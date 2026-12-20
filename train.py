"""Train a Quick Draw CNN and keep the best validation checkpoint."""

import argparse
import json
from pathlib import Path
import select
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D


ROOT = Path(__file__).resolve().parent
HOLDOUT = 100
BATCH_SIZE = 64
PATIENCE = 3
GROUP_BYTES = 128 * 1024**2


def select_categories(num_categories):
    available = {file.stem: file for file in sorted((ROOT / "Data").glob("*.npy"))}
    if not 1 <= num_categories <= len(available):
        raise ValueError(f"Choose between 1 and {len(available)} available categories.")
    if num_categories == 200:
        mapping = json.loads((ROOT / "categories_200.json").read_text())["categories"]
    else:
        mapping = list(available)[:num_categories]

    files = [available[category] for category in mapping]
    counts = []
    for file in files:
        data = np.load(file, mmap_mode="r")
        if data.ndim != 2 or data.shape[1] != 64 * 64 or data.dtype != np.uint8:
            raise ValueError(f"Unexpected drawing data in {file}")
        counts.append(len(data))

    if min(counts) <= 2 * HOLDOUT:
        raise ValueError("Not enough drawings for training, validation and testing.")
    return files, mapping, min(counts)


def make_dataset(files, start, count, rng, shuffle=False):
    # Keep the packed uint8 drawings for each group within a fixed memory budget.
    group_size = max(1, min(100, GROUP_BYTES // (count * 64 * 64), len(files)))

    def batches():
        class_ids = np.arange(len(files), dtype=np.int32)
        if shuffle:
            rng.shuffle(class_ids)

        for offset in range(0, len(files), group_size):
            group = class_ids[offset:offset + group_size]
            X = np.empty((len(group) * count, 64, 64, 1), dtype=np.uint8)
            y = np.repeat(group, count)
            for index, class_id in enumerate(group):
                data = np.load(files[class_id], mmap_mode="r")[start:start + count]
                X[index * count:(index + 1) * count] = data.reshape(count, 64, 64, 1)

            order = rng.permutation(len(y)) if shuffle else np.arange(len(y))
            for index in range(0, len(y), BATCH_SIZE):
                selected = order[index:index + BATCH_SIZE]
                yield X[selected].astype(np.float32) / 255.0, y[selected]

    steps = sum(
        (min(group_size, len(files) - offset) * count + BATCH_SIZE - 1) // BATCH_SIZE
        for offset in range(0, len(files), group_size)
    )
    dataset = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((None, 64, 64, 1), tf.float32),
            tf.TensorSpec((None,), tf.int32),
        ),
    )
    return dataset.apply(tf.data.experimental.assert_cardinality(steps)).prefetch(1)


def build_model(num_categories):
    compact = num_categories <= 20
    filters = (32, 64, 64) if compact else (32, 64, 128, 128)
    layers = [Input(shape=(64, 64, 1))]
    for count in filters:
        layers.extend([Conv2D(count, 3, padding="same", activation="relu"), MaxPooling2D(2)])
    layers.extend([
        Flatten(),
        Dense(128 if compact else 256, activation="relu"),
        Dropout(0.3 if compact else 0.5),
        Dense(num_categories),
    ])
    model = Sequential(layers, name=f"quick_draw_{num_categories}")
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


class SaveBest(tf.keras.callbacks.Callback):
    def __init__(self, path, mapping, accuracy):
        super().__init__()
        self.path = path
        self.mapping = mapping
        self.accuracy = accuracy

    def on_epoch_end(self, epoch, logs=None):
        accuracy = logs["val_accuracy"]
        if not accuracy > self.accuracy:
            return

        temporary = self.path.with_suffix(".tmp.keras")
        try:
            self.model.save(temporary)
            self.path.with_suffix(".labels.json").write_text(json.dumps(self.mapping, indent=2) + "\n")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

        self.accuracy = float(accuracy)
        print(f"\nNew best validation accuracy: {self.accuracy:.2%}")


def wait_for_next_stage(seconds=10):
    if not sys.stdin.isatty():
        return True
    print(f"Next stage in {seconds}s. Enter n to stop, or press Enter to continue.", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], seconds)
    return not ready or sys.stdin.readline().strip().lower() != "n"


def train(num_categories=200, samples_per_class=250, epochs_per_stage=15):
    if samples_per_class < 1 or epochs_per_stage < 1:
        raise ValueError("Samples and epochs must be positive.")

    files, mapping, min_count = select_categories(num_categories)
    train_start = 2 * HOLDOUT
    rng = np.random.default_rng(42)
    validation_data = make_dataset(files, HOLDOUT, HOLDOUT, rng)
    test_data = make_dataset(files, 0, HOLDOUT, rng)

    saved_models = ROOT / "saved_models"
    saved_models.mkdir(exist_ok=True)
    best_path = saved_models / f"best_{num_categories}.keras"
    if num_categories == 345:
        best_path = saved_models / "model_345_best.keras"

    best_accuracy = -1.0
    if best_path.exists():
        saved_mapping = json.loads(best_path.with_suffix(".labels.json").read_text())
        if saved_mapping != mapping:
            raise ValueError("Saved checkpoint labels do not match the selected categories.")
        model = tf.keras.models.load_model(best_path)
        best_accuracy = model.evaluate(validation_data, verbose=0)[1]
        print(f"Continuing from {best_path.name} at {best_accuracy:.2%} validation accuracy")
    else:
        model = build_model(num_categories)

    model.summary()
    print(f"{num_categories} categories, {min_count - train_start:,} training drawings each")
    save_best = SaveBest(best_path, mapping, best_accuracy)

    for start in range(train_start, min_count, samples_per_class):
        count = min(samples_per_class, min_count - start)
        print(f"Training drawings {start:,}-{start + count - 1:,} from each category")
        train_data = make_dataset(files, start, count, rng, shuffle=True)
        model.fit(
            train_data,
            epochs=epochs_per_stage,
            validation_data=validation_data,
            shuffle=False,
            callbacks=[
                save_best,
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    mode="max",
                    patience=PATIENCE,
                    restore_best_weights=True,
                ),
            ],
        )
        del train_data
        if start + count < min_count and not wait_for_next_stage():
            break

    print(f"Best checkpoint: {best_path}")
    best_model = tf.keras.models.load_model(best_path)
    _, accuracy = best_model.evaluate(test_data, verbose=1)
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", type=int, default=200, help="Number of categories")
    parser.add_argument("--samples", type=int, default=250, help="New drawings per category in each stage")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum epochs per stage")
    args = parser.parse_args()
    train(args.categories, args.samples, args.epochs)
