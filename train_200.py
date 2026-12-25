"""Dedicated 200-category Quick Draw CNN trainer with balanced chunked loading.

Key features:
- Strictly locked to the 200 categories defined in categories_200.json.
- Validates every category against Data/*.npy and web_interface/examples/*.png
  so the exported .labels.json always matches what the UI expects.
- Loads training data in memory-safe, balanced chunks that include ALL 200
  categories equally (avoiding catastrophic forgetting across partial-class chunks).
- Trains a compact VGG-style CNN with BatchNormalization for fast convergence,
  then folds BatchNormalization into Conv2D/Dense weights when saving
  best_200.keras so web_interface/export_model.py and the browser WASM worker
  can load it directly with zero changes.
- Resumes cleanly from runs/model_200_v2/ without overwriting saved_models/best_200.keras.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
    ReLU,
)

ROOT = Path(__file__).resolve().parent
CATEGORIES_FILE = ROOT / "categories_200.json"
DATA_DIR = ROOT / "Data"
EXAMPLES_DIR = ROOT / "web_interface" / "examples"
SAVED_MODELS_DIR = ROOT / "saved_models"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "model_200_v2"

EXPECTED_CATEGORIES = 200
IMAGE_SIDE = 64
FLAT_PIXELS = IMAGE_SIDE * IMAGE_SIDE
# Matches train.py holdout layout so validation/test scores are directly comparable.
TEST_PER_CLASS = 100
VAL_PER_CLASS = 100
TRAIN_START = TEST_PER_CLASS + VAL_PER_CLASS

DEFAULT_PER_CLASS = 250  # 200 * 250 = 50,000 uint8 images (~200 MB RAM)
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS_PER_CHUNK = 2
DEFAULT_PATIENCE = 3
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LABEL_SMOOTHING = 0.05
DEFAULT_AUGMENT_SHIFT = 2
WARMUP_CHUNKS = 2
CV_HISTORY_FIELDS = (
    "chunk",
    "epoch",
    "lr",
    "train_loss",
    "train_acc",
    "train_top5",
    "val_loss",
    "val_acc",
    "val_top5",
    "is_best",
)


def _install_numpy1_keras_compat() -> None:
    """Work around Keras 3.16 passing copy=None to np.array() under NumPy 1.x."""
    if tuple(int(p) for p in np.__version__.split(".")[:2]) >= (2, 0):
        return
    try:
        from keras.src.backend.common.variables import Variable
    except Exception:
        return

    def _compat_array(self, dtype=None, *, copy=None):
        arr = np.asarray(self.value.__array__())
        if copy is None:
            return np.array(arr, dtype=dtype)
        return np.array(arr, dtype=dtype, copy=copy)

    Variable.__array__ = _compat_array


_install_numpy1_keras_compat()


def categories_digest(categories: list[str]) -> str:
    payload = json.dumps(categories, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_and_validate_categories(
    categories_file: Path = CATEGORIES_FILE,
    data_dir: Path = DATA_DIR,
    examples_dir: Path = EXAMPLES_DIR,
    check_examples: bool = True,
) -> tuple[list[str], list[Path], int, str]:
    """Load categories_200.json and verify data and UI assets exist in order."""
    if not categories_file.is_file():
        raise FileNotFoundError(f"Missing categories file: {categories_file}")

    raw = json.loads(categories_file.read_text(encoding="utf-8"))
    categories = raw["categories"] if isinstance(raw, dict) else raw
    if not isinstance(categories, list) or len(categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected exactly {EXPECTED_CATEGORIES} categories in {categories_file}, "
            f"found {len(categories) if isinstance(categories, list) else type(categories).__name__}."
        )
    if any(not isinstance(c, str) or not c.strip() for c in categories):
        raise ValueError("All category names must be non-empty strings.")
    if len(set(categories)) != EXPECTED_CATEGORIES:
        raise ValueError("Duplicate category names found in categories_200.json.")

    files: list[Path] = []
    missing_data: list[str] = []
    missing_examples: list[str] = []
    counts: list[int] = []

    for name in categories:
        npy_path = data_dir / f"{name}.npy"
        if not npy_path.is_file():
            missing_data.append(name)
        else:
            arr = np.load(npy_path, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[1] != FLAT_PIXELS or arr.dtype != np.uint8:
                raise ValueError(
                    f"Unexpected array in {npy_path}: shape={arr.shape}, dtype={arr.dtype}. "
                    f"Expected (N, {FLAT_PIXELS}) uint8."
                )
            counts.append(int(arr.shape[0]))
            files.append(npy_path)

        if check_examples and examples_dir.is_dir():
            if not (examples_dir / f"{name}.png").is_file():
                missing_examples.append(name)

    if missing_data:
        raise FileNotFoundError(
            f"Missing .npy files for {len(missing_data)} categories: {missing_data[:10]}"
        )
    if missing_examples:
        raise FileNotFoundError(
            f"Missing UI gallery PNGs for {len(missing_examples)} categories: {missing_examples[:10]}"
        )

    min_count = min(counts)
    if min_count <= TRAIN_START:
        raise ValueError(
            f"Each category needs more than {TRAIN_START} drawings, found minimum {min_count}."
        )

    return categories, files, min_count, categories_digest(categories)


def load_balanced_chunk(
    files: list[Path], start: int, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load an equal slice [start:start+count] from ALL 200 categories into uint8 RAM."""
    num_classes = len(files)
    total = num_classes * count
    X = np.empty((total, IMAGE_SIDE, IMAGE_SIDE, 1), dtype=np.uint8)
    y = np.empty((total,), dtype=np.int32)

    for class_id, path in enumerate(files):
        chunk = np.load(path, mmap_mode="r")[start : start + count]
        if len(chunk) != count:
            raise ValueError(
                f"Expected {count} drawings from {path} at [{start}:{start + count}], got {len(chunk)}."
            )
        lo = class_id * count
        hi = lo + count
        X[lo:hi] = chunk.reshape(count, IMAGE_SIDE, IMAGE_SIDE, 1)
        y[lo:hi] = class_id

    return X, y


def _augment_sketch(images: tf.Tensor, max_shift: int) -> tf.Tensor:
    """Apply safe sketch augmentations: small shift and stroke-intensity jitter."""
    x = images
    if max_shift > 0:
        padded = tf.pad(
            x, [[0, 0], [max_shift, max_shift], [max_shift, max_shift], [0, 0]]
        )
        batch_size = tf.shape(x)[0]
        x = tf.image.random_crop(padded, [batch_size, IMAGE_SIDE, IMAGE_SIDE, 1])
    # Simulate slightly lighter/heavier strokes without changing sketch geometry.
    gain = tf.random.uniform([tf.shape(x)[0], 1, 1, 1], 0.85, 1.15, dtype=tf.float32)
    return tf.clip_by_value(x * gain, 0.0, 1.0)


def make_dataset(
    X_u8: np.ndarray,
    y_i32: np.ndarray,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
    augment_shift: int = 0,
    augment: bool = False,
) -> tf.data.Dataset:
    """Stream uint8 images in shuffled balanced batches, scaling to float32 per batch."""
    n = len(y_i32)
    order = rng.permutation(n) if shuffle else np.arange(n, dtype=np.int64)

    def gen():
        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            yield X_u8[idx], y_i32[idx]

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec((None, IMAGE_SIDE, IMAGE_SIDE, 1), tf.uint8),
            tf.TensorSpec((None,), tf.int32),
        ),
    )

    def preprocess(images: tf.Tensor, labels: tf.Tensor):
        x = tf.cast(images, tf.float32) * (1.0 / 255.0)
        if augment:
            x = _augment_sketch(x, augment_shift)
        y_onehot = tf.one_hot(labels, EXPECTED_CATEGORIES, dtype=tf.float32)
        return x, y_onehot

    steps = (n + batch_size - 1) // batch_size
    ds = (
        ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .apply(tf.data.experimental.assert_cardinality(steps))
        .prefetch(tf.data.AUTOTUNE)
    )
    if shuffle:
        opts = tf.data.Options()
        opts.experimental_deterministic = False
        ds = ds.with_options(opts)
    return ds


def scheduled_learning_rate(
    start_pos: int, chunk_index: int, min_count: int, base_lr: float
) -> float:
    """Linear warmup over the first chunks, then cosine decay across the pass."""
    if chunk_index < WARMUP_CHUNKS:
        fraction = (chunk_index + 1) / WARMUP_CHUNKS
        return float(base_lr * (0.2 + 0.8 * fraction))
    progress = (start_pos - TRAIN_START) / max(1, min_count - TRAIN_START)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = base_lr * 0.05
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * progress)))


def append_cv_history(csv_path: Path, row: dict) -> None:
    write_header = not csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CV_HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_training_model(learning_rate: float = DEFAULT_LR) -> Sequential:
    """Compact VGG-style CNN with BatchNorm that folds cleanly for the browser UI.

    Spatial progression: 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> Flatten(1024) -> Dense(384) -> Dense(200)
    Uses AdamW (decoupled weight decay + global gradient clipping), label smoothing,
    and Top-1 / Top-5 metrics matching the browser UI.
    After BN folding: ~1.37M params (~2.6 MB int16 weights.i16.bin in the browser).
    """
    model = Sequential(
        [
            Input(shape=(IMAGE_SIDE, IMAGE_SIDE, 1), name="sketch"),
            # Stage 1: 64x64 -> 32x32
            Conv2D(32, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            MaxPooling2D(2),
            # Stage 2: 32x32 -> 16x16
            Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            MaxPooling2D(2),
            # Stage 3: 16x16 -> 8x8 (stacked 3x3 for larger receptive field)
            Conv2D(96, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            Conv2D(96, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            MaxPooling2D(2),
            # Stage 4: 8x8 -> 4x4
            Conv2D(160, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            Conv2D(160, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            MaxPooling2D(2),
            # Stage 5: 4x4 -> 2x2
            Conv2D(256, 3, padding="same", use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            MaxPooling2D(2),
            # Compact spatial head: preserves quadrant layout (2x2x256 = 1024)
            Flatten(),
            Dropout(0.35),
            Dense(384, use_bias=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            ReLU(),
            Dropout(0.35),
            Dense(EXPECTED_CATEGORIES, activation="linear", name="logits"),
        ],
        name="quick_draw_200_v2",
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=DEFAULT_WEIGHT_DECAY,
            global_clipnorm=1.0,
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=DEFAULT_LABEL_SMOOTHING
        ),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5"),
        ],
    )
    return model


def _fold_bn_params(
    kernel: np.ndarray,
    bias: np.ndarray | None,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float,
    is_conv: bool,
) -> tuple[np.ndarray, np.ndarray]:
    scale = gamma / np.sqrt(var + eps)
    if is_conv:
        folded_kernel = kernel * scale.reshape(1, 1, 1, -1)
    else:
        folded_kernel = kernel * scale.reshape(1, -1)
    base_bias = np.zeros_like(mean) if bias is None else bias
    folded_bias = (base_bias - mean) * scale + beta
    return folded_kernel.astype(np.float32), folded_bias.astype(np.float32)


def export_folded_inference_model(train_model: Sequential, verify: bool = True) -> Sequential:
    """Fold BatchNormalization layers into preceding Conv2D/Dense layers.

    Produces a pure Conv2D + MaxPooling2D + Flatten + Dense Sequential model
    directly supported by web_interface/export_model.py and inference-worker.js.
    """
    src_layers = list(train_model.layers)
    dst_layers: list[tf.keras.layers.Layer] = [Input(shape=(IMAGE_SIDE, IMAGE_SIDE, 1))]
    weight_assignments: list[tuple[int, list[np.ndarray]]] = []

    i = 0
    while i < len(src_layers):
        layer = src_layers[i]
        if isinstance(layer, Dropout):
            i += 1
            continue
        if isinstance(layer, Flatten):
            dst_layers.append(Flatten())
            i += 1
            continue
        if isinstance(layer, MaxPooling2D):
            dst_layers.append(
                MaxPooling2D(
                    pool_size=layer.pool_size,
                    strides=layer.strides,
                    padding=layer.padding,
                )
            )
            i += 1
            continue
        if isinstance(layer, (Conv2D, Dense)):
            is_conv = isinstance(layer, Conv2D)
            has_bn = (
                i + 2 < len(src_layers)
                and isinstance(src_layers[i + 1], BatchNormalization)
                and isinstance(src_layers[i + 2], ReLU)
            )
            raw_weights = layer.get_weights()
            kernel = raw_weights[0]
            bias = raw_weights[1] if layer.use_bias else None

            if has_bn:
                bn = src_layers[i + 1]
                gamma, beta, mean, var = bn.get_weights()
                folded_k, folded_b = _fold_bn_params(
                    kernel, bias, gamma, beta, mean, var, bn.epsilon, is_conv=is_conv
                )
                activation = "relu"
                step = 3
            else:
                folded_k = kernel.astype(np.float32)
                folded_b = (
                    np.zeros(kernel.shape[-1], dtype=np.float32)
                    if bias is None
                    else bias.astype(np.float32)
                )
                activation = layer.activation.__name__
                step = 1

            if is_conv:
                new_layer = Conv2D(
                    filters=layer.filters,
                    kernel_size=layer.kernel_size,
                    strides=layer.strides,
                    padding=layer.padding,
                    use_bias=True,
                    activation=activation,
                )
            else:
                new_layer = Dense(
                    units=layer.units,
                    use_bias=True,
                    activation=activation,
                )
            weight_assignments.append((len(dst_layers), [folded_k, folded_b]))
            dst_layers.append(new_layer)
            i += step
            continue

        raise ValueError(f"Unexpected layer during BN folding: {type(layer).__name__}")

    folded = Sequential(dst_layers, name="quick_draw_200_inference")
    for idx, weights in weight_assignments:
        folded.layers[idx - 1].set_weights(weights)

    if verify:
        rng = np.random.default_rng(0)
        probe = rng.random((4, IMAGE_SIDE, IMAGE_SIDE, 1), dtype=np.float32)
        expected = train_model(probe, training=False).numpy()
        actual = folded(probe, training=False).numpy()
        max_diff = float(np.max(np.abs(expected - actual)))
        if max_diff > 1e-4:
            raise RuntimeError(
                f"BatchNorm folding mismatch: max abs diff = {max_diff:.3e}"
            )

    return folded


def atomic_save_model(model: Sequential, path: Path) -> None:
    tmp = path.with_suffix(".tmp.keras")
    try:
        model.save(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path: Path, data: dict | list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def estimate_ram_mb(per_class: int) -> float:
    return (EXPECTED_CATEGORIES * per_class * FLAT_PIXELS) / (1024**2)


def promote_to_saved_models(output_dir: Path) -> None:
    """Copy best_200.keras + best_200.labels.json into saved_models/ with backup."""
    src_model = output_dir / "best_200.keras"
    src_labels = output_dir / "best_200.labels.json"
    if not src_model.is_file() or not src_labels.is_file():
        raise FileNotFoundError(f"Missing best_200 artifacts in {output_dir}")

    SAVED_MODELS_DIR.mkdir(exist_ok=True)
    dst_model = SAVED_MODELS_DIR / "best_200.keras"
    dst_labels = SAVED_MODELS_DIR / "best_200.labels.json"

    if dst_model.is_file():
        backup = SAVED_MODELS_DIR / "best_200.prev.keras"
        shutil.copy2(dst_model, backup)
        print(f"Backed up previous checkpoint to {backup}")

    shutil.copy2(src_labels, dst_labels)
    shutil.copy2(src_model, dst_model)
    print(f"Promoted {src_model} -> {dst_model}")
    print("Next step to update the web UI:")
    print("  python web_interface/export_model.py")


def train(args: argparse.Namespace) -> None:
    categories, files, min_count, digest = load_and_validate_categories(
        check_examples=not args.skip_example_check
    )
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_model_path = output_dir / "latest_200_train.keras"
    best_model_path = output_dir / "best_200.keras"
    best_labels_path = output_dir / "best_200.labels.json"
    state_path = output_dir / "training_state.json"
    cv_history_path = output_dir / "cv_history.csv"

    chunk_mb = estimate_ram_mb(args.per_class)
    val_mb = estimate_ram_mb(VAL_PER_CLASS)
    print(f"Categories: {len(categories)} (validated against Data/*.npy)")
    print(f"Chunk size: {args.per_class}/class x 200 = {args.per_class * 200:,} drawings (~{chunk_mb:.1f} MB uint8 RAM)")
    print(f"Val/Test:   {VAL_PER_CLASS}/class each (~{val_mb:.1f} MB uint8 RAM)")
    print(f"Available training drawings per class: {min_count - TRAIN_START:,}")
    print(f"Output directory: {output_dir}")

    if args.verify_only:
        model = build_training_model(args.lr)
        folded = export_folded_inference_model(model, verify=True)
        print(f"Training params:  {model.count_params():,}")
        print(f"Inference params: {folded.count_params():,} (~{folded.count_params() * 2 / 1024**2:.2f} MB int16)")
        print("BN folding verification passed (max diff < 1e-4).")
        print("Note: labels match web_interface/examples/*.png and categories_200.json.")
        return

    rng = np.random.default_rng(args.seed)

    # Restore state if resuming a prior run.
    state = {
        "schema": 2,
        "categories_sha256": digest,
        "next_start": TRAIN_START,
        "best_val_accuracy": -1.0,
        "best_val_top5": -1.0,
        "best_val_chunk": 0,
        "chunks_completed": 0,
        "per_class": args.per_class,
    }
    if train_model_path.is_file() and state_path.is_file() and not args.fresh:
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        if saved_state.get("categories_sha256") != digest:
            raise ValueError(
                "categories_200.json changed since the saved run started. "
                "Pass --fresh or choose a new --output-dir."
            )
        state.update(saved_state)
        model = tf.keras.models.load_model(train_model_path)
        print(
            f"Resuming from chunk start={state['next_start']:,} "
            f"(best CV top-1: {state['best_val_accuracy']:.2%}, "
            f"top-5: {state['best_val_top5']:.2%}, "
            f"chunks done: {state['chunks_completed']})"
        )
    else:
        if args.fresh and cv_history_path.is_file():
            cv_history_path.unlink()
        model = build_training_model(args.lr)
        save_json(best_labels_path, categories)

    if state["next_start"] >= min_count:
        print("All training chunks have been completed! Wrapping back to the start for another pass.")
        state["next_start"] = TRAIN_START

    # Preload held-out cross-validation set once in compact uint8 (~78 MB).
    X_val, y_val = load_balanced_chunk(files, TEST_PER_CLASS, VAL_PER_CLASS)
    val_ds = make_dataset(X_val, y_val, args.batch_size, shuffle=False, rng=rng)
    val_total = len(y_val)

    start_pos = int(state["next_start"])
    chunks_run = 0
    max_chunks = args.max_chunks
    active_chunk = 0
    active_lr = args.lr

    class CrossValReporter(tf.keras.callbacks.Callback):
        """Log a clear cross-validation report every epoch and save the best folded model."""

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            train_loss = float(logs.get("loss", float("nan")))
            train_acc = float(logs.get("accuracy", float("nan")))
            train_top5 = float(logs.get("top5", float("nan")))
            val_loss = float(logs.get("val_loss", float("nan")))
            val_acc = float(logs.get("val_accuracy", float("nan")))
            val_top5 = float(logs.get("val_top5", float("nan")))

            prev_best = state["best_val_accuracy"]
            is_best = val_acc > prev_best
            delta_str = (
                f"NEW BEST (+{(val_acc - max(0.0, prev_best)) * 100:.2f} pts)"
                if is_best
                else f"{(val_acc - prev_best) * 100:+.2f} pts vs best"
            )
            if is_best:
                folded = export_folded_inference_model(self.model, verify=True)
                save_json(best_labels_path, categories)
                atomic_save_model(folded, best_model_path)
                state["best_val_accuracy"] = val_acc
                state["best_val_top5"] = val_top5
                state["best_val_chunk"] = active_chunk
                save_json(state_path, state)
                del folded

            append_cv_history(
                cv_history_path,
                {
                    "chunk": active_chunk,
                    "epoch": epoch + 1,
                    "lr": f"{active_lr:.6e}",
                    "train_loss": f"{train_loss:.5f}",
                    "train_acc": f"{train_acc:.5f}",
                    "train_top5": f"{train_top5:.5f}",
                    "val_loss": f"{val_loss:.5f}",
                    "val_acc": f"{val_acc:.5f}",
                    "val_top5": f"{val_top5:.5f}",
                    "is_best": int(is_best),
                },
            )

            print(
                f"\n--- Cross-Validation | Chunk {active_chunk} Epoch {epoch + 1}/{args.epochs} "
                f"(held-out val: {val_total:,} drawings) ---\n"
                f"  Train : loss={train_loss:.4f} | top1={train_acc:.2%} | top5={train_top5:.2%}\n"
                f"  Val   : loss={val_loss:.4f} | top1={val_acc:.2%} | top5={val_top5:.2%}\n"
                f"  Gap   : loss={train_loss - val_loss:+.4f} | top1={(train_acc - val_acc) * 100:+.2f} pts\n"
                f"  Best  : top1={state['best_val_accuracy']:.2%} ({delta_str}) | "
                f"top5={state['best_val_top5']:.2%} (chunk {state['best_val_chunk']})"
                + (f"\n  Saved : {best_model_path.name}" if is_best else "")
            )

    try:
        while start_pos < min_count:
            if max_chunks is not None and chunks_run >= max_chunks:
                print(f"Reached --max-chunks={max_chunks}.")
                break

            count = min(args.per_class, min_count - start_pos)
            if count < args.batch_size and start_pos + count == min_count:
                # Skip tiny trailing remainder to keep chunks balanced.
                break

            active_chunk = state["chunks_completed"] + 1
            active_lr = scheduled_learning_rate(
                start_pos, state["chunks_completed"], min_count, args.lr
            )
            model.optimizer.learning_rate.assign(active_lr)

            print(
                f"\n=== Chunk {active_chunk} | "
                f"drawings [{start_pos:,}:{start_pos + count:,}] x 200 classes "
                f"({count * 200:,} samples, lr={active_lr:.2e}) ==="
            )
            t0 = time.perf_counter()
            X_train, y_train = load_balanced_chunk(files, start_pos, count)
            train_ds = make_dataset(
                X_train,
                y_train,
                args.batch_size,
                shuffle=True,
                rng=rng,
                augment_shift=args.shift,
                augment=True,
            )
            print(f"Loaded balanced chunk in {time.perf_counter() - t0:.1f}s")

            model.fit(
                train_ds,
                epochs=args.epochs,
                validation_data=val_ds,
                shuffle=False,
                callbacks=[
                    CrossValReporter(),
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_accuracy",
                        mode="max",
                        patience=args.patience,
                        restore_best_weights=True,
                    ),
                ],
            )

            del train_ds, X_train, y_train
            gc.collect()

            start_pos += count
            chunks_run += 1
            state["next_start"] = start_pos
            state["chunks_completed"] += 1
            atomic_save_model(model, train_model_path)
            save_json(state_path, state)
    except KeyboardInterrupt:
        print("\nInterrupted by user — latest completed chunk and best model are safely saved.")

    # Release validation arrays before loading test arrays to keep peak RAM low.
    del val_ds, X_val, y_val
    gc.collect()

    if best_model_path.is_file():
        print(f"\nEvaluating best folded model on held-out test set ({TEST_PER_CLASS}/class)...")
        X_test, y_test = load_balanced_chunk(files, 0, TEST_PER_CLASS)
        test_ds = make_dataset(X_test, y_test, args.batch_size, shuffle=False, rng=rng)
        best_model = tf.keras.models.load_model(best_model_path, compile=False)
        best_model.compile(
            loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
            metrics=[
                tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5"),
            ],
        )
        _, test_acc, test_top5 = best_model.evaluate(test_ds, verbose=1)
        print(
            f"\n=== Final Summary ===\n"
            f"  Best CV (val) : top1={state['best_val_accuracy']:.2%} | top5={state['best_val_top5']:.2%} (chunk {state['best_val_chunk']})\n"
            f"  Test (heldout): top1={test_acc:.2%} | top5={test_top5:.2%}\n"
            f"  CV history    : {cv_history_path}\n"
            f"  Best model    : {best_model_path}\n"
            f"  Labels        : {best_labels_path}"
        )
        print(
            "\nTo export this model alone for testing:\n"
            f"  python web_interface/export_model.py --model {best_model_path} "
            f"--labels {best_labels_path} --output web_interface/models/200"
        )
        if args.promote:
            promote_to_saved_models(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-class",
        type=int,
        default=DEFAULT_PER_CLASS,
        help="Drawings loaded per category in each balanced chunk (default: 250 -> ~200 MB RAM).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS_PER_CHUNK,
        help="Max epochs per chunk before advancing to the next chunk (default: 2).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size (default: 64).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help="Early-stopping patience per chunk (default: 3).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="Initial learning rate for cosine decay (default: 1e-3).",
    )
    parser.add_argument(
        "--shift",
        type=int,
        default=DEFAULT_AUGMENT_SHIFT,
        help="Max random translation augmentation in pixels (default: 2; 0 disables).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Stop after running this many chunks (useful for short sessions).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for checkpoints and training state (default: runs/model_200_v2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from scratch instead of resuming from latest_200_train.keras.",
    )
    parser.add_argument(
        "--skip-example-check",
        action="store_true",
        help="Skip checking web_interface/examples/*.png.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate categories, print RAM/param estimates, and verify BN folding without training.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy best_200.keras & labels into saved_models/ (backing up previous best_200.keras).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.per_class < 1 or args.epochs < 1 or args.batch_size < 1:
        sys.exit("--per-class, --epochs, and --batch-size must be positive.")
    train(args)
