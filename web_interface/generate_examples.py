"""Select recognizable example drawings from the Quick Draw dataset."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def generate_examples(model_path, data_dir, output_dir, samples_per_category, max_samples, batch_size):
    model = tf.keras.models.load_model(model_path, compile=False)
    labels = json.loads(model_path.with_suffix(".labels.json").read_text())
    if len(labels) != model.output_shape[-1]:
        raise ValueError("Model outputs and category labels disagree.")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    input_shape = model.input_shape[1:]

    @tf.function(input_signature=[tf.TensorSpec((None, *input_shape), tf.float32)])
    def probabilities(images):
        return tf.nn.softmax(model(images, training=False))

    examples = {}
    for class_id, category in enumerate(labels):
        data = np.load(data_dir / f"{category}.npy", mmap_mode="r")
        candidate_indices = rng.choice(len(data), min(max_samples, len(data)), replace=False)
        initial_count = min(samples_per_category, len(candidate_indices))
        checked = 0
        best = None

        # Prefer a correct prediction, then the highest probability for the true category.
        # Search additional drawings if the initial sample has no correct predictions.
        while checked < len(candidate_indices):
            target = initial_count if checked == 0 else min(checked + samples_per_category, len(candidate_indices))
            for start in range(checked, target, batch_size):
                indices = candidate_indices[start:min(start + batch_size, target)]
                pixels = data[indices].astype(np.float32) / 255.0
                scores = probabilities(pixels.reshape((-1, *input_shape))).numpy()
                predictions = scores.argmax(axis=1)
                for index, predicted, confidence in zip(indices, predictions, scores[:, class_id]):
                    rank = (predicted == class_id, float(confidence))
                    if best is None or rank > best[0]:
                        best = (rank, int(index), int(predicted))
            checked = target
            if best[0][0]:
                break

        (_, confidence), index, predicted = best
        image_path = output_dir / f"{category}.png"
        if not cv2.imwrite(str(image_path), data[index].reshape(64, 64)):
            raise OSError(f"Could not write {image_path}")
        examples[category] = {
            "index": index,
            "confidence": confidence,
            "predicted": labels[predicted],
            "candidates": checked,
        }
        if (class_id + 1) % 25 == 0 or class_id + 1 == len(labels):
            print(f"Selected {class_id + 1}/{len(labels)} categories", flush=True)

    manifest = {
        "model": model_path.name,
        "examples": examples,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root.parent / "saved_models/model_345_best.keras")
    parser.add_argument("--data", type=Path, default=root.parent / "Data")
    parser.add_argument("--output", type=Path, default=root / "examples")
    parser.add_argument("--samples-per-category", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not 0 < args.samples_per_category <= args.max_samples or args.batch_size < 1:
        parser.error("Use positive sample and batch sizes, with max-samples at least samples-per-category.")
    generate_examples(args.model, args.data, args.output, args.samples_per_category, args.max_samples, args.batch_size)
