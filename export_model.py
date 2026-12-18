"""Export a trained Keras dense model for the static web demo."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model


def export_model(model_path, labels_path, output_dir):
    model = load_model(model_path, compile=False)
    labels = json.loads(Path(labels_path).read_text())
    side = math.isqrt(model.input_shape[-1])
    if side * side != model.input_shape[-1] or len(labels) != model.output_shape[-1]:
        raise ValueError("Model input or output size does not match the labels")

    layers = []
    offset = 0
    weights = []
    for layer in model.layers:
        kernel, bias = layer.get_weights()
        activation = layer.activation.__name__
        if activation not in {"relu", "linear"}:
            raise ValueError(f"Unsupported activation: {activation}")
        layers.append({
            "units": int(bias.size),
            "activation": activation,
            "kernelOffset": offset,
            "biasOffset": offset + int(kernel.size),
        })
        weights.extend([kernel.ravel(), bias.ravel()])
        offset += kernel.size + bias.size

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.concatenate(weights).astype("<f4").tofile(output_dir / "weights.bin")
    metadata = {"side": side, "labels": labels, "layers": layers, "weightCount": offset}
    (output_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root / "saved_models/best.keras")
    parser.add_argument("--labels", type=Path, default=root / "saved_models/best.labels.json")
    parser.add_argument("--output", type=Path, default=root / "web_interface")
    args = parser.parse_args()
    export_model(args.model, args.labels, args.output)
