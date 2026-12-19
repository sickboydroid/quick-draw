"""Export Keras drawing classifiers for the browser inference worker."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import load_model


def export_model(model_path, labels_path, output_dir):
    model = load_model(model_path, compile=False)
    labels = json.loads(Path(labels_path).read_text())
    input_shape = list(model.input_shape[1:])
    if len(input_shape) == 1:
        side = math.isqrt(input_shape[0])
        if side * side != input_shape[0]:
            raise ValueError("Expected a flattened square image")
    elif len(input_shape) == 3 and input_shape[0] == input_shape[1] and input_shape[2] == 1:
        side = input_shape[0]
    else:
        raise ValueError("Expected a square grayscale image")
    if len(labels) != model.output_shape[-1]:
        raise ValueError("Model output size does not match the labels")

    layers = []
    weights = []
    offset = 0
    for layer in model.layers:
        if isinstance(layer, Dropout):
            continue  # Dropout is inactive during inference.
        if isinstance(layer, Flatten):
            if layer.data_format != "channels_last":
                raise ValueError("Only channels-last flattening is supported")
            layers.append({"type": "flatten"})
            continue
        if isinstance(layer, MaxPooling2D):
            if layer.data_format != "channels_last":
                raise ValueError("Only channels-last pooling is supported")
            layers.append({"type": "maxPool2d", "poolSize": list(layer.pool_size),
                           "strides": list(layer.strides), "padding": layer.padding})
            continue
        if isinstance(layer, Conv2D):
            if layer.data_format != "channels_last" or layer.groups != 1 or layer.dilation_rate != (1, 1):
                raise ValueError("Unsupported convolution configuration")
            config = {"type": "conv2d", "strides": list(layer.strides), "padding": layer.padding}
        elif isinstance(layer, Dense):
            config = {"type": "dense"}
        else:
            raise ValueError(f"Unsupported layer: {type(layer).__name__}")

        kernel, bias = layer.get_weights()
        activation = layer.activation.__name__
        if activation not in {"relu", "linear"}:
            raise ValueError(f"Unsupported activation: {activation}")
        config.update({
            "activation": activation,
            "kernelShape": list(kernel.shape),
            "kernelOffset": offset,
            "biasOffset": offset + int(kernel.size),
            "biasSize": int(bias.size),
        })
        layers.append(config)
        weights.extend([kernel.ravel(), bias.ravel()])
        offset += kernel.size + bias.size

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.concatenate(weights).astype("<f4").tofile(output_dir / "weights.bin")
    metadata = {
        "sourceModel": Path(model_path).name,
        "side": side,
        "inputShape": input_shape,
        "labels": labels,
        "layers": layers,
        "weightCount": offset,
    }
    (output_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=root)
    args = parser.parse_args()
    export_model(args.model, args.labels, args.output)
