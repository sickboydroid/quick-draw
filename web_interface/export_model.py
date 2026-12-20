"""Export Keras drawing classifiers for the browser inference worker."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import load_model


def quantize_weights(values):
    """Store each weight tensor as signed 16-bit values with its own scale."""
    scale = float(np.max(np.abs(values))) / 32767 or 1.0
    encoded = np.clip(np.rint(values / scale), -32767, 32767).astype("<i2")
    return encoded.ravel(), scale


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
        encoded_kernel, kernel_scale = quantize_weights(kernel)
        encoded_bias, bias_scale = quantize_weights(bias)
        config.update({
            "activation": activation,
            "kernelScale": kernel_scale,
            "biasScale": bias_scale,
            "kernelShape": list(kernel.shape),
            "kernelOffset": offset,
            "biasOffset": offset + int(kernel.size),
            "biasSize": int(bias.size),
        })
        layers.append(config)
        weights.extend([encoded_kernel, encoded_bias])
        offset += kernel.size + bias.size

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.concatenate(weights).astype("<i2").tofile(output_dir / "weights.i16.bin")
    metadata = {
        "sourceModel": Path(model_path).name,
        "side": side,
        "inputShape": input_shape,
        "labels": labels,
        "layers": layers,
        "weightCount": offset,
        "weightEncoding": "int16",
    }
    (output_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")


def export_saved_models(saved_models, output_dir, excluded=()):
    """Generate browser data and the model selector catalog."""
    saved_models = Path(saved_models)
    output_dir = Path(output_dir)
    default = saved_models / "best_200.keras"
    if not default.is_file():
        raise FileNotFoundError(f"Missing default checkpoint: {default}")

    checkpoints = sorted(
        path for path in saved_models.glob("*.keras")
        if not path.name.startswith("latest_")
        and not path.name.endswith(".tmp.keras")
        and path.name not in excluded
    )
    if default not in checkpoints:
        raise ValueError("The default checkpoint cannot be excluded")
    checkpoints.remove(default)
    checkpoints.insert(0, default)
    entries = []
    used_ids = set()
    for checkpoint in checkpoints:
        labels_path = checkpoint.with_suffix(".labels.json")
        labels = json.loads(labels_path.read_text())
        count = len(labels)
        model_id = str(count)
        name = f"{count} categories"
        if model_id in used_ids:
            model_id = f"{model_id}-{checkpoint.stem}"
            name += f" ({checkpoint.stem})"
        if checkpoint == default and model_id != "200":
            raise ValueError("The default checkpoint must have 200 categories")
        used_ids.add(model_id)

        directory = output_dir / "models" / model_id
        export_model(checkpoint, labels_path, directory)
        entries.append({"id": model_id, "name": name, "count": count, "labels": labels})
        print(f"Exported {checkpoint.name} -> models/{model_id}/")

    entries.sort(key=lambda entry: entry["count"])
    (output_dir / "models.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, default=root)
    parser.add_argument("--exclude", action="append", default=[], help="Skip a checkpoint filename when exporting the model list")
    args = parser.parse_args()
    if args.model:
        labels = args.labels or args.model.with_suffix(".labels.json")
        export_model(args.model, labels, args.output)
    elif args.labels:
        parser.error("--labels requires --model")
    else:
        export_saved_models(root.parent / "saved_models", args.output, args.exclude)
