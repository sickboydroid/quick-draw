# Saved models

Each model has a matching `.labels.json` file listing its categories in output order. Drawings use 64 × 64 grayscale pixels normalized to [0, 1].

| Checkpoint | Model | Browser demo |
| --- | --- | --- |
| `best_200.keras` | 200-category CNN | [Default](https://sickboydroid.github.io/quick-draw/) |
| `model_345_best.keras` | 345-category CNN | [345 categories](https://sickboydroid.github.io/quick-draw/345/) |
| `model_11_dense.keras` | 11-category dense network | [11 categories](https://sickboydroid.github.io/quick-draw/11/) |

The CNN uses four convolution layers with 32, 64, 128 and 128 filters, max pooling and a 256-unit dense layer with dropout. The dense network uses 128, 128 and 64 hidden units.

The [training notebook](../train.ipynb) saves the highest validation-accuracy checkpoint and a separate `latest_<count>.keras` checkpoint for resuming. The accompanying `.progress.json` records the offset of the next training stage. Latest checkpoints and progress files are local training state.

The 200-category checkpoint currently represents the best saved performance during ongoing training.
