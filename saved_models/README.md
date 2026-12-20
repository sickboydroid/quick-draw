# Saved models

Each model has a matching `.labels.json` file listing its categories in output order. Drawings use 64 × 64 grayscale pixels normalized to [0, 1].

| Checkpoint | Model |
| --- | --- |
| `model_11_dense.keras` | 11-category dense network |
| `best_20.keras` | 20-category CNN |
| `best_200.keras` | 200-category CNN (default) |
| `model_345_best.keras` | 345-category CNN |

The 200- and 345-category CNNs use four convolution layers with 32, 64, 128 and 128 filters, max pooling and a 256-unit dense layer with dropout. The 20-category CNN uses three convolution layers with 32, 64 and 64 filters and a 128-unit dense layer with dropout. The 11-category dense network uses 128, 128 and 64 hidden units.

[train.py](../train.py) keeps the checkpoint with the highest validation accuracy for each category count and can continue training from it. [train.ipynb](../train.ipynb) offers the same three training settings in a notebook.
