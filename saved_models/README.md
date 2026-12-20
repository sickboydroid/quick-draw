# Saved models

All models use 64 × 64 grayscale drawings normalized to [0, 1]. The output layer produces logits, and softmax converts them to class probabilities. Each `.labels.json` file lists the category names in the exact output order of its checkpoint.

| Checkpoint | Model | Purpose |
| --- | --- | --- |
| `model_11_dense.keras` | 11-category dense network | Original experiment; local only. |
| `model_345_best.keras` | 345-category CNN | Best saved full-category model and source of the browser demo. |
| `best_200.keras` | 200-category CNN | Highest validation accuracy during the reduced-category training; local only. |
| `latest_200.keras` | 200-category CNN | Most recent completed training stage; used to resume; local only. |

## 11-category dense network

- Input is a flattened vector of 4,096 pixels.
- Three ReLU dense layers with 128, 128 and 64 units, followed by 11 output units.
- `model_11_dense.labels.json` maps outputs to the 11 original categories.
- Training experiment and implementation in [`train_dense.ipynb`](../train_dense.ipynb).

## 345-category CNN

- Input is a 64 × 64 × 1 image.
- Four 3 × 3 ReLU convolution layers with 32, 64, 128 and 128 filters, each followed by 2 × 2 max pooling.
- Flattening, a 256-unit ReLU dense layer, 30% dropout and 345 output units (853,465 trainable parameters).
- The category evaluation sampled 500 drawings per category from the local dataset and reported 60.89% accuracy. The sample may include drawings seen during training.
- `model_345_best.labels.json` stores the complete output mapping.
- [`train_cnn.ipynb`](../train_cnn.ipynb) trains or resumes the CNN. [`evaluate_categories.ipynb`](../evaluate_categories.ipynb) evaluates it.

## 200-category CNN

- Same convolution and dense layer sizes as the full-category CNN, with 50% dropout and 200 output units (816,200 trainable parameters).
- Uses the selected categories in [`categories_200.json`](../categories_200.json), with staged training in [`guess_me_200.ipynb`](../guess_me_200.ipynb).
- `best_200.labels.json` maps the best checkpoint outputs.
- `latest_200.labels.json` maps the latest checkpoint outputs.
- `latest_200.progress.json` records the next training data offset and best validation accuracy for resuming training.
- Training is in progress; final evaluation results are pending.

This repository includes the full-category checkpoint and its labels. The other models and training state are kept in the local course checkout.
