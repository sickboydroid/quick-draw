# Quick, Draw! (64 × 64)

This dataset contains 4,627,848 drawings across 30 categories (18.96 GB). Each image is rendered directly from Google's [simplified binary stroke dataset](https://github.com/googlecreativelab/quickdraw-dataset#binary-files-bin), with centered, padded antialiased strokes.

## Data format

- Each `.npy` file contains all available drawings for one category.
- Array shape: `(number_of_drawings, 4096)`.
- Each row is a flattened 64 × 64 grayscale image in row-major order.
- Dtype: `uint8`, with 0 for black background and 255 for white strokes.
- Class labels are assigned alphabetically by filename. There is no predefined train/test split.

| ID | Category | Drawings |
| ---: | --- | ---: |
| 0 | Airplane | 151,623 |
| 1 | Apple | 144,722 |
| 2 | Banana | 307,936 |
| 3 | Bicycle | 126,527 |
| 4 | Bus | 166,208 |
| 5 | Butterfly | 117,999 |
| 6 | Car | 182,764 |
| 7 | Cat | 123,202 |
| 8 | Clock | 120,536 |
| 9 | Dog | 152,159 |
| 10 | Duck | 135,480 |
| 11 | Elephant | 126,969 |
| 12 | Fish | 134,150 |
| 13 | Flower | 144,818 |
| 14 | Frog | 159,047 |
| 15 | Guitar | 120,451 |
| 16 | House | 135,420 |
| 17 | Ice cream | 123,133 |
| 18 | Lion | 120,949 |
| 19 | Moon | 121,661 |
| 20 | Mushroom | 142,167 |
| 21 | Octopus | 150,152 |
| 22 | Owl | 169,632 |
| 23 | Pizza | 130,371 |
| 24 | Rabbit | 155,288 |
| 25 | Sailboat | 136,506 |
| 26 | Snowman | 340,029 |
| 27 | Spider | 209,447 |
| 28 | Sun | 133,781 |
| 29 | Tree | 144,721 |
| | **Total** | **4,627,848** |

## Loading and displaying a drawing

From the `quick_draw` project directory:

```python
import numpy as np
import matplotlib.pyplot as plt

cats = np.load('Data/cat.npy', mmap_mode='r')
plt.imshow(cats[0].reshape(64, 64), cmap='gray_r', vmin=0, vmax=255)
plt.axis('off')
plt.show()
```

## Loading a balanced training subset

The project's `data_loader.py` uses memory-mapped files, samples rows without replacement and writes directly into one shuffled output array.

```python
from data_loader import load_data

X, y, mapping = load_data(3_000, dtype=np.float16)
print(X.shape)  # (90000, 4096)
print(y.shape)  # (90000,)
```

`X` is normalized to [0, 1], `y` contains integer class IDs, and `mapping` lists the class names in label order. With 3,000 drawings per class, `X` uses about 737 MB with `float16`, or 1.47 GB with `float32`. Increase the sample count once sufficient RAM is available.

Use `X.shape[1]` as the dense model input dimension and `len(mapping)` as the number of output classes. The alphabetical label order changed when the dataset expanded from 10 to 30 classes. For an older model trained on the 10-class dataset, the original mapping was airplane, bicycle, butterfly, cat, elephant, fish, guitar, house, octopus, pizza. Always save the label mapping alongside a trained model.
