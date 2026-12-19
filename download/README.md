# Quick, Draw! (64 × 64)

This dataset contains 4,627,848 drawings across 30 categories (18.96 GB). Each image is rendered directly from Google's [simplified binary stroke dataset](https://github.com/googlecreativelab/quickdraw-dataset#binary-files-bin), with centered, padded antialiased strokes.

## Data format

- Each `.npy` file contains all available drawings for one category.
- Array shape: `(number_of_drawings, 4096)`.
- Each row is a flattened 64 × 64 grayscale image in row-major order.
- Dtype: `uint8`, with 0 for black background and 255 for white strokes.
- The training notebook assigns class labels alphabetically by filename for the selected categories. There is no predefined train/test split.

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

From the `quick-draw` project directory:

```python
import numpy as np
import matplotlib.pyplot as plt

cats = np.load('Data/cat.npy', mmap_mode='r')
plt.imshow(cats[0].reshape(64, 64), cmap='gray_r', vmin=0, vmax=255)
plt.axis('off')
plt.show()
```

## Loading a training subset

The [training notebook](../guess_me.ipynb) memory-maps each selected category's `.npy` file and reads its first `max_samples_per_class` drawings. Edit `selected_classes` and `max_samples_per_class` in the first cell to choose the categories and limit.

The notebook splits the flattened 64 × 64 images into training and test sets and normalizes them to [0, 1]. The `mapping` list stores the class names in label order and is saved alongside the trained model.

The alphabetical label order changed when the dataset expanded from 10 to 30 classes. For an older model trained on the 10-class dataset, the original mapping was airplane, bicycle, butterfly, cat, elephant, fish, guitar, house, octopus, pizza. Always use the label mapping saved alongside a trained model.
