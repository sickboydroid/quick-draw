# Quick, Draw! (64 × 64)

The default download contains 3,450,000 drawings across all 345 Quick, Draw! categories (14.13 GB). Each image is rendered directly from Google's [simplified binary stroke dataset](https://github.com/googlecreativelab/quickdraw-dataset#binary-files-bin), with centered, padded antialiased strokes.

The [category list](categories.txt) contains the complete vocabulary. The downloader reads only the requested number of drawings from each source.

## Data format

- Each `.npy` file contains up to 10,000 drawings for one category by default.
- Array shape: `(number_of_drawings, 4096)`.
- Each row is a flattened 64 × 64 grayscale image in row-major order.
- Dtype: `uint8`, with 0 for black background and 255 for white strokes.
- Class labels are assigned in sorted filename order by the training notebook. Keep the matching label mapping with each trained model.

## Downloading data

From the `quick-draw` project directory:

```bash
python download/download_data.py
```

You can select categories and change the sample limit:

```bash
python download/download_data.py --classes cat dog bicycle --limit 1000
```

## Loading and displaying a drawing

```python
import numpy as np
import matplotlib.pyplot as plt

cats = np.load('Data/cat.npy', mmap_mode='r')
plt.imshow(cats[0].reshape(64, 64), cmap='gray_r', vmin=0, vmax=255)
plt.axis('off')
plt.show()
```

The [CNN training notebook](../guess_me_convo.ipynb) loads one stage at a time to keep memory usage manageable. It reserves independent validation and test samples from each category, and normalizes images to [0, 1] before training.
