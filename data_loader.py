"""Load a randomized, normalized subset of the Quick, Draw! bitmap data."""

from pathlib import Path
import operator

import numpy as np


def load_data(max_samples_per_class, data_dir=None, seed=42, *, dtype=np.float32):
    """Return shuffled images, integer labels and the class-name mapping.

    Images are flattened and normalized to [0, 1]. The output array is allocated
    once, and source drawings are read from disk in small chunks.
    """
    limit = operator.index(max_samples_per_class)
    if limit <= 0:
        raise ValueError("max_samples_per_class must be positive")

    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise ValueError("dtype must be float32 or float16")

    data_dir = Path(data_dir) if data_dir is not None else Path(__file__).parent / "Data"
    files = sorted(data_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {data_dir}")

    mapping = [file.stem for file in files]
    drawings = [np.load(file, mmap_mode="r", allow_pickle=False) for file in files]
    if any(array.ndim != 2 or array.dtype != np.uint8 for array in drawings):
        raise ValueError("Each file must contain a two-dimensional uint8 array")

    n_features = drawings[0].shape[1]
    if any(array.shape[1] != n_features for array in drawings):
        raise ValueError("Every category must have the same number of pixels")

    counts = [min(len(array), limit) for array in drawings]
    rng = np.random.default_rng(seed)

    # Generate the final label order before allocating the image array.
    y = np.repeat(np.arange(len(files), dtype=np.int32), counts)
    rng.shuffle(y)
    X = np.empty((len(y), n_features), dtype=dtype)

    # Read at most 4 MiB of source pixels at a time. Sorting source indices
    # reduces scattered reads while writing to their original shuffled positions.
    batch_rows = max(1, (4 * 1024**2) // n_features)
    for class_id, (array, count) in enumerate(zip(drawings, counts)):
        selected = rng.choice(len(array), count, replace=False)
        positions = np.flatnonzero(y == class_id)
        order = np.argsort(selected)

        for start in range(0, count, batch_rows):
            batch = order[start : start + batch_rows]
            X[positions[batch]] = array[selected[batch]]

    X /= 255.0
    return X, y, mapping
