"""Download and rasterize Google's Quick, Draw! vector drawings at 64 × 64."""

import argparse
import struct
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np


COUNTS = {'airplane': 151623,
 'apple': 144722,
 'banana': 307936,
 'bicycle': 126527,
 'bus': 166208,
 'butterfly': 117999,
 'car': 182764,
 'cat': 123202,
 'clock': 120536,
 'dog': 152159,
 'duck': 135480,
 'elephant': 126969,
 'fish': 134150,
 'flower': 144818,
 'frog': 159047,
 'guitar': 120451,
 'house': 135420,
 'ice cream': 123133,
 'lion': 120949,
 'moon': 121661,
 'mushroom': 142167,
 'octopus': 150152,
 'owl': 169632,
 'pizza': 130371,
 'rabbit': 155288,
 'sailboat': 136506,
 'snowman': 340029,
 'spider': 209447,
 'sun': 133781,
 'tree': 144721}

SIDE = 64
SHIFT = 4
SCALE = SIDE / 304 * (1 << SHIFT)
LOOKUP = np.rint(np.arange(256) * SCALE).astype(np.int32)
HEADER = struct.Struct("<Q2sBIH")
POINT_COUNT = struct.Struct("<H")


def drawings(raw):
    """Parse the simplified binary format, yielding each drawing's strokes."""
    offset = 0
    while offset < len(raw):
        stroke_count = HEADER.unpack_from(raw, offset)[-1]
        offset += HEADER.size
        strokes = []
        for _ in range(stroke_count):
            n = POINT_COUNT.unpack_from(raw, offset)[0]
            offset += POINT_COUNT.size
            xs = raw[offset:offset + n]
            ys = raw[offset + n:offset + 2 * n]
            if len(xs) != n or len(ys) != n:
                raise ValueError("Truncated binary drawing")
            offset += 2 * n
            if n:
                strokes.append((xs, ys))
        yield strokes


def rasterize(strokes):
    """Center and draw the original stroke coordinates with antialiasing."""
    image = np.zeros((SIDE, SIDE), dtype=np.uint8)
    if not strokes:
        return image.ravel()
    min_x = min(min(xs) for xs, _ in strokes)
    max_x = max(max(xs) for xs, _ in strokes)
    min_y = min(min(ys) for _, ys in strokes)
    max_y = max(max(ys) for _, ys in strokes)
    center_x = round((152 - (min_x + max_x) / 2) * SCALE)
    center_y = round((152 - (min_y + max_y) / 2) * SCALE)
    lines = []
    for xs, ys in strokes:
        coords = np.empty((len(xs), 2), dtype=np.int32)
        coords[:, 0] = LOOKUP[np.frombuffer(xs, dtype=np.uint8)] + center_x
        coords[:, 1] = LOOKUP[np.frombuffer(ys, dtype=np.uint8)] + center_y
        if len(coords) == 1:
            cv2.circle(image, tuple(map(int, coords[0])), round(8 * SCALE), 255,
                       thickness=-1, lineType=cv2.LINE_AA, shift=SHIFT)
        else:
            lines.append(coords)
    if lines:
        cv2.polylines(image, lines, False, 255, thickness=3,
                      lineType=cv2.LINE_AA, shift=SHIFT)
    return image.ravel()


def download_category(category, output_dir, limit=None):
    count = min(COUNTS[category], limit) if limit else COUNTS[category]
    target = output_dir / f"{category}.npy"
    if target.exists():
        array = np.load(target, mmap_mode="r", allow_pickle=False)
        if array.shape == (count, SIDE * SIDE) and array.dtype == np.uint8:
            print(f"{category}: already available")
            return
        raise FileExistsError(f"{target} has a different shape; use another output directory")

    url = "https://storage.googleapis.com/quickdraw_dataset/full/binary/" + quote(category + ".bin")
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8,
                                       shape=(count, SIDE * SIDE))
    try:
        written = 0
        for strokes in drawings(raw):
            output[written] = rasterize(strokes)
            written += 1
            if written == count:
                break
        if written != count:
            raise ValueError(f"Expected {count} drawings, found {written}")
        output.flush()
        del output
        partial.rename(target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    print(f"{category}: {count:,} drawings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--limit", type=int, help="Keep the first N drawings per class")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Data")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for category in args.classes:
        download_category(category, args.output, args.limit)
