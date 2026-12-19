"""Download and rasterize Google's Quick, Draw! vector drawings at 64 × 64."""

import argparse
import io
import struct
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np


CATEGORIES = (Path(__file__).parent / "categories.txt").read_text().splitlines()

SIDE = 64
SHIFT = 4
SCALE = SIDE / 304 * (1 << SHIFT)
LOOKUP = np.rint(np.arange(256) * SCALE).astype(np.int32)
HEADER = struct.Struct("<Q2sBIH")
POINT_COUNT = struct.Struct("<H")


def drawings(stream):
    """Read drawings one at a time from the simplified binary stream."""
    while True:
        header = stream.read(HEADER.size)
        if not header:
            return
        if len(header) != HEADER.size:
            raise ValueError("Truncated drawing header")
        stroke_count = HEADER.unpack(header)[-1]
        strokes = []
        for _ in range(stroke_count):
            count = stream.read(POINT_COUNT.size)
            if len(count) != POINT_COUNT.size:
                raise ValueError("Truncated point count")
            n = POINT_COUNT.unpack(count)[0]
            points = stream.read(2 * n)
            if len(points) != 2 * n:
                raise ValueError("Truncated binary drawing")
            if n:
                strokes.append((points[:n], points[n:]))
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


def write_header(output, count):
    np.lib.format.write_array_header_1_0(output, {
        "descr": "|u1", "fortran_order": False, "shape": (count, SIDE * SIDE)
    })


def download_category(category, output_dir, limit=10_000):
    target = output_dir / f"{category}.npy"
    if target.exists():
        array = np.load(target, mmap_mode="r", allow_pickle=False)
        if array.shape == (limit, SIDE * SIDE) and array.dtype == np.uint8:
            print(f"{category}: already available")
            return
        raise FileExistsError(f"{target} has a different shape; use another output directory")

    url = "https://storage.googleapis.com/quickdraw_dataset/full/binary/" + quote(category + ".bin")
    with tempfile.NamedTemporaryFile(dir=output_dir, prefix=f".{category}.", suffix=".part", delete=False) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(url, timeout=60) as response, partial.open("w+b") as output:
            stream = io.BufferedReader(response)
            write_header(output, limit)
            offset = output.tell()
            block = np.empty((512, SIDE * SIDE), dtype=np.uint8)
            count = 0
            for strokes in drawings(stream):
                block[count % len(block)] = rasterize(strokes)
                count += 1
                if count % len(block) == 0:
                    output.write(memoryview(block))
                if count == limit:
                    break
            if not count:
                raise ValueError(f"No drawings found for {category}")
            if count < limit and getattr(response, "length", None) not in (None, 0):
                raise IOError(f"The source download ended early for {category}")
            remaining = count % len(block)
            if remaining:
                output.write(memoryview(block[:remaining]))
            output.seek(0)
            write_header(output, count)
            if output.tell() != offset:
                raise ValueError("Unexpected NumPy header size")
        if target.exists():
            raise FileExistsError(target)
        partial.rename(target)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{category}: {count:,} drawings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--limit", type=int, default=10_000, help="Keep the first N drawings per class (default: 10000)")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Data")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for category in args.classes:
        download_category(category, args.output, args.limit)
