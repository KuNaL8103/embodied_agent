"""Lossless row-major run-length codec for binary instance masks.

Encoding contract
-----------------
* Flattening order: C/row-major ``(height, width)``.
* Runs alternate starting with background (0). Even indices are background
  counts; odd indices are foreground counts.
* Canonical encoding trims a trailing zero-length background run and encodes an
  all-background mask as an empty tuple of counts.
* ``counts == (0, width * height)`` encodes an all-foreground mask.
* Decoding allocates at most ``max_pixels`` booleans and accepts at most
  ``max_runs`` run entries, bounding memory on untrusted input.
"""

from __future__ import annotations

import numpy as np

from .types import MASK_RLE_ENCODING, MaskRLE, PerceptionError

DEFAULT_MAX_PIXELS = 25_000_000
DEFAULT_MAX_RUNS = 2_000_000
DEFAULT_MAX_DIMENSION = 16_384


def _validate_dimensions(
    width: int,
    height: int,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> tuple[int, int]:
    if isinstance(width, bool) or isinstance(height, bool):
        raise PerceptionError(
            "INVALID_MASK_ENCODING", "mask dimensions must be integers", stage="mask_codec"
        )
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise PerceptionError(
            "INVALID_MASK_ENCODING",
            f"mask dimensions must be positive, got {w}x{h}",
            stage="mask_codec",
        )
    if w > max_dimension or h > max_dimension:
        raise PerceptionError(
            "INVALID_MASK_ENCODING",
            f"mask dimension exceeds limit {max_dimension}: {w}x{h}",
            stage="mask_codec",
        )
    if w * h > max_pixels:
        raise PerceptionError(
            "MASK_PAYLOAD_TOO_LARGE",
            f"mask pixel count {w * h} exceeds limit {max_pixels}",
            stage="mask_codec",
        )
    return w, h


def encode_mask(
    mask: np.ndarray,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> MaskRLE:
    """Encode a 2D boolean mask into canonical row-major RLE."""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise PerceptionError(
            "INVALID_MASK_ENCODING",
            f"mask must be 2D, got shape {array.shape}",
            stage="mask_codec",
        )
    if array.dtype != np.bool_:
        if np.issubdtype(array.dtype, np.integer):
            values = np.unique(array)
            if not np.all((values == 0) | (values == 1)):
                raise PerceptionError(
                    "INVALID_MASK_ENCODING",
                    "integer mask must contain only 0 and 1",
                    stage="mask_codec",
                )
            array = array.astype(bool)
        elif np.issubdtype(array.dtype, np.floating):
            if not np.isfinite(array).all() or not np.all((array == 0.0) | (array == 1.0)):
                raise PerceptionError(
                    "INVALID_MASK_ENCODING",
                    "floating mask must contain finite 0/1 values",
                    stage="mask_codec",
                )
            array = array.astype(bool)
        else:
            raise PerceptionError(
                "INVALID_MASK_ENCODING",
                f"unsupported mask dtype {array.dtype}",
                stage="mask_codec",
            )
    height, width = int(array.shape[0]), int(array.shape[1])
    w, h = _validate_dimensions(width, height, max_pixels=max_pixels, max_dimension=max_dimension)
    flat = np.ascontiguousarray(array, dtype=bool).reshape(-1)
    total = w * h
    if not flat.any():
        return MaskRLE(width=w, height=h, counts=())
    if flat.all():
        return MaskRLE(width=w, height=h, counts=(0, total))
    # Find transition indices where value changes; append total as sentinel.
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [total]))
    runs = np.diff(boundaries).astype(np.int64)
    counts = [int(v) for v in runs]
    if int(flat[0]):
        counts.insert(0, 0)
    # Canonical trailing work: a final background run is preserved because it
    # covers image pixels; only zero-length trailing runs are stripped.
    while counts and counts[-1] == 0 and len(counts) > 1:
        counts.pop()
    if len(counts) > DEFAULT_MAX_RUNS:
        raise PerceptionError(
            "MASK_PAYLOAD_TOO_LARGE",
            f"mask run count {len(counts)} exceeds limit {DEFAULT_MAX_RUNS}",
            stage="mask_codec",
        )
    rle = MaskRLE(width=w, height=h, counts=tuple(counts))
    # Validate internal invariants before returning.
    _validate_runs(rle, max_runs=DEFAULT_MAX_RUNS)
    return rle


def _validate_runs(rle: MaskRLE, *, max_runs: int = DEFAULT_MAX_RUNS) -> None:
    w, h = _validate_dimensions(rle.width, rle.height)
    counts = rle.counts
    if len(counts) > max_runs:
        raise PerceptionError(
            "MASK_PAYLOAD_TOO_LARGE",
            f"mask run count {len(counts)} exceeds limit {max_runs}",
            stage="mask_codec",
        )
    total = w * h
    if not counts:
        return
    if len(counts) == 1:
        if int(counts[0]) != total:
            raise PerceptionError(
                "INVALID_MASK_ENCODING",
                f"single run count {counts[0]} must equal pixel count {total}",
                stage="mask_codec",
            )
        return
    for index, value in enumerate(counts):
        if isinstance(value, bool) or int(value) != value:
            raise PerceptionError(
                "INVALID_MASK_ENCODING", "mask run counts must be integers", stage="mask_codec"
            )
        if int(value) < 0:
            raise PerceptionError(
                "INVALID_MASK_ENCODING", "mask run counts must be non-negative", stage="mask_codec"
            )
        if int(value) == 0 and index != 0:
            raise PerceptionError(
                "INVALID_MASK_ENCODING",
                f"zero-length run at index {index} is not canonical",
                stage="mask_codec",
            )
    if sum(int(v) for v in counts) != total:
        raise PerceptionError(
            "INVALID_MASK_ENCODING",
            f"mask runs sum to {sum(int(v) for v in counts)} but pixel count is {total}",
            stage="mask_codec",
        )


def decode_mask(
    rle: MaskRLE | dict | tuple[int, int, list[int] | tuple[int, ...]],
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_runs: int = DEFAULT_MAX_RUNS,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> np.ndarray:
    """Decode RLE into a new 2D boolean array, with bounded allocations."""

    if isinstance(rle, MaskRLE):
        width, height, counts = rle.width, rle.height, rle.counts
    elif isinstance(rle, dict):
        if rle.get("encoding", MASK_RLE_ENCODING) != MASK_RLE_ENCODING:
            raise PerceptionError(
                "INVALID_MASK_ENCODING",
                f"unsupported mask encoding {rle.get('encoding')!r}",
                stage="mask_codec",
            )
        width = int(rle["width"])
        height = int(rle["height"])
        raw_counts = rle.get("counts", [])
        if not isinstance(raw_counts, (list, tuple)):
            raise PerceptionError(
                "INVALID_MASK_ENCODING", "mask counts must be a list", stage="mask_codec"
            )
        counts = tuple(raw_counts)
    elif isinstance(rle, tuple) and len(rle) == 3:
        width, height, raw_counts = rle
        counts = tuple(raw_counts)
    else:
        raise PerceptionError(
            "INVALID_MASK_ENCODING", "unsupported mask representation", stage="mask_codec"
        )
    w, h = _validate_dimensions(
        int(width), int(height), max_pixels=max_pixels, max_dimension=max_dimension
    )
    normalized = MaskRLE(width=w, height=h, counts=tuple(counts))
    _validate_runs(normalized, max_runs=max_runs)
    flat = np.zeros(w * h, dtype=bool)
    if not counts:
        return flat.reshape((h, w))
    position = 0
    foreground = False
    for count in counts:
        value = int(count)
        if value > 0:
            if foreground:
                flat[position : position + value] = True
            position += value
        foreground = not foreground
    return flat.reshape((h, w))
