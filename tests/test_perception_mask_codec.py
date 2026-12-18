"""Unit tests for lossless binary mask RLE encoding/decoding."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_perception.mask_codec import decode_mask, encode_mask
from embodied_perception.types import MASK_RLE_ENCODING, MaskRLE, PerceptionError

pytestmark = pytest.mark.unit


def test_roundtrip_edge_cases():
    masks = [
        np.zeros((4, 5), dtype=bool),
        np.ones((4, 5), dtype=bool),
        np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=bool),
        np.array([[0, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=bool),
        np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=bool),
        np.zeros((7, 9), dtype=bool),
    ]
    masks[-1][0, :] = True
    masks[-1][-1, :] = True
    masks[-1][:, 0] = True
    masks[-1][:, -1] = True
    for mask in masks:
        rle = encode_mask(mask)
        decoded = decode_mask(rle)
        assert decoded.shape == mask.shape
        assert decoded.dtype == np.bool_
        assert np.array_equal(decoded, mask)
        assert rle.foreground_pixels == int(mask.sum())


def test_all_background_and_all_foreground_encodings():
    empty = encode_mask(np.zeros((3, 4), dtype=bool))
    assert empty.counts == ()
    assert empty.foreground_pixels == 0
    assert decode_mask(empty).sum() == 0

    full = encode_mask(np.ones((3, 4), dtype=bool))
    assert full.counts == (0, 12)
    assert full.foreground_pixels == 12
    assert decode_mask(full).all()


def test_mask_rle_dict_roundtrip_and_encoding_rejections():
    rle = MaskRLE(width=4, height=2, counts=(1, 2, 5))
    payload = rle.to_dict()
    assert payload["encoding"] == MASK_RLE_ENCODING
    restored = MaskRLE.from_dict(payload)
    assert restored == rle
    assert np.array_equal(decode_mask(payload), decode_mask(rle))
    with pytest.raises(ValueError):
        MaskRLE.from_dict({"encoding": "other", "width": 4, "height": 2, "counts": []})
    with pytest.raises(ValueError):
        MaskRLE.from_dict({"width": 4, "height": 2, "counts": "bad"})


def test_encode_rejects_nonbinary_and_wrong_shape():
    with pytest.raises(PerceptionError) as exc:
        encode_mask(np.zeros((4, 4, 3), dtype=bool))
    assert exc.value.code == "INVALID_MASK_ENCODING"
    with pytest.raises(PerceptionError) as exc:
        encode_mask(np.array([[0, 2], [1, 0]], dtype=np.uint8))
    assert exc.value.code == "INVALID_MASK_ENCODING"
    with pytest.raises(PerceptionError):
        encode_mask(np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32))
    with pytest.raises(PerceptionError):
        encode_mask(np.zeros((0, 5), dtype=bool))
    with pytest.raises(PerceptionError):
        encode_mask(np.zeros((2, 2), dtype="<U1"))


def test_decode_rejects_corrupted_counts_dimensions_and_limits():
    with pytest.raises(PerceptionError) as exc:
        decode_mask(MaskRLE(width=4, height=2, counts=(3, 2)))
    assert exc.value.code == "INVALID_MASK_ENCODING"
    with pytest.raises(PerceptionError):
        decode_mask(MaskRLE(width=4, height=2, counts=(-1, 9)))
    with pytest.raises(PerceptionError):
        decode_mask(MaskRLE(width=4, height=2, counts=(2, 0, 6)))
    with pytest.raises(PerceptionError):
        decode_mask(MaskRLE(width=0, height=2, counts=()))
    with pytest.raises(PerceptionError):
        decode_mask(MaskRLE(width=4, height=2, counts=(8, 0)))
    with pytest.raises(PerceptionError) as exc:
        decode_mask(MaskRLE(width=100, height=100, counts=(0, 10000)), max_pixels=100)
    assert exc.value.code == "MASK_PAYLOAD_TOO_LARGE"
    with pytest.raises(PerceptionError) as exc:
        decode_mask(MaskRLE(width=16, height=16, counts=tuple([1] * 600)), max_runs=100)
    assert exc.value.code == "MASK_PAYLOAD_TOO_LARGE"
    with pytest.raises(PerceptionError):
        decode_mask({"encoding": "bad", "width": 2, "height": 2, "counts": []})
    with pytest.raises(PerceptionError):
        decode_mask({"width": 2, "height": 2, "counts": "nope"})
    with pytest.raises(PerceptionError):
        decode_mask("not-a-mask")
