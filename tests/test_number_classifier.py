"""The small number classifier: how its three heads become a number, and reading through a saved checkpoint."""

from __future__ import annotations

import numpy as np
import pytest

from footylab.objects.number_classifier import _decode


def one_hot(index: int, size: int, p: float) -> np.ndarray:
    out = np.full(size, (1 - p) / (size - 1))
    out[index] = p
    return out


def test_heads_decode_to_no_number_one_digit_or_two_digits():
    assert _decode(one_hot(0, 3, 0.9), one_hot(4, 10, 0.5), one_hot(2, 10, 0.5)) == ("", pytest.approx(0.9))
    assert _decode(one_hot(1, 3, 0.9), one_hot(7, 10, 0.8), one_hot(2, 10, 0.5)) == ("7", pytest.approx(0.72))
    number, p = _decode(one_hot(2, 3, 0.9), one_hot(1, 10, 0.9), one_hot(5, 10, 0.5))
    assert number == "15" and p == pytest.approx(0.9 * 0.9 * 0.5)    # every head's doubt counts


def test_a_saved_checkpoint_reads_any_size_of_crop(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    from footylab.objects.number_classifier import SmallReader, build

    torch.manual_seed(0)
    checkpoint = tmp_path / "numbers.pt"
    torch.save({"backbone": "mobilenet", "state_dict": build("mobilenet").state_dict()}, checkpoint)
    crops = [np.zeros((34, 50, 3), np.uint8), np.full((120, 160, 3), 200, np.uint8)]   # smaller and bigger than the input

    reads = SmallReader(checkpoint).read(crops)

    assert len(reads) == 2
    assert all(isinstance(number, str) and 0.0 <= p <= 1.0 for number, p in reads)
