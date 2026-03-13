from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")
pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("rembg")

from src.avatar_segmenter import apply_mask, center_and_resize, sanitize_avatar_name


def test_center_and_resize_keeps_canvas_size() -> None:
    image = np.zeros((300, 600, 4), dtype=np.uint8)
    image[:, :, 3] = 255
    resized = center_and_resize(image, (1024, 1024))
    assert resized.shape == (1024, 1024, 4)
    assert np.count_nonzero(resized[:, :, 3]) > 0


def test_apply_mask_sets_transparency() -> None:
    image = np.ones((4, 4, 4), dtype=np.uint8) * 255
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    masked = apply_mask(image, mask)
    assert masked[0, 0, 3] == 255
    assert masked[3, 3, 3] == 0


def test_sanitize_avatar_name() -> None:
    assert sanitize_avatar_name("My Avatar 01") == "My_Avatar_01"
    with pytest.raises(ValueError):
        sanitize_avatar_name("   ")
