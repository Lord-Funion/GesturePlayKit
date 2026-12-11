"""Synthetic hand occlusion tests (no camera or model download)."""
import numpy as np
import pytest

from gestureplaykit import Hand, show_behind_hand, hide_all_pictures, show_all_pictures


def make_hand():
    points = [(50, 90), (18, 75), (12, 65), (7, 55), (3, 45)]
    for x in (20, 40, 60, 80):
        points.extend((x, y) for y in (50, 35, 25, 15))
    return Hand(tuple(points), False, False, False, False)


def test_occludes_palm_and_fingers_but_not_gaps():
    frame = np.full((120, 120, 3), 25, dtype=np.uint8)
    sprite = np.full((100, 100, 3), 200, dtype=np.uint8)
    result = show_behind_hand(frame, sprite, make_hand(), at=(60, 60))
    assert result is frame
    assert (frame[65, 50] == 25).all()  # palm
    assert (frame[25, 40] == 25).all()  # finger
    assert (frame[25, 50] == 200).all()  # gap between fingers
    assert (frame[20, 100] == 200).all()  # outside hand
    assert (frame[0, 0] == 25).all()  # outside sprite


def test_transparency_opacity_and_clipping():
    frame = np.full((120, 120, 3), 40, dtype=np.uint8)
    sprite = np.full((100, 100, 4), 240, dtype=np.uint8)
    sprite[..., 3] = 128
    show_behind_hand(frame, sprite, make_hand(), at=(60, 15), opacity=0.5)
    assert (frame[25, 40] == 40).all()
    assert (frame[25, 100] == 90).all()
    assert (frame[100, 100] == 40).all()


def test_hidden_or_missing_hand_skips_image_loading(tmp_path):
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    missing = tmp_path / "missing.png"
    assert show_behind_hand(frame, missing, None) is frame
    hide_all_pictures()
    try:
        assert show_behind_hand(frame, missing, make_hand()) is frame
        assert not frame.any()
    finally:
        show_all_pictures()


def test_padding_validation_and_default_position():
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    sprite = np.full((10, 10, 3), 255, dtype=np.uint8)
    hand = make_hand()
    assert show_behind_hand(frame, sprite, hand) is frame
    assert not frame.any()  # centered small sprite entirely behind palm
    with pytest.raises(ValueError):
        show_behind_hand(frame, sprite, hand, padding=0)
