"""Synthetic 3-D palm orientation tests; no camera or model download."""
from dataclasses import replace

import numpy as np
import pytest

from gestureplaykit import Hand


def make_hand(side="Right", angle=0):
    points = np.zeros((21, 3))
    # Right palm up, fingers pointing toward camera. Mirror for left.
    for base, x in zip((5, 9, 13, 17), (-.4, -.13, .13, .4)):
        for offset, z in enumerate((-1., -1.5, -1.8, -2.)):
            points[base + offset] = (x, 0., z)
    points *= .04  # world coordinates in meters
    if side == "Left":
        points[:, 0] *= -1
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    points = points @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    # Projection deliberately loses depth, making 2-D extension unreliable.
    pixels = tuple((round(1000*x), round(1000*y)) for x, y, _ in points)
    return Hand(pixels, False, False, False, False, handedness=side,
                world_points=tuple(map(tuple, points)))


@pytest.mark.parametrize("side", ["Right", "Left"])
@pytest.mark.parametrize("angle, expected", [(0, True), (30, True),
                                             (60, False), (90, False),
                                             (-90, False), (180, False)])
def test_palm_up_orientation(side, angle, expected):
    assert make_hand(side, angle).palm_up is expected


def test_palm_up_does_not_require_2d_open_palm():
    hand = make_hand()
    assert not hand.open_palm
    assert hand.palm_up


@pytest.mark.parametrize("base", [5, 9, 13, 17])
def test_palm_up_rejects_curled_fingers(base):
    hand = make_hand()
    points = np.array(hand.world_points)
    points[base + 3] = points[base + 1] + (0, .01, .01)
    assert not replace(hand, world_points=tuple(map(tuple, points))).palm_up


def test_palm_up_missing_or_invalid_landmarks():
    hand = make_hand()
    assert not replace(hand, world_points=()).palm_up
    assert not replace(hand, handedness=None).palm_up
    assert not replace(hand, world_points=((0., 0., 0.),) * 21).palm_up
    points = list(hand.world_points)
    points[5] = (float("nan"), 0., 0.)
    assert not replace(hand, world_points=tuple(points)).palm_up
