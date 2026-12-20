import math

import numpy as np
import pytest

from anyvisloc_loc.geo import Camera
from anyvisloc_loc.retrieval import expected_scale
from anyvisloc_loc.pnp import nadir_rotation
from anyvisloc_loc.synth import tilt_rotation


def test_expected_scale_nadir_unchanged():
    cam = Camera.from_fov(640, 480, 52.0)
    base = expected_scale(cam, 100.0, 0.2)
    assert expected_scale(cam, 100.0, 0.2, pitch_deg=0.0) == pytest.approx(base)
    assert expected_scale(cam, 100.0, 0.2, pitch_deg=None) == pytest.approx(base)


def test_expected_scale_pitch_cos():
    cam = Camera.from_fov(640, 480, 52.0)
    base = expected_scale(cam, 100.0, 0.2)
    for pitch in (10.0, 25.0, 40.0):
        got = expected_scale(cam, 100.0, 0.2, pitch_deg=pitch)
        assert got == pytest.approx(base * math.cos(math.radians(pitch)))


def test_tilt_rotation_matches_nadir_at_zero_pitch():
    for yaw in (0.0, 37.0, 210.0):
        assert np.allclose(tilt_rotation(yaw, 0.0), nadir_rotation(yaw))


def test_tilt_rotation_is_orthonormal():
    for yaw, pitch in ((10.0, 20.0), (300.0, 45.0), (0.0, 60.0)):
        R = tilt_rotation(yaw, pitch)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
