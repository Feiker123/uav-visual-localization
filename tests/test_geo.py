import math

import numpy as np
import pytest

from anyvisloc_loc.geo import Affine, Camera, bilinear_sample


def test_affine_roundtrip():
    aff = Affine.from_resolution(0.2, (500000.0, 4000000.0))
    cols = np.array([0.0, 10.5, 999.0])
    rows = np.array([0.0, 3.25, 1499.0])
    x, y = aff.pixel_to_world(cols, rows)
    c2, r2 = aff.world_to_pixel(x, y)
    assert np.allclose(c2, cols)
    assert np.allclose(r2, rows)
    assert aff.meters_per_pixel == pytest.approx(0.2)


def test_affine_rotated():
    aff = Affine.from_six([0.2, 0.0, 100.0, 0.0, -0.2, 200.0])
    x, y = aff.pixel_to_world(5, 5)
    assert x == pytest.approx(101.0)
    assert y == pytest.approx(199.0)


def test_bilinear_ramp():
    img = np.arange(25, dtype=np.float32).reshape(5, 5)
    # 在 (1.5, 2.5) 处，四个角为 7,8,12,13 -> 10
    val = bilinear_sample(img, np.array([2.5]), np.array([1.5]))
    assert val[0] == pytest.approx(10.0)


def test_camera_projection_matches_rendering_convention():
    cam = Camera.from_fov(640, 480, 52.0)
    R = np.array([
        [math.cos(math.radians(30)), math.sin(math.radians(30)), 0],
        [math.sin(math.radians(30)), -math.cos(math.radians(30)), 0],
        [0, 0, -1],
    ])
    C = np.array([10.0, 20.0, 100.0])
    # 光学中心正下方的地面点应投影到主点
    P = np.array([[10.0, 20.0, 0.0]])
    p_cam = (R @ (P - C).T).T
    uv = cam.project(p_cam)
    assert uv[0, 0] == pytest.approx(cam.cx)
    assert uv[0, 1] == pytest.approx(cam.cy)
