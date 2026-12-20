import numpy as np
import cv2

from anyvisloc_loc.geo import Camera
from anyvisloc_loc.render import (
    _gradient_cost,
    _scaled_camera,
    _sobel_mag,
    render_view,
    to_gray,
)
from anyvisloc_loc.synth import make_world, render_query, tilt_rotation


def _scene():
    refmap = make_world(seed=7, size_m=(300.0, 240.0), resolution=0.2, relief_amp=12.0)
    camera = Camera.from_fov(640, 480, 52.0)
    xmin, ymin, xmax, ymax = refmap.world_bounds()
    xy = ((xmin + xmax) / 2 - 20.0, (ymin + ymax) / 2 + 15.0)
    alt, yaw, pitch = 90.0, 30.0, 20.0
    q = render_query(refmap, camera, xy, alt, yaw, pitch, rng=np.random.default_rng(0))
    gray = cv2.cvtColor(q.image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ground = float(refmap.height_world(np.array([xy[0]]), np.array([xy[1]]))[0])
    center = np.array([xy[0], xy[1], ground + alt])
    R = tilt_rotation(yaw, pitch)
    return refmap, camera, gray, R, center


def test_gradient_cost_prefers_true_pose_under_radiometric_perturbation():
    """强 gamma/增益/偏置扰动下，梯度幅值残差仍应判定真值位姿优于偏移位姿。"""
    refmap, camera, gray, R, center = _scene()
    # 强非线性辐射扰动（会严重破坏 NCC，但保留边缘结构）
    pert = 255.0 * np.clip(gray / 255.0, 0.0, 1.0) ** 2.2
    pert = np.clip(0.6 * pert + 40.0, 0.0, 255.0)

    base = to_gray(refmap.ortho)
    cam = _scaled_camera(camera, 0.25)
    q_small = cv2.resize(pert, (cam.width, cam.height), interpolation=cv2.INTER_AREA).astype(np.float64)
    q_grad = _sobel_mag(q_small)

    img_true, mask_true = render_view(refmap, cam, R, center, gray=base)
    center_shift = center.copy()
    center_shift[0] += 2.0  # 水平平移 2m
    img_shift, mask_shift = render_view(refmap, cam, R, center_shift, gray=base)
    m = mask_true & mask_shift

    cost_true = _gradient_cost(q_grad, img_true, m)
    cost_shift = _gradient_cost(q_grad, img_shift, m)
    assert cost_true < cost_shift, (cost_true, cost_shift)
