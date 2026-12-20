# -*- coding: utf-8 -*-
"""PnP-RANSAC 位姿求解与位姿误差。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .config import PnPCfg
from .geo import Camera


@dataclass
class Pose:
    ok: bool = False
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    t: Optional[np.ndarray] = None
    center: Optional[np.ndarray] = None      # 相机中心 (X, Y, Z)
    inliers: int = 0
    reproj_px: float = float("nan")
    reason: str = ""


def _flag(name: str, fallback: int) -> int:
    return getattr(cv2, name, fallback)


def solve_pnp(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    camera: Camera,
    cfg: PnPCfg,
    R0: Optional[np.ndarray] = None,
    C0: Optional[np.ndarray] = None,
) -> Pose:
    """PnP-RANSAC + LM 精化。

    近平面场景的位姿存在二义解，RANSAC 可能收敛到“相机在地面以下、光轴朝天”
    的错误分支。给出物理初值 (R0, C0)（例如由检索中心和偏航先验构造的天底位姿）
    时，用它在内点集上做 LM 精化，可稳定落到正确分支。
    """
    obj = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    if len(obj) < 4:
        return Pose(reason=f"对应点不足（{len(obj)} < 4）")

    K = camera.K
    attempts = []
    # 有高程起伏时 SQPNP 更稳；平面场景 AP3P 更稳。两者都试，取内点最多者。
    attempts.append(_flag("SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE))
    attempts.append(cv2.SOLVEPNP_AP3P)
    if len(set(attempts)) == 1:
        attempts = [cv2.SOLVEPNP_ITERATIVE]

    best: Optional[Pose] = None
    for flags in attempts:
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, img, K, None,
                iterationsCount=cfg.iterations,
                reprojectionError=cfg.reproj_px,
                confidence=cfg.confidence,
                flags=flags,
            )
        except cv2.error:
            continue
        if not ok or inliers is None or len(inliers) < 4:
            continue
        idx = inliers.ravel()
        if R0 is not None and C0 is not None:
            # 从物理可行的天底位姿出发精化，避开平面镜像分支
            rvec, tvec = cv2.Rodrigues(np.asarray(R0, dtype=np.float64).reshape(3, 3))
            tvec = (-np.asarray(R0, dtype=np.float64).reshape(3, 3) @ np.asarray(C0, dtype=np.float64).reshape(3)).reshape(3, 1)
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], K, None, rvec, tvec)
        except cv2.error:
            pass
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        center = -R.T @ t
        proj, _ = cv2.projectPoints(obj[idx], rvec, tvec, K, None)
        reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img[idx], axis=1)))
        pose = Pose(
            ok=True, rvec=rvec, tvec=tvec, R=R, t=t, center=center,
            inliers=len(idx), reproj_px=reproj,
        )
        if best is None or pose.inliers > best.inliers:
            best = pose

    if best is None:
        return Pose(reason="PnP-RANSAC 未找到一致解")
    return best


def physical_pose(R: np.ndarray, C: np.ndarray, ground_z: float, altitude: float):
    """把近平面 PnP 的镜像解转成物理可行的“相机在地面以上、光轴朝下”的位姿。

    镜像解与正确解的光轴水平分量相同、垂直分量相反，因此保留前者的水平方向、
    把 z 分量强制向下，再用原 x 轴正交化即可。位置取原水平坐标与
    ``ground_z + altitude`` 的高度。
    """
    f = np.asarray(R, dtype=np.float64).reshape(3, 3)[2].copy()
    f[2] = -abs(f[2])
    nf = float(np.linalg.norm(f))
    f = np.array([0.0, 0.0, -1.0]) if nf < 1e-9 else f / nf

    r = np.asarray(R, dtype=np.float64).reshape(3, 3)[0].copy()
    r = r - float(r @ f) * f
    if float(np.linalg.norm(r)) < 1e-9:
        r = np.array([1.0, 0.0, 0.0]) - f[0] * f
    r = r / float(np.linalg.norm(r))
    d = np.cross(f, r)

    R_new = np.stack([r, d, f], axis=0)
    C_new = np.array([float(C[0]), float(C[1]), float(ground_z) + float(altitude)])
    return R_new, C_new


def nadir_rotation(yaw_deg: float) -> np.ndarray:
    """天底视角（俯仰 -90°）的旋转矩阵：世界 -> 相机。"""
    psi = math.radians(yaw_deg)
    right = np.array([math.cos(psi), math.sin(psi), 0.0])
    down = np.array([math.sin(psi), -math.cos(psi), 0.0])
    forward = np.array([0.0, 0.0, -1.0])
    return np.stack([right, down, forward], axis=0)


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    if R_pred is None or R_gt is None:
        return float("nan")
    cos_angle = (np.trace(R_pred @ R_gt.T) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cos_angle, -1.0, 1.0))))


def horizontal_error(center: np.ndarray, gt_xy) -> float:
    if center is None or gt_xy is None:
        return float("nan")
    return float(math.hypot(center[0] - gt_xy[0], center[1] - gt_xy[1]))
