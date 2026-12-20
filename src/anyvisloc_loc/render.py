# -*- coding: utf-8 -*-
"""Render-and-compare：按位姿把正射图 + DSM 渲染成查询视角，再做光度精化。

render_view 是 synth.render_query 的 6 自由度推广：对每个像素沿视线迭代求与
DSM 的交点，再采样正射图。refine_pose 以 PnP 解为初值，用梯度幅值残差做
高斯-牛顿（数值雅可比）精化，把位姿从“几何一致”推到“光度一致”。

局限：不做遮挡测试，山体不会遮住其背后的地面；精化吸引域有限，因此只做
局部精化，初值仍由 PnP 提供。梯度幅值比 NCC 对“正射图 vs 原始照片”的辐射
差异（增益/偏置/非线性）更稳健。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import RenderCfg
from .geo import Camera, RefMap, bilinear_sample


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return image.astype(np.float64)


def render_view(
    refmap: RefMap,
    camera: Camera,
    R: np.ndarray,
    center: np.ndarray,
    gray: Optional[np.ndarray] = None,
    use_relief: bool = True,
    max_iter: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """按位姿渲染参考图。

    R 为世界 -> 相机旋转（与 pnp.solve_pnp 的输出一致），center 为相机中心。
    返回 (float 灰度图, 有效掩膜)；越界、视线朝上或落到相机后方的像素无效。
    """
    h, w = camera.height, camera.width
    u, v = np.meshgrid(
        np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    )
    dx = (u - camera.cx) / camera.fx
    dy = (v - camera.cy) / camera.fy
    d_cam = np.stack([dx, dy, np.ones_like(dx)], axis=-1)

    # 世界方向 = R^T d_cam；对行向量即 d_cam @ R
    dirs = d_cam @ np.asarray(R, dtype=np.float64).reshape(3, 3)
    dz = dirs[..., 2]
    down = dz < -1e-6
    denom = np.where(down, -dz, 1.0)

    z0 = refmap.dsm_median if refmap.dsm is not None else 0.0
    lam = np.where(down, (float(center[2]) - z0) / denom, 0.0)

    for _ in range(max_iter):
        X = float(center[0]) + lam * dirs[..., 0]
        Y = float(center[1]) + lam * dirs[..., 1]
        zg = refmap.height_world(X, Y) if use_relief else np.zeros_like(X)
        lam_new = (float(center[2]) - zg) / denom
        lam = np.where(down, lam_new, lam)

    X = float(center[0]) + lam * dirs[..., 0]
    Y = float(center[1]) + lam * dirs[..., 1]
    col, row = refmap.affine.world_to_pixel(X, Y)

    mh, mw = refmap.shape
    inside = (col >= 0.0) & (col <= mw - 1.0) & (row >= 0.0) & (row <= mh - 1.0)
    valid = down & inside & (lam > 0.0)

    base = gray if gray is not None else to_gray(refmap.ortho)
    img = bilinear_sample(base, col, row)
    img = np.where(valid, img, 0.0).astype(np.float64)
    return img, valid


def masked_ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """掩膜内的零均值归一化互相关。"""
    n = int(mask.sum())
    if n < 64:
        return float("nan")
    x = a[mask]
    y = b[mask]
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    if denom < 1e-9:
        return float("nan")
    return float((x * y).sum() / denom)


@dataclass
class RefineResult:
    ok: bool = False
    R: Optional[np.ndarray] = None
    center: Optional[np.ndarray] = None
    ncc: float = float("nan")
    ncc_init: float = float("nan")
    cost: float = float("inf")      # 梯度幅值残差（优化目标，越小越好）
    cost_init: float = float("inf")
    evals: int = 0
    reason: str = ""


def _sobel_mag(img: np.ndarray) -> np.ndarray:
    """图像梯度幅值（float64）。"""
    img = np.asarray(img, dtype=np.float64)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _gradient_cost(q_grad: np.ndarray, img: np.ndarray, mask: np.ndarray) -> float:
    """查询图与渲染图在掩膜内梯度幅值的均方残差（越小越一致）。"""
    r = q_grad - _sobel_mag(img)
    r = r[mask]
    if r.size == 0:
        return float("inf")
    return float(np.mean(r * r))


def _rotate_world(R: np.ndarray, axis: int, deg: float) -> np.ndarray:
    vec = np.zeros(3, dtype=np.float64)
    vec[axis] = 1.0
    dR, _ = cv2.Rodrigues(vec * math.radians(deg))
    return dR @ R


def _perturb(R: np.ndarray, C: np.ndarray, ax: int, delta: float):
    """对位姿做单自由度扰动；ax∈[0..5]（0/1/2=x/y/z 米，3/4/5=绕 x/y/z 旋转·度）。"""
    if ax < 3:
        C2 = C.copy()
        C2[ax] += delta
        return R, C2
    return _rotate_world(R, ax - 3, delta), C


def _update(R: np.ndarray, C: np.ndarray, delta, free_axes):
    """把高斯-牛顿增量应用到位姿（旋转部分用 Rodrigues 合成）。"""
    C2 = C.copy()
    rot = np.zeros(3, dtype=np.float64)
    for ax, d in zip(free_axes, delta):
        if ax < 3:
            C2[ax] += d
        else:
            rot[ax - 3] += d
    if np.any(rot):
        dR, _ = cv2.Rodrigues(np.radians(rot))
        return dR @ R, C2
    return R, C2


def _scaled_camera(camera: Camera, scale: float) -> Camera:
    """按比例缩放相机；主点按像素中心平移，避免渲染图与 resize 后的查询图差半个像素
    （否则光度最优位姿会被系统性拉偏约 0.3 m）。"""
    scale = float(scale) if scale > 0 else 1.0
    return Camera(
        width=int(round(camera.width * scale)),
        height=int(round(camera.height * scale)),
        fx=camera.fx * scale,
        fy=camera.fy * scale,
        cx=(camera.cx + 0.5) * scale - 0.5,
        cy=(camera.cy + 0.5) * scale - 0.5,
    )


def refine_pose(
    refmap: RefMap,
    query_gray: np.ndarray,
    camera: Camera,
    R0: np.ndarray,
    center0: np.ndarray,
    cfg: RenderCfg,
    gray: Optional[np.ndarray] = None,
) -> RefineResult:
    """以 PnP 位姿为初值，用梯度幅值残差做高斯-牛顿精化。

    目标：最小化查询图与渲染图在有效掩膜内梯度幅值的均方残差。相比 NCC，
    梯度幅值对“正射图 vs 原始照片”的辐射差异（增益/偏置/非线性）更稳健；
    相比坐标下降，高斯-牛顿一步同时更新全部自由度，收敛更快更稳。
    """
    cam = _scaled_camera(camera, cfg.scale)
    q = cv2.resize(
        query_gray, (cam.width, cam.height), interpolation=cv2.INTER_AREA
    ).astype(np.float64)
    base = gray if gray is not None else to_gray(refmap.ortho)
    q_grad = _sobel_mag(q)

    R = np.asarray(R0, dtype=np.float64).reshape(3, 3).copy()
    C = np.asarray(center0, dtype=np.float64).reshape(3).copy()

    img0, mask0 = render_view(refmap, cam, R, C, gray=base)
    if int(mask0.sum()) < 0.25 * cam.width * cam.height:
        return RefineResult(reason="渲染有效区域不足（初始位姿可能偏离参考图）")
    base_mask = mask0
    ncc_init = masked_ncc(q, img0, base_mask)
    cost_init = _gradient_cost(q_grad, img0, base_mask)

    free_axes = [k for k in range(6) if cfg.free_z or k != 2]
    # 数值差分步长：平移用米、旋转用度（与 _perturb 一致）
    eps = [float(cfg.pos_step)] * 3 + [float(cfg.rot_step_deg)] * 3

    R_cur, C_cur, cost_cur = R, C, cost_init
    evals = 1

    for _ in range(max(1, int(cfg.passes))):
        img, valid = render_view(refmap, cam, R_cur, C_cur, gray=base)
        m = base_mask & valid
        if int(m.sum()) < 0.9 * int(base_mask.sum()):
            break
        gi = _sobel_mag(img)
        r = (q_grad - gi)[m].astype(np.float64).ravel()
        n = r.size
        if n < 32:
            break
        J = np.zeros((n, len(free_axes)))
        for j, ax in enumerate(free_axes):
            e = eps[ax]
            Rp, Cp = _perturb(R_cur, C_cur, ax, e)
            img_p, _ = render_view(refmap, cam, Rp, Cp, gray=base)
            rp = (q_grad - _sobel_mag(img_p))[m].ravel()
            J[:, j] = (rp - r) / e
        H = J.T @ J
        g = J.T @ r
        lam = 1e-3 * max(float(H.diagonal().max()), 1.0)
        try:
            delta = np.linalg.solve(H + lam * np.eye(len(free_axes)), -g)
        except np.linalg.LinAlgError:
            break
        accepted = False
        for scale in (1.0, 0.5, 0.25):
            Rt, Ct = _update(R_cur, C_cur, scale * delta, free_axes)
            img_t, valid_t = render_view(refmap, cam, Rt, Ct, gray=base)
            mt = base_mask & valid_t
            if int(mt.sum()) < 0.9 * int(base_mask.sum()):
                continue
            cost_t = _gradient_cost(q_grad, img_t, mt)
            evals += 1
            if cost_t < cost_cur:
                R_cur, C_cur, cost_cur = Rt, Ct, cost_t
                accepted = True
                break
        if not accepted:
            break

    img_f, valid_f = render_view(refmap, cam, R_cur, C_cur, gray=base)
    ncc_final = masked_ncc(q, img_f, base_mask & valid_f)
    return RefineResult(
        ok=True, R=R_cur, center=C_cur, ncc=ncc_final, ncc_init=ncc_init,
        cost=cost_cur, cost_init=cost_init, evals=evals,
    )
