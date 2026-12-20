# -*- coding: utf-8 -*-
"""局部特征匹配：在候选窗口内做 SIFT/ORB + ratio test + 相似变换 RANSAC。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import MatchingCfg
from .geo import Camera, RefMap
from .retrieval import Candidate

MAX_WORK_DIM = 1600


@dataclass
class MatchResult:
    pts_query: np.ndarray                 # (N,2) 原查询图像素，仅一致内点
    pts_map: np.ndarray                   # (N,2) 全分辨率参考图像素，仅一致内点
    affine: Optional[np.ndarray]          # 3x3，参考图像素 -> 查询图像素
    pts_query_raw: np.ndarray = None      # (M,2) 通过 ratio test 的全部匹配
    pts_map_raw: np.ndarray = None
    inliers: int = 0
    n_raw: int = 0
    ok: bool = False

    @staticmethod
    def empty() -> "MatchResult":
        z = np.zeros((0, 2), np.float32)
        return MatchResult(pts_query=z, pts_map=z.copy(), affine=None, pts_query_raw=z.copy(), pts_map_raw=z.copy())


def _make_detector(cfg: MatchingCfg):
    if cfg.method.lower() == "orb":
        return cv2.ORB_create(nfeatures=cfg.max_features, scaleFactor=1.2, nlevels=8, fastThreshold=7)
    return cv2.SIFT_create(nfeatures=cfg.max_features, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6)


def _matcher_norm(cfg: MatchingCfg) -> int:
    return cv2.NORM_HAMMING if cfg.method.lower() == "orb" else cv2.NORM_L2


def match_candidate(
    query_gray: np.ndarray,
    refmap: RefMap,
    cand: Candidate,
    camera: Camera,
    cfg: MatchingCfg,
) -> MatchResult:
    """以 cand 为中心裁参考图窗口，与查询图做特征匹配。

    cand.scale 为 图像像素/参考图像素；把两者都换算到参考图分辨率后再检测，
    可避免大尺度差导致的特征重复与误匹配。
    """
    s = cand.scale if cand.scale > 0 else 1.0
    win_w = max(64, int(camera.width / s * 1.35))
    win_h = max(64, int(camera.height / s * 1.35))
    col0 = int(round(cand.col - win_w / 2.0))
    row0 = int(round(cand.row - win_h / 2.0))
    patch, (c0, r0) = refmap.crop(col0, row0, win_w, win_h)
    if patch.size == 0:
        return MatchResult.empty()

    patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch

    # 统一到参考图分辨率，再按上限整体缩放
    g = 1.0
    q_w = query_gray.shape[1] / s
    m_w = patch_gray.shape[1]
    largest = max(q_w, m_w)
    if largest > MAX_WORK_DIM:
        g = MAX_WORK_DIM / largest

    q_factor = g / s          # 原查询像素 -> 工作像素
    m_factor = g              # 参考图像素  -> 工作像素

    query_work = cv2.resize(
        query_gray, (max(8, int(round(query_gray.shape[1] * q_factor))), max(8, int(round(query_gray.shape[0] * q_factor)))),
        interpolation=cv2.INTER_AREA,
    )
    patch_work = cv2.resize(
        patch_gray, (max(8, int(round(patch_gray.shape[1] * m_factor))), max(8, int(round(patch_gray.shape[0] * m_factor)))),
        interpolation=cv2.INTER_AREA,
    )

    detector = _make_detector(cfg)
    kp_q, des_q = detector.detectAndCompute(query_work, None)
    kp_m, des_m = detector.detectAndCompute(patch_work, None)
    if des_q is None or des_m is None or len(kp_q) < 6 or len(kp_m) < 6:
        return MatchResult.empty()

    bf = cv2.BFMatcher(_matcher_norm(cfg), crossCheck=False)
    knn = bf.knnMatch(des_q, des_m, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < cfg.ratio * n.distance:
            good.append(m)
    if len(good) < 4:
        return MatchResult.empty()

    pts_q_work = np.float32([kp_q[m.queryIdx].pt for m in good])
    pts_m_work = np.float32([kp_m[m.trainIdx].pt for m in good])

    affine_work, mask = cv2.estimateAffinePartial2D(
        pts_m_work, pts_q_work, method=cv2.RANSAC,
        ransacReprojThreshold=cfg.ransac_px, maxIters=5000, confidence=0.999,
    )
    if affine_work is None or mask is None:
        return MatchResult.empty()

    mask = mask.ravel().astype(bool)
    if mask.sum() < 4:
        return MatchResult.empty()

    # 工作坐标 -> 原坐标
    pts_q_all = pts_q_work / q_factor
    pts_m_all = pts_m_work / m_factor + np.array([c0, r0], dtype=np.float32)
    pts_q = pts_q_all[mask]
    pts_m = pts_m_all[mask]

    # 仿射合成：p_map(full) -> p_map(work) -> p_query(work) -> p_query(full)
    A = np.eye(3, dtype=np.float64)
    A[:2, :] = affine_work
    S_m = np.array([[m_factor, 0, 0], [0, m_factor, 0], [0, 0, 1]], dtype=np.float64)
    S_q_inv = np.array([[1 / q_factor, 0, 0], [0, 1 / q_factor, 0], [0, 0, 1]], dtype=np.float64)
    T_neg = np.array([[1, 0, -c0], [0, 1, -r0], [0, 0, 1]], dtype=np.float64)
    # 全分辨率参考图 -> 裁剪坐标 -> 工作图 -> 查询工作图 -> 原查询图
    affine_full = S_q_inv @ A @ S_m @ T_neg

    return MatchResult(
        pts_query=pts_q.astype(np.float32),
        pts_map=pts_m.astype(np.float32),
        affine=affine_full,
        pts_query_raw=pts_q_all.astype(np.float32),
        pts_map_raw=pts_m_all.astype(np.float32),
        inliers=int(mask.sum()),
        n_raw=len(good),
        ok=True,
    )


def draw_matches(image: np.ndarray, pts: np.ndarray, color=(0, 255, 0), radius: int = 4) -> np.ndarray:
    vis = image.copy()
    for u, v in pts:
        cv2.circle(vis, (int(round(u)), int(round(v))), radius, color, 1, cv2.LINE_AA)
    return vis
