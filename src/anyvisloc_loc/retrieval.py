# -*- coding: utf-8 -*-
"""粗检索：在参考图上做多尺度归一化互相关（NCC）模板搜索。

不用学习型检索（NetVLAD/CAMP 等），原因有二：
1. 无训练依赖，符合“简单几何拟合”的定位；
2. 无人机俯视图像与正射图之间近似相似变换，模板匹配本身就是强基线。

对大幅参考图，先在降采样金字塔上粗搜，再由后续特征匹配在局部窗口精化。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import RetrievalCfg
from .geo import Camera, RefMap


@dataclass
class Candidate:
    col: float          # 全分辨率参考图上的中心列
    row: float
    scale: float        # 图像像素 / 参考图像素（全分辨率）
    score: float


def expected_scale(camera: Camera, altitude: float, map_resolution: float, pitch_deg: Optional[float] = None) -> float:
    """天底视角下，图像像素与实际米的比例 / 参考图比例。

    m_per_img_px = altitude / f,  m_per_map_px = resolution
    => image_px_per_map_px = resolution * f / altitude

    倾斜视角（pitch 为天底角，0 = 垂直下视）下，沿航向的地面采样距离按
    1/cos²β 放大、垂直航向不变，单一全局尺度取几何平均 ≈ cosβ，故乘上
    cos(pitch)。实测（scripts/probe_scale.py）最优乘子约等于 cosβ。
    """
    s = map_resolution * camera.f_mean / max(altitude, 1e-6)
    if pitch_deg is not None:
        s *= math.cos(math.radians(pitch_deg))
    return s


def _nms_peaks(response: np.ndarray, threshold: float, count: int, suppress: int) -> List[Tuple[int, int, float]]:
    resp = response.copy()
    peaks: List[Tuple[int, int, float]] = []
    for _ in range(count * 4):
        _, max_val, _, max_loc = cv2.minMaxLoc(resp)
        if max_val < threshold:
            break
        peaks.append((max_loc[0], max_loc[1], float(max_val)))
        x, y = max_loc
        x0, y0 = max(0, x - suppress), max(0, y - suppress)
        x1, y1 = min(resp.shape[1], x + suppress + 1), min(resp.shape[0], y + suppress + 1)
        resp[y0:y1, x0:x1] = -1.0
        if len(peaks) >= count:
            break
    return peaks


def search_image(
    query_gray: np.ndarray,
    refmap: RefMap,
    camera: Camera,
    altitude: Optional[float],
    cfg: RetrievalCfg,
    prior_xy: Optional[Tuple[float, float]] = None,
    pitch_deg: Optional[float] = None,
) -> List[Candidate]:
    ortho = refmap.ortho
    h, w = ortho.shape[:2]
    gray = cv2.cvtColor(ortho, cv2.COLOR_BGR2GRAY) if ortho.ndim == 3 else ortho

    factor = max(1, int(math.ceil(max(h, w) / float(cfg.max_dim))))
    coarse = (
        cv2.resize(gray, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
        if factor > 1
        else gray
    )

    map_res = refmap.affine.meters_per_pixel
    candidates: List[Candidate] = []
    ch, cw = coarse.shape[:2]

    # 多尺度 NCC 检索；尺度先验含 cos(pitch) 俯仰修正。
    if altitude is not None and altitude > 0:
        base = expected_scale(camera, altitude, map_res, pitch_deg)
        scales = [base * m for m in cfg.scales]
    else:
        scales = list(np.geomspace(0.15, 3.0, 8))

    for s_full in scales:
        # 图像像素/粗参考图像素 = s_full * factor
        s_coarse = s_full * factor
        if s_coarse <= 0:
            continue
        tpl = cv2.resize(
            query_gray,
            (max(8, int(round(query_gray.shape[1] / s_coarse))), max(8, int(round(query_gray.shape[0] / s_coarse)))),
            interpolation=cv2.INTER_AREA,
        )
        th, tw = tpl.shape[:2]
        if th >= ch * 0.95 or tw >= cw * 0.95 or th < 16 or tw < 16:
            continue
        resp = cv2.matchTemplate(coarse, tpl, cv2.TM_CCOEFF_NORMED)
        suppress = max(8, min(th, tw) // 3)
        for x, y, score in _nms_peaks(resp, cfg.min_score, cfg.top_k, suppress):
            col = (x + tw / 2.0) * factor
            row = (y + th / 2.0) * factor
            if prior_xy is not None:
                px, py = refmap.affine.world_to_pixel(*prior_xy)
                # 有粗先验时按距离轻微降权，但不硬性排除
                dist = math.hypot(col - float(px), row - float(py)) / max(w, h)
                score *= math.exp(-2.0 * dist)
            candidates.append(Candidate(col=col, row=row, scale=s_full, score=score))

    candidates.sort(key=lambda c: -c.score)
    # 去重：位置接近且尺度接近的只保留最高分（尺度不同可能是有效候选）
    kept: List[Candidate] = []
    for cand in candidates:
        duplicate = any(
            math.hypot(cand.col - k.col, cand.row - k.row) < 0.08 * max(w, h)
            and abs(math.log(cand.scale / k.scale)) < 0.12
            for k in kept
        )
        if not duplicate:
            kept.append(cand)
        if len(kept) >= cfg.top_k:
            break
    return kept
