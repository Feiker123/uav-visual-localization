# -*- coding: utf-8 -*-
"""把参考图上的二维匹配点抬升为三维点。

三种模式对应上一份报告里的三种“拟合”假设：
* dsm   —— 用数字表面模型给出每个像素的高程（最贴近真实几何）
* plane —— 假设局部地面为水平面（平面 PnP，强高程起伏时会偏）
* zero  —— 假设高程为 0（仅作对照）
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .geo import RefMap


def lift_points(
    refmap: RefMap,
    pts_map: np.ndarray,
    mode: str = "dsm",
    plane_z: Optional[float] = None,
) -> np.ndarray:
    if pts_map.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    pts = np.asarray(pts_map, dtype=np.float64)
    col, row = pts[:, 0], pts[:, 1]
    x, y = refmap.affine.pixel_to_world(col, row)

    if mode == "dsm" and refmap.dsm is not None:
        z = refmap.height(col, row)
    elif mode == "plane":
        z = np.full(len(pts), refmap.dsm_median if plane_z is None else float(plane_z))
    elif mode == "zero":
        z = np.zeros(len(pts))
    else:
        # 没有 DSM 时自动退化为平面
        z = np.full(len(pts), refmap.dsm_median if plane_z is None else float(plane_z))

    return np.stack([x, y, z], axis=1)
