# -*- coding: utf-8 -*-
"""几何基元：像素<->世界坐标仿射、DSM 双线性采样、相机模型、参考图。

约定
----
* 世界坐标 (X, Y, Z)：X 向东、Y 向北、Z 向上，单位米（通常为 UTM）。
* 栅格坐标 (col, row)：col 向右、row 向下，可为浮点。
* 仿射：X = x0 + a*col + b*row,  Y = y0 + d*col + e*row。
  常见的正射影像（北向上）满足 b = d = 0, a = +res, e = -res。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Affine:
    x0: float
    y0: float
    a: float
    b: float = 0.0
    d: float = 0.0
    e: float = -1.0

    @classmethod
    def from_resolution(cls, res: float, origin: Tuple[float, float]) -> "Affine":
        return cls(x0=float(origin[0]), y0=float(origin[1]), a=float(res), b=0.0, d=0.0, e=-float(res))

    @classmethod
    def from_six(cls, values) -> "Affine":
        """[a, b, x0, d, e, y0]（与 GDAL GeoTransform 顺序一致）。"""
        a, b, x0, d, e, y0 = [float(v) for v in values]
        return cls(x0=x0, y0=y0, a=a, b=b, d=d, e=e)

    @property
    def meters_per_pixel(self) -> float:
        return math.sqrt(abs(self.a * self.e - self.b * self.d))

    def pixel_to_world(self, col, row):
        col = np.asarray(col, dtype=np.float64)
        row = np.asarray(row, dtype=np.float64)
        x = self.x0 + self.a * col + self.b * row
        y = self.y0 + self.d * col + self.e * row
        return x, y

    def world_to_pixel(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        det = self.a * self.e - self.b * self.d
        if abs(det) < 1e-12:
            raise ValueError("仿射矩阵不可逆")
        col = (self.e * (x - self.x0) - self.b * (y - self.y0)) / det
        row = (-self.d * (x - self.x0) + self.a * (y - self.y0)) / det
        return col, row

    def to_six(self):
        return [self.a, self.b, self.x0, self.d, self.e, self.y0]


def bilinear_sample(img: np.ndarray, col, row) -> np.ndarray:
    """对二维栅格做双线性采样，越界按边缘复制。NaN 视为 0。"""
    if img.ndim != 2:
        raise ValueError("bilinear_sample 仅支持二维数组")
    h, w = img.shape
    col = np.asarray(col, dtype=np.float64)
    row = np.asarray(row, dtype=np.float64)
    col = np.clip(col, 0.0, w - 1.0)
    row = np.clip(row, 0.0, h - 1.0)

    c0 = np.floor(col).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    c1 = np.minimum(c0 + 1, w - 1)
    r1 = np.minimum(r0 + 1, h - 1)
    dc = col - c0
    dr = row - r0

    # 只对采样结果做 NaN 处理：对整幅 DSM 调用 nan_to_num 会随渲染次数放大成
    # 主要耗时（每次数百毫秒），而 NaN 空洞经插值后仍是 NaN，最后统一归零即可。
    data = np.asarray(img)
    v = (
        data[r0, c0] * (1 - dc) * (1 - dr)
        + data[r0, c1] * dc * (1 - dr)
        + data[r1, c0] * (1 - dc) * dr
        + data[r1, c1] * dc * dr
    )
    return np.where(np.isfinite(v), v, 0.0)


@dataclass
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def f_mean(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def scaled(self, factor: float) -> "Camera":
        return Camera(
            width=int(round(self.width * factor)),
            height=int(round(self.height * factor)),
            fx=self.fx * factor,
            fy=self.fy * factor,
            cx=self.cx * factor,
            cy=self.cy * factor,
        )

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> "Camera":
        fx = 0.5 * width / math.tan(math.radians(hfov_deg) * 0.5)
        return cls(width=width, height=height, fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0)

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """相机坐标 (N,3) -> 像素 (N,2)。"""
        z = points_cam[:, 2]
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = self.fx * points_cam[:, 0] / z + self.cx
        v = self.fy * points_cam[:, 1] / z + self.cy
        return np.stack([u, v], axis=1)


@dataclass
class RefMap:
    ortho: np.ndarray                 # HxWx3 (BGR) 或 HxW
    dsm: Optional[np.ndarray]         # HxW float，单位米；None 表示平地
    affine: Affine
    name: str = "map"
    # DSM 与正射图分辨率不同时（大场景常见），DSM 单独给仿射；缺省与 affine 相同
    dsm_affine: Optional[Affine] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return self.ortho.shape[:2]

    @property
    def dsm_min(self) -> float:
        return float(np.nanmin(self.dsm)) if self.dsm is not None else 0.0

    @property
    def dsm_median(self) -> float:
        # 缓存：nanmedian 要扫描整幅 DSM，渲染精化会反复取这个值
        cached = getattr(self, "_dsm_median_cache", None)
        if cached is None:
            cached = float(np.nanmedian(self.dsm)) if self.dsm is not None else 0.0
            self._dsm_median_cache = cached
        return cached

    def height(self, col, row) -> np.ndarray:
        """参考图像素坐标处的地表高程。"""
        if self.dsm is None:
            return np.zeros_like(np.asarray(col, dtype=np.float64))
        if self.dsm_affine is None:
            return bilinear_sample(self.dsm, col, row)
        x, y = self.affine.pixel_to_world(col, row)
        c, r = self.dsm_affine.world_to_pixel(x, y)
        return bilinear_sample(self.dsm, c, r)

    def height_world(self, x, y) -> np.ndarray:
        if self.dsm is None:
            return np.zeros_like(np.asarray(x, dtype=np.float64))
        af = self.dsm_affine or self.affine
        col, row = af.world_to_pixel(x, y)
        return bilinear_sample(self.dsm, col, row)

    def world_bounds(self) -> Tuple[float, float, float, float]:
        h, w = self.shape
        xs, ys = self.affine.pixel_to_world(np.array([0, w - 1, 0, w - 1]), np.array([0, 0, h - 1, h - 1]))
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

    def crop(self, col0: int, row0: int, width: int, height: int):
        """裁剪并返回 (patch, (col0, row0))，边界自动收缩。"""
        h, w = self.shape
        c0 = max(0, min(int(col0), w - 1))
        r0 = max(0, min(int(row0), h - 1))
        c1 = max(c0 + 1, min(int(col0) + int(width), w))
        r1 = max(r0 + 1, min(int(row0) + int(height), h))
        return self.ortho[r0:r1, c0:c1], (c0, r0)


def horizontal_error(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(float(x1) - float(x2), float(y1) - float(y2))


def tilt_rotation(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """世界 -> 相机旋转（OpenCV 约定，行 = right/down/forward）。

    yaw 为航向角，pitch 为天底角（0 = 垂直下视，正值向航向前方倾斜）。
    与 AnyVisLoc 的 euler 约定一致：pitch=0 时退化为 ``pnp.nadir_rotation``。
    """
    psi = math.radians(yaw_deg)
    beta = math.radians(pitch_deg)
    cb, sb = math.cos(beta), math.sin(beta)
    cpsi, spsi = math.cos(psi), math.sin(psi)
    right = np.array([cpsi, spsi, 0.0])
    down = np.array([cb * spsi, -cb * cpsi, sb])
    forward = np.array([sb * spsi, -sb * cpsi, -cb])
    return np.stack([right, down, forward], axis=0)
