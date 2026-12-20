# -*- coding: utf-8 -*-
"""栅格读取：正射影像、DSM、地理仿射。

优先使用 rasterio（可读 GeoTIFF 的 CRS 与仿射）；未安装时退回 OpenCV/PIL，
此时仿射必须来自 .tfw/.jgw 世界文件或配置文件。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import MapCfg
from ..geo import Affine, RefMap
from .imgio import imread as _imread

_WORLD_SUFFIXES = (".tfw", ".jgw", ".wld", ".pgw")


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def read_ortho(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"正射影像不存在: {path}")
    img = _imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"无法读取正射影像: {path}（若为压缩 GeoTIFF，请安装 rasterio）")
    if img.dtype != np.uint8:
        # 16 位影像压缩到 8 位，仅用于匹配
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return _ensure_bgr(img)


def read_dsm(path: str | Path, scale: float = 1.0) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DSM 不存在: {path}")
    img = _imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"无法读取 DSM: {path}（若为压缩 GeoTIFF，请安装 rasterio）")
    return img.astype(np.float32) * float(scale)


def read_world_file(path: str | Path) -> Optional[Affine]:
    path = Path(path)
    for suffix in _WORLD_SUFFIXES:
        candidate = path.with_suffix(suffix)
        if candidate.exists():
            values = []
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line:
                    values.append(float(line.split()[0]))
            if len(values) >= 6:
                return Affine.from_six(values[:6])
    return None


def read_rasterio_affine(path: str | Path) -> Optional[Affine]:
    try:
        import rasterio  # type: ignore
    except Exception:
        return None
    try:
        with rasterio.open(str(path)) as src:
            t = src.transform
            return Affine(x0=t.c, y0=t.f, a=t.a, b=t.b, d=t.d, e=t.e)
    except Exception:
        return None


def read_affine(path: str | Path, cfg: Optional[MapCfg] = None, shape: Optional[tuple] = None) -> Affine:
    """按优先级解析仿射：配置显式值 > GeoTIFF > 世界文件 > 配置分辨率+原点。"""
    if cfg is not None and cfg.affine:
        return Affine.from_six(cfg.affine)

    geo = read_rasterio_affine(path)
    if geo is not None:
        return geo

    world = read_world_file(path)
    if world is not None:
        return world

    if cfg is not None and cfg.resolution is not None and cfg.origin is not None:
        return Affine.from_resolution(cfg.resolution, cfg.origin)

    raise ValueError(
        f"无法确定 {path} 的地理仿射。请安装 rasterio，或在配置中提供 "
        "map.affine（[a,b,x0,d,e,y0]）或 map.resolution + map.origin。"
    )


def load_refmap(map_cfg: MapCfg, root: str | Path) -> RefMap:
    root = Path(root)
    ortho_path = (root / map_cfg.ortho).resolve()
    ortho = read_ortho(ortho_path)
    affine = read_affine(ortho_path, map_cfg, ortho.shape)

    dsm = None
    if map_cfg.dsm:
        dsm_path = (root / map_cfg.dsm).resolve()
        dsm = read_dsm(dsm_path, scale=map_cfg.dsm_scale)
        if dsm.shape != ortho.shape[:2]:
            dsm = cv2.resize(dsm, (ortho.shape[1], ortho.shape[0]), interpolation=cv2.INTER_LINEAR)

    return RefMap(ortho=ortho, dsm=dsm, affine=affine, name=map_cfg.ortho)
