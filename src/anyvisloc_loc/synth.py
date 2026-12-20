# -*- coding: utf-8 -*-
"""合成场景：生成带高程的正射图、DSM 与无人机视角查询图。

用途：
1. 在没有 AnyVisLoc 数据时验证整条管线；
2. 作为受控实验，量化“平地假设 vs DSM”的差距——这正是上一份报告中
   AnyVisLoc 论文给出的 11.2% A@5m 提升所对应的机制。

渲染采用光线投射：对每个像素沿视线迭代求与 DSM 的交点，再采样正射图。
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

from .geo import Affine, Camera, RefMap, tilt_rotation
from .io.imgio import imwrite as _imwrite


@dataclass
class SynthQuery:
    name: str
    image: np.ndarray
    camera: Camera
    xy: Tuple[float, float]
    altitude: float
    yaw_deg: float
    ground_z: float


def make_world(
    seed: int = 0,
    size_m: Tuple[float, float] = (400.0, 300.0),
    resolution: float = 0.2,
    relief_amp: float = 22.0,
    origin: Tuple[float, float] = (500000.0, 4000000.0),
) -> RefMap:
    rng = np.random.default_rng(seed)
    width_m, height_m = size_m
    w = int(width_m / resolution)
    h = int(height_m / resolution)

    # --- 纹理：低频色块 + 建筑矩形 + 道路 + 高频噪声 ---
    low = rng.normal(0, 1, (max(2, h // 24), max(2, w // 24), 3)).astype(np.float32)
    base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    for _ in range(260):
        x0 = int(rng.integers(0, w - 10))
        y0 = int(rng.integers(0, h - 10))
        bw = int(rng.integers(8, 90))
        bh = int(rng.integers(8, 90))
        color = tuple(int(c) for c in rng.integers(30, 235, 3))
        cv2.rectangle(base, (x0, y0), (min(w - 1, x0 + bw), min(h - 1, y0 + bh)), color, -1)
        if rng.random() < 0.35:
            cv2.rectangle(base, (x0, y0), (min(w - 1, x0 + bw), min(h - 1, y0 + bh)), (20, 20, 20), 1)

    for _ in range(14):
        pts = np.array([[int(rng.integers(0, w)), int(rng.integers(0, h))] for _ in range(4)], np.int32)
        cv2.polylines(base, [pts], False, (70, 70, 70), int(rng.integers(4, 12)), cv2.LINE_AA)

    noise = rng.normal(0, 7, base.shape).astype(np.float32)
    ortho = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ortho = cv2.GaussianBlur(ortho, (3, 3), 0.6)

    # --- DSM：缓坡 + 几座高斯山丘 ---
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) * resolution
    z = 4.0 * np.sin(2 * np.pi * xx / 160.0) * np.cos(2 * np.pi * yy / 130.0)
    for _ in range(5):
        cx = float(rng.uniform(0.15, 0.85)) * width_m
        cy = float(rng.uniform(0.15, 0.85)) * height_m
        sigma = float(rng.uniform(25, 55))
        amp = float(rng.uniform(0.45, 1.0)) * relief_amp
        z += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    z = np.clip(z, 0, None).astype(np.float32)

    affine = Affine.from_resolution(resolution, origin)
    return RefMap(ortho=ortho, dsm=z, affine=affine, name="synthetic")


def render_query(
    refmap: RefMap,
    camera: Camera,
    xy: Tuple[float, float],
    altitude: float,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    use_relief: bool = True,
    rng: np.random.Generator | None = None,
) -> SynthQuery:
    """按 (yaw, pitch) 姿态渲染查询图；pitch 为天底角（0 = 垂直下视）。"""
    rng = rng or np.random.default_rng(0)
    xc, yc = float(xy[0]), float(xy[1])
    ground = float(refmap.height_world(np.array([xc]), np.array([yc]))[0]) if use_relief else 0.0
    zc = ground + altitude

    u, v = np.meshgrid(np.arange(camera.width, dtype=np.float64), np.arange(camera.height, dtype=np.float64))
    dx = (u - camera.cx) / camera.fx
    dy = (v - camera.cy) / camera.fy
    d_cam = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    # 世界方向 = R^T d_cam；对行向量即 d_cam @ R
    dirs = d_cam @ tilt_rotation(yaw_deg, pitch_deg)
    dir_x, dir_y, dir_z = dirs[..., 0], dirs[..., 1], dirs[..., 2]

    # 沿视线迭代求与 DSM 的交点：点 = (xc, yc, zc) + lam * (dir_x, dir_y, dir_z)
    down = dir_z < -1e-6
    denom = np.where(down, -dir_z, 1.0)
    lam = np.where(down, (zc - ground) / denom, 0.0)
    for _ in range(8):
        X = xc + lam * dir_x
        Y = yc + lam * dir_y
        Zg = refmap.height_world(X, Y) if use_relief else np.zeros_like(X)
        lam = np.where(down, (zc - Zg) / denom, lam)

    X = xc + lam * dir_x
    Y = yc + lam * dir_y
    col, row = refmap.affine.world_to_pixel(X, Y)
    img = cv2.remap(
        refmap.ortho,
        col.astype(np.float32),
        row.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    img = img.astype(np.float32)
    img += rng.normal(0, 3.5, img.shape).astype(np.float32)
    gain = float(rng.uniform(0.85, 1.12))
    img = np.clip(img * gain, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return SynthQuery(
        name="", image=img, camera=camera, xy=(xc, yc), altitude=altitude,
        yaw_deg=yaw_deg, ground_z=ground,
    )


def make_demo(out_dir: str | Path, n_queries: int = 8, seed: int = 0) -> Path:
    """生成演示数据与配置，返回配置文件路径。"""
    out_dir = Path(out_dir)
    data_dir = out_dir / "data"
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    refmap = make_world(seed=seed)
    h, w = refmap.shape
    _imwrite(data_dir / "map_ortho.png", refmap.ortho)
    dsm_cm = np.clip(refmap.dsm * 100.0, 0, 65535).astype(np.uint16)
    _imwrite(data_dir / "map_dsm.png", dsm_cm)

    camera = Camera.from_fov(640, 480, hfov_deg=52.0)
    rng = np.random.default_rng(seed + 1)
    xmin, ymin, xmax, ymax = refmap.world_bounds()
    margin_x = (xmax - xmin) * 0.16
    margin_y = (ymax - ymin) * 0.16

    rows: List[dict] = []
    for i in range(n_queries):
        x = float(rng.uniform(xmin + margin_x, xmax - margin_x))
        y = float(rng.uniform(ymin + margin_y, ymax - margin_y))
        alt = float(rng.uniform(80, 120))
        yaw = float(rng.uniform(0, 360))
        q = render_query(refmap, camera, (x, y), alt, yaw, rng=rng)
        rel = f"images/q{i:03d}.jpg"
        _imwrite(data_dir / rel, q.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(
            {
                "name": f"q{i:03d}",
                "image": rel,
                "fx": f"{camera.fx:.3f}",
                "fy": f"{camera.fy:.3f}",
                "cx": f"{camera.cx:.3f}",
                "cy": f"{camera.cy:.3f}",
                "altitude": f"{alt:.3f}",
                "gt_x": f"{x:.3f}",
                "gt_y": f"{y:.3f}",
                "yaw": f"{yaw:.3f}",
            }
        )

    with (data_dir / "queries.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cfg = {
        "dataset": {
            "name": "synthetic-demo",
            "root": "data",
            "map": {
                "ortho": "map_ortho.png",
                "dsm": "map_dsm.png",
                "dsm_scale": 0.01,
                "resolution": refmap.affine.meters_per_pixel,
                "origin": [refmap.affine.x0, refmap.affine.y0],
            },
            "queries": {"manifest": "queries.csv", "image_root": ""},
        },
        "retrieval": {"max_dim": 1200, "scales": [0.85, 0.95, 1.0, 1.05, 1.15], "top_k": 3, "min_score": 0.2},
        "matching": {"method": "sift", "max_features": 4000, "ratio": 0.75, "ransac_px": 3.0, "min_inliers": 12},
        "pnp": {"reproj_px": 4.0, "iterations": 5000, "confidence": 0.999},
        "evaluation": {"thresholds": [1.0, 3.0, 5.0, 10.0, 20.0]},
        "output": {"dir": "outputs"},
    }
    cfg_path = out_dir / "demo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg_path
