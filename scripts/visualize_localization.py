# -*- coding: utf-8 -*-
"""生成定位效果演示图：查询图（SIFT 匹配内点）+ 正射图（估计位姿 vs 真值）。

用法：
    python scripts/visualize_localization.py --out outputs/vis_demo

产物：
    localization_demo.png   3 组代表性样本（误差 0.06 / 1.0 / 3.0 m）
                           左=查询图+SIFT 内点，右=正射图裁剪（绿×真值，蓝●估计）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anyvisloc_loc.config import AppConfig
from anyvisloc_loc.io.anyvisloc_npz import discover_scenes, load_reference, load_queries
from anyvisloc_loc.io.dataset import load_query_image
from anyvisloc_loc.pipeline import localize_query

# 验证过的配色（dataviz 参考调色板）
GT_COLOR = (10, 172, 35)       # status good 绿 #0aac23
EST_COLOR = (37, 125, 224)     # 系列蓝 #257de0
INK = "#191919"
SEC = "#666666"

SAMPLES = ("L01_0916", "L01_0234", "L01_1112")  # 误差 0.06 / 1.0 / 3.0 m


def _cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.retrieval.max_dim = 3000
    cfg.retrieval.scales = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]
    cfg.retrieval.top_k = 5
    cfg.matching.max_features = 4000
    return cfg


def _map_panel(refmap, rec, est_xy, half_m=60.0):
    """渲染正射图裁剪：真值（绿×）与估计（蓝●）。"""
    ortho = refmap.ortho
    if ortho.ndim == 3:
        ortho = cv2.cvtColor(ortho, cv2.COLOR_BGR2GRAY)
    gx, gy = rec.gt_xy
    pc = refmap.affine.world_to_pixel(gx, gy)
    pe = refmap.affine.world_to_pixel(est_xy[0], est_xy[1])
    # 取 GT 与估计的并集中心，四周各留 half_m
    cx = 0.5 * (pc[0] + pe[0])
    cy = 0.5 * (pc[1] + pe[1])
    span = half_m / refmap.affine.meters_per_pixel
    c0 = int(round(cx - span)); c1 = int(round(cx + span))
    r0 = int(round(cy - span)); r1 = int(round(cy + span))
    h, w = ortho.shape
    c0, r0 = max(0, c0), max(0, r0)
    c1, r1 = min(w, c1), min(h, r1)
    crop = ortho[r0:r1, c0:c1].copy()
    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    # 标记（颜色为 BGR）
    def mark(p, color, r, th):
        x, y = int(round(p[0] - c0)), int(round(p[1] - r0))
        cv2.drawMarker(crop, (x, y), color, cv2.MARKER_CROSS, th, r, cv2.LINE_AA)
    mark(pc, GT_COLOR[::-1], 6, 2)   # 绿×（真值）
    mark(pe, EST_COLOR[::-1], 5, 2)  # 蓝●（估计）
    cv2.circle(crop, (int(round(pe[0]-c0)), int(round(pe[1]-r0))), 4, EST_COLOR[::-1], -1, cv2.LINE_AA)
    cv2.line(crop, (int(pc[0]-c0), int(pc[1]-r0)), (int(pe[0]-c0), int(pe[1]-r0)),
             (120, 120, 120), 1, cv2.LINE_AA)
    return crop


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/vis_demo")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scene = discover_scenes("anyvisloc_data")[0]
    refmap = load_reference(scene, "aerial", map_scale=2)
    by_name = {r.name: r for r in load_queries(scene)}
    cfg = _cfg()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(len(SAMPLES), 2, figsize=(8.6, 4.6 * len(SAMPLES)))
    for i, name in enumerate(SAMPLES):
        rec = by_name[name]
        qr = localize_query(rec, refmap, cfg, methods=("pnp_plane",),
                            vis_dir=out / "match")
        r = qr.results["pnp_plane"]
        img, _ = load_query_image(rec)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 覆盖 SIFT 内点（vis 已保存，这里直接画）
        vis = cv2.imread(str(out / "match" / f"{name}_match.png"))
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB) if vis is not None else img_rgb
        axes[i, 0].imshow(vis_rgb)
        axes[i, 0].set_title(f"{name} 查询图（SIFT 内点 {r.n_inliers} 个）", fontsize=9, color=INK)
        axes[i, 0].axis("off")

        mp = _map_panel(refmap, rec, (r.x, r.y))
        axes[i, 1].imshow(mp)
        axes[i, 1].set_title(f"定位误差 {r.err_xy:.2f} m（绿×真值，蓝●估计）", fontsize=9, color=INK)
        axes[i, 1].axis("off")

    fig.suptitle("AnyVisLoc 纯几何定位效果（Scene_01，CPU 无 GPU）", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png = out / "localization_demo.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    print(f"已生成 {png.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
