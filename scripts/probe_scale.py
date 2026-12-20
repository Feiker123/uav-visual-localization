# -*- coding: utf-8 -*-
"""测量倾斜视角下的最优检索尺度，验证尺度模型的俯仰修正公式。

对每个俯仰角生成倾斜查询图，扫描尺度乘子 m，测量在真实“视中心”处 NCC 最高的尺度
best_s，与 nadir 尺度 base 比较，确认修正系数应为 cos²β 还是 1/cos²β。

    python scripts/probe_scale.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anyvisloc_loc.geo import Camera  # noqa: E402
from anyvisloc_loc.retrieval import expected_scale  # noqa: E402
from anyvisloc_loc.synth import make_world, render_query  # noqa: E402


def view_center_world(xy, altitude, ground_z, yaw_deg, pitch_deg):
    """光学轴与地面的交点（水平坐标），与 anyvisloc_npz 的 view center 一致。"""
    psi = math.radians(yaw_deg)
    off = altitude * math.tan(math.radians(pitch_deg))
    return (xy[0] + off * math.sin(psi), xy[1] - off * math.cos(psi))


def main() -> int:
    refmap = make_world(seed=5, size_m=(400.0, 400.0), resolution=0.2, relief_amp=5.0)
    camera = Camera.from_fov(640, 480, 52.0)
    ortho_gray = cv2.cvtColor(refmap.ortho, cv2.COLOR_BGR2GRAY)

    xmin, ymin, xmax, ymax = refmap.world_bounds()
    xy = ((xmin + xmax) / 2 - 40.0, (ymin + ymax) / 2 + 20.0)
    altitude = 80.0
    yaw = 40.0
    res = refmap.affine.meters_per_pixel
    base = expected_scale(camera, altitude, res)

    print(f"base（nadir 尺度，image_px/map_px）= {base:.4f}")
    print(f"{'pitch':>7}{'best_m':>9}{'best_s':>9}{'cos^2':>9}{'1/cos^2':>9}{'ncc':>7}")

    for pitch in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        q = render_query(refmap, camera, xy, altitude, yaw, pitch, rng=np.random.default_rng(0))
        gray = cv2.cvtColor(q.image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        # 与管线一致：按 +yaw 转正（合成器约定下实测 +yaw 才对得齐）
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), yaw, 1.0)
        rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        ground = float(refmap.height_world(np.array([xy[0]]), np.array([xy[1]]))[0])
        vx, vy = view_center_world(xy, altitude, ground, yaw, pitch)
        vc, vr = refmap.affine.world_to_pixel(vx, vy)

        best_m, best_ncc = None, -1.0
        for m in np.geomspace(0.1, 3.0, 60):
            s = base * m
            tw = max(16, int(round(w / s)))
            th = max(16, int(round(h / s)))
            tpl = cv2.resize(rot, (tw, th), interpolation=cv2.INTER_AREA)
            c0 = int(vc) - tw
            r0 = int(vr) - th
            # 模板须完全落在图内且以视中心居中，否则跳过（避免边界裁剪破坏居中假设）
            if c0 < 0 or r0 < 0 or c0 + 2 * tw > ortho_gray.shape[1] or r0 + 2 * th > ortho_gray.shape[0]:
                continue
            patch = ortho_gray[r0:r0 + 2 * th, c0:c0 + 2 * tw]
            resp = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
            ncc = float(resp[th // 2, tw // 2])
            if ncc > best_ncc:
                best_ncc, best_m = ncc, m

        beta = math.radians(pitch)
        print(f"{pitch:>7.0f}{best_m:>9.3f}{base * best_m:>9.4f}"
              f"{math.cos(beta) ** 2:>9.3f}{1.0 / math.cos(beta) ** 2:>9.3f}{best_ncc:>7.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
