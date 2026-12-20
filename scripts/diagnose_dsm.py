# -*- coding: utf-8 -*-
"""DSM 对齐诊断：检查官方 NPZ 场景的 DSM 与相机位姿是否一致。

背景：真实数据上 pnp_dsm（中位 6.89 m）反而比 pnp_plane（2.82 m）差，与合成数据
（0.30 m vs 11.04 m）完全相反。这个反转若来自 DSM 错位 / 空洞填充 / 分辨率过粗，
诊断脚本应当能直接暴露。

用法：
    python scripts/diagnose_dsm.py --root D:/data/anyvisloc_data --scene Scene_01 --mode aerial --n 50

检查项：
1. 原始 DSM 统计（含被当作无效值 -3.4e4 的像素占比），判断中值填充是否可能污染数据；
2. 地图与 DSM 的分辨率 / 原点 / 相对偏移，看仿射是否合理；
3. 抽样查询：相机绝对高程 xyz[2] 与 DSM 在该水平位置的地面高程之差。
   正常应 ≈ 相对飞行高度，为正值且在合理范围（几十到几百米）。
   - 大量负值 / 巨大正负散乱 => DSM 水平错位或仿射符号错误；
   - 恒定的巨大偏移 => DSM 与 xyz 的高度基准（datum）不一致，而非水平错位。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anyvisloc_loc.io.anyvisloc_npz import discover_scenes, load_queries, load_reference  # noqa: E402

# 相对飞行高度的合理上界（米），超出即判为可疑
MAX_AGL = 500.0


def raw_dsm_stats(path: Path) -> dict:
    """读取原始 DSM，统计无效像素占比与有效值范围（不经过中值填充）。"""
    dsm = np.load(str(path)).astype(np.float32)
    if dsm.ndim == 3:
        dsm = dsm[..., 0]
    invalid = ~np.isfinite(dsm) | (dsm <= -1000.0)
    valid = dsm[~invalid]
    return {
        "shape": dsm.shape,
        "invalid_pct": float(100.0 * invalid.mean()),
        "min": float(valid.min()) if valid.size else float("nan"),
        "max": float(valid.max()) if valid.size else float("nan"),
        "median": float(np.median(valid)) if valid.size else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="含 *_reference.json 的上级目录")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--mode", default="aerial", choices=["aerial", "satellite"])
    ap.add_argument("--map-scale", type=int, default=2)
    ap.add_argument("--n", type=int, default=50, help="抽样的查询张数")
    args = ap.parse_args()

    scenes = discover_scenes(args.root)
    if not scenes:
        raise SystemExit(f"{args.root} 下没有 *_reference.json")
    if args.scene:
        scenes = [s for s in scenes if s.name == args.scene or s.scene_dir.name == args.scene]
        if not scenes:
            raise SystemExit(f"未找到场景 {args.scene}")
    scene = scenes[0]

    print(f"场景 {scene.name}（{scene.scene_dir}）")
    mm = scene.meta.get("modes", {}).get(args.mode)
    if not mm:
        raise SystemExit(f"场景没有参考模式 {args.mode}，可用 {list(scene.meta.get('modes', {}))}")

    map_res = (mm.get("map_resolution") or [1.0, 1.0])[0]
    dsm_res = (mm.get("dsm_resolution") or [map_res, map_res])[0]
    origin = mm.get("map_origin_local") or [0.0, 0.0]
    dsm_origin_rel = mm.get("dsm_origin_local") or [0.0, 0.0]
    print(f"地图分辨率 {map_res} m/px，原点 {origin}")
    print(f"DSM  分辨率 {dsm_res} m/px，相对原点偏移 {dsm_origin_rel}")

    dsm_path = scene.scene_dir / str(mm.get("dsm_path") or "")
    if dsm_path.exists():
        s = raw_dsm_stats(dsm_path)
        print(f"原始 DSM {s['shape']}：无效像素 {s['invalid_pct']:.1f}%，"
              f"min {s['min']:.1f} / median {s['median']:.1f} / max {s['max']:.1f} m")
    else:
        print("未找到 DSM 文件")

    refmap = load_reference(scene, mode=args.mode, map_scale=args.map_scale)
    records = load_queries(scene, limit=args.n)
    print(f"\n抽样 {len(records)} 张查询：xyz[2]（相机高程） 与 DSM 地面高程对比")
    print(f"{'name':<20}{'xyz[2]':>9}{'Z_ground':>10}{'diff':>9}{'pitch':>7}  判定")

    bad = 0
    diffs = []
    for rec in records:
        if rec.gt_xy is None or rec.altitude is None:
            print(f"{rec.name:<20}  缺少真值，跳过")
            continue
        zg = float(refmap.height_world(np.array([rec.gt_xy[0]]), np.array([rec.gt_xy[1]]))[0])
        diff = float(rec.altitude) - zg
        diffs.append(diff)
        pitch = float(rec.meta.get("pitch_deg", "nan"))
        flag = ""
        if not (0.0 < diff < MAX_AGL):
            flag = "  <-- 可疑"
            bad += 1
        print(f"{rec.name:<20}{rec.altitude:>9.1f}{zg:>10.1f}{diff:>9.1f}{pitch:>7.1f}{flag}")

    diffs = np.array(diffs, dtype=np.float64)
    if diffs.size:
        print(f"\ndiff 分布：min {diffs.min():.1f} / median {np.median(diffs):.1f} / max {diffs.max():.1f}")
    print(f"可疑 {bad}/{len(records)}。")
    print("判定：多数为负或散乱 => 优先查 dsm_origin_local / dsm_resolution 的处理；"
          "恒定的巨大偏移 => 高度基准不一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
