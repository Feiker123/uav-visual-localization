# -*- coding: utf-8 -*-
"""在 AnyVisLoc 官方 NPZ 场景上批量运行，并增量写 CSV（可中断续跑）。

    python scripts/run_anyvisloc_scene.py \
        --root "D:/.../anyvisloc_data" --scene Scene_01 --mode aerial \
        --map-scale 2 --methods template,sim,pnp_plane,pnp_dsm,render_compare \
        --out outputs/Scene_01_aerial

与 ``run.py npz`` 的区别：每处理完一张图就追加一行并 flush，长任务中断后
重跑会跳过已完成样本；同时按俯仰角分桶统计，便于分析倾斜视角的影响。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anyvisloc_loc.config import AppConfig                     # noqa: E402
from anyvisloc_loc.evaluate import plot_curves, summarize      # noqa: E402
from anyvisloc_loc.io.anyvisloc_npz import discover_scenes, load_queries, load_reference  # noqa: E402
from anyvisloc_loc.pipeline import METHODS, localize_query     # noqa: E402

COLUMNS = ["name", "method", "ok", "x", "y", "z", "gt_x", "gt_y", "err_xy", "err_rot",
           "n_matches", "n_inliers", "score", "ncc", "runtime_ms", "pitch_deg", "reason"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="含 Lxx_reference.json 的上级目录")
    p.add_argument("--scene", default=None)
    p.add_argument("--mode", default="aerial", choices=["aerial", "satellite"])
    p.add_argument("--map-scale", type=int, default=2)
    p.add_argument("--max-dim", type=int, default=3000)
    p.add_argument("--features", type=int, default=4000)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--out", required=True)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit(f"未知方法 {unknown}，可选 {METHODS}")

    scenes = discover_scenes(args.root)
    if not scenes:
        raise SystemExit(f"{args.root} 下没有 *_reference.json")
    if args.scene:
        scenes = [s for s in scenes if s.name == args.scene or s.scene_dir.name == args.scene]
        if not scenes:
            raise SystemExit(f"未找到场景 {args.scene}")
    scene = scenes[0]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"

    done = set()
    if csv_path.exists() and not args.no_resume:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                done.add(row["name"])
        print(f"续跑：已完成 {len(done)} 张")

    t0 = time.time()
    refmap = load_reference(scene, mode=args.mode, map_scale=args.map_scale)
    print(f"参考图 {refmap.shape[1]}x{refmap.shape[0]} @ {refmap.affine.meters_per_pixel:.3f} m/px，"
          f"DSM {'无' if refmap.dsm is None else refmap.dsm.shape}，载入 {time.time()-t0:.1f}s")

    records = [r for r in load_queries(scene, limit=args.limit, step=args.step) if r.name not in done]
    print(f"待处理 {len(records)} 张，方法 {methods}")

    cfg = AppConfig()
    cfg.dataset.root = str(scene.scene_dir)
    cfg.retrieval.max_dim = args.max_dim
    cfg.retrieval.top_k = args.top_k
    cfg.retrieval.scales = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]
    cfg.matching.max_features = args.features
    cfg.render.scale = 0.18          # 约 2.5 m/px 的渲染分辨率，单帧约 1 秒
    cfg.render.passes = 2
    cfg.render.pos_step = 1.0
    cfg.output.dir = str(out_dir)

    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    fh = csv_path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()

    t_start = time.time()
    for i, rec in enumerate(records, 1):
        qr = localize_query(rec, refmap, cfg, methods=methods)
        pitch = float(rec.meta.get("pitch_deg", "nan"))
        for method, r in qr.results.items():
            writer.writerow({
                "name": rec.name, "method": method, "ok": int(r.ok),
                "x": r.x, "y": r.y, "z": r.z,
                "gt_x": rec.gt_xy[0], "gt_y": rec.gt_xy[1],
                "err_xy": r.err_xy, "err_rot": r.err_rot,
                "n_matches": r.n_matches, "n_inliers": r.n_inliers,
                "score": r.score, "ncc": r.ncc,
                "runtime_ms": r.runtime_ms, "pitch_deg": pitch,
                "reason": r.reason.replace("\n", " "),
            })
        fh.flush()
        if i % 10 == 0 or i == len(records):
            elapsed = time.time() - t_start
            eta = elapsed / i * (len(records) - i)
            print(f"[{i}/{len(records)}] {rec.name}  {elapsed/60:.1f} min，剩余约 {eta/60:.1f} min", flush=True)
    fh.close()

    # 汇总
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh2:
        rows = list(csv.DictReader(fh2))
    for row in rows:
        for key in ("err_xy", "err_rot", "runtime_ms", "x", "y", "z", "score", "ncc", "pitch_deg"):
            try:
                row[key] = float(row[key])
            except (KeyError, TypeError, ValueError):
                row[key] = float("nan")
        row["ok"] = int(float(row.get("ok", 0) or 0))

    thresholds = cfg.evaluation.thresholds
    summary = summarize(rows, thresholds)
    buckets = {}
    for row in rows:
        p = row.get("pitch_deg", float("nan"))
        key = "0-10" if p < 10 else "10-20" if p < 20 else "20-30" if p < 30 else "30-45" if p < 45 else ">=45"
        buckets.setdefault(key, {}).setdefault(row["method"], []).append(row)

    def _acc(items):
        ok = np.array([r["ok"] for r in items], dtype=bool)
        err = np.array([r["err_xy"] for r in items], dtype=float)
        err = np.where(ok, err, np.nan)
        return {f"A@{t:g}": float(np.nanmean(err <= t)) for t in thresholds}

    by_pitch = {k: {m: _acc(v) for m, v in ms.items()} for k, ms in buckets.items()}
    (out_dir / "summary.json").write_text(
        json.dumps({"thresholds": thresholds, "summary": summary, "by_pitch": by_pitch},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        import pandas  # noqa: F401
        plot_curves(rows, out_dir / "accuracy_curve.png")
    except Exception as exc:  # 缺 matplotlib 时仍然保留 CSV/JSON
        print("绘图跳过:", exc)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"完成，用时 {(time.time()-t_start)/60:.1f} min，结果在 {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
