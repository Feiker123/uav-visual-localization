# -*- coding: utf-8 -*-
"""命令行入口：

    python -m anyvisloc_loc.cli inspect --root D:/data/AnyVisLoc
    python -m anyvisloc_loc.cli demo --out outputs/demo
    python -m anyvisloc_loc.cli run --config configs/anyvisloc.yaml --limit 20 --vis
    python -m anyvisloc_loc.cli evaluate --results outputs/run/results.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Sequence

from .config import load_config
from .evaluate import format_table, plot_curves, summarize, write_csv, write_json
from .io.dataset import inspect_dataset, load_dataset
from .io.raster import load_refmap
from .pipeline import METHODS, run_dataset


def _methods(text: str) -> Sequence[str]:
    items = tuple(x.strip() for x in text.split(",") if x.strip())
    unknown = [m for m in items if m not in METHODS]
    if unknown:
        raise argparse.ArgumentTypeError(f"未知方法 {unknown}，可选 {METHODS}")
    return items or METHODS


def _write_outputs(cfg, rows) -> None:
    out_dir = Path(cfg.output.dir)
    write_csv(rows, out_dir / "results.csv")
    summaries = summarize(rows, cfg.evaluation.thresholds)
    write_json(
        {"thresholds": cfg.evaluation.thresholds, "summary": summaries},
        out_dir / "summary.json",
    )
    plot_curves(rows, out_dir / "accuracy_curve.png")

    print()
    print(format_table(summaries, cfg.evaluation.thresholds))
    print()
    print(f"结果目录: {out_dir.resolve()}")


def _execute(cfg, args) -> int:
    refmap = load_refmap(cfg.dataset.map, cfg.dataset.root)
    records = load_dataset(cfg)
    if not records:
        print("未找到查询图像，请检查 dataset.queries 配置", file=sys.stderr)
        return 2

    print(f"参考图 {refmap.shape[1]}x{refmap.shape[0]}，分辨率 {refmap.affine.meters_per_pixel:.3f} m/px；"
          f"查询 {len(records)} 张")
    rows = run_dataset(cfg, refmap, records, methods=args.methods, save_vis=args.vis, limit=args.limit)
    _write_outputs(cfg, rows)
    return 0


def cmd_inspect(args) -> int:
    print(inspect_dataset(args.root, max_depth=args.depth))
    return 0


def cmd_demo(args) -> int:
    from .synth import make_demo

    cfg_path = make_demo(args.out, n_queries=args.queries, seed=args.seed)
    cfg = load_config(cfg_path)
    cfg.output.dir = str((Path(args.out) / "outputs").resolve())
    print(f"演示数据: {cfg_path.parent / 'data'}")
    return _execute(cfg, args)


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    if args.out:
        cfg.output.dir = str(Path(args.out).resolve())
    return _execute(cfg, args)


def cmd_npz(args) -> int:
    """直接读取 AnyVisLoc 官方 NPZ 发布包运行。"""
    from .config import AppConfig
    from .io.anyvisloc_npz import discover_scenes, load_queries, load_reference

    scenes = discover_scenes(args.root)
    if not scenes:
        print(f"{args.root} 下没有找到 *{'_reference.json'}", file=sys.stderr)
        return 2
    if args.scene:
        matched = [s for s in scenes if s.name == args.scene or s.scene_dir.name == args.scene]
        if not matched:
            print(f"未找到场景 {args.scene}，可用: {[s.name for s in scenes]}", file=sys.stderr)
            return 2
        scene = matched[0]
    else:
        scene = scenes[0]

    cfg = AppConfig()
    cfg.dataset.root = str(scene.scene_dir)
    cfg.output.dir = str(Path(args.out).resolve()) if args.out else str(
        Path("outputs") / f"{scene.name}_{args.mode}"
    )
    cfg.retrieval.max_dim = int(args.max_dim)
    cfg.retrieval.scales = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]
    cfg.matching.max_features = int(args.features)

    print(f"场景 {scene.name}（{scene.scene_dir}），参考模式 {args.mode}，地图降采样 1/{args.map_scale}")
    refmap = load_reference(scene, mode=args.mode, map_scale=args.map_scale)
    records = load_queries(scene, limit=args.limit, step=args.step)
    if not records:
        print("场景内没有查询 NPZ", file=sys.stderr)
        return 2
    print(f"参考图 {refmap.shape[1]}x{refmap.shape[0]}，分辨率 {refmap.affine.meters_per_pixel:.3f} m/px；"
          f"查询 {len(records)} 张")

    rows = run_dataset(cfg, refmap, records, methods=args.methods, save_vis=args.vis)
    _write_outputs(cfg, rows)
    return 0


def cmd_evaluate(args) -> int:
    path = Path(args.results)
    if not path.exists():
        print(f"结果文件不存在: {path}", file=sys.stderr)
        return 2
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in ("err_xy", "err_rot", "runtime_ms", "x", "y", "z", "score"):
            try:
                row[key] = float(row[key])
            except (KeyError, TypeError, ValueError):
                row[key] = float("nan")
        row["ok"] = int(float(row.get("ok", 0) or 0))
    thresholds = [float(t) for t in args.thresholds.split(",")]
    summaries = summarize(rows, thresholds)
    print(format_table(summaries, thresholds))
    if args.out:
        write_json({"thresholds": thresholds, "summary": summaries}, args.out)
        plot_curves(rows, Path(args.out).with_suffix(".png"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uav-visual-localization", description="基于 2.5D 参考图的简单视觉定位")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="探测数据集目录、CSV 表头与 EXIF 字段")
    p.add_argument("--root", required=True)
    p.add_argument("--depth", type=int, default=3)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("demo", help="生成合成场景并跑通全流程")
    p.add_argument("--out", default="outputs/demo")
    p.add_argument("--queries", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", type=_methods, default=METHODS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--vis", action="store_true")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("run", help="在真实数据上运行")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--methods", type=_methods, default=METHODS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--vis", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("npz", help="直接运行 AnyVisLoc 官方 NPZ 发布包（单场景）")
    p.add_argument("--root", required=True, help="数据根目录（含 Lxx_reference.json 的上级）")
    p.add_argument("--scene", default=None, help="场景名，默认第一个")
    p.add_argument("--mode", default="aerial", choices=["aerial", "satellite"])
    p.add_argument("--map-scale", type=int, default=2, help="参考图降采样倍数（2 约 0.64 m/px）")
    p.add_argument("--max-dim", type=int, default=3000, help="粗检索时参考图最长边")
    p.add_argument("--features", type=int, default=4000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--step", type=int, default=1, help="每 step 张取一张")
    p.add_argument("--methods", type=_methods, default=METHODS)
    p.add_argument("--out", default=None)
    p.add_argument("--vis", action="store_true")
    p.set_defaults(func=cmd_npz)

    p = sub.add_parser("evaluate", help="对已有 results.csv 重新汇总")
    p.add_argument("--results", required=True)
    p.add_argument("--thresholds", default="1,3,5,10,20")
    p.add_argument("--out", default=None, help="summary.json 输出路径")
    p.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
