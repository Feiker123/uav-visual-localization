# -*- coding: utf-8 -*-
"""定位精度汇总：A@T、误差分位数、旋转误差、耗时。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

METHOD_ORDER = ("template", "sim", "pnp_plane", "pnp_dsm", "render_compare")


def _finite(values) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    return arr[np.isfinite(arr)]


def summarize(rows: List[dict], thresholds: Sequence[float]) -> List[dict]:
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    methods += sorted({r["method"] for r in rows} - set(methods))

    out = []
    for method in methods:
        rs = [r for r in rows if r["method"] == method]
        errs = np.array([r["err_xy"] for r in rs], dtype=np.float64)
        valid = _finite(errs)
        item: Dict[str, float] = {"method": method, "n": len(rs)}
        for t in thresholds:
            item[f"A@{t:g}m"] = float(np.mean(errs <= t)) * 100.0 if len(errs) else float("nan")
        item["median_err"] = float(np.median(valid)) if len(valid) else float("nan")
        item["mean_err"] = float(np.mean(valid)) if len(valid) else float("nan")
        item["p90_err"] = float(np.percentile(valid, 90)) if len(valid) else float("nan")
        rot = _finite([r["err_rot"] for r in rs])
        item["median_rot_deg"] = float(np.median(rot)) if len(rot) else float("nan")
        ms = _finite([r["runtime_ms"] for r in rs])
        item["median_ms"] = float(np.median(ms)) if len(ms) else float("nan")
        out.append(item)
    return out


def format_table(summaries: List[dict], thresholds: Sequence[float]) -> str:
    head = f"{'method':<12}{'n':>5}" + "".join(f"{'A@' + format(t, 'g') + 'm':>10}" for t in thresholds)
    head += f"{'median':>10}{'p90':>10}{'rot°':>8}{'ms':>9}"
    lines = [head, "-" * len(head)]
    for s in summaries:
        line = f"{s['method']:<12}{s['n']:>5d}"
        line += "".join(f"{s[f'A@{t:g}m']:>9.1f}%" for t in thresholds)
        line += f"{s['median_err']:>10.2f}{s['p90_err']:>10.2f}{s['median_rot_deg']:>8.2f}{s['median_ms']:>9.1f}"
        lines.append(line)
    return "\n".join(lines)


def write_csv(rows: Iterable[dict], path: str | Path) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_curves(rows: List[dict], path: str | Path, max_threshold: float = 50.0) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:
        return False

    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False

    grid = np.geomspace(0.5, max_threshold, 120)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    colors = {"template": "#8C8C8C", "sim": "#4C72B0", "pnp_plane": "#DD8452",
              "pnp_dsm": "#55A868", "render_compare": "#8172B2"}
    for method in METHOD_ORDER:
        rs = [r for r in rows if r["method"] == method]
        if not rs:
            continue
        errs = np.array([r["err_xy"] for r in rs], dtype=np.float64)
        curve = [np.mean(errs <= t) * 100 for t in grid]
        ax.plot(grid, curve, lw=1.8, color=colors.get(method), label=method)
    ax.set_xscale("log")
    ax.set_xlabel("水平定位误差阈值 (m)")
    ax.set_ylabel("召回率 (%)")
    ax.set_ylim(0, 103)
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return True
