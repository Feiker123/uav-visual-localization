# -*- coding: utf-8 -*-
"""分析 Scene 批量运行结果，生成指标表、分俯仰统计图与官方对比表。

    python scripts/analyze_scene.py --results outputs/Scene_01_aerial/results.csv \
        --out outputs/Scene_01_aerial

产物：
    metrics.csv / metrics.xlsx   分方法总览、分俯仰精度、官方指标对比
    accuracy_curve.png           A@T 曲线（复用 evaluate.plot_curves）
    pitch_breakdown.png          各俯仰区间的 A@5 与中位误差
    error_vs_pitch.png           单图误差随俯仰角的散点
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

from anyvisloc_loc.evaluate import plot_curves  # noqa: E402

METHODS = ("template", "sim", "pnp_plane", "pnp_dsm", "render_compare")
LABELS = {
    "template": "模板中心（0 DoF）",
    "sim": "相似变换（4 DoF）",
    "pnp_plane": "平面 PnP（6 DoF）",
    "pnp_dsm": "DSM-PnP（6 DoF）",
    "render_compare": "渲染拟合（6 DoF + 光度）",
}
THRESH = (1, 3, 5, 10, 20)
PITCH_KEYS = ("0-10", "10-20", "20-30", "30-45", ">=45")
# 相似变换在病态 RANSAC 解下可能把主点反投影到天文数字，这类解在几何上不成立。
# A@T 中仍计为失败；中位数/均值/P90 只统计地图范围附近（<=100 km）的解。
MAX_SANE_ERR = 1e5

# AnyVisLoc 论文（arXiv:2503.10692）Table 3/4/6 的原始数字，A@5 / A@10 / A@20（%）
OFFICIAL = [
    ["NCC + SP+LG，Top1（CPU 级检索）", "航测 (0.070 m)", 7.5, 9.8, 11.4, "论文 Table 3；检索仅取首位"],
    ["NCC + RoMa，Top1", "航测 (0.070 m)", 10.8, 13.3, 15.2, "论文 Table 3"],
    ["NCC + RoMa，Top5 重排序", "航测 (0.070 m)", 22.4, 28.3, 31.4, "论文 Table 3"],
    ["CAMP + SIFT，Top1（CPU）", "航测 (0.070 m)", 43.9, 55.7, 62.5, "论文 Table 4；A@10/20 取该表 10/20 列"],
    ["CAMP + SIFT，Top5 重排序（CPU）", "航测 (0.070 m)", 52.5, 64.5, 70.8, "论文 Table 4"],
    ["CAMP + SP+LG，Top5 重排序", "航测 (0.070 m)", 74.6, 87.6, 94.2, "论文 Table 3，学习特征"],
    ["AnyVisLoc 基线汇总", "航测 (0.070 m)", 74.1, 87.7, 94.2, "论文 Table 6；R@1 61.6、P@1 0.922"],
    ["AnyVisLoc 基线汇总", "卫星 (0.197 m)", 18.5, 38.7, 58.5, "论文 Table 6；DSM 30 m"],
]


def load_rows(path: Path) -> List[dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for r in rows:
        for k in ("x", "y", "z", "gt_x", "gt_y", "err_xy", "err_rot", "n_matches",
                  "n_inliers", "score", "ncc", "runtime_ms", "pitch_deg"):
            try:
                r[k] = float(r[k])
            except (KeyError, TypeError, ValueError):
                r[k] = float("nan")
        r["ok"] = int(float(r.get("ok", 0) or 0))
    return rows


def pitch_bucket(p: float) -> str:
    if not np.isfinite(p):
        return "未知"
    if p < 10:
        return "0-10"
    if p < 20:
        return "10-20"
    if p < 30:
        return "20-30"
    if p < 45:
        return "30-45"
    return ">=45"


def method_metrics(rs: List[dict]) -> Dict[str, float]:
    err = np.array([r["err_xy"] for r in rs], dtype=float)
    ok = np.array([r["ok"] for r in rs], dtype=bool)
    valid = err[np.isfinite(err) & (err <= MAX_SANE_ERR)]
    out = {"n": len(rs), "ok_pct": 100.0 * ok.mean() if len(rs) else np.nan}
    for t in THRESH:
        out[f"A@{t}"] = 100.0 * float(np.mean(err <= t)) if len(err) else np.nan
    out["median"] = float(np.median(valid)) if len(valid) else np.nan
    out["mean"] = float(np.mean(valid)) if len(valid) else np.nan
    out["p90"] = float(np.percentile(valid, 90)) if len(valid) else np.nan
    rot = np.array([r["err_rot"] for r in rs], dtype=float)
    rot = rot[np.isfinite(rot)]
    out["rot_median"] = float(np.median(rot)) if len(rot) else np.nan
    ms = np.array([r["runtime_ms"] for r in rs], dtype=float)
    ms = ms[np.isfinite(ms)]
    out["ms_median"] = float(np.median(ms)) if len(ms) else np.nan
    return out


def write_xlsx(path: Path, overall: Dict[str, dict], by_pitch: Dict[str, Dict[str, dict]],
               official: List[list]) -> bool:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except Exception:
        return False

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="1F3864")
    head_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, n_rows, n_cols, widths):
        for c in range(1, n_cols + 1):
            cell = ws.cell(row=1, column=c)
            cell.fill = head_fill
            cell.font = head_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.column_dimensions[get_column_letter(c)].width = widths[c - 1]
        for r in range(1, n_rows + 1):
            for c in range(1, n_cols + 1):
                cell = ws.cell(row=r, column=c)
                cell.border = border
                if r > 1:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.freeze_panes = "B2"

    # 表 1：总览
    ws = wb.active
    ws.title = "方法总览"
    head = ["方法", "说明", "样本数", "出解率%"] + [f"A@{t}m (%)" for t in THRESH] + \
           ["中位误差 (m)", "均值 (m)", "P90 (m)", "中位旋转误差 (°)", "单帧耗时 (ms)"]
    ws.append(head)
    for m in METHODS:
        s = overall.get(m)
        if not s:
            continue
        ws.append([m, LABELS[m], s["n"], round(s["ok_pct"], 1)] +
                  [round(s[f"A@{t}"], 1) for t in THRESH] +
                  [round(s["median"], 2), round(s["mean"], 2), round(s["p90"], 2),
                   round(s["rot_median"], 1), round(s["ms_median"], 1)])
    style_sheet(ws, ws.max_row, len(head), [16, 22, 8, 9, 9, 9, 9, 10, 10, 11, 9, 11, 13, 12])

    # 表 2：分俯仰
    ws = wb.create_sheet("分俯仰")
    head = ["俯仰区间 (°)", "方法", "样本数"] + [f"A@{t}m (%)" for t in THRESH] + ["中位误差 (m)", "P90 (m)"]
    ws.append(head)
    for key in PITCH_KEYS + ("未知",):
        bucket = by_pitch.get(key)
        if not bucket:
            continue
        for m in METHODS:
            s = bucket.get(m)
            if not s:
                continue
            ws.append([key, m, s["n"]] + [round(s[f"A@{t}"], 1) for t in THRESH] +
                      [round(s["median"], 2), round(s["p90"], 2)])
    style_sheet(ws, ws.max_row, len(head), [12, 16, 8, 9, 9, 9, 9, 10, 11, 11])

    # 表 3：与官方对比
    ws = wb.create_sheet("官方对比")
    head = ["方法 / 设置", "参考图", "A@5 (%)", "A@10 (%)", "A@20 (%)", "备注"]
    ws.append(head)
    for row in official:
        ws.append(row)
    style_sheet(ws, ws.max_row, len(head), [42, 18, 11, 11, 11, 52])

    ws = wb.create_sheet("说明")
    notes = [
        ["数据", "AnyVisLoc Scene_01，航测参考图（aerial），全部查询影像"],
        ["评价指标", "A@T：水平定位误差 ≤ T 米的查询占比；失败查询计入失败"],
        ["真值", "官方 NPZ 中的相机中心 xyz（世界坐标，米）"],
        ["先验", "本方法使用单目高度（altitude）与偏航（yaw）先验；官方基线不使用位姿先验"],
        ["官方数字", "论文 Table 3/6 的全数据集（25 场景、约 1.8 万张）汇总值，非本场景"],
        ["地图分辨率", "本场景航测图 0.32 m/px、DSM 1.98 m；官方全库平均 0.070 m、DSM 0.947 m"],
        ["硬件", "CPU 单线程推理（无 GPU、无学习特征），单帧耗时含五种方法"],
        ["退化解", "相似变换在病态 RANSAC 解下可能给出天文数字坐标：A@T 仍计为失败，"
                   "中位数/均值/P90 只统计 100 km 以内的解"],
    ]
    ws.append(["项", "说明"])
    for n in notes:
        ws.append(n)
    style_sheet(ws, ws.max_row, 2, [14, 100])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return True


def plot_pitch(rows: List[dict], path: Path) -> bool:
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

    colors = {"template": "#8C8C8C", "sim": "#4C72B0", "pnp_plane": "#DD8452",
              "pnp_dsm": "#55A868", "render_compare": "#8172B2"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

    keys = [k for k in PITCH_KEYS if any(pitch_bucket(r["pitch_deg"]) == k for r in rows)]
    for m in METHODS:
        acc, med = [], []
        for k in keys:
            rs = [r for r in rows if r["method"] == m and pitch_bucket(r["pitch_deg"]) == k]
            if not rs:
                acc.append(np.nan)
                med.append(np.nan)
                continue
            e = np.array([r["err_xy"] for r in rs])
            acc.append(100 * np.mean(e <= 5))
            v = e[np.isfinite(e)]
            med.append(np.median(v) if len(v) else np.nan)
        axes[0].plot(keys, acc, "o-", color=colors[m], lw=1.6, ms=4, label=m)
        axes[1].plot(keys, med, "o-", color=colors[m], lw=1.6, ms=4, label=m)

    axes[0].set_ylabel("A@5m (%)")
    axes[1].set_ylabel("中位水平误差 (m)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("俯仰角区间 (°，0 为垂直向下)")
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               fontsize=7.6, bbox_to_anchor=(0.5, 1.02), columnspacing=1.2,
               handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return True


def plot_error_scatter(rows: List[dict], path: Path) -> bool:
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

    colors = {"template": "#8C8C8C", "sim": "#4C72B0", "pnp_plane": "#DD8452",
              "pnp_dsm": "#55A868", "render_compare": "#8172B2"}
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m and np.isfinite(r["err_xy"])
              and r["err_xy"] <= MAX_SANE_ERR]
        ax.scatter([r["pitch_deg"] for r in rs], [r["err_xy"] for r in rs], s=6, alpha=0.55,
                   color=colors[m], label=m, linewidths=0)
    ax.axhline(5, color="0.4", ls="--", lw=0.9)
    ax.text(59.0, 6.3, "5 m", fontsize=7, color="0.35", ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("俯仰角 (°)")
    ax.set_ylabel("水平定位误差 (m)")
    ax.text(0.99, 0.02, "仅绘出 ≤100 km 的解", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6.8, color="0.45")
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, markerscale=2.0, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return True


def plot_compare(overall: Dict[str, dict], path: Path) -> bool:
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

    items = [
        ("模板中心（NCC 检索）", overall["template"]["A@5"], "#B0B0B0", "本工程"),
        ("NCC + SP+LG，Top1", 7.5, "#7F9BC4", "官方"),
        ("NCC + RoMa，Top1", 10.8, "#7F9BC4", "官方"),
        ("NCC + RoMa，Top5 重排序", 22.4, "#7F9BC4", "官方"),
        ("相似变换（4 DoF）", overall["sim"]["A@5"], "#B0B0B0", "本工程"),
        ("DSM-PnP", overall["pnp_dsm"]["A@5"], "#7BA88B", "本工程"),
        ("渲染拟合", overall["render_compare"]["A@5"], "#8172B2", "本工程"),
        ("平面 PnP", overall["pnp_plane"]["A@5"], "#DD8452", "本工程"),
        ("CAMP + SIFT，Top1", 43.9, "#7F9BC4", "官方"),
        ("CAMP + SIFT，Top5 重排序", 52.5, "#4C72B0", "官方"),
        ("CAMP + RoMa，Top5 重排序", 74.6, "#4C72B0", "官方"),
        ("AnyVisLoc 基线汇总", 74.1, "#2F5597", "官方"),
    ]
    items = [(("本工程 · " if it[3] == "本工程" else "官方 · ") + it[0], it[1], it[2], it[3])
             for it in items]
    items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(items))
    ax.barh(y, [i[1] for i in items], color=[i[2] for i in items], height=0.62)
    for yi, it in zip(y, items):
        ax.text(it[1] + 0.8, yi, f"{it[1]:.1f}", va="center", fontsize=7.6, color="0.25")
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items], fontsize=8)
    ax.set_xlim(0, 88)
    ax.set_xlabel("A@5m (%)")
    ax.grid(True, axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=7.8, length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Scene_01")
    args = ap.parse_args()

    rows = load_rows(Path(args.results))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_img = len({r["name"] for r in rows})
    print(f"{n_img} 张查询，{len(rows)} 行")

    overall = {m: method_metrics([r for r in rows if r["method"] == m]) for m in METHODS}
    by_pitch: Dict[str, Dict[str, dict]] = {}
    for r in rows:
        by_pitch.setdefault(pitch_bucket(r["pitch_deg"]), {}).setdefault(r["method"], []).append(r)
    by_pitch = {k: {m: method_metrics(v) for m, v in ms.items()} for k, ms in by_pitch.items()}

    # metrics.csv
    with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "method", "n", "ok_pct"] + [f"A@{t}" for t in THRESH] +
                   ["median", "mean", "p90", "rot_median", "ms_median"])
        for m in METHODS:
            s = overall[m]
            w.writerow(["all", m, s["n"], f"{s['ok_pct']:.1f}"] +
                       [f"{s[f'A@{t}']:.1f}" for t in THRESH] +
                       [f"{s['median']:.2f}", f"{s['mean']:.2f}", f"{s['p90']:.2f}",
                        f"{s['rot_median']:.1f}", f"{s['ms_median']:.0f}"])
        for k in PITCH_KEYS + ("未知",):
            for m in METHODS:
                s = by_pitch.get(k, {}).get(m)
                if not s:
                    continue
                w.writerow([k, m, s["n"], f"{s['ok_pct']:.1f}"] +
                           [f"{s[f'A@{t}']:.1f}" for t in THRESH] +
                           [f"{s['median']:.2f}", f"{s['mean']:.2f}", f"{s['p90']:.2f}",
                            f"{s['rot_median']:.1f}", f"{s['ms_median']:.0f}"])

    # 控制台表
    head = f"{'method':<15}{'A@1':>7}{'A@3':>7}{'A@5':>7}{'A@10':>7}{'A@20':>7}{'median':>9}{'P90':>9}{'rot':>7}{'ms':>7}"
    print(head)
    for m in METHODS:
        s = overall[m]
        print(f"{m:<15}" + "".join(f"{s[f'A@{t}']:>7.1f}" for t in THRESH) +
              f"{s['median']:>9.2f}{s['p90']:>9.1f}{s['rot_median']:>7.1f}{s['ms_median']:>7.0f}")

    # 失败原因归类（以平面 PnP 分支为准：它覆盖所有进入匹配与求解的样本）
    def reason_class(r):
        if r["ok"]:
            return "成功"
        reason = (r.get("reason") or "").strip()
        if reason.startswith("检索失败"):
            return "检索失败"
        if reason.startswith("匹配失败") and "0 对" in reason:
            return "候选内零匹配"
        if reason.startswith("匹配失败"):
            return "匹配未成一致变换"
        if reason.startswith("PnP"):
            return "PnP 无一致解"
        return reason[:24] or "未知"

    from collections import Counter
    probe = "pnp_plane"
    counts = Counter(reason_class(r) for r in rows if r["method"] == probe)
    n_probe = sum(counts.values())
    fail_stats = {"method": probe, "n": n_probe,
                  "counts": {k: v for k, v in counts.items()},
                  "shares": {k: 100.0 * v / n_probe for k, v in counts.items()}}

    (out_dir / "analysis.json").write_text(json.dumps(
        {"n_images": n_img, "thresholds": list(THRESH), "overall": overall,
         "by_pitch": by_pitch, "failures": fail_stats},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("失败原因:", fail_stats["counts"])

    plot_curves(rows, out_dir / "accuracy_curve.png")
    plot_pitch(rows, out_dir / "pitch_breakdown.png")
    plot_error_scatter(rows, out_dir / "error_vs_pitch.png")
    plot_compare(overall, out_dir / "compare_a5.png")

    if write_xlsx(out_dir / "metrics.xlsx", overall, by_pitch, OFFICIAL):
        print("表格:", out_dir / "metrics.xlsx")
    print("图表:", out_dir / "accuracy_curve.png", out_dir / "pitch_breakdown.png",
          out_dir / "error_vs_pitch.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
