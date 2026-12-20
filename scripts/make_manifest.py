# -*- coding: utf-8 -*-
"""扫描图像目录，生成 queries.csv（内参 + EXIF 高度/偏航）。

    python scripts/make_manifest.py --root D:/data/AnyVisLoc --images images --out queries.csv

说明
----
* 内参优先取 --camera-json（{文件名: [fx, fy, cx, cy]}）；否则用 --hfov 估算。
* altitude / yaw 从 EXIF 与 DJI XMP 尽力读取，读不到的留空，可后续在表里补。
* gt_x / gt_y 留空；若有官方真值表，按 name 合并后再评测。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyvisloc_loc.io.dataset import IMAGE_SUFFIXES, read_exif_summary  # noqa: E402
from anyvisloc_loc.io.imgio import imread as _imread  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据集根目录")
    ap.add_argument("--images", default="images", help="图像子目录（相对 root）")
    ap.add_argument("--out", default="queries.csv")
    ap.add_argument("--camera-json", default=None, help="{文件名: [fx, fy, cx, cy]} 或 {文件名: {fx:..}}")
    ap.add_argument("--hfov", type=float, default=60.0, help="无内参时的水平视场角（度）")
    args = ap.parse_args()

    root = Path(args.root)
    image_root = root / args.images if args.images else root
    camera_map = {}
    if args.camera_json:
        camera_map = json.loads(Path(args.camera_json).read_text(encoding="utf-8"))

    paths = sorted(p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        print(f"未找到图像：{image_root}")
        return 2

    rows = []
    for p in paths:
        img = _imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        cam = camera_map.get(p.name) or camera_map.get(p.stem) or {}
        if isinstance(cam, list) and len(cam) == 4:
            fx, fy, cx, cy = cam
        elif isinstance(cam, dict):
            fx = float(cam.get("fx", 0)) or 0.5 * w / math.tan(math.radians(args.hfov / 2))
            fy = float(cam.get("fy", fx))
            cx = float(cam.get("cx", w / 2))
            cy = float(cam.get("cy", h / 2))
        else:
            fx = 0.5 * w / math.tan(math.radians(args.hfov / 2))
            fy, cx, cy = fx, w / 2, h / 2

        exif = read_exif_summary(p)
        rows.append({
            "name": p.stem,
            "image": str(p.relative_to(image_root)).replace("\\", "/"),
            "fx": f"{fx:.3f}", "fy": f"{fy:.3f}", "cx": f"{cx:.3f}", "cy": f"{cy:.3f}",
            "altitude": f"{exif['altitude']:.3f}" if "altitude" in exif else "",
            "gt_x": "", "gt_y": "",
            "yaw": f"{exif['yaw']:.3f}" if "yaw" in exif else "",
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"写入 {out}：{len(rows)} 条；高度缺失 {sum(1 for r in rows if not r['altitude'])} 条，"
          f"偏航缺失 {sum(1 for r in rows if not r['yaw'])} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
