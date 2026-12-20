# -*- coding: utf-8 -*-
"""AnyVisLoc 适配层。

官方仓库的数据组织在不同版本间有差异，因此这里采用**清单优先**的策略：

1. `queries.manifest` 指向一个 CSV，列名通过 `queries.columns` 映射；
2. 若没有清单，退化为扫描 `image_root` 下的图片并尝试读取 EXIF GPS；
3. `inspect_dataset()` 打印目录树、CSV 表头与 EXIF 字段，便于对照填写配置。

CSV 至少需要：image, fx, fy, cx, cy, altitude。
可选：name, gt_x, gt_y, yaw。
"""
from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import AppConfig, ColumnsCfg
from ..geo import Camera
from .imgio import imread as _imread

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class QueryRecord:
    name: str
    image_path: Path
    camera: Camera
    altitude: Optional[float] = None
    gt_xy: Optional[Tuple[float, float]] = None
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None       # 天底角（0 = 垂直下视），用于检索尺度先验
    prior_yaw_deg: Optional[float] = None   # 相机航向（位姿先验用），缺省回退到 yaw_deg
    prior_xy: Optional[Tuple[float, float]] = None
    meta: Dict[str, str] = field(default_factory=dict)
    image: Optional[np.ndarray] = None   # 内存中的图像（测试/合成场景用）
    dist: Optional[np.ndarray] = None    # 畸变系数 (k1,k2,p1,p2,k3,...)，有则先去畸变
    gt_R: Optional[np.ndarray] = None    # 真值 世界->相机 旋转（OpenCV 约定），用于旋转误差


def _f(value, default=None):
    if value is None:
        return default
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with path.open("r", encoding=encoding, newline="") as fh:
                return list(csv.DictReader(fh))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"无法解码 {path}")


def _camera_from_row(row: Dict[str, str], cols: ColumnsCfg, image_path: Path) -> Camera:
    img = _imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"无法读取查询图像: {image_path}")
    h, w = img.shape[:2]

    fx = _f(row.get(cols.fx))
    fy = _f(row.get(cols.fy), fx)
    cx = _f(row.get(cols.cx), w / 2.0)
    cy = _f(row.get(cols.cy), h / 2.0)
    if fx is None or fx <= 0:
        # 无内参时的保守默认：水平视场角 60°
        fx = 0.5 * w / math.tan(math.radians(30.0))
        fy = fx
    return Camera(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy)


def load_dataset(cfg: AppConfig) -> List[QueryRecord]:
    root = Path(cfg.dataset.root)
    qcfg = cfg.dataset.queries
    cols = qcfg.columns

    if qcfg.manifest:
        manifest = (root / qcfg.manifest).resolve()
        if not manifest.exists():
            raise FileNotFoundError(f"清单不存在: {manifest}")
        rows = _read_csv_rows(manifest)
        image_root = (root / qcfg.image_root).resolve() if qcfg.image_root else manifest.parent
        records = []
        for i, row in enumerate(rows):
            image_rel = row.get(cols.image, "")
            if not image_rel:
                continue
            image_path = (image_root / image_rel).resolve()
            name = row.get(cols.name) or Path(image_rel).stem or f"query_{i:04d}"
            records.append(
                QueryRecord(
                    name=name,
                    image_path=image_path,
                    camera=_camera_from_row(row, cols, image_path),
                    altitude=_f(row.get(cols.altitude)),
                    gt_xy=(_f(row.get(cols.gt_x)), _f(row.get(cols.gt_y)))
                    if _f(row.get(cols.gt_x)) is not None and _f(row.get(cols.gt_y)) is not None
                    else None,
                    yaw_deg=_f(row.get(cols.yaw)),
                    meta=dict(row),
                )
            )
        if not records:
            raise ValueError(f"清单 {manifest} 中没有有效记录")
        return records

    # 扫描模式：仅用于快速查看数据，缺少内参时使用 60° 视场假设
    image_root = (root / qcfg.image_root).resolve() if qcfg.image_root else root
    paths = sorted(p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    records = []
    for p in paths:
        exif = read_exif_summary(p)
        img = _imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        f = exif.get("focal_px") or 0.5 * w / math.tan(math.radians(30.0))
        # 注意：EXIF 给的是经纬度，不是 UTM；这里不冒充真值，只放进 meta
        records.append(
            QueryRecord(
                name=p.stem,
                image_path=p,
                camera=Camera(width=w, height=h, fx=f, fy=f, cx=w / 2.0, cy=h / 2.0),
                altitude=exif.get("altitude"),
                gt_xy=None,
                yaw_deg=exif.get("yaw"),
                meta={
                    "source": "scan",
                    "lat": str(exif.get("lat", "")),
                    "lon": str(exif.get("lon", "")),
                },
            )
        )
    return records


def load_query_image(record: QueryRecord):
    if record.image is not None:
        img = record.image
    elif str(record.image_path).lower().endswith(".npz"):
        with np.load(str(record.image_path)) as data:
            raw = data["image"]
        # NPZ 中为 RGB，工程内部统一 BGR
        img = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if raw.ndim == 3 else raw
    else:
        if record.image_path is None:
            raise ValueError(f"查询 {record.name} 既没有图像也没有路径")
        img = _imread(record.image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"无法读取查询图像: {record.image_path}")
    camera = record.camera
    h, w = img.shape[:2]
    if (w, h) != (camera.width, camera.height):
        camera = camera.scaled(w / float(camera.width))
        camera.width, camera.height = w, h
    if record.dist is not None and np.any(record.dist):
        img = cv2.undistort(img, camera.K, np.asarray(record.dist, dtype=np.float64))
    return img, camera


# ----------------------------------------------------------------------------
# EXIF / XMP（尽力而为，字段缺失返回空）
# ----------------------------------------------------------------------------
_RATIO_RE = re.compile(r"([0-9.]+)/([0-9.]+)")


def _rational(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    m = _RATIO_RE.fullmatch(text.strip())
    if m:
        den = float(m.group(2))
        return float(m.group(1)) / den if den else None
    try:
        return float(text)
    except ValueError:
        return None


def _dms_to_deg(dms) -> Optional[float]:
    try:
        d, m, s = [_rational(v) or 0.0 for v in dms]
        return d + m / 60.0 + s / 3600.0
    except Exception:
        return None


def read_exif_summary(path: Path) -> Dict[str, float]:
    """读取 GPS、高度、焦距与 DJI XMP 字段，失败时返回空字典。"""
    out: Dict[str, float] = {}
    try:
        from PIL import Image, ExifTags
    except Exception:
        return out

    try:
        with Image.open(path) as im:
            exif = im.getexif()
            gps = exif.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(exif, "get_ifd") else {}
            lat = _dms_to_deg(gps.get(2)) if gps else None
            lon = _dms_to_deg(gps.get(4)) if gps else None
            if lat is not None and gps.get(1) in ("S", b"S"):
                lat = -lat
            if lon is not None and gps.get(3) in ("W", b"W"):
                lon = -lon
            if lat is not None:
                out["lat"] = lat
            if lon is not None:
                out["lon"] = lon
            alt = _rational(gps.get(6)) if gps else None
            if alt is not None:
                out["altitude"] = alt

            focal = _rational(exif.get(37386))          # FocalLength (mm)
            focal35 = _rational(exif.get(41989))        # 35mm equivalent
            width = _rational(exif.get(40962)) or im.width
            if focal35 and width:
                out["focal_px"] = focal35 / 36.0 * float(width)
            elif focal and width:
                out["focal_px"] = focal / 36.0 * float(width)
    except Exception:
        pass

    # DJI 的相对高度/云台角只写在 XMP 里
    try:
        head = path.open("rb").read(262144).decode("utf-8", errors="ignore")
        for key in ("RelativeAltitude", "GimbalYawDegree", "FlightYawDegree", "GimbalPitchDegree"):
            m = re.search(rf'drone-dji:{key}="([-0-9.]+)"', head)
            if m:
                out[key] = float(m.group(1))
        if "altitude" not in out and "RelativeAltitude" in out:
            out["altitude"] = out["RelativeAltitude"]
        if "GimbalYawDegree" in out:
            out["yaw"] = out["GimbalYawDegree"]
    except Exception:
        pass
    return out


def inspect_dataset(root: str | Path, max_depth: int = 3) -> str:
    """生成数据目录探测报告：目录树、扩展名统计、CSV 表头、EXIF 字段。"""
    root = Path(root)
    if not root.exists():
        return f"目录不存在: {root}"

    lines = [f"数据集根目录: {root}", ""]
    lines.append("== 目录树（深度 {}）==".format(max_depth))
    base_depth = len(root.parts)
    counts: Dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        indent = "  " * depth
        rel = Path(dirpath).relative_to(root)
        lines.append(f"{indent}{rel if str(rel) != '.' else '.'}/")
        for fn in sorted(filenames)[:8]:
            lines.append(f"{indent}  {fn}")
        if len(filenames) > 8:
            lines.append(f"{indent}  ... 其余 {len(filenames) - 8} 个文件")
        for fn in filenames:
            suffix = Path(fn).suffix.lower()
            counts[suffix] = counts.get(suffix, 0) + 1

    lines.append("")
    lines.append("== 扩展名统计 ==")
    for suffix, n in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
        lines.append(f"{suffix or '(无扩展名)'}: {n}")

    lines.append("")
    lines.append("== CSV / JSON 表头 ==")
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() == ".csv":
            try:
                rows = _read_csv_rows(p)
                header = list(rows[0].keys()) if rows else []
                lines.append(f"{p.relative_to(root)}  行数={len(rows)}")
                lines.append(f"  列: {', '.join(header[:20])}")
            except Exception as exc:
                lines.append(f"{p.relative_to(root)}  读取失败: {exc}")
        elif p.suffix.lower() == ".json":
            lines.append(f"{p.relative_to(root)}  (JSON，请检查是否为逐图内参)")

    images = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    # 优先挑查询图（目录名含 image/query/uav），避免把参考图当成示例
    images.sort(key=lambda p: (0 if any(k in p.parent.name.lower() for k in ("image", "query", "uav")) else 1, str(p)))
    if images:
        lines.append("")
        lines.append(f"== 首张图像 EXIF: {images[0].relative_to(root)} ==")
        exif = read_exif_summary(images[0])
        if exif:
            for k, v in exif.items():
                lines.append(f"  {k}: {v}")
        else:
            lines.append("  （未读到可用 EXIF 字段）")
    return "\n".join(lines)
