# -*- coding: utf-8 -*-
"""AnyVisLoc 官方 NPZ 数据格式适配。

官方发布包（``anyvisloc_ref_png_npy_json_v1``）每个场景包含：

* ``Lxx_reference.json``：``aerial`` / ``satellite`` 两种参考模式的地图与
  DSM 路径、分辨率、局部坐标原点；
* ``aerial_map.png`` / ``aerial_dsm.npy``（以及 satellite 对应文件）；
* ``Lxx_####.npz``：查询影像、内参、畸变、位姿（``pose_c2w``）与
  ``xyz`` / ``euler_deg`` 真值。

坐标约定（见官方 docs/GROUND_TRUTH.md 与 avl_utils.py）：

* 局部坐标系以参考图**左上角**为原点，``col = x / res``、``row = y / res``，
  因此行方向与 +y 同向；
* ``xyz`` 是**相机中心**；影像主点对应的地面点（官方称 view center）还要
  沿偏航方向平移 ``z * tan(pitch)``；
* ``euler_deg`` 的 pitch 是天底角（0° 为垂直下视），yaw 与影像在参考图中的
  旋转方向相反——工程内部约定是 ``yaw_deg = -euler_yaw``。

DSM 以米为单位，无效值约为 -3.4e4，加载时置为 NaN 并用中值填充；随后重采样
到与（降采样后的）正射图同一网格，供 ``RefMap`` 统一使用。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..geo import Affine, Camera, RefMap
from .dataset import QueryRecord

REF_SUFFIX = "_reference.json"
# 相机坐标系与 OpenCV 相差一个绕 x 轴的 180° 旋转（官方相机 +z 朝上/朝后）
_FLIP_X = np.diag([1.0, -1.0, -1.0])


@dataclass
class SceneInfo:
    scene_dir: Path
    ref_json: Path
    meta: dict

    @property
    def name(self) -> str:
        return str(self.meta.get("scene_name") or self.scene_dir.name)

    @property
    def scene_id(self) -> Optional[int]:
        value = self.meta.get("scene_id")
        return int(value) if value is not None else None

    @property
    def modes(self) -> List[str]:
        return list((self.meta.get("modes") or {}).keys())


def discover_scenes(root: str | Path) -> List[SceneInfo]:
    """在数据根目录下递归查找所有 ``Lxx_reference.json``。"""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"数据根目录不存在: {root}")
    scenes: List[SceneInfo] = []
    for path in sorted(root.rglob(f"*{REF_SUFFIX}")):
        try:
            with path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        scenes.append(SceneInfo(scene_dir=path.parent, ref_json=path, meta=meta))
    return scenes


def _mode_meta(scene: SceneInfo, mode: str) -> dict:
    modes = scene.meta.get("modes") or {}
    key = mode.lower()
    if key not in modes:
        raise KeyError(f"{scene.ref_json} 中没有参考模式 {mode!r}，可用 {list(modes)}")
    return modes[key]


def _imread_unicode(path: Path, flag: int) -> Optional[np.ndarray]:
    """cv2.imread 在 Windows 上不支持中文路径，统一走 imgio.imread（imdecode）。"""
    from .imgio import imread
    return imread(path, flag)


def _read_reduced_gray(path: Path, scale: int) -> Tuple[np.ndarray, float]:
    """按最接近的 2 的幂读取降采样灰度图，返回 (图像, 实际降采样倍数)。"""
    scale = max(1, int(scale))
    level = int(round(math.log2(scale))) if scale > 1 else 0
    level = max(0, min(3, level))
    flag = {
        0: cv2.IMREAD_GRAYSCALE,
        1: cv2.IMREAD_REDUCED_GRAYSCALE_2,
        2: cv2.IMREAD_REDUCED_GRAYSCALE_4,
        3: cv2.IMREAD_REDUCED_GRAYSCALE_8,
    }[level]
    img = _imread_unicode(path, flag)
    if img is None:
        raise IOError(f"无法读取参考图: {path}")
    actual = 2 ** level
    if actual != scale:
        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (max(1, int(round(w * actual / scale))), max(1, int(round(h * actual / scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return img, float(scale)


def _load_dsm(path: Path) -> np.ndarray:
    """读取 DSM（米），把无效值置为中值。"""
    dsm = np.load(str(path)).astype(np.float32)
    if dsm.ndim == 3:
        dsm = dsm[..., 0]
    valid = np.isfinite(dsm) & (dsm > -1000.0)
    if not np.all(valid):
        fill = float(np.median(dsm[valid])) if np.any(valid) else 0.0
        dsm = np.where(valid, dsm, fill).astype(np.float32)
    return dsm


def load_reference(scene: SceneInfo, mode: str = "aerial", map_scale: int = 2) -> RefMap:
    """加载一个场景的参考图与 DSM。

    正射图按 ``map_scale`` 降采样（默认 1/2，约 0.64 m/px），DSM 保持原生分辨率，
    单独记录仿射。这样大场景也不会把 2 GB 的全分辨率影像读进内存。
    """
    mm = _mode_meta(scene, mode)
    map_path = scene.scene_dir / str(mm.get("map_path") or "")
    dsm_path = scene.scene_dir / str(mm.get("dsm_path") or "")
    if not map_path.exists():
        raise FileNotFoundError(f"参考图不存在: {map_path}")

    res = (mm.get("map_resolution") or [1.0, 1.0])[0]
    origin = mm.get("map_origin_local") or [0.0, 0.0]
    ortho, actual_scale = _read_reduced_gray(map_path, map_scale)
    map_res = float(res) * actual_scale
    affine = Affine(x0=float(origin[0]), y0=float(origin[1]), a=map_res, b=0.0, d=0.0, e=map_res)

    dsm = None
    dsm_affine = None
    if dsm_path.exists():
        dsm_res = (mm.get("dsm_resolution") or [res, res])[0]
        dsm_origin_rel = mm.get("dsm_origin_local") or [0.0, 0.0]
        # dsm_origin_local 是相对地图原点的偏移（官方 avl_utils 的约定）
        dsm_affine = Affine(
            x0=float(origin[0]) + float(dsm_origin_rel[0]),
            y0=float(origin[1]) + float(dsm_origin_rel[1]),
            a=float(dsm_res), b=0.0, d=0.0, e=float(dsm_res),
        )
        dsm = _load_dsm(dsm_path)
    return RefMap(ortho=ortho, dsm=dsm, affine=affine, name=scene.name, dsm_affine=dsm_affine)


def _to_opencv_rotation(pose_c2w: np.ndarray) -> np.ndarray:
    """官方相机系（+z 朝上/朝后）-> 工程相机系（OpenCV，+z 朝前）。"""
    r = np.asarray(pose_c2w, dtype=np.float64)[:3, :3]
    return _FLIP_X @ r.T


def load_queries(
    scene: SceneInfo,
    limit: Optional[int] = None,
    step: int = 1,
) -> List[QueryRecord]:
    """读取场景内全部查询记录（影像按需从 NPZ 读取，不在列表中常驻）。"""
    files = sorted(scene.scene_dir.glob("*.npz"))
    if step > 1:
        files = files[::step]
    if limit:
        files = files[: int(limit)]

    records: List[QueryRecord] = []
    for path in files:
        with np.load(str(path)) as data:
            k = np.asarray(data["K"], dtype=np.float64)
            size = np.asarray(data["image_size"]).reshape(-1)
            if size.size >= 2 and int(size[0]) > 0:
                h, w = int(size[0]), int(size[1])
            else:
                h, w = int(data["image"].shape[0]), int(data["image"].shape[1])
            cam = Camera(width=w, height=h, fx=float(k[0, 0]), fy=float(k[1, 1]),
                         cx=float(k[0, 2]), cy=float(k[1, 2]))
            xyz = np.asarray(data["xyz"], dtype=np.float64).reshape(3)
            euler = np.asarray(data["euler_deg"], dtype=np.float64).reshape(3)
            dist = np.asarray(data["dist"], dtype=np.float64).reshape(-1) if "dist" in data else None
            r_c2w = np.asarray(data["pose_c2w"], dtype=np.float64)[:3, :3]

            pitch, yaw = float(euler[1]), float(euler[2])
            # 主点对应的地面点（官方 view center），仅用于诊断与检索先验
            view_x = xyz[0] + xyz[2] * math.tan(math.radians(pitch)) * math.sin(math.radians(yaw))
            view_y = xyz[1] - xyz[2] * math.tan(math.radians(pitch)) * math.cos(math.radians(yaw))

            records.append(
                QueryRecord(
                    name=path.stem,
                    image_path=path,
                    camera=cam,
                    altitude=float(xyz[2]),
                    gt_xy=(float(xyz[0]), float(xyz[1])),
                    # 检索转正用 -yaw（cv2 旋转方向），位姿先验用 +yaw（相机航向）
                    yaw_deg=-yaw,
                    pitch_deg=pitch,
                    prior_yaw_deg=yaw,
                    dist=dist,
                    gt_R=_to_opencv_rotation(r_c2w),
                    meta={
                        "scene": scene.name,
                        "scene_dir": str(scene.scene_dir),
                        "pitch_deg": f"{pitch:.4f}",
                        "roll_deg": f"{float(euler[0]):.4f}",
                        "euler_yaw_deg": f"{yaw:.4f}",
                        "view_x": f"{view_x:.4f}",
                        "view_y": f"{view_y:.4f}",
                    },
                )
            )
    return records
