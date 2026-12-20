# -*- coding: utf-8 -*-
"""配置加载：YAML -> 嵌套 dataclass，未知字段忽略并给出提示。"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, get_type_hints

import yaml


@dataclass
class MapCfg:
    ortho: str = ""
    dsm: Optional[str] = None
    # 每像素地面分辨率（米）。若提供 GeoTIFF 且装了 rasterio，可留空自动读取
    resolution: Optional[float] = None
    # 参考图左上角的世界坐标 (X, Y)
    origin: Optional[Tuple[float, float]] = None
    # 完整仿射六参数 [a, b, x0, d, e, y0]；提供后覆盖 resolution/origin
    affine: Optional[List[float]] = None
    # DSM 数值缩放：文件中存的是厘米时填 0.01
    dsm_scale: float = 1.0


@dataclass
class ColumnsCfg:
    name: str = "name"
    image: str = "image"
    fx: str = "fx"
    fy: str = "fy"
    cx: str = "cx"
    cy: str = "cy"
    altitude: str = "altitude"
    gt_x: str = "gt_x"
    gt_y: str = "gt_y"
    yaw: str = "yaw"


@dataclass
class QueriesCfg:
    manifest: str = ""
    image_root: str = ""
    columns: ColumnsCfg = field(default_factory=ColumnsCfg)


@dataclass
class DatasetCfg:
    name: str = "dataset"
    root: str = "."
    map: MapCfg = field(default_factory=MapCfg)
    queries: QueriesCfg = field(default_factory=QueriesCfg)


@dataclass
class RetrievalCfg:
    max_dim: int = 1200
    scales: List[float] = field(default_factory=lambda: [0.8, 0.9, 1.0, 1.1, 1.25])
    top_k: int = 3
    min_score: float = 0.15
    query_width: int = 320


@dataclass
class MatchingCfg:
    method: str = "sift"          # sift | orb
    max_features: int = 4000
    ratio: float = 0.75
    ransac_px: float = 3.0
    min_inliers: int = 12


@dataclass
class PnPCfg:
    reproj_px: float = 4.0
    iterations: int = 5000
    confidence: float = 0.999


@dataclass
class RenderCfg:
    # 渲染分辨率相对查询图的比例：越小越快，越大越精细
    scale: float = 0.25
    # 高斯-牛顿迭代轮数
    passes: int = 2
    pos_step: float = 0.5          # 平移数值差分步长（米）
    rot_step_deg: float = 0.2      # 旋转数值差分步长（度）
    # 天底视角下高度与尺度近乎退化，默认锁定 Z，只用 PnP 的高程
    free_z: bool = False


@dataclass
class EvaluationCfg:
    thresholds: List[float] = field(default_factory=lambda: [1.0, 3.0, 5.0, 10.0, 20.0])


@dataclass
class OutputCfg:
    dir: str = "outputs/run"


@dataclass
class AppConfig:
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    retrieval: RetrievalCfg = field(default_factory=RetrievalCfg)
    matching: MatchingCfg = field(default_factory=MatchingCfg)
    pnp: PnPCfg = field(default_factory=PnPCfg)
    render: RenderCfg = field(default_factory=RenderCfg)
    evaluation: EvaluationCfg = field(default_factory=EvaluationCfg)
    output: OutputCfg = field(default_factory=OutputCfg)

    @property
    def root(self) -> Path:
        return Path(self.dataset.root)


def _build(cls, data: Any, where: str = "") -> Any:
    """递归把 dict 转成 dataclass；未知键忽略。"""
    if data is None:
        return cls()
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"配置节点 {where or cls.__name__} 应为字典，得到 {type(data).__name__}")

    known = {f.name: f for f in fields(cls)}
    hints = get_type_hints(cls)
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            print(f"[配置] 忽略未知字段: {(where + '.') if where else ''}{key}", file=sys.stderr)
            continue
        ftype = hints.get(key, known[key].type)
        default = known[key].default
        if is_dataclass(ftype):
            kwargs[key] = _build(ftype, value, f"{where}.{key}" if where else key)
        elif isinstance(value, list) and default is not None and isinstance(default, tuple):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = _build(AppConfig, raw)
    # 相对路径统一相对配置文件所在目录解析，PyCharm 里改工作目录也不会出错
    base = path.parent
    if cfg.dataset.root and not Path(cfg.dataset.root).is_absolute():
        cfg.dataset.root = str((base / cfg.dataset.root).resolve())
    return cfg


def dump_config(cfg: AppConfig) -> Dict[str, Any]:
    from dataclasses import asdict
    return asdict(cfg)
