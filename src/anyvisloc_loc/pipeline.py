# -*- coding: utf-8 -*-
"""端到端定位管线与四种基线的对照。

同一组匹配点上比较四种“拟合”方式，外加一个光度精化分支：
  template        仅用检索窗口中心（最简基线，等价于模板匹配定位）
  sim             相似变换拟合（无高程，等价于平地假设的二维配准）
  pnp_plane       平面 PnP（高程取区域中位数）
  pnp_dsm         DSM 抬升 + PnP（完整 2.5D 几何）
  render_compare  以 pnp_dsm 为初值，渲染 DSM+正射图并最大化与查询图的 NCC
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from tqdm import tqdm

from . import pnp as pnp_mod
from . import render as render_mod
from .config import AppConfig
from .features import MatchResult, draw_matches, match_candidate
from .geo import Camera, RefMap
from .io.dataset import QueryRecord, load_query_image
from .io.imgio import imwrite as _imwrite
from .lift import lift_points
from .pnp import horizontal_error
from .retrieval import Candidate, search_image

METHODS = ("template", "sim", "pnp_plane", "pnp_dsm", "render_compare")


@dataclass
class MethodResult:
    method: str
    ok: bool = False
    x: float = float("nan")
    y: float = float("nan")
    z: float = float("nan")
    err_xy: float = float("nan")
    err_rot: float = float("nan")
    n_matches: int = 0
    n_inliers: int = 0
    score: float = float("nan")
    ncc: float = float("nan")
    runtime_ms: float = float("nan")
    reason: str = ""


@dataclass
class QueryResult:
    name: str
    results: Dict[str, MethodResult]
    n_candidates: int = 0
    runtime_ms: float = 0.0


def _world_at(refmap: RefMap, col: float, row: float) -> tuple:
    x, y = refmap.affine.pixel_to_world(col, row)
    z = float(refmap.height(np.array([col]), np.array([row]))[0])
    return float(x), float(y), z


def _select_candidate(
    gray: np.ndarray, refmap: RefMap, camera: Camera, record: QueryRecord, cfg: AppConfig
) -> tuple:
    # 正射图是北向上，无人机图像带偏航角；模板匹配对旋转敏感，
    # 因此有 yaw 先验时先把它转正（像素中心不变，不影响后续反投影）
    search_img = gray
    if record.yaw_deg is not None:
        h, w = gray.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(record.yaw_deg), 1.0)
        search_img = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    cands = search_image(search_img, refmap, camera, record.altitude, cfg.retrieval, record.prior_xy, record.pitch_deg)
    if not cands:
        return None, None, 0

    best_cand: Optional[Candidate] = None
    best_match: Optional[MatchResult] = None
    best_score = -1.0
    for cand in cands:
        match = match_candidate(gray, refmap, cand, camera, cfg.matching)
        if best_match is None:
            # 兜底保留首个候选（即使匹配失败，供上层给出 reason）
            best_cand, best_match = cand, match
        if match is not None and match.ok:
            # 联合打分：内点数 × (0.5 + 内点比例)，既奖励多内点也奖励高几何一致性。
            # 重复纹理下，错误田块可能匹配到更多“相似的”原始点，但内点比例往往偏低，
            # 单看内点数会误判；内点比例能区分“真正一致的变换”与“大量噪声里的一点一致”。
            ratio = match.inliers / max(match.n_raw, 1)
            score = match.inliers * (0.5 + ratio)
            if score > best_score:
                best_score, best_cand, best_match = score, cand, match
            # 仅在“内点多且比例高”时提前停，避免在错误但内点多的重复纹理候选上停
            if match.inliers >= 60 and ratio >= 0.5:
                break
    return best_cand, best_match, len(cands)


def localize_query(
    record: QueryRecord,
    refmap: RefMap,
    cfg: AppConfig,
    methods: Sequence[str] = METHODS,
    vis_dir: Optional[Path] = None,
) -> QueryResult:
    t0 = time.perf_counter()
    img, camera = load_query_image(record)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cand, match, n_cands = _select_candidate(gray, refmap, camera, record, cfg)
    results: Dict[str, MethodResult] = {}

    failure_reason = "检索失败：参考图中未找到相似区域"
    if match is not None and not match.ok:
        failure_reason = f"匹配失败：原始匹配 {match.n_raw} 对，未形成一致变换"

    for method in methods:
        results[method] = MethodResult(method=method, reason=failure_reason, score=float(cand.score) if cand else float("nan"))

    if cand is not None:
        # 1) 模板中心基线
        if "template" in results:
            x, y, z = _world_at(refmap, cand.col, cand.row)
            r = results["template"]
            r.ok = True
            r.x, r.y, r.z = x, y, z
            r.err_xy = horizontal_error(np.array([x, y, z]), record.gt_xy)
            r.score = float(cand.score)

        # 2) 相似变换基线：查询主点反投影到参考图
        if "sim" in results and match is not None and match.ok and match.affine is not None:
            try:
                A = match.affine
                p = np.linalg.inv(A) @ np.array([camera.cx, camera.cy, 1.0])
                x, y, z = _world_at(refmap, float(p[0]), float(p[1]))
                r = results["sim"]
                r.ok = True
                r.x, r.y, r.z = x, y, z
                r.err_xy = horizontal_error(np.array([x, y, z]), record.gt_xy)
                r.n_matches, r.n_inliers = match.n_raw, match.inliers
                r.score = float(cand.score)
            except np.linalg.LinAlgError:
                pass

        # 3/4) PnP 基线与 5) 渲染拟合共用同一组求解结果
        if match is not None and match.ok:
            poses: Dict[str, pnp_mod.Pose] = {}
            for method, lift_mode in (("pnp_plane", "plane"), ("pnp_dsm", "dsm")):
                # 用全部 ratio-test 匹配交给 PnP-RANSAC 自行剔除离群点：
                # 相似变换的内点会偏向近地平面，直接沿用会低估高程起伏的影响
                obj = lift_points(refmap, match.pts_map_raw, mode=lift_mode)
                pose = pnp_mod.solve_pnp(obj, match.pts_query_raw, camera, cfg.pnp)
                poses[method] = pose
                if method not in results:
                    continue
                r = results[method]
                r.n_matches, r.n_inliers = match.n_raw, match.inliers
                r.score = float(cand.score)
                if not pose.ok:
                    r.reason = pose.reason
                    continue
                r.ok = True
                r.x, r.y, r.z = [float(v) for v in pose.center]
                r.err_xy = horizontal_error(pose.center, record.gt_xy)
                if record.gt_R is not None:
                    r.err_rot = pnp_mod.rotation_error_deg(pose.R, record.gt_R)
                elif record.yaw_deg is not None:
                    r.err_rot = pnp_mod.rotation_error_deg(pose.R, pnp_mod.nadir_rotation(record.yaw_deg))
                r.reason = ""

            # 5) 渲染拟合：从几何上更自洽的 PnP 解出发做局部光度精化。
            #    用 PnP 内点数选初值（真实数据上平面 PnP 内点更多更准，合成高程场景
            #    DSM-PnP 内点更多）；NCC 在真实数据上信号太弱，不宜用来选初值。
            if "render_compare" in results:
                r = results["render_compare"]
                r.n_matches, r.n_inliers = match.n_raw, match.inliers
                r.score = float(cand.score)
                bases = [poses.get(m) for m in ("pnp_dsm", "pnp_plane")]
                bases = [b for b in bases if b is not None and b.ok]
                if not bases:
                    r.reason = "缺少 PnP 初值，无法做渲染拟合"
                elif record.altitude:
                    # 选内点更多、重投影更低的 PnP 解；再换成物理可行位姿（避免镜像分支）
                    base = max(bases, key=lambda b: (b.inliers, -b.reproj_px))
                    gz = float(refmap.height_world(
                        np.array([base.center[0]]), np.array([base.center[1]])
                    )[0])
                    R0, C0 = pnp_mod.physical_pose(base.R, base.center, gz, record.altitude)
                    refined = render_mod.refine_pose(refmap, gray, camera, R0, C0, cfg.render)
                    if not refined.ok:
                        r.reason = refined.reason
                    else:
                        # 光度没有实质提升时保留 PnP 结果，避免精化把好解带偏
                        use = refined.cost < refined.cost_init
                        R_best, C_best = (refined.R, refined.center) if use else (R0, C0)
                        r.ncc = max(refined.ncc, refined.ncc_init)
                        r.x, r.y, r.z = [float(v) for v in C_best]
                        r.err_xy = horizontal_error(C_best, record.gt_xy)
                        if record.gt_R is not None:
                            r.err_rot = pnp_mod.rotation_error_deg(R_best, record.gt_R)
                        elif record.yaw_deg is not None:
                            r.err_rot = pnp_mod.rotation_error_deg(
                                R_best, pnp_mod.nadir_rotation(record.yaw_deg)
                            )
                        # 成败判据用梯度成本是否改善（与优化目标一致），NCC 仅作报告字段
                        r.ok = True
                        r.reason = "" if use else "光度精化未改善，保留 PnP 结果"

    if vis_dir is not None and match is not None and match.ok:
        vis_dir.mkdir(parents=True, exist_ok=True)
        _imwrite(vis_dir / f"{record.name}_match.png", draw_matches(img, match.pts_query))

    elapsed = (time.perf_counter() - t0) * 1000.0
    for r in results.values():
        r.runtime_ms = elapsed / max(1, len(results))
    return QueryResult(name=record.name, results=results, n_candidates=n_cands, runtime_ms=elapsed)


def run_dataset(
    cfg: AppConfig,
    refmap: RefMap,
    records: List[QueryRecord],
    methods: Sequence[str] = METHODS,
    save_vis: bool = False,
    limit: Optional[int] = None,
) -> List[dict]:
    out_dir = Path(cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "vis" if save_vis else None
    if limit:
        records = records[:limit]

    rows: List[dict] = []
    for rec in tqdm(records, desc="localize", unit="img"):
        qr = localize_query(rec, refmap, cfg, methods=methods, vis_dir=vis_dir)
        for method, r in qr.results.items():
            rows.append(
                {
                    "name": rec.name,
                    "method": method,
                    "ok": int(r.ok),
                    "x": r.x,
                    "y": r.y,
                    "z": r.z,
                    "gt_x": record_gt(rec, 0),
                    "gt_y": record_gt(rec, 1),
                    "err_xy": r.err_xy,
                    "err_rot": r.err_rot,
                    "n_matches": r.n_matches,
                    "n_inliers": r.n_inliers,
                    "score": r.score,
                    "ncc": r.ncc,
                    "runtime_ms": r.runtime_ms,
                    "reason": r.reason,
                }
            )
    return rows


def record_gt(record: QueryRecord, index: int) -> float:
    if record.gt_xy is None:
        return float("nan")
    return float(record.gt_xy[index])
