import numpy as np
import pytest

from anyvisloc_loc.config import (
    AppConfig, DatasetCfg, EvaluationCfg, MapCfg, PnPCfg, RetrievalCfg, MatchingCfg,
)
from anyvisloc_loc.geo import Camera
from anyvisloc_loc.io.dataset import QueryRecord
from anyvisloc_loc.pipeline import METHODS, localize_query
from anyvisloc_loc.synth import make_world, render_query


@pytest.fixture(scope="module")
def scene():
    refmap = make_world(seed=3, size_m=(260.0, 200.0), resolution=0.25, relief_amp=20.0)
    camera = Camera.from_fov(480, 360, 52.0)
    cfg = AppConfig(
        dataset=DatasetCfg(),
        retrieval=RetrievalCfg(max_dim=900, scales=[0.9, 1.0, 1.1], top_k=3, min_score=0.15),
        matching=MatchingCfg(method="sift", max_features=3000, ratio=0.75, ransac_px=3.0),
        pnp=PnPCfg(reproj_px=4.0, iterations=3000, confidence=0.999),
        evaluation=EvaluationCfg(),
    )
    return refmap, camera, cfg


def _record(refmap, camera, xy, alt, yaw, idx):
    query = render_query(refmap, camera, xy, alt, yaw, rng=np.random.default_rng(idx))
    return query, QueryRecord(
        name=f"t{idx}", image_path=None, camera=camera, altitude=alt,
        gt_xy=xy, yaw_deg=yaw, image=query.image,
    )


def test_end_to_end_nadir(scene):
    refmap, camera, cfg = scene
    xmin, ymin, xmax, ymax = refmap.world_bounds()
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2

    errors = {"pnp_dsm": [], "pnp_plane": [], "template": []}
    for i, (dx, dy, yaw) in enumerate([(0.0, 0.0, 0.0), (20.0, -15.0, 75.0)]):
        xy = (cx + dx, cy + dy)
        _, rec = _record(refmap, camera, xy, 85.0, yaw, i)
        result = localize_query(rec, refmap, cfg, methods=METHODS)
        for method in errors:
            errors[method].append(result.results[method].err_xy)

    assert all(np.isfinite(v) for v in errors["pnp_dsm"]), errors
    assert max(errors["pnp_dsm"]) < 5.0, errors
    assert max(errors["template"]) < 8.0, errors
    # 平地假设应被高程起伏拖累
    assert np.mean(errors["pnp_plane"]) > np.mean(errors["pnp_dsm"]), errors


def test_render_compare_refines_dsm_pose(scene):
    refmap, camera, cfg = scene
    xmin, ymin, xmax, ymax = refmap.world_bounds()
    xy = ((xmin + xmax) / 2 + 30.0, (ymin + ymax) / 2 - 20.0)
    _, rec = _record(refmap, camera, xy, 90.0, 40.0, 7)

    result = localize_query(rec, refmap, cfg, methods=("pnp_dsm", "render_compare"))
    base = result.results["pnp_dsm"]
    rc = result.results["render_compare"]

    assert base.ok, base.reason
    assert rc.ok, (rc.reason, rc.ncc)
    assert rc.ncc > 0.3, rc.ncc
    assert rc.err_xy < 5.0, (rc.err_xy, base.err_xy)


def test_tilted_query_localizes_with_pitch_prior(scene):
    refmap, camera, cfg = scene
    xmin, ymin, xmax, ymax = refmap.world_bounds()
    # 取靠中心的位置，给倾斜视角的视中心偏移留出余量
    xy = ((xmin + xmax) / 2 - 10.0, (ymin + ymax) / 2 + 5.0)
    alt, yaw, pitch = 90.0, 30.0, 20.0
    q = render_query(refmap, camera, xy, alt, yaw, pitch, rng=np.random.default_rng(11))
    rec = QueryRecord(name="tilt", image_path=None, camera=camera, altitude=alt,
                      gt_xy=xy, yaw_deg=yaw, pitch_deg=pitch, image=q.image)

    result = localize_query(rec, refmap, cfg, methods=("pnp_dsm",))
    r = result.results["pnp_dsm"]
    assert r.ok, r.reason
    assert r.err_xy < 3.0, r.err_xy
