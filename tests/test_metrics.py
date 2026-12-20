import numpy as np

from anyvisloc_loc.evaluate import summarize


def _rows(errors, method="pnp_dsm"):
    return [
        {"method": method, "err_xy": e, "err_rot": 1.0, "runtime_ms": 10.0, "ok": 1}
        for e in errors
    ]


def test_summarize_thresholds():
    rows = _rows([0.5, 2.0, 4.0, float("nan")])
    s = summarize(rows, [1.0, 3.0, 5.0])[0]
    assert s["n"] == 4
    assert s["A@1m"] == 25.0          # nan 计入失败
    assert s["A@3m"] == 50.0
    assert s["A@5m"] == 75.0
    assert s["median_err"] == 2.0     # 仅统计有限值


def test_summarize_orders_methods():
    rows = _rows([1.0], "pnp_dsm") + _rows([1.0], "template")
    methods = [s["method"] for s in summarize(rows, [1.0])]
    assert methods[0] == "template"
