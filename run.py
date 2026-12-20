# -*- coding: utf-8 -*-
"""PyCharm 直接运行的入口（无需 pip install -e）。

Run Configuration:
    Script path : <项目根>/run.py
    Parameters  : demo --out outputs/demo
    Working dir : <项目根>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Windows 控制台默认 GBK，统一成 UTF-8 避免中文乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from anyvisloc_loc.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
