# -*- coding: utf-8 -*-
"""图像读写：统一用 imdecode/imencode 绕过 OpenCV 对非 ASCII 路径（如中文）的限制。

``cv2.imread`` / ``cv2.imwrite`` 在 Windows 上无法处理含中文的路径（静默返回
None / False），这里统一改为 ``np.fromfile + cv2.imdecode`` 与
``cv2.imencode + ndarray.tofile``，行为与 imread / imwrite 保持一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


def imread(path: str | Path, flag: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """读取图像，支持中文路径；失败返回 None（与 ``cv2.imread`` 一致）。"""
    p = Path(path)
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flag)


def imwrite(path: str | Path, img: np.ndarray, params: Optional[Sequence[int]] = None) -> bool:
    """写图像，支持中文路径；返回是否成功（与 ``cv2.imwrite`` 一致）。

    ``params`` 与 ``cv2.imwrite`` 的第三个参数相同，例如
    ``[cv2.IMWRITE_JPEG_QUALITY, 92]``。
    """
    p = Path(path)
    ext = p.suffix or ".png"
    ok, buf = cv2.imencode(ext, img, list(params or []))
    if not ok:
        return False
    try:
        buf.tofile(str(p))
        return True
    except OSError:
        return False
