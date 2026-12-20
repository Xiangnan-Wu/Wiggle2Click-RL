"""Unified two-image grounding and short visible action explanations via local Fast-RUA."""

import base64
import io
from pathlib import Path

from PIL import Image

MODEL = "Fast-RUA-27B-RL"


def png(x):
    if isinstance(x, Path):
        return x.read_bytes()
    if isinstance(x, bytes):
        return x
    a = io.BytesIO()
    Image.fromarray(x).save(a, "PNG")
    return a.getvalue()


def vis(x):
    return dict(
        type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(png(x)).decode())
    )


def txt(s):
    return dict(type="text", text=s)
