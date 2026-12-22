"""Image encoders shared by local and Anthropic-compatible providers."""

from __future__ import annotations

import base64
import io
from typing import Any


def _encode_image_base64(image) -> str:
    from PIL import Image

    if isinstance(image, Image.Image):
        im = image
    else:
        im = Image.fromarray(image)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _encode_image_anthropic_block(image) -> dict[str, Any]:
    """Encode PIL image as Anthropic multimodal content block."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    # Resize if too large (Anthropic recommends < 1568px on long edge for speed)
    max_long_edge = 1568
    w, h = image.size
    if max(w, h) > max_long_edge:
        if w >= h:
            new_w = max_long_edge
            new_h = int(h * max_long_edge / w)
        else:
            new_h = max_long_edge
            new_w = int(w * max_long_edge / h)
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": b64,
        },
    }
