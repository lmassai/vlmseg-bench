"""Page images for the VLMs."""
from __future__ import annotations

import io
import math
from pathlib import Path

from PIL import Image


def fit_size(width: float, height: float, max_w: int, max_h: int, multiple: int = 28) -> tuple[int, int]:
    """Largest size within (max_w, max_h) with the page aspect ratio, rounded to `multiple`."""
    s = min(max_w / width, max_h / height)
    w = max(multiple, int(math.floor(width * s / multiple)) * multiple)
    h = max(multiple, int(math.floor(height * s / multiple)) * multiple)
    return w, h


def dad_image_path(dad_root: str | Path, page_id: str, doc_id: str) -> Path:
    return Path(dad_root) / "dad" / "documents" / doc_id / f"{page_id}.jpg"


def load_page_image(source: str, *, dad_root=None, pdf_path=None, page_id=None, doc_id=None,
                    page=None, dpi: int = 200) -> Image.Image:
    if source == "dad_jpg":
        return Image.open(dad_image_path(dad_root, page_id, doc_id)).convert("RGB")
    if source == "pdf":
        import pymupdf
        if pdf_path is None or not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF of {doc_id or page_id} not found (check paths.pdf_dir)")
        with pymupdf.open(pdf_path) as doc:
            pix = doc[page - 1].get_pixmap(dpi=dpi, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    raise ValueError(f"unknown image source {source}")


def encode_for_model(img: Image.Image, size: tuple[int, int]) -> tuple[bytes, tuple[int, int]]:
    """Resize to the size sent to the model and encode as PNG (lossless)."""
    im = img.resize(size, Image.LANCZOS) if img.size != size else img
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), im.size
