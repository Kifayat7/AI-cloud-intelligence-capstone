"""Builds a SYNTHETIC document-IMAGE dataset (Invoice, Receipt, Resume, Application Form).

Pages are drawn with Pillow using the text generators from dataset_builder, in four different
layouts (table + title band for invoices, a narrow strip for receipts, a coloured side column
for resumes, boxed fields for forms), then randomly rotated, noised and recoloured. About 15% of
pages use a plain generic layout on purpose, which makes some pages genuinely ambiguous.

This is teaching data. Accuracy on it will be higher than on real scanned documents.
"""
from __future__ import annotations

import random
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config.settings import DATASET_DIR, DOC_CATEGORIES
from modules import dataset_builder as db

IMAGE_DIR = DATASET_DIR / "images"
W, H = 480, 640


@lru_cache(maxsize=64)
def _font(size: int, bold: bool = False):
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1 ships a scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def _text(draw, xy, txt, font, fill, bold=False):
    draw.text(xy, txt, font=font, fill=fill)
    if bold:
        draw.text((xy[0] + 1, xy[1]), txt, font=font, fill=fill)


def _lines(label: str, r: random.Random) -> list[str]:
    return [t for t, _ in db.MAKERS[label](r)]


def _generic(lines, r):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, y = _font(r.choice([13, 15, 17])), 30
    for line in lines:
        if y > H - 30:
            break
        _text(d, (30, y), line[:60], f, "black")
        y += f.size + 6 if hasattr(f, "size") else 20
    return img


def _invoice(lines, r):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    accent = r.choice(["#1E40AF", "#0F766E", "#7C2D12", "#374151"])
    d.rectangle([0, 0, W, 78], fill=accent)
    _text(d, (28, 20), lines[0][:18], _font(34), "white", bold=True)
    f, y = _font(14), 96
    body = lines[1:]
    for line in body:
        if y > H - 40:
            break
        is_row = line.count(" ") >= 4 and any(c.isdigit() for c in line) and "," in line or line.startswith("Description")
        _text(d, (28, y), line[:62], f, "black", bold=line.startswith("Description"))
        if line.startswith("Description"):
            d.line([20, y - 4, W - 20, y - 4], fill=accent, width=2)
            d.line([20, y + 20, W - 20, y + 20], fill=accent, width=2)
        elif is_row:
            d.line([20, y + 20, W - 20, y + 20], fill="#CBD5E1", width=1)
        y += 24
    for x in (w for w in (W - 190, W - 110)):
        d.line([x, 150, x, min(y, H - 60)], fill="#CBD5E1", width=1)
    return img


def _receipt(lines, r):
    img = Image.new("RGB", (W, H), r.choice(["#E5E7EB", "#D1D5DB", "#F3F4F6"]))
    d = ImageDraw.Draw(img)
    x0, x1 = 120, W - 120
    d.rectangle([x0, 10, x1, H - 10], fill="#FFFEFA")
    f, y = _font(12), 24
    for i, line in enumerate(lines):
        if y > H - 90:
            break
        _text(d, (x0 + 12, y), line[:30], f, "#111827")
        y += 17
        if i in (2, 3) or line.lower().startswith(("subtotal", "total")):
            d.line([x0 + 10, y, x1 - 10, y], fill="#6B7280", width=1)
            y += 6
    bx = x0 + 20
    while bx < x1 - 25:   # barcode
        wbar = r.choice([1, 2, 3])
        d.rectangle([bx, H - 70, bx + wbar, H - 28], fill="black")
        bx += wbar + r.choice([2, 3])
    return img


def _resume(lines, r):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    side = r.choice(["#1F2937", "#4338CA", "#0E7490", "#7C3AED"])
    d.rectangle([0, 0, 150, H], fill=side)
    _text(d, (14, 30), lines[0][:14], _font(20), "white", bold=True)
    fs, y = _font(11), 70
    for t in lines[1].split("|"):
        _text(d, (14, y), t.strip()[:20], fs, "#E5E7EB")
        y += 18
    f, y = _font(13), 30
    for line in lines[2:]:
        if y > H - 30:
            break
        heading = line in ("Work Experience", "Education", "Skills", "Objective", "Professional Summary", "Career Objective")
        if heading:
            y += 6
            _text(d, (170, y), line.upper(), _font(15), side, bold=True)
            d.line([170, y + 20, W - 24, y + 20], fill=side, width=2)
            y += 28
        else:
            _text(d, (170, y), line[:46], f, "#111827")
            y += 19
    return img


def _form(lines, r):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, W - 10, H - 10], outline="black", width=2)
    _text(d, (30, 24), lines[0][:30], _font(22), "black", bold=True)
    d.line([20, 62, W - 20, 62], fill="black", width=2)
    f, y = _font(13), 76
    for line in lines[1:]:
        if y > H - 60:
            break
        if ":" in line and not line.startswith("Declaration"):
            label = line.split(":", 1)[0]
            _text(d, (28, y), label[:22], f, "black")
            d.rectangle([190, y - 4, W - 28, y + 20], outline="#374151", width=1)
            y += 32
        elif "[ ]" in line:
            _text(d, (28, y), "Select:", f, "black")
            for bx in (120, 200):
                d.rectangle([bx, y, bx + 14, y + 14], outline="black", width=2)
            y += 28
        else:
            _text(d, (28, y), line[:56], f, "#111827")
            y += 22
    d.line([28, H - 36, 240, H - 36], fill="black", width=1)
    return img


_LAYOUTS = {"Invoice": _invoice, "Receipt": _receipt, "Resume": _resume, "Application Form": _form}


def render(label: str, r: random.Random) -> Image.Image:
    lines = _lines(label, r)
    img = _generic(lines, r) if r.random() < 0.15 else _LAYOUTS[label](lines, r)
    img = img.rotate(r.uniform(-2.5, 2.5), resample=Image.BICUBIC, fillcolor="white")
    arr = np.asarray(img).astype(np.float32)
    arr = arr * r.uniform(0.85, 1.0) + np.random.default_rng(r.randint(0, 10**6)).normal(0, r.uniform(0, 7), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if r.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.0)))
    return img


def build(root: Path = IMAGE_DIR, train_per_class: int = 60, val_per_class: int = 15, test_per_class: int = 20,
          seed: int = 7, overwrite: bool = True) -> Path:
    """Write root/{train,val,test}/<class>/*.png. Different seeds per split, so no image is shared."""
    if overwrite and root.exists():
        shutil.rmtree(root)
    for split, n, offset in (("train", train_per_class, 0), ("val", val_per_class, 1), ("test", test_per_class, 2)):
        r = random.Random(seed * 1000 + offset)
        for label in DOC_CATEGORIES:
            folder = root / split / label.replace(" ", "_")
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                render(label, r).save(folder / f"{i:03d}.png", compress_level=1)
    return root


def class_folders() -> list[str]:
    return [c.replace(" ", "_") for c in DOC_CATEGORIES]
