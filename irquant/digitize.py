"""Read a spectrum curve out of a picture of an IR graph (PNG/JPG).

Approximate by nature: the picture has limited resolution and the axis
ranges must be known. Defaults are the usual IR report layout, 4000 -> 400
cm-1 left to right and 0-100 %T bottom to top; the app lets the user change
them. Steps:
  1. find the plot frame: the longest dark horizontal and vertical lines;
  2. inside it, ignore grid lines (rows/columns that are dark almost
     everywhere) and printed text (small isolated blobs are tolerated by a
     median filter);
  3. for every pixel column take the median height of the curve pixels;
  4. map pixels to wavenumber and %T linearly.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from .io import PCT_T, Spectrum, to_absorbance


def _frame(dark: np.ndarray) -> tuple[int, int, int, int]:
    h, w = dark.shape
    rows = dark.sum(axis=1)
    cols = dark.sum(axis=0)
    long_rows = np.where(rows > 0.5 * w)[0]
    long_cols = np.where(cols > 0.5 * h)[0]
    top = long_rows.min() if len(long_rows) else 0
    bottom = long_rows.max() if len(long_rows) else h - 1
    left = long_cols.min() if len(long_cols) else 0
    right = long_cols.max() if len(long_cols) else w - 1
    if bottom - top < 0.3 * h:          # only one horizontal axis found
        top = 0 if long_rows.min() > h / 2 else top
        bottom = h - 1 if long_rows.max() < h / 2 else bottom
    if right - left < 0.3 * w:
        right = w - 1 if long_cols.max() < w / 2 else right
        left = 0 if long_cols.min() > w / 2 else left
    return int(top), int(bottom), int(left), int(right)


def digitize_image(data: bytes, name: str = "graph", x_left: float = 4000.0,
                   x_right: float = 400.0, y_bottom: float = 0.0,
                   y_top: float = 100.0) -> Spectrum:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(img).astype(float)
    grey = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    ink = (grey < 110) | (sat > 80)              # dark or coloured pixels
    top, bottom, left, right = _frame(grey < 110)
    m = 4                                         # skip the frame lines themselves
    inner = ink[top + m:bottom - m, left + m:right - m].copy()
    if inner.size == 0:
        raise ValueError("Could not find the plot area in the image.")
    ih, iw = inner.shape
    inner[inner.sum(axis=1) > 0.6 * iw, :] = False   # horizontal grid lines
    inner[:, inner.sum(axis=0) > 0.6 * ih] = False   # vertical grid lines
    ys = np.full(iw, np.nan)
    for j in range(iw):
        r = np.where(inner[:, j])[0]
        if len(r):
            ys[j] = np.median(r)
    ok = ~np.isnan(ys)
    if ok.mean() < 0.5:
        raise ValueError("Could not trace a continuous curve in the image.")
    ys = np.interp(np.arange(iw), np.where(ok)[0], ys[ok])
    ys = median_filter(ys, size=5)
    px = np.arange(iw) + left + m
    py = ys + top + m
    x = x_left + (px - left) / (right - left) * (x_right - x_left)
    y = y_top + (py - top) / (bottom - top) * (y_bottom - y_top)
    order = np.argsort(x)
    x, y = x[order], np.clip(y[order], 0.1, 100)
    notes = [f"Digitised from image {img.width}x{img.height} px; plot frame "
             f"x {left}-{right}, y {top}-{bottom}; axes {x_left:g}->{x_right:g} cm-1, "
             f"{y_bottom:g}-{y_top:g} %T.",
             "Values read from a picture are approximate (about ±1 pixel)."]
    return Spectrum(x=x, absorbance=to_absorbance(y, PCT_T), raw_y=y, y_kind=PCT_T,
                    name=name, header={}, notes=notes)
