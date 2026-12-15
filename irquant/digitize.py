"""Read a spectrum curve out of a picture of an IR graph (PNG/JPG).

Approximate by nature: the picture has limited resolution, and the axis
values must be known (the user confirms them; defaults 4000 -> 400 cm-1 and
0-100 %T). Steps:

1. Plot frame: the two longest vertical dark lines give left/right; their
   common vertical extent gives top/bottom. (Long horizontal lines are not
   trusted on their own: instrument printouts have footer tables.)
2. Curve colour: the most common saturated colour inside the frame (e.g.
   OPUS draws spectra blue). Only pixels close to that colour are used, so
   red peak markers, black labels and logos are ignored. A black-only plot
   falls back to dark pixels.
3. Tracking: in each pixel column the curve pixels form vertical runs; the
   run nearest the previous column's position is kept (continuity), and its
   lowest point is taken so that absorption peaks keep their full depth.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from .io import PCT_T, Spectrum, to_absorbance


def _longest_run(mask_col: np.ndarray) -> tuple[int, int, int]:
    """(length, start, end) of the longest run of True in a 1-D mask."""
    best = (0, 0, 0)
    start = None
    for i, v in enumerate(np.append(mask_col, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i - 1)
            start = None
    return best


def find_frame(dark: np.ndarray) -> tuple[int, int, int, int]:
    h, w = dark.shape
    cols = []
    for j in range(w):
        if dark[:, j].sum() > 0.25 * h:
            n, a, b = _longest_run(dark[:, j])
            if n > 0.25 * h:
                cols.append((j, a, b))
    if len(cols) >= 2:
        left, right = cols[0], cols[-1]
        if right[0] - left[0] > 0.3 * w:
            top = max(left[1], right[1])
            bottom = min(left[2], right[2])
            if bottom - top > 0.25 * h:
                return int(top), int(bottom), int(left[0]), int(right[0])
    if cols:   # only a left axis: frame runs to the right edge of the ink
        j, a, b = cols[0]
        right = int(np.where(dark[a:b].any(axis=0))[0].max())
        return int(a), int(b), int(j), right
    return 0, h - 1, 0, w - 1


def curve_mask(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """Pixels that belong to the spectrum line."""
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    coloured = sat > 90
    if coloured.sum() > 0.002 * coloured.size:
        q = (rgb[coloured] // 32).astype(int)
        keys, counts = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_counts=True)
        k = keys[np.argmax(counts)]
        ref = (np.array([k // 64, (k // 8) % 8, k % 8]) * 32 + 16).astype(float)
        dist = np.sqrt(((rgb - ref) ** 2).sum(axis=2))
        return (dist < 90) & coloured, f"curve colour RGB{tuple(int(v) for v in ref)}"
    return rgb.mean(axis=2) < 110, "dark pixels"


_OCR = None


def _ocr_engine():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def _num(t: str) -> float | None:
    t = t.strip().replace(",", ".").replace(" ", "")
    try:
        return float(t)
    except ValueError:
        return None


def _robust_line(pts: list[tuple[float, float]]) -> tuple[float, float, list] | None:
    """Fit value = a*pixel + b through the most mutually consistent labels."""
    if len(pts) < 2:
        return None
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (p1, v1), (p2, v2) = pts[i], pts[j]
            if p1 == p2 or v1 == v2:
                continue
            a = (v2 - v1) / (p2 - p1)
            b = v1 - a * p1
            span = abs(max(v for _, v in pts) - min(v for _, v in pts)) or 1.0
            inl = [(p, v) for p, v in pts if abs(a * p + b - v) < 0.02 * span]
            if best is None or len(inl) > len(best):
                best = inl
    if not best or len(best) < 2:
        return None
    P = np.array([p for p, _ in best])
    V = np.array([v for _, v in best])
    a, b = np.polyfit(P, V, 1)
    return float(a), float(b), best


def read_axes(rgb: np.ndarray, frame: tuple[int, int, int, int]) -> dict | None:
    """Read the tick labels with OCR and calibrate both axes.

    x labels: numbers just below the frame; y labels: numbers just left of it.
    Returns the pixel->value fits, or None if OCR is unavailable or fails.
    """
    try:
        res, _ = _ocr_engine()(rgb.astype(np.uint8))
    except Exception:  # noqa: BLE001 - OCR is optional
        return None
    if not res:
        return None
    top, bottom, left, right = frame
    xs, ys, words = [], [], []
    for box, txt, conf in res:
        b = np.asarray(box, float)
        cx, cy = b[:, 0].mean(), b[:, 1].mean()
        words.append(txt.lower())
        v = _num(txt)
        if v is None or conf < 0.6:
            continue
        if bottom < cy < bottom + 45 and left - 30 < cx < right + 30 and 300 <= v <= 8000:
            xs.append((cx, v))
        elif b[:, 0].max() < left + 5 and left - 90 < b[:, 0].max() and top - 15 < cy < bottom + 15:
            ys.append((cy, v))
    fx, fy = _robust_line(xs), _robust_line(ys)
    if fx is None or fy is None:
        return None
    text = " ".join(words)
    kind = "absorbance" if "absorb" in text else "transmittance"
    return {"x": fx, "y": fy, "y_kind": kind}


def digitize_image(data: bytes, name: str = "graph", x_left: float = 4000.0,
                   x_right: float = 400.0, y_bottom: float = 0.0,
                   y_top: float = 100.0, auto_axes: bool = True) -> Spectrum:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(img).astype(float)
    top, bottom, left, right = find_frame(rgb.mean(axis=2) < 110)
    axes = read_axes(rgb, (top, bottom, left, right)) if auto_axes else None
    m = 2
    sub = rgb[top + m:bottom - m + 1, left + m:right - m + 1]
    if sub.size == 0:
        raise ValueError("Could not find the plot area in the image.")
    mask, how = curve_mask(sub)
    ih, iw = mask.shape
    ys = np.full(iw, np.nan)
    prev = None
    for j in range(iw):
        rows = np.where(mask[:, j])[0]
        if not len(rows):
            continue
        splits = np.where(np.diff(rows) > 2)[0] + 1
        runs = np.split(rows, splits)
        if prev is None:
            run = max(runs, key=len)
        else:
            run = min(runs, key=lambda r: min(abs(r[0] - prev), abs(r[-1] - prev)))
        ys[j] = run.max()                     # deepest point = full peak depth
        prev = (run.min() + run.max()) / 2
    ok = ~np.isnan(ys)
    if ok.mean() < 0.5:
        raise ValueError("Could not trace a continuous curve in the image.")
    ys = np.interp(np.arange(iw), np.where(ok)[0], ys[ok])
    ys = median_filter(ys, size=3)
    px = np.arange(iw) + left + m
    py = ys + top + m
    kind = PCT_T
    if axes:
        (ax_, bx, _), (ay, by, _) = axes["x"], axes["y"]
        x, y = ax_ * px + bx, ay * py + by
        x_left, x_right = ax_ * left + bx, ax_ * right + bx
        y_top, y_bottom = ay * top + by, ay * bottom + by
        src = "read from the tick labels (OCR)"
        if axes["y_kind"] == "absorbance":
            from .io import ABS
            kind = ABS
    else:
        x = x_left + (px - left) / (right - left) * (x_right - x_left)
        y = y_top + (py - top) / (bottom - top) * (y_bottom - y_top)
        src = "entered/default values"
    order = np.argsort(x)
    x, y = x[order], y[order]
    if kind == PCT_T:
        y = np.clip(y, 0.01, 100)
    unit = "%T" if kind == PCT_T else "A"
    notes = [f"Digitised from image {img.width}x{img.height} px using {how}; plot frame "
             f"x {left}-{right}, y {top}-{bottom}. Axes {src}: {x_left:.0f} -> {x_right:.0f} cm-1, "
             f"{y_bottom:.4g} - {y_top:.4g} {unit}.",
             "Values read from a picture are approximate. For best results export the "
             "data from the instrument software (OPUS: File > Save As > Data Point Table / CSV)."]
    return Spectrum(x=x, absorbance=to_absorbance(y, kind), raw_y=y, y_kind=kind,
                    name=name, header={"frame": (top, bottom, left, right),
                                       "axes_auto": bool(axes)}, notes=notes)
