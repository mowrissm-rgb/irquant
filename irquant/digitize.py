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


def _runs(mask_col: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(np.append(mask_col, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def find_frame(dark: np.ndarray) -> tuple[int, int, int, int]:
    """Plot frame from long vertical lines. With several stacked panels the
    first (top) panel is used."""
    h, w = dark.shape
    min_len = int(0.2 * h)
    cols = [(j, _runs(dark[:, j], min_len)) for j in range(w)]
    cols = [(j, r) for j, r in cols if r]
    if len(cols) >= 2:
        (jl, rl), (jr, rr) = cols[0], cols[-1]
        if jr - jl > 0.3 * w:
            best = None
            for a1, b1 in rl:
                for a2, b2 in rr:
                    top, bottom = max(a1, a2), min(b1, b2)
                    if bottom - top > min_len and (best is None or top < best[0]):
                        best = (top, bottom)
            if best:
                return int(best[0]), int(best[1]), int(jl), int(jr)
    cols = [(j, a, b) for j, r in cols for a, b in r[:1]]
    if cols:   # only a left axis: frame runs to the right edge of the ink
        j, a, b = cols[0]
        right = int(np.where(dark[a:b].any(axis=0))[0].max())
        return int(a), int(b), int(j), right
    return 0, h - 1, 0, w - 1


def curve_mask(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """Pixels that belong to the spectrum line."""
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = mx - mn
    coloured = sat > 90
    if coloured.sum() > 0.002 * coloured.size:
        # dominant hue of the strongly coloured pixels; then accept every pixel
        # of that hue, including the paler anti-aliased edges of the line
        hue = _hue(rgb)
        hist, edges = np.histogram(hue[coloured], bins=36, range=(0, 360))
        h0 = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
        dh = np.abs((hue - h0 + 180) % 360 - 180)
        mask = (dh < 25) & (sat > 40)
        return mask, f"curve hue {h0:.0f} deg"
    return rgb.mean(axis=2) < 110, "dark pixels"


def _hue(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    d = np.where(mx - mn == 0, 1, mx - mn)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60.0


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
    xs, xs_um, ys, words = [], [], [], []
    for box, txt, conf in res:
        b = np.asarray(box, float)
        cx, cy = b[:, 0].mean(), b[:, 1].mean()
        words.append(txt.lower())
        v = _num(txt)
        if v is None or conf < 0.6:
            continue
        if bottom < cy < bottom + 45 and left - 30 < cx < right + 30:
            if 300 <= v <= 8000:
                xs.append((cx, v))
            elif 1 <= v <= 30:
                xs_um.append((cx, v))       # wavelength axis in micrometres
        elif b[:, 0].max() < left + 5 and left - 90 < b[:, 0].max() and top - 15 < cy < bottom + 15:
            ys.append((cy, v))
    text = " ".join(words)
    x_unit = "cm-1"
    if ("micromet" in text or "µm" in text or "wavelength" in text or len(xs_um) > len(xs)) \
            and len(xs_um) >= 2:
        xs, x_unit = xs_um, "um"
    fx, fy = _robust_line(xs), _robust_line(ys)
    if fx is None or fy is None:
        return None
    if "absorb" in text:
        kind = "absorbance"
    elif "reflect" in text:
        kind = "reflectance"
    else:
        kind = "transmittance"
    return {"x": fx, "y": fy, "y_kind": kind, "x_unit": x_unit}


def digitize_image(data: bytes, name: str = "graph", x_left: float = 4000.0,
                   x_right: float = 400.0, y_bottom: float = 0.0,
                   y_top: float = 100.0, auto_axes: bool = True) -> Spectrum:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(img).astype(float)
    top, bottom, left, right = find_frame(rgb.mean(axis=2) < 180)
    axes = read_axes(rgb, (top, bottom, left, right)) if auto_axes else None
    m = 2
    sub = rgb[top + m:bottom - m + 1, left + m:right - m + 1]
    if sub.size == 0:
        raise ValueError("Could not find the plot area in the image.")
    mask, how = curve_mask(sub)
    ih, iw = mask.shape
    ys = np.full(iw, np.nan)
    ys_top = np.full(iw, np.nan)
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
        ys[j] = run.max()                     # lowest point = full depth of a %T band
        ys_top[j] = run.min()                 # highest point = full height of an A band
        prev = (run.min() + run.max()) / 2
    ok = ~np.isnan(ys)
    if ok.mean() < 0.5:
        raise ValueError("Could not trace a continuous curve in the image.")
    if axes and axes["y_kind"] == "absorbance":
        ys = ys_top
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
        if axes.get("x_unit") == "um":
            # wavelength axis: convert micrometres to wavenumbers, 10000 / lambda
            x = 1e4 / np.clip(x, 0.5, None)
            x_left, x_right = 1e4 / max(x_left, 0.5), 1e4 / max(x_right, 0.5)
            src = "read from the tick labels (OCR; wavelength axis in micrometres, " \
                  "converted with wavenumber = 10000 / wavelength)"
        from .io import ABS, FRAC_T, REFL
        ymax_axis = max(y_top, y_bottom)
        if axes["y_kind"] == "absorbance":
            kind = ABS
        elif axes["y_kind"] == "reflectance":
            kind = REFL if ymax_axis <= 1.5 else PCT_T
            if kind == REFL:
                y = np.clip(y, 1e-3, None)
        elif ymax_axis <= 1.5:
            kind = FRAC_T              # transmittance drawn as a 0-1 fraction
    else:
        x = x_left + (px - left) / (right - left) * (x_right - x_left)
        y = y_top + (py - top) / (bottom - top) * (y_bottom - y_top)
        src = "entered/default values"
    order = np.argsort(x)
    x, y = x[order], y[order]
    if kind == PCT_T:
        y = np.clip(y, 0.01, 100)
    elif kind in ("fraction_transmittance", "reflectance"):
        y = np.clip(y, 1e-4, 1.0)
    unit = {"percent_transmittance": "%T", "fraction_transmittance": "T",
            "reflectance": "R"}.get(kind, "A")
    notes = [f"Digitised from image {img.width}x{img.height} px using {how}; plot frame "
             f"x {left}-{right}, y {top}-{bottom}. Axes {src}: {x_left:.0f} -> {x_right:.0f} cm-1, "
             f"{y_bottom:.4g} - {y_top:.4g} {unit}.",
             "Values read from a picture are approximate. For best results export the "
             "data from the instrument software (OPUS: File > Save As > Data Point Table / CSV)."]
    return Spectrum(x=x, absorbance=to_absorbance(y, kind), raw_y=y, y_kind=kind,
                    name=name, header={"frame": (top, bottom, left, right),
                                       "axes_auto": bool(axes)}, notes=notes)
