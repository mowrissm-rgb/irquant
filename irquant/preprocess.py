"""Put every spectrum on one wavenumber grid, remove the baseline, normalise."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Analysis grid: 2 cm-1 steps from 700 to 3700 cm-1.
GRID = np.arange(700.0, 3700.0 + 1e-9, 2.0)

# Regions used for matching and unmixing. Left out:
#  * 1850-2700 cm-1: almost no drug/excipient bands, but atmospheric CO2
#    (~2350 cm-1) and ATR-diamond artefacts that differ between instruments;
#  * 2800-3000, 1450-1475, 1365-1385 cm-1: the bands of Nujol (mineral oil),
#    because several demo references were recorded as Nujol mulls.
REGIONS = [(700.0, 1365.0), (1385.0, 1450.0), (1475.0, 1850.0),
           (2700.0, 2800.0), (3000.0, 3700.0)]
EXCLUDED_TEXT = ("1365-1385, 1450-1475, 1850-2700 and 2800-3000 cm-1 "
                 "(atmospheric CO2, ATR artefacts, mull-oil bands)")
MASK = np.zeros_like(GRID, dtype=bool)
for lo, hi in REGIONS:
    MASK |= (GRID >= lo) & (GRID <= hi)


def resample(x: np.ndarray, y: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Linear interpolation; points outside the measured range become NaN."""
    out = np.interp(grid, x, y)
    out[(grid < x.min()) | (grid > x.max())] = np.nan
    return out


def als_baseline(y: np.ndarray, lam: float = 1e6, p: float = 0.01, n_iter: int = 10) -> np.ndarray:
    """Asymmetric least-squares baseline (Eilers & Boelens, 2005)."""
    n = len(y)
    d = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    dd = lam * d.dot(d.T)
    w = np.ones(n)
    z = y
    for _ in range(n_iter):
        wm = sparse.spdiags(w, 0, n, n)
        z = spsolve(sparse.csc_matrix(wm + dd), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def rubberband_baseline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Lower convex hull of the spectrum ("rubber-band" baseline).

    The same idea as the rubber-band correction in instrument software: a
    band stretched under the spectrum touches it only at the minima, so broad
    real bands (e.g. hydrogen-bonded O-H) are kept, unlike flexible smoothers.
    """
    hull = []
    for i in range(len(x)):
        while len(hull) >= 2:
            i0, i1 = hull[-2], hull[-1]
            cross = (x[i1] - x[i0]) * (y[i] - y[i0]) - (y[i1] - y[i0]) * (x[i] - x[i0])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


def atr_correct(x: np.ndarray, absorbance: np.ndarray) -> np.ndarray:
    """Convert an ATR spectrum to transmission-like band ratios.

    In ATR the evanescent wave penetrates d_p = lambda / (2 pi n1 sqrt(sin^2 theta
    - (n2/n1)^2)) into the sample, so d_p is proportional to the wavelength,
    i.e. to 1/wavenumber: low-wavenumber bands look too strong. Multiplying
    by wavenumber / 1000 cm-1 removes that dependence (the simple "ATR
    correction" of instrument software; band positions are unchanged)."""
    return absorbance * (np.asarray(x, float) / 1000.0)


def prepare(x: np.ndarray, absorbance: np.ndarray) -> dict:
    """Resample -> fill gaps -> baseline-correct -> area-normalise.

    Returns a dict with the corrected spectrum on GRID, the baseline, the
    integrated area used for normalisation and the normalised spectrum.
    """
    a = resample(x, absorbance)
    missing = np.isnan(a)
    coverage = 1.0 - missing[MASK].mean()
    if missing.any():
        a[missing] = np.interp(GRID[missing], GRID[~missing], a[~missing])
    base = rubberband_baseline(GRID, a)
    corr = np.clip(a - base, 0.0, None)
    corr[missing] = 0.0
    area = float(np.trapezoid(corr[MASK], GRID[MASK])) if hasattr(np, "trapezoid") \
        else float(np.trapz(corr[MASK], GRID[MASK]))
    if area <= 0:
        raise ValueError("The spectrum has no absorption bands after baseline correction.")
    return {"grid": GRID, "raw": a, "baseline": base, "corrected": corr,
            "area": area, "norm": corr / area, "coverage": coverage,
            "missing": missing}
