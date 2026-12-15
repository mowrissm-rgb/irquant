"""Identification (library match) and quantitative estimation (CLS unmixing).

Model (Classical Least Squares, a direct use of Beer-Lambert additivity):

    A_sample(nu) = sum_i  c_i * A_i(nu)  +  e(nu)

A_i are the area-normalised pure-component reference spectra, c_i >= 0 are
solved by non-negative least squares over the analysis regions, and

    % component i = c_i / sum_j c_j * 100

Assumption stated in every report: equal integrated absorptivity per unit
mass for all components. It is exact only when the references are recorded
at a fixed loading on the same instrument as the sample (the in-house
library planned after this demo); with the online demo library it is an
approximation, so results are labelled semi-quantitative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .library import Reference
from .preprocess import GRID, MASK

MIN_FRACTION = 0.02       # components below 2 % are dropped and the fit redone


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a[MASK] - a[MASK].mean()
    b = b[MASK] - b[MASK].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def library_match(sample_norm: np.ndarray, refs: tuple[Reference, ...]) -> list[dict]:
    hits = [{"ref": r, "r": pearson(sample_norm, r.prep["norm"])} for r in refs]
    for h in hits:
        h["hqi"] = 100.0 * max(h["r"], 0.0) ** 2     # hit-quality index, 0-100
    return sorted(hits, key=lambda h: -h["r"])


@dataclass
class CLSResult:
    refs: list
    coef: np.ndarray            # c_i (sum ~ 1 if the sample is fully explained)
    se: np.ndarray              # standard errors of c_i
    fractions: np.ndarray       # % of each component
    fraction_se: np.ndarray     # % uncertainty (fit-based lower bound)
    fitted: np.ndarray          # sum c_i A_i on GRID
    residual: np.ndarray
    r2: float
    rmse: float
    dropped: list


def cls_unmix(sample_norm: np.ndarray, refs: tuple[Reference, ...]) -> CLSResult:
    active = list(refs)
    dropped = []
    y = sample_norm[MASK]
    while True:
        X = np.column_stack([r.prep["norm"][MASK] for r in active])
        c, _ = nnls(X, y)
        total = c.sum()
        frac = c / total if total > 0 else c
        weak = [i for i, f in enumerate(frac) if f < MIN_FRACTION]
        if not weak or len(active) == 1:
            break
        dropped += [active[i] for i in weak]
        active = [r for i, r in enumerate(active) if i not in weak]
    X = np.column_stack([r.prep["norm"][MASK] for r in active])
    c, _ = nnls(X, y)
    fit_m = X @ c
    res = y - fit_m
    n, p = X.shape
    sigma2 = float(res @ res) / max(n - p, 1)
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov = np.zeros((p, p))
        se = np.full(p, np.nan)
    total = c.sum()
    frac = 100.0 * c / total
    # propagate to fractions: d(f_i)/d(c_j) = (delta_ij*S - c_i)/S^2
    J = (np.eye(p) * total - c[:, None]) / total ** 2
    frac_se = 100.0 * np.sqrt(np.clip(np.diag(J @ cov @ J.T), 0, None))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(res @ res) / ss_tot if ss_tot > 0 else 0.0
    fitted = np.column_stack([r.prep["norm"] for r in active]) @ c
    order = np.argsort(-frac)
    return CLSResult(refs=[active[i] for i in order], coef=c[order], se=se[order],
                     fractions=frac[order], fraction_se=frac_se[order],
                     fitted=fitted, residual=sample_norm - fitted, r2=r2,
                     rmse=float(np.sqrt((res ** 2).mean())), dropped=dropped)


def marker_band(api: Reference, others: list[Reference], half_width: float = 12.0) -> dict:
    """Pick the API band least overlapped by the other components."""
    a = api.prep["norm"]
    o = np.max(np.column_stack([r.prep["norm"] for r in others]), axis=1) if others \
        else np.zeros_like(a)
    score = np.where(MASK, a - 1.5 * o, -np.inf)
    # only consider reasonably strong API bands
    score[a < 0.4 * a[MASK].max()] = -np.inf
    i = int(np.argmax(score))
    if not np.isfinite(score[i]):
        i = int(np.argmax(np.where(MASK, a, -np.inf)))
    centre = float(GRID[i])
    return {"centre": centre, "lo": centre - half_width, "hi": centre + half_width,
            "interference": float(o[i] / a[i]) if a[i] > 0 else np.nan}


def band_area(spec_norm: np.ndarray, lo: float, hi: float) -> float:
    sel = (GRID >= lo) & (GRID <= hi)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(spec_norm[sel], GRID[sel]))
