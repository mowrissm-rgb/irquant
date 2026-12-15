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


# Fingerprint region: the bands that make each compound unique. The broad
# O-H / N-H region above 2700 cm-1 changes with moisture (wet KBr) and sample
# preparation, so it gets less weight in the match.
FINGERPRINT = MASK & (GRID < 1850.0)
W_FINGERPRINT = 0.7
LOW_QUALITY_PENALTY = 0.1   # subtracted from r when ranking reflectance references


def _pearson_on(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Match score r: 70 % fingerprint correlation + 30 % whole-range correlation."""
    return W_FINGERPRINT * _pearson_on(a, b, FINGERPRINT) + \
        (1 - W_FINGERPRINT) * _pearson_on(a, b, MASK)


def library_match(sample_norm: np.ndarray, refs: tuple[Reference, ...]) -> list[dict]:
    hits = []
    for r in refs:
        r_fp = _pearson_on(sample_norm, r.prep["norm"], FINGERPRINT)
        r_all = _pearson_on(sample_norm, r.prep["norm"], MASK)
        hits.append({"ref": r, "r_fp": r_fp, "r_all": r_all,
                     "r": W_FINGERPRINT * r_fp + (1 - W_FINGERPRINT) * r_all})
    for h in hits:
        h["hqi"] = 100.0 * max(h["r"], 0.0) ** 2     # hit-quality index, 0-100
    # Distorted diffuse-reflectance references are less trusted: when a good
    # transmission/ATR reference scores nearly as well, it is ranked first.
    def key(h):
        return h["r"] - (LOW_QUALITY_PENALTY if h["ref"].low_quality else 0)
    # One line per compound: the compound is represented by whichever of its
    # spectra (e.g. NIST KBr or SWGDRUG ATR) matches the sample best.
    best: dict[str, dict] = {}
    for h in hits:
        c = h["ref"].compound
        if c not in best or key(h) > key(best[c]):
            best[c] = h
    return sorted(best.values(), key=lambda h: -key(h))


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


def _by_compound(active: list, values: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for r, v in zip(active, values):
        out[r.compound] = out.get(r.compound, 0.0) + float(v)
    return out


def cls_unmix(sample_norm: np.ndarray, refs: tuple[Reference, ...]) -> CLSResult:
    """NNLS unmixing. A compound may have several reference spectra (NIST KBr,
    SWGDRUG ATR); all enter the fit and their shares are added per compound."""
    active = list(refs)
    dropped = []
    y = sample_norm[MASK]
    while True:
        X = np.column_stack([r.prep["norm"][MASK] for r in active])
        c, _ = nnls(X, y)
        total = c.sum()
        share = _by_compound(active, c / total if total > 0 else c)
        weak = {k for k, f in share.items() if f < MIN_FRACTION}
        if not weak or len(share) == 1:
            break
        dropped += [r for r in active if r.compound in weak]
        active = [r for r in active if r.compound not in weak]
    X = np.column_stack([r.prep["norm"][MASK] for r in active])
    c, _ = nnls(X, y)
    keep = c > 0
    if keep.any() and not keep.all():           # spectra NNLS set to zero
        active = [r for r, k in zip(active, keep) if k]
        X, c = X[:, keep], c[keep]
    fit_m = X @ c
    res = y - fit_m
    n, p = X.shape
    sigma2 = float(res @ res) / max(n - p, 1)
    try:
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se_spec = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov = np.zeros((p, p))
        se_spec = np.full(p, np.nan)
    total = c.sum()
    # propagate to fractions: d(f_i)/d(c_j) = (delta_ij*S - c_i)/S^2
    J = (np.eye(p) * total - c[:, None]) / total ** 2
    cov_f = J @ cov @ J.T
    # aggregate spectra -> compounds
    names = list(dict.fromkeys(r.compound for r in active))
    G = np.array([[1.0 if r.compound == k else 0.0 for r in active] for k in names])
    coef = G @ c
    frac = 100.0 * coef / total
    frac_se = 100.0 * np.sqrt(np.clip(np.diag(G @ cov_f @ G.T), 0, None))
    se = np.sqrt(np.clip(np.diag(G @ cov @ G.T), 0, None)) if np.isfinite(se_spec).all() \
        else np.full(len(names), np.nan)
    # each compound is shown by its spectrum with the largest coefficient
    rep = [max((i for i, r in enumerate(active) if r.compound == k), key=lambda i: c[i])
           for k in names]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(res @ res) / ss_tot if ss_tot > 0 else 0.0
    fitted = np.column_stack([r.prep["norm"] for r in active]) @ c
    order = np.argsort(-frac)
    return CLSResult(refs=[active[rep[i]] for i in order], coef=coef[order], se=se[order],
                     fractions=frac[order], fraction_se=frac_se[order],
                     fitted=fitted, residual=sample_norm - fitted, r2=r2,
                     rmse=float(np.sqrt((res ** 2).mean())), dropped=dropped)


MIN_R2_GAIN = 0.004   # a component must improve the fit by at least this much


def cls_prune(sample_norm: np.ndarray, refs: tuple[Reference, ...], fit: CLSResult,
              keep: str | None = None) -> CLSResult:
    """Backward elimination: remove, one at a time, the compound whose removal
    lowers R^2 least, while that loss is below MIN_R2_GAIN; then refit.

    With a large library, least squares spreads the noise of a traced picture
    over many small "components" (a pure caffeine picture came out as 79 %
    caffeine + six compounds at 3-6 %). Components that do not measurably
    improve the fit are not evidence of a real ingredient. `keep` (the
    identified compound) is never removed."""
    c = fit
    while True:
        comps = list(dict.fromkeys(r.compound for r in c.refs))
        if len(comps) <= 1:
            return c
        trials = []
        for k in comps:
            if k == keep:
                continue
            rest = tuple(r for r in refs if r.compound in comps and r.compound != k)
            c2 = cls_unmix(sample_norm, rest)
            trials.append((c.r2 - c2.r2, c2))
        if not trials:
            return c
        loss, c2 = min(trials, key=lambda t: t[0])
        if loss >= MIN_R2_GAIN:
            return c
        c = c2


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
