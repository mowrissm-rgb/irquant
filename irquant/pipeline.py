"""End-to-end analysis: spectrum in, structured result out."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import hooke
from .io import Spectrum
from .library import Reference, load_library
from .preprocess import GRID, prepare
from .quantify import CLSResult, band_area, cls_unmix, library_match, marker_band


@dataclass
class Analysis:
    spectrum: Spectrum
    prep: dict
    hits: list
    cls: CLSResult
    main: Reference
    peaks: list
    marker: dict | None
    marker_sample_area: float | None
    marker_ref_area: float | None
    warnings: list = field(default_factory=list)


def analyse(spectrum: Spectrum, refs: tuple[Reference, ...] | None = None) -> Analysis:
    refs = refs or load_library()
    prep = prepare(spectrum.x, spectrum.absorbance)
    warnings = []
    if prep["coverage"] < 0.85:
        warnings.append(
            f"The spectrum covers only {100*prep['coverage']:.0f} % of the analysed "
            "range (700-1850 and 2700-3700 cm-1); missing parts were interpolated.")

    hits = library_match(prep["norm"], refs)
    cls = cls_unmix(prep["norm"], refs)

    apis = [r for r in cls.refs if r.is_api]
    main = apis[0] if apis else cls.refs[0]
    if not apis:
        warnings.append("No active ingredient from the library was detected; the "
                        "sample may contain a drug that is not in the library yet.")
    if cls.r2 < 0.90:
        warnings.append(
            f"The library components explain only {100*cls.r2:.0f} % of the spectrum "
            "(R^2 < 0.90). The sample probably contains something that is not in the "
            "library, or was measured very differently; treat the percentages with caution.")
    if hits[0]["ref"].id != main.id and hits[0]["r"] > 0.95 and len(cls.refs) == 1:
        warnings.append("Direct library match and unmixing disagree on the main compound.")

    peaks = hooke.pick_peaks(GRID, prep["corrected"])
    smiles = []
    for r in cls.refs:
        s = r.smiles or hooke.PROXY_SMILES.get(r.id)
        if s:
            smiles.append(s)
    peaks = hooke.assign(peaks, hooke.allowed_groups(smiles))

    marker = ms = mr = None
    if main.is_api:
        others = [r for r in cls.refs if r.id != main.id]
        marker = marker_band(main, others)
        ms = band_area(prep["norm"], marker["lo"], marker["hi"])
        mr = band_area(main.prep["norm"], marker["lo"], marker["hi"])

    return Analysis(spectrum=spectrum, prep=prep, hits=hits, cls=cls, main=main,
                    peaks=peaks, marker=marker, marker_sample_area=ms,
                    marker_ref_area=mr, warnings=warnings)


def simulate_mixture(components: dict[str, float], noise: float = 0.002,
                     seed: int = 0, as_percent_t: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Make a test spectrum from library references mixed by mass fraction.

    Used for the demo examples and the tests. Mixing follows the same
    Beer-Lambert additivity the CLS model assumes, so it checks the
    arithmetic and the software, not the chemistry of real tablets.
    """
    refs = {r.id: r for r in load_library()}
    total = sum(components.values())
    a = sum((w / total) * refs[k].prep["norm"] for k, w in components.items())
    a = a / a.max() * 0.9 + 0.05                       # realistic absorbance scale
    a = a + 0.03 * (GRID - GRID.min()) / np.ptp(GRID)  # sloping baseline
    rng = np.random.default_rng(seed)
    a = a + rng.normal(0, noise, a.size)
    if as_percent_t:
        return GRID.copy(), 100.0 * 10 ** (-a)
    return GRID.copy(), a
