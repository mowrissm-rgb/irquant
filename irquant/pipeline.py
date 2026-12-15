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
    verdict: str = "identified"       # identified | possible | none
    quantified: bool = True
    main_hqi: float = 0.0


# Decision rules (reported in every report):
#   identity: the best library match (r = 0.7 r_fingerprint + 0.3 r_all, HQI = 100 r^2)
#   identified: HQI >= 70, or HQI >= 40 with CLS R^2 >= 0.95
#   possible:   HQI >= 40, or HQI >= 25 with R^2 >= 0.90 - shown, but to be verified
#   none:       otherwise - the compound is not in the library; no structure
#               and no percentage are reported
#   a percentage is reported only when the verdict is not "none" and R^2 >= 0.95
#   diffuse-reflectance references can give at most "possible"
HQI_ID, HQI_POSSIBLE = 70.0, 40.0
R2_ID, R2_POSSIBLE, R2_SUPPORT = 0.95, 0.80, 0.90
# A percentage needs the library to explain the spectrum almost fully: a pure
# compound measured in another laboratory fits only to R^2 ~ 0.90 and would
# otherwise be given a misleading purity (e.g. 80 % for pure benzocaine).
R2_QUANT = 0.95


def analyse(spectrum: Spectrum, refs: tuple[Reference, ...] | None = None) -> Analysis:
    refs = refs or load_library()
    prep = prepare(spectrum.x, spectrum.absorbance)
    warnings = []
    if prep["coverage"] < 0.85:
        warnings.append(
            f"The spectrum covers only {100*prep['coverage']:.0f} % of the analysed "
            "range (700-1850 and 2700-3700 cm-1); missing parts were interpolated.")

    hits = library_match(prep["norm"], refs)
    # Composition: unmixing over the whole library (Beer-Lambert additivity).
    cls = cls_unmix(prep["norm"], refs)

    # Identity comes from the library match; the unmixing gives the composition.
    top = hits[0]["ref"]
    main = top
    if not top.is_api:
        share = dict(zip((r.id for r in cls.refs), cls.fractions))
        apis = [h for h in hits
                if h["ref"].is_api and share.get(h["ref"].id, 0) >= 10
                and h["hqi"] >= HQI_POSSIBLE and h["hqi"] >= 0.75 * hits[0]["hqi"]]
        if apis:
            main = apis[0]["ref"]          # a tablet: report its drug, not the diluent
    main_hqi = next(h["hqi"] for h in hits if h["ref"].id == main.id)
    if main.id not in [r.id for r in cls.refs]:
        # the matched compound must be part of the composition it is reported in
        cls = cls_unmix(prep["norm"], (main,) + tuple(cls.refs))
    apis = [r for r in cls.refs if r.is_api]
    r2 = cls.r2
    if main_hqi >= HQI_ID or (r2 >= R2_ID and main_hqi >= HQI_POSSIBLE):
        verdict = "identified"
    elif main_hqi >= HQI_POSSIBLE or (r2 >= R2_SUPPORT and main_hqi >= 25):
        verdict = "possible"
    else:
        verdict = "none"
    if verdict == "identified" and main.low_quality:
        verdict = "possible"
        warnings.append(
            f"The {main.name} reference is a diffuse-reflectance spectrum (the only solid "
            "spectrum NIST has); its bands are distorted compared with KBr / ATR spectra, "
            "so it can suggest but not confirm the identity.")
    quantified = verdict != "none" and r2 >= R2_QUANT

    if verdict == "none":
        warnings.append(
            f"No compound in the library matches this spectrum (best match "
            f"{hits[0]['ref'].name}, HQI {hits[0]['hqi']:.1f} / 100; library fit "
            f"R^2 = {r2:.2f}). The compound is probably not in the library yet. "
            "Functional groups are still listed from the peak positions.")
    else:
        if not apis:
            warnings.append("No active ingredient from the library was detected; the "
                            "sample may contain a drug that is not in the library yet.")
        if verdict == "possible":
            warnings.append(
                f"Only a possible match: {main.name} (HQI {main_hqi:.1f}, R^2 {r2:.2f}). "
                "Confirm with a reference spectrum measured on the same instrument.")
        if not quantified:
            warnings.append(
                f"Quantity not reported: the library explains only {100*max(r2, 0):.0f} % "
                f"of the spectrum (R^2 < {R2_QUANT:.2f}). The sample may contain something that is "
                "not in the library, or was measured very differently.")

    peak_abs = float(np.max(prep["corrected"]))
    if peak_abs < 0.02:
        warnings.append(
            f"Very weak spectrum: the strongest band has absorbance {peak_abs:.4f} "
            f"(only about {100*(1-10**-peak_abs):.1f} %T deep). A good solid spectrum has "
            "bands of 0.2-1.5 absorbance (20-60 %T). Use more sample / better ATR contact "
            "or a KBr disc and record again.")

    peaks = hooke.pick_peaks(GRID, prep["corrected"])
    allowed = None
    if verdict != "none":
        smiles = []
        for r in cls.refs:
            s = r.smiles or hooke.PROXY_SMILES.get(r.id)
            if s:
                smiles.append(s)
        allowed = hooke.allowed_groups(smiles)
    peaks = hooke.assign(peaks, allowed)

    marker = ms = mr = None
    if main.is_api and quantified:
        others = [r for r in cls.refs if r.id != main.id]
        marker = marker_band(main, others)
        ms = band_area(prep["norm"], marker["lo"], marker["hi"])
        mr = band_area(main.prep["norm"], marker["lo"], marker["hi"])

    return Analysis(spectrum=spectrum, prep=prep, hits=hits, cls=cls, main=main,
                    peaks=peaks, marker=marker, marker_sample_area=ms,
                    marker_ref_area=mr, warnings=warnings, verdict=verdict,
                    quantified=quantified, main_hqi=main_hqi)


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
