"""Turn an Analysis into a lab-notebook style report.

The report is a list of blocks (heading, text, calc, table, image, note,
result). The Streamlit app renders the blocks on screen and ``to_html``
writes the same blocks to a stand-alone HTML file for download/printing.
"""
from __future__ import annotations

import base64
import html
import io
import math
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import __version__, hooke  # noqa: E402
from .io import ABS, FRAC_T, PCT_T, REFL  # noqa: E402
from .pipeline import R2_QUANT, Analysis  # noqa: E402
from .preprocess import EXCLUDED_TEXT, GRID, MASK  # noqa: E402


def B(kind, content, **kw):
    return {"kind": kind, "content": content, **kw}


# ---------------------------------------------------------------- figures
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def fig_spectrum(an: Analysis) -> bytes:
    s = an.spectrum
    fig, ax = plt.subplots(figsize=(9, 3.4))
    if s.y_kind in (PCT_T, FRAC_T):
        ax.plot(s.x, s.raw_y, color="#1f3b73", lw=1)
        ax.set_ylabel("% Transmittance" if s.y_kind == PCT_T else "Transmittance")
    else:
        ax.plot(s.x, s.absorbance, color="#1f3b73", lw=1)
        ax.set_ylabel("Absorbance")
    for p in an.peaks:
        y = np.interp(p["wavenumber"], s.x, s.raw_y if s.y_kind in (PCT_T, FRAC_T) else s.absorbance)
        ax.annotate(f"{p['wavenumber']:.0f}", (p["wavenumber"], y), fontsize=7,
                    rotation=90, ha="center",
                    va="top" if s.y_kind in (PCT_T, FRAC_T) else "bottom",
                    xytext=(0, -4 if s.y_kind in (PCT_T, FRAC_T) else 4),
                    textcoords="offset points", color="#b03a2e")
    ax.set_xlim(max(s.x.max(), 4000), min(s.x.min(), 400))
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_title("Uploaded IR spectrum with picked peaks", fontsize=10)
    ax.grid(alpha=0.25)
    return _png(fig)


def fig_fit(an: Analysis) -> bytes:
    c = an.cls
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    y = np.where(MASK, an.prep["norm"], np.nan)
    ax.plot(GRID, y, color="black", lw=1.2, label="Sample (baseline-corrected, normalised)")
    ax.plot(GRID, np.where(MASK, c.fitted, np.nan), color="#c0392b", lw=1, ls="--",
            label=f"CLS fit (R$^2$ = {c.r2:.3f})")
    colors = plt.cm.tab10.colors
    for i, (r, coef) in enumerate(zip(c.refs, c.coef)):
        ax.fill_between(GRID, 0, np.where(MASK, coef * r.prep["norm"], np.nan),
                        color=colors[i % 10], alpha=0.3, label=f"{r.name} contribution")
    ax.set_ylabel("Normalised absorbance")
    ax.legend(fontsize=7, loc="upper center", framealpha=0.9)
    ax2.plot(GRID, np.where(MASK, c.residual, np.nan), color="grey", lw=0.8)
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_ylabel("Residual")
    ax2.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax2.set_xlim(3700, 700)
    if an.marker:
        for a_ in (ax, ax2):
            a_.axvspan(an.marker["lo"], an.marker["hi"], color="gold", alpha=0.3)
    ax.set_title("Sample = sum of pure-component spectra (Classical Least Squares)", fontsize=10)
    return _png(fig)


def structure_png(smiles: str) -> bytes | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
    except ImportError:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    img = Draw.MolToImage(m, size=(320, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def mol_props(smiles: str) -> str:
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
    except ImportError:
        return ""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    return (f"Molecular formula {rdMolDescriptors.CalcMolFormula(m)}, "
            f"molar mass {Descriptors.MolWt(m):.2f} g/mol")


# ---------------------------------------------------------------- report
def build(an: Analysis) -> list[dict]:
    s, c, main = an.spectrum, an.cls, an.main
    blocks = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    blocks.append(B("title", "IR Quantitative Estimation Report"))
    blocks.append(B("text", f"Sample file: **{s.name}**  |  Generated {now}  |  IRQuant v{__version__}"))

    # ---------------- result first, like the final line of a lab record
    api_rows = [(r, f, e) for r, f, e in zip(c.refs, c.fractions, c.fraction_se)]
    main_f = next(f for r, f, _ in api_rows if r.compound == main.compound)
    main_e = next(e for r, _, e in api_rows if r.compound == main.compound)
    rest = [(r, f) for r, f, _ in api_rows if r.compound != main.compound]
    rest_txt = ", ".join(f"{r.name} {f:.1f} %" for r, f in rest)
    pm = "< 0.1" if main_e < 0.1 else f"{main_e:.1f}"
    res = f"**{main.name}: {main_f:.1f} % ± {pm} %** of the sample (w/w, semi-quantitative)"
    if rest:
        res += f"<br>Other components: {100 - main_f:.1f} %  ({rest_txt})"
    summary = {
        "main": main.name, "pct": main_f, "pm": pm, "role": main.role,
        "hqi": next(h["hqi"] for h in an.hits if h["ref"].compound == main.compound),
        "r2": c.r2,
        "components": [(r.name, r.role, f) for r, f, _ in api_rows],
        "reliable": c.r2 >= R2_QUANT,
        "verdict": an.verdict,
        "alternatives": [r.name for r in an.alternatives],
        "quantified": an.quantified,
        "closest": [(h["ref"].name, h["hqi"]) for h in an.hits[:3]],
        "groups": sorted({g.label for p in an.peaks for g in p["groups"]}),
    }
    blocks.append(B("summary", summary))
    for w in an.warnings:
        blocks.append(B("warning", w))

    # ---------------- 1. observation: data and conversion
    blocks.append(B("h2", "1. Observation: spectrum and unit conversion"))
    blocks.append(B("image", fig_spectrum(an), caption="Figure 1. Uploaded spectrum."))
    kind_txt = {PCT_T: "% transmittance", FRAC_T: "transmittance (fraction)",
                ABS: "absorbance", REFL: "reflectance"}[s.y_kind]
    blocks.append(B("text",
        f"Data points: {len(s.x)}; range {s.x.min():.0f}–{s.x.max():.0f} cm⁻¹; "
        f"y-axis read as **{kind_txt}**. Quantitation needs absorbance because the "
        f"Beer–Lambert law, A = ε·b·c, is linear in absorbance, not in transmittance."))
    for n in s.notes:
        if n.startswith("Digitised"):
            blocks.append(B("text", "Read from a picture: " + n.split("; ", 1)[-1]
                            + " Values read from a picture are approximate."))
    if an.peaks:
        p0 = max(an.peaks, key=lambda p: p["absorbance"])
        yv = float(np.interp(p0["wavenumber"], s.x, s.raw_y))
        av = float(np.interp(p0["wavenumber"], s.x, s.absorbance))
        if s.y_kind == PCT_T:
            lines = ["Formula: A = 2 − log10(%T)",
                     f"At {p0['wavenumber']:.0f} cm⁻¹: %T = {yv:.2f}",
                     f"A = 2 − log10({yv:.2f}) = 2 − {math.log10(max(yv,1e-3)):.4f} = {av:.4f}"]
        elif s.y_kind == FRAC_T:
            lines = ["Formula: A = −log10(T)",
                     f"At {p0['wavenumber']:.0f} cm⁻¹: T = {yv:.4f}",
                     f"A = −log10({yv:.4f}) = {av:.4f}"]
        elif s.y_kind == REFL:
            lines = ["Formula: A = log10(1/R)", f"At {p0['wavenumber']:.0f} cm⁻¹: R = {yv:.4f}",
                     f"A = log10(1/{yv:.4f}) = {av:.4f}"]
        else:
            lines = [f"At {p0['wavenumber']:.0f} cm⁻¹: A = {av:.4f} (no conversion needed)"]
        lines.append("The same conversion is applied to every data point.")
        blocks.append(B("calc", lines, title="Worked conversion (strongest band)"))
    blocks.append(B("text",
        "Pre-processing: resampled to a 2 cm⁻¹ grid (700–3700 cm⁻¹); baseline removed by "
        "the rubber-band method (lower convex hull, as in instrument software); spectrum divided "
        "by its integrated area so that samples of different thickness or concentration can be "
        f"compared. Not used for matching and unmixing: {EXCLUDED_TEXT}."))
    if an.atr_corrected:
        blocks.append(B("calc", [
            "The spectrum matched the library better after the ATR correction, so it was",
            "treated as an ATR spectrum. In ATR the depth of penetration of the infrared",
            "beam is proportional to the wavelength (1/ν̄), so low-wavenumber bands look",
            "too strong; multiplying by ν̄ restores transmission-like band ratios:",
            "  A_corrected(ν̄) = A_ATR(ν̄) × ν̄ / 1000 cm⁻¹",
            "  e.g. at 1000 cm⁻¹ the factor is 1.000; at 3000 cm⁻¹ it is 3.000",
            "Band positions do not change. Library ATR spectra are compared in the same form."],
            title="ATR correction (applied)"))

    # ---------------- 2. identification
    blocks.append(B("h2", "2. Identification of the compound (library match)"))
    blocks.append(B("text",
        "Each library spectrum is compared with the sample by the Pearson correlation "
        "coefficient, over the fingerprint region 700–1850 cm⁻¹ (r_fp) and over the whole "
        "analysed range (r_all). The fingerprint gets 70 % of the weight because the broad "
        "O–H / N–H region changes with moisture and sample preparation: "
        "r = 0.7·r_fp + 0.3·r_all, and the hit-quality index is HQI = 100·r²."))
    top = an.hits[:5]
    blocks.append(B("table", pd.DataFrame({
        "Rank": range(1, len(top) + 1),
        "Reference compound": [h["ref"].name for h in top],
        "Role": [h["ref"].role for h in top],
        "r_fp": [f"{h['r_fp']:.3f}" for h in top],
        "r_all": [f"{h['r_all']:.3f}" for h in top],
        "r": [f"{h['r']:.3f}" for h in top],
        "HQI": [f"{h['hqi']:.1f}" for h in top]})))
    h0 = an.hits[0]
    blocks.append(B("calc", [
        f"Best match {h0['ref'].name.split(' (')[0]}:",
        f"  r   = 0.7 × r_fp + 0.3 × r_all = 0.7 × {h0['r_fp']:.3f} + 0.3 × {h0['r_all']:.3f}"
        f" = {h0['r']:.3f}",
        f"  HQI = 100 × r² = 100 × {h0['r']:.3f}² = {h0['hqi']:.1f}",
        "Decision rule:",
        "  identified  if HQI ≥ 70,  or HQI ≥ 40 with library fit R² ≥ 0.95",
        "  possible    if HQI ≥ 40,  or HQI ≥ 25 with R² ≥ 0.90   (to be verified)",
        "  not in library otherwise  (no structure or percentage is reported)",
        f"  a percentage is reported only if the library fit R² ≥ {R2_QUANT:.2f}",
        f"This sample: HQI({main.name.split(' (')[0]}) = {an.main_hqi:.1f};  R² = {c.r2:.3f}"
        f"  →  {dict(identified='identified', possible='possible match', none='not in library')[an.verdict]}"],
        title="Identification decision"))
    if an.verdict == "none":
        blocks.append(B("key", "Result: **no compound in the library matches this spectrum**. "
                        f"Closest: {an.hits[0]['ref'].name} (HQI {an.hits[0]['hqi']:.1f}), "
                        "which is not a match."))
    else:
        blocks.append(B("text",
            f"Unmixing (section 4) detects **{len(c.refs)}** component(s): "
            + ", ".join(r.name for r in c.refs) + f". Main compound: **{main.name}**."))
        word = "Identified" if an.verdict == "identified" else "Possible match (verify)"
        blocks.append(B("key", f"{word}: **{main.name}** ({main.role}), "
                        f"HQI {summary['hqi']:.1f}"
                        + (f"; with {', '.join(r.name for r in c.refs if r.compound != main.compound)}"
                           if len(c.refs) > 1 else "")))
    for r in (c.refs if an.verdict != "none" else []):
        if r.smiles:
            png = structure_png(r.smiles)
            if png:
                blocks.append(B("structure", png, caption=f"{r.name} — {r.role}. "
                                + mol_props(r.smiles) + f". SMILES: `{r.smiles}`"))
        else:
            blocks.append(B("text", f"**{r.name}** — {r.role}. {r.formula_text}"))

    # ---------------- 3. peaks + Hooke
    blocks.append(B("h2", "3. Functional groups from the peaks (Hooke's law)"))
    blocks.append(B("calc", [
        "ν̄ = (1 / 2πc) · √(k / μ)          μ = m₁·m₂ / (m₁ + m₂)",
        "ν̄ wavenumber (cm⁻¹); c = 2.9979×10¹⁰ cm/s; k bond force constant (N/m);",
        "μ reduced mass (kg); 1 amu = 1.6605×10⁻²⁷ kg"], title="Formula"))
    rows = []
    for p in an.peaks:
        g = p["groups"]
        rows.append({"Observed (cm⁻¹)": f"{p['wavenumber']:.0f}",
                     "Relative intensity": f"{p['relative']:.2f}",
                     ("Assignment (consistent with identified structure)" if an.verdict != "none"
                      else "Possible assignments (correlation table)"):
                         "; ".join(x.label for x in g) if g else "fingerprint / skeletal band",
                     "Predicted by Hooke (cm⁻¹)":
                         ", ".join(f"{hooke.hooke_wavenumber(x.k, hooke.reduced_mass(*x.atoms)):.0f}"
                                   for x in g if x.k) or "—"})
    blocks.append(B("table", pd.DataFrame(rows)))
    done = set()
    for p in an.peaks:
        for g in p["groups"]:
            if g.k and g.key not in done:
                done.add(g.key)
                blocks.append(B("calc", hooke.hooke_worked(g, p["wavenumber"]),
                                title=f"{g.label} — band at {p['wavenumber']:.0f} cm⁻¹ (k = {g.k:g} N/m)"))
    blocks.append(B("text",
        "Hooke's law treats a bond as an isolated spring, so it predicts the region of a band; "
        "the observed position also depends on conjugation, resonance and hydrogen bonding. "
        "Bending modes (amide II, C–H out-of-plane) are assigned from correlation tables."))

    # ---------------- 4. quantitative estimation
    blocks.append(B("h2", "4. Quantitative estimation"))
    if an.verdict == "none":
        blocks.append(B("key", "**Not performed**: quantitation needs a reference spectrum of "
                        "the compound, and this compound is not in the library."))
    _quant_blocks(blocks, an, main, main_f) if an.verdict != "none" else None

    # ---------------- 5. conclusion
    blocks.append(B("h2", "5. Result"))
    blocks.append(B("summary", summary))
    _tail_blocks(blocks, an)
    return blocks


def _quant_blocks(blocks, an, main, main_f):
    c = an.cls
    blocks.append(B("h3", "4a. Classical Least Squares (Beer–Lambert additivity)"))
    names = " + ".join(f"c{i+1}·A({r.name.split(' (')[0]})" for i, r in enumerate(c.refs))
    blocks.append(B("calc", [
        "Beer–Lambert: A = ε·b·c, and absorbances of components add:",
        "A_sample(ν̄) = Σ cᵢ·Aᵢ(ν̄) + e(ν̄)",
        f"A_sample = {names}",
        f"Solved by non-negative least squares over {int(MASK.sum())} spectral points."],
        title="Model"))
    blocks.append(B("table", pd.DataFrame({
        "Component": [r.name for r in c.refs],
        "Role": [r.role for r in c.refs],
        "Coefficient cᵢ": [f"{x:.4f}" for x in c.coef],
        "± SE": [f"{x:.4f}" for x in c.se],
        "Content (%)": [f"{x:.1f}" for x in c.fractions],
        "± (%)": ["< 0.1" if x < 0.1 else f"{x:.1f}" for x in c.fraction_se]})))
    S = c.coef.sum()
    lines = [f"Σcᵢ = " + " + ".join(f"{x:.4f}" for x in c.coef) + f" = {S:.4f}"]
    for r, x in zip(c.refs, c.coef):
        lines.append(f"% {r.name} = cᵢ/Σc × 100 = {x:.4f} / {S:.4f} × 100 = {100*x/S:.1f} %")
    lines.append(f"Goodness of fit: R² = {c.r2:.4f}  (1.000 = sample fully explained by the library)")
    lines.append(f"Closure Σcᵢ = {S:.3f} (≈1 when nothing is missing from the model)")
    blocks.append(B("calc", lines, title="Substitution"))
    if an.quantified:
        blocks.append(B("key", f"CLS result: **{main.name} = {main_f:.1f} %** w/w  "
                        f"(R² = {c.r2:.3f})"))
    else:
        blocks.append(B("key", f"CLS result **not reported**: fit R² = {c.r2:.3f} < {R2_QUANT:.2f}, "
                        "so the numbers above are not reliable."))
    if c.dropped:
        names = list(dict.fromkeys(r.name for r in c.dropped))
        shown = ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
        blocks.append(B("text", "Tested and rejected (< 2 %): " + shown + "."))
    blocks.append(B("text",
        "Each remaining component was kept only if it improves the fit by ΔR² ≥ 0.004 "
        "(backward elimination). Otherwise least squares spreads the noise of a measurement, "
        "or of a traced picture, over many small false components."))
    blocks.append(B("image", fig_fit(an), caption="Figure 2. CLS fit; shaded areas are each "
                    "component's contribution, gold band = marker band used in 4b."))

    if an.marker:
        m = an.marker
        blocks.append(B("h3", "4b. Single-band check (pharmacopoeial standard-comparison formula)"))
        pct = 100 * an.marker_sample_area / an.marker_ref_area
        blocks.append(B("calc", [
            "% content = (A_test / A_std) × 100   (same normalisation for test and standard)",
            f"Marker band of {main.name}: {m['lo']:.0f}–{m['hi']:.0f} cm⁻¹ "
            f"(chosen where other components absorb least; their relative absorbance here = {m['interference']:.2f})",
            f"A_test (integrated band area, sample)   = {an.marker_sample_area:.5f}",
            f"A_std  (integrated band area, reference) = {an.marker_ref_area:.5f}",
            f"% content = ({an.marker_sample_area:.5f} / {an.marker_ref_area:.5f}) × 100 = {pct:.1f} %"],
            title="Calculation"))
        blocks.append(B("key", f"Single-band check: **{main.name} = {pct:.1f} %**"))
        diff = pct - main_f
        blocks.append(B("text",
            f"Single-band estimate {pct:.1f} % vs CLS {main_f:.1f} % (difference {diff:+.1f} %). "
            "CLS uses the whole spectrum and is reported as the result; the single band is an "
            "independent check and is inflated if excipients absorb in the marker band."))


def _tail_blocks(blocks, an):
    c = an.cls
    blocks.append(B("h2", "Assumptions and limitations"))
    blocks.append(B("note", [
        "Semi-quantitative: no calibration standards were measured with this sample. "
        "Each pure-component reference is used as its own one-point standard.",
        "Equal integrated absorptivity per unit mass is assumed for every component. "
        "This holds when the references are recorded at a fixed loading on the same "
        "instrument as the sample; the current demo library comes from different "
        "instruments (see Sources), so expect errors of several percent.",
        "Only compounds in the library can be detected. A low R² signals unexplained components.",
        "The ± values come from the least-squares fit and are a lower bound: neighbouring "
        "spectral points are correlated, and reference/sample measurement differences are not included.",
        "Structure is assigned by matching to a library of known compounds; IR alone cannot "
        "determine the structure of a compound that is not in the library.",
    ]))
    blocks.append(B("h2", "Sources"))
    srcs = c.refs if an.verdict != "none" else [h["ref"] for h in an.hits[:3]]
    blocks.append(B("note", [
        f"{r.name}: {r.meta['source']}; {r.meta['origin'] or r.meta['owner']}; state: "
        f"{r.meta['state']}. {r.meta['url']}" for r in srcs]))
    if any(r.is_atr for r in srcs):
        blocks.append(B("text", "SWGDRUG spectra: Scientific Working Group for the Analysis "
                        "of Seized Drugs, IR Library v3.1 (FTIR-ATR), https://www.swgdrug.org/ir.htm. "
                        "Downloaded from swgdrug.org when the app starts; not redistributed."))


# ---------------------------------------------------------------- result card
CARD_CSS = """
.irq-card{border:2px solid #1f3b73;border-radius:14px;padding:18px 22px;margin:10px 0 18px;
  background:linear-gradient(180deg,#eef3fb 0%,#ffffff 100%);color:#1a1a1a;font-family:inherit}
.irq-card .lbl{font-size:.8em;letter-spacing:.08em;text-transform:uppercase;color:#1f3b73;font-weight:700}
.irq-card .name{font-size:1.35em;font-weight:700;margin-top:2px}
.irq-card .pct{font-size:3.2em;font-weight:800;color:#0b7a3b;line-height:1.1}
.irq-card .pct small{font-size:.35em;color:#444;font-weight:600}
.irq-card .meta{font-size:.85em;color:#444;margin-top:4px}
.irq-card .bar{display:flex;height:16px;border-radius:8px;overflow:hidden;margin:12px 0 8px;border:1px solid #ccd}
.irq-card .bar div{height:100%}
.irq-card table{border-collapse:collapse;width:100%;font-size:.92em}
.irq-card td{padding:3px 6px;border-bottom:1px solid #e3e7ef}
.irq-card td.r{text-align:right;font-weight:700}
.irq-card .warn{color:#a15c00;font-weight:600;font-size:.85em;margin-top:6px}
.irq-none{border-color:#a15c00;background:linear-gradient(180deg,#fff4e5 0%,#ffffff 100%)}
.irq-key{background:#fff6cc;border-left:5px solid #e0a800;padding:8px 12px;margin:8px 0;
  border-radius:4px;color:#1a1a1a}
"""
_PALETTE = ["#0b7a3b", "#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


def card_html(d: dict) -> str:
    if d.get("verdict") == "none":
        close = ", ".join(f"{html.escape(n)} (HQI {h:.0f})" for n, h in d["closest"])
        groups = ", ".join(html.escape(g) for g in d["groups"]) or "none assigned"
        return ('<div class="irq-card irq-none"><div class="lbl">Main result · identification</div>'
                '<div class="name">Not in the reference library</div>'
                '<div class="pct" style="color:#a15c00;font-size:2em">No match</div>'
                f'<div class="meta">Closest library spectra (not matches): {close}</div>'
                f'<div class="meta" style="margin-top:8px"><b>Functional groups suggested by the '
                f'peaks:</b> {groups}</div>'
                '<div class="warn">Quantity cannot be estimated without a reference spectrum of '
                'this compound. Add its spectrum to the library (see README).</div></div>')
    alt = ""
    if d.get("alternatives"):
        alt = ('<div class="warn">Could also be: <b>' + html.escape(", ".join(d["alternatives"]))
               + '</b> (spectra too similar to tell apart from this sample)</div>')
    if not d.get("quantified", True):
        return ('<div class="irq-card"><div class="lbl">Main result · identification</div>'
                f'<div class="name">{html.escape(d["main"])}</div>'
                f'<div class="pct" style="color:#a15c00;font-size:1.8em">'
                f'{"Identified" if d["verdict"] == "identified" else "Possible match"}'
                ' · quantity not reported</div>'
                f'<div class="meta">Identification HQI {d["hqi"]:.1f} / 100 · library fit '
                f'R² = {d["r2"]:.3f} (below {R2_QUANT:.2f})</div>'
                '<div class="warn">The library does not explain this spectrum well enough to '
                'give a percentage; see the warnings.</div>' + alt + '</div>')
    comps = d["components"]
    bar = "".join(f'<div style="width:{f:.2f}%;background:{_PALETTE[i % len(_PALETTE)]}" '
                  f'title="{html.escape(n)} {f:.1f} %"></div>' for i, (n, _, f) in enumerate(comps))
    rows = "".join(
        f'<tr><td><span style="color:{_PALETTE[i % len(_PALETTE)]}">■</span> {html.escape(n)}'
        f' <span style="color:#666">({html.escape(r)})</span></td><td class="r">{f:.1f} %</td></tr>'
        for i, (n, r, f) in enumerate(comps))
    warn = "" if d["reliable"] else (
        f'<div class="warn">⚠ Low fit quality (R² &lt; {R2_QUANT:.2f}): treat these numbers with caution.</div>')
    return (f'<div class="irq-card"><div class="lbl">Main result · quantitative estimation</div>'
            f'<div class="name">{html.escape(d["main"])}</div>'
            f'<div class="pct">{d["pct"]:.1f} % <small>± {d["pm"]} % w/w (semi-quantitative)</small></div>'
            f'<div class="meta">Identification HQI {d["hqi"]:.1f} / 100 · fit R² = {d["r2"]:.3f}</div>'
            f'<div class="bar">{bar}</div><table>{rows}</table>{warn}{alt}</div>')


def key_html(text: str) -> str:
    return f'<div class="irq-key">★ {_md_inline(text)}</div>'


# ---------------------------------------------------------------- HTML export
def _img(png: bytes) -> str:
    return f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}" style="max-width:100%">'


def _md_inline(s: str) -> str:
    out = html.escape(s).replace("&lt;br&gt;", "<br>")
    parts = out.split("`")
    out = "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))
    parts = out.split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


def to_html(blocks: list[dict]) -> str:
    css = """body{font-family:Georgia,serif;max-width:900px;margin:2em auto;color:#222;line-height:1.5}
h1{border-bottom:2px solid #1f3b73}h2{color:#1f3b73;margin-top:1.6em}
.calc{font-family:Consolas,monospace;background:#f6f8fb;border-left:3px solid #1f3b73;padding:.6em 1em;white-space:pre-wrap;font-size:.9em}
.calc b{display:block;font-family:Georgia,serif;margin-bottom:.3em}
.result{background:#eaf5ea;border:1px solid #2e7d32;padding:.8em 1em;font-size:1.1em}
.warning{background:#fff4e5;border:1px solid #e69500;padding:.6em 1em}
table{border-collapse:collapse;font-size:.9em}td,th{border:1px solid #ccc;padding:.3em .6em}
figcaption{font-size:.85em;color:#555}""" + CARD_CSS
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>IR Quantitative Estimation Report</title><style>{css}</style></head><body>"]
    for b in blocks:
        k, v = b["kind"], b["content"]
        if k == "title":
            out.append(f"<h1>{html.escape(v)}</h1>")
        elif k in ("h2", "h3"):
            out.append(f"<{k}>{html.escape(v)}</{k}>")
        elif k == "text":
            out.append(f"<p>{_md_inline(v)}</p>")
        elif k == "result":
            out.append(f"<div class='result'>{_md_inline(v)}</div>")
        elif k == "warning":
            out.append(f"<div class='warning'>⚠ {_md_inline(v)}</div>")
        elif k == "summary":
            out.append(card_html(v))
        elif k == "key":
            out.append(key_html(v))
        elif k == "calc":
            t = f"<b>{html.escape(b.get('title',''))}</b>" if b.get("title") else ""
            out.append(f"<div class='calc'>{t}{html.escape(chr(10).join(v))}</div>")
        elif k == "table":
            out.append(v.to_html(index=False, escape=True))
        elif k in ("image", "structure"):
            out.append(f"<figure>{_img(v)}<figcaption>{_md_inline(b.get('caption',''))}</figcaption></figure>")
        elif k == "note":
            out.append("<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in v) + "</ul>")
    out.append("</body></html>")
    return "\n".join(out)
