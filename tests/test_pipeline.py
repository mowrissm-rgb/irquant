import math
from pathlib import Path

import numpy as np
import pytest

from irquant import hooke, report
from irquant import io as irio
from irquant.digitize import digitize_image
from irquant.library import load_library
from irquant.pipeline import analyse, simulate_mixture

EX = Path(__file__).resolve().parents[1] / "examples"


def _csv(x, y, header="Wavenumber,%T", sep=",", dec="."):
    rows = [f"{a:.2f}{sep}{b:.3f}".replace(".", dec) if dec != "." else f"{a:.2f}{sep}{b:.3f}"
            for a, b in zip(x, y)]
    return header + "\n" + "\n".join(rows)


# ---------------------------------------------------------------- reading
def test_csv_comma():
    x, y = simulate_mixture({"paracetamol": 1})
    s = irio.parse_table_text(_csv(x, y))
    assert s.y_kind == irio.PCT_T and len(s.x) == len(x)


def test_csv_semicolon_decimal_comma():
    x, y = simulate_mixture({"paracetamol": 1})
    text = "x;y\n" + "\n".join(f"{a:.2f};{b:.3f}".replace(".", ",") for a, b in zip(x, y))
    s = irio.parse_table_text(text)
    assert np.isclose(s.x.max(), x.max()) and s.y_kind == irio.PCT_T


def test_tab_with_instrument_header_and_reversed_order():
    x, y = simulate_mixture({"aspirin": 1})
    text = "Instrument: FTIR-8400S\nScans: 32\n" + "\n".join(
        f"{a:.2f}\t{b:.3f}" for a, b in zip(x[::-1], y[::-1]))
    s = irio.parse_table_text(text)
    assert np.all(np.diff(s.x) > 0)


def test_absorbance_input_detected():
    x, a = simulate_mixture({"aspirin": 1}, as_percent_t=False)
    s = irio.parse_table_text(_csv(x, a, header="cm-1,Absorbance"))
    assert s.y_kind == irio.ABS


def test_percent_t_conversion_formula():
    assert math.isclose(irio.to_absorbance(np.array([10.0]), irio.PCT_T)[0], 1.0)
    assert math.isclose(irio.to_absorbance(np.array([100.0]), irio.PCT_T)[0], 0.0)


def test_rejects_non_ir_data():
    with pytest.raises(ValueError):
        irio.parse_table_text("\n".join(f"{i},{i*2}" for i in range(100)))


# ---------------------------------------------------------------- Hooke
def test_hooke_carbonyl_near_1720():
    g = next(g for g in hooke.GROUPS if g.key == "CO_amide")
    nu = hooke.hooke_wavenumber(g.k, hooke.reduced_mass("C", "O"))
    assert 1700 < nu < 1740


def test_hooke_ch_near_2950():
    nu = hooke.hooke_wavenumber(480, hooke.reduced_mass("C", "H"))
    assert 2900 < nu < 3000


def test_paracetamol_groups_filtered_by_structure():
    allowed = hooke.allowed_groups(["CC(=O)Nc1ccc(O)cc1"])
    assert {"OH", "NH", "CO_amide", "CC_ar"} <= allowed
    assert "CO_ester" not in allowed and "SiO" not in allowed


# ---------------------------------------------------------------- quantitation
@pytest.mark.parametrize("mix", [
    {"paracetamol": 65, "lactose": 20, "cellulose": 15},
    {"aspirin": 80, "mannitol": 20},
    {"paracetamol": 50, "caffeine": 30, "talc": 20},
    {"paracetamol": 90, "lactose": 8, "stearic_acid": 2},
])
def test_simulated_mixture_recovered(mix):
    x, y = simulate_mixture(mix, noise=0.003)
    an = analyse(irio.parse_table_text(_csv(x, y)))
    got = {r.compound: f for r, f in zip(an.cls.refs, an.cls.fractions)}
    total = sum(mix.values())
    for k, w in mix.items():
        # components below 2 % are not reported by design, so a 2 % component
        # may be missing: an error of up to 2.0 points is the reporting limit
        assert abs(got.get(k, 0) - 100 * w / total) <= 2.0, (k, got)
    assert an.cls.r2 > 0.99
    apis = {r.id: mix[r.id] for r in load_library() if r.is_api and r.id in mix}
    assert an.main.compound == max(apis, key=apis.get)


def test_pure_reference_is_100_percent():
    for r in load_library():
        if r.is_api:
            x, y = simulate_mixture({r.id: 1}, noise=0.0)
            an = analyse(irio.parse_table_text(_csv(x, y)))
            assert an.main.compound == r.compound
            assert an.cls.fractions[0] > 98


def test_graph_image_example():
    s = digitize_image((EX / "simulated_tablet_graph.png").read_bytes(), "g.png")
    an = analyse(s)
    got = {r.compound: f for r, f in zip(an.cls.refs, an.cls.fractions)}
    assert an.main.compound == "paracetamol"
    # a traced picture loses detail; part of it is taken up by phenacetin, the
    # near-twin of paracetamol, so the tolerance is wider than for data files
    assert abs(got["paracetamol"] - 65) < 7


def test_independent_spectrum_identified():
    """Real hydrochlorothiazide KBr spectrum from another laboratory (not in the
    library): the right compound, and no false purity."""
    s = irio.load_bytes((EX / "hydrochlorothiazide_other_lab_KBr.jdx").read_bytes(), "h.jdx")
    an = analyse(s)
    assert an.hits[0]["ref"].compound == "hydrochlorothiazide"
    assert an.verdict in ("identified", "possible") and an.main.compound == "hydrochlorothiazide"


def test_report_contains_worked_calculations():
    x, y = simulate_mixture({"paracetamol": 65, "lactose": 35})
    an = analyse(irio.parse_table_text(_csv(x, y)))
    html = report.to_html(report.build(an))
    for needed in ("A = 2 − log10(", "sqrt(k/mu)", "cᵢ/Σc × 100", "A_test / A_std",
                   "Paracetamol (Acetaminophen)"):
        assert needed in html, needed


# ---------------------------------------------------------------- unknowns and pictures
def test_compound_not_in_library_is_reported_as_no_match():
    """A drug missing from the library must not be named as its nearest neighbour."""
    lib = load_library()
    without_aspirin = tuple(r for r in lib if r.compound not in ("aspirin", "salicylic_acid"))
    x, y = simulate_mixture({"aspirin": 1})
    an = analyse(irio.parse_table_text(_csv(x, y)), refs=without_aspirin)
    assert an.verdict in ("none", "possible")
    assert not an.quantified
    card = report.card_html(next(b["content"] for b in report.build(an) if b["kind"] == "summary"))
    assert "No match" in card or "quantity not reported" in card


def test_graph_axes_read_automatically():
    s = digitize_image((EX / "simulated_tablet_graph.png").read_bytes(), "g.png",
                       x_left=1, x_right=2, y_bottom=0, y_top=1)   # wrong manual values
    if not s.header.get("axes_auto"):
        pytest.skip("OCR not installed")
    assert abs(s.x.max() - 4000) < 60 and abs(s.x.min() - 400) < 60
    assert 0 <= s.raw_y.min() and s.raw_y.max() <= 100


def _picture(x, y, xlabel, ylabel, ylim):
    import io as _io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, color="black", lw=0.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def test_picture_with_wavelength_axis_in_micrometres():
    ref = next(r for r in load_library() if r.id == "hydrochlorothiazide")
    lam = 1e4 / ref.x
    pct = 100 * 10 ** (-ref.absorbance)
    png = _picture(lam, pct, "Wavelength (micrometers)", "Transmittance (%)", (0, 105))
    s = digitize_image(png, "um.png")
    assert "micrometres" in s.notes[0]
    an = analyse(s)
    assert an.hits[0]["ref"].compound == "hydrochlorothiazide" and an.verdict == "identified"


def test_absorbance_picture_peaks_point_up():
    ref = next(r for r in load_library() if r.id == "aspirin")
    png = _picture(ref.x[::-1], ref.absorbance[::-1], "Wavenumber (cm-1)", "Absorbance",
                   (0, float(ref.absorbance.max()) * 1.1))
    import matplotlib.pyplot as plt  # noqa: F401
    s = digitize_image(png, "abs.png")
    assert s.y_kind == "absorbance"
    an = analyse(s)
    assert an.hits[0]["ref"].compound == "aspirin" and an.verdict == "identified"
