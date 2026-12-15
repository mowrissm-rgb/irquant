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
    got = {r.id: f for r, f in zip(an.cls.refs, an.cls.fractions)}
    total = sum(mix.values())
    for k, w in mix.items():
        assert abs(got.get(k, 0) - 100 * w / total) < 2.0, (k, got)
    assert an.cls.r2 > 0.99
    apis = {r.id: mix[r.id] for r in load_library() if r.is_api and r.id in mix}
    assert an.main.id == max(apis, key=apis.get)


def test_pure_reference_is_100_percent():
    for r in load_library():
        if r.is_api:
            x, y = simulate_mixture({r.id: 1}, noise=0.0)
            an = analyse(irio.parse_table_text(_csv(x, y)))
            assert an.main.id == r.id
            assert an.cls.fractions[0] > 98


def test_graph_image_example():
    s = digitize_image((EX / "simulated_tablet_graph.png").read_bytes(), "g.png")
    an = analyse(s)
    got = {r.id: f for r, f in zip(an.cls.refs, an.cls.fractions)}
    assert an.main.id == "paracetamol"
    assert abs(got["paracetamol"] - 65) < 5


def test_independent_spectrum_identified_and_flagged():
    """Real paracetamol from another lab/method: right identity, low R^2 warning."""
    s = irio.load_bytes((EX / "paracetamol_PNNL_independent.jdx").read_bytes(), "p.jdx")
    an = analyse(s)
    assert an.hits[0]["ref"].id == "paracetamol"
    assert an.cls.r2 < 0.9 and any("R^2" in w for w in an.warnings)


def test_report_contains_worked_calculations():
    x, y = simulate_mixture({"paracetamol": 65, "lactose": 35})
    an = analyse(irio.parse_table_text(_csv(x, y)))
    html = report.to_html(report.build(an))
    for needed in ("A = 2 − log10(", "sqrt(k/mu)", "cᵢ/Σc × 100", "A_test / A_std",
                   "Paracetamol (Acetaminophen)"):
        assert needed in html, needed
