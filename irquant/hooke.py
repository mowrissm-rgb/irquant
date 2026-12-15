"""Peak picking and functional-group assignment with Hooke's law.

    nu_bar = (1 / (2*pi*c)) * sqrt(k / mu),   mu = m1*m2 / (m1 + m2)

nu_bar in cm-1, c = speed of light in cm/s, k = bond force constant in N/m,
mu = reduced mass in kg. Force constants are typical textbook values
(Pavia, Lampman, Kriz & Vyvyan, *Introduction to Spectroscopy*; Silverstein,
*Spectrometric Identification of Organic Compounds*). Hooke's law treats the
bond as an isolated harmonic oscillator, so it predicts the region; the
observed shift from that value is explained by conjugation, resonance and
hydrogen bonding, which the report states for each group.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

C_CM = 2.99792458e10          # speed of light, cm/s
AMU = 1.66053906660e-27       # kg per atomic mass unit
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Si": 28.086,
        "S": 32.06, "Cl": 35.45}


@dataclass(frozen=True)
class Group:
    key: str
    label: str
    lo: float
    hi: float
    atoms: tuple | None       # (atom1, atom2) for stretches; None for bends
    k: float | None           # N/m
    smarts: str | None        # substructure that must exist in the compound
    shift_note: str = ""


GROUPS = [
    Group("OH", "O-H stretch (hydrogen-bonded)", 3150, 3550, ("O", "H"), 770, "[OX2H]",
          "H-bonding weakens O-H and broadens the band"),
    Group("NH", "N-H stretch", 3100, 3500, ("N", "H"), 640, "[NX3;H1,H2]",
          "H-bonding lowers the frequency"),
    Group("CH_ar", "aromatic C-H stretch", 3000, 3110, ("C", "H"), 510, "[cH]", ""),
    Group("CH_al", "aliphatic C-H stretch", 2840, 3000, ("C", "H"), 480, "[CX4;!H0]", ""),
    Group("CO_ester", "C=O stretch (ester)", 1730, 1775, ("C", "O"), 1200,
          "[#6X3](=O)[OX2][#6]", ""),
    Group("CO_acid", "C=O stretch (carboxylic acid)", 1660, 1725, ("C", "O"), 1200,
          "[#6X3](=O)[OX2H1]", "dimer H-bonding and ring conjugation lower it"),
    Group("CO_amide", "C=O stretch (amide I)", 1630, 1690, ("C", "O"), 1200,
          "[#6X3](=O)[#7X3]", "N lone-pair resonance gives C=O partial single-bond character"),
    Group("CO_imide", "C=O stretch (cyclic amide/urea)", 1640, 1720, ("C", "O"), 1200,
          "[#7;R][#6X3;R](=O)", "conjugation with the ring N atoms lowers it"),
    Group("NH_bend", "N-H bend (amide II)", 1500, 1570, None, None, "[#7X3H1][#6X3]=O",
          ""),
    Group("CN_double", "C=N stretch (imine / azole ring)", 1580, 1690, ("C", "N"), 1000,
          "[#6]=,:[#7]", "ring conjugation lowers it"),
    Group("CF", "C-F stretch", 1000, 1400, ("C", "F"), 590, "[#6]F",
          "aryl C-F is strengthened by resonance with the ring"),
    Group("NO2", "N-O stretch (nitro, asymmetric)", 1490, 1570, ("N", "O"), 1000,
          "[N+](=O)[O-]", "resonance spreads the N=O double bond over both N-O bonds"),
    Group("SO2", "S=O stretch (sulfonamide / sulfone)", 1120, 1370, ("S", "O"), 900,
          "[#16](=O)=O", "two coupled S=O bonds give symmetric (~1150) and asymmetric (~1330) bands"),
    Group("CCl", "C-Cl stretch", 700, 850, ("C", "Cl"), 340, "[#6]Cl", ""),
    Group("CC_ar", "aromatic C=C ring stretch", 1440, 1625, ("C", "C"), 760, "c",
          "ring stretching is a coupled vibration of the whole ring (bond order ~1.5), which a single spring underestimates"),
    Group("CO3", "carbonate C-O asymmetric stretch", 1380, 1470, ("C", "O"), 700,
          "[O-]C(=O)[O-]", "bond order ~1.33"),
    Group("CN", "C-N stretch", 1180, 1360, ("C", "N"), 490, "[#6][#7X3]",
          "an aryl or amide C-N bond has partial double-bond character (resonance), which raises it"),
    Group("CO_single", "C-O stretch", 1000, 1300, ("C", "O"), 500, "[#6][OX2]",
          "aryl/ester C-O is strengthened by resonance and couples with C-C stretches"),
    Group("SiO", "Si-O stretch (silicate)", 950, 1100, ("Si", "O"), 600, "[Si]~O", ""),
    Group("CH_oop", "aromatic C-H out-of-plane bend", 690, 900, None, None, "[cH]", ""),
]

# SMILES used only for substructure checks of non-molecular references.
PROXY_SMILES = {
    "cellulose": "OCC1OC(OC)C(O)C(O)C1O",      # one glucose repeat unit
    "talc": "O[Si](O)(O)O",                     # silicate + O-H
    "silica": "O[Si](O)(O)O",
}


def reduced_mass(a1: str, a2: str) -> float:
    m1, m2 = MASS[a1], MASS[a2]
    return m1 * m2 / (m1 + m2)


def hooke_wavenumber(k: float, mu_amu: float) -> float:
    return (1.0 / (2 * math.pi * C_CM)) * math.sqrt(k / (mu_amu * AMU))


def hooke_worked(g: Group, observed: float) -> list[str]:
    """Return the step-by-step Hooke's-law calculation as text lines."""
    a1, a2 = g.atoms
    m1, m2 = MASS[a1], MASS[a2]
    mu = reduced_mass(a1, a2)
    mu_kg = mu * AMU
    nu = hooke_wavenumber(g.k, mu)
    pre = 1.0 / (2 * math.pi * C_CM)
    root = math.sqrt(g.k / mu_kg)
    diff = observed - nu
    lines = [
        f"mu({a1},{a2}) = m1*m2/(m1+m2) = ({m1} x {m2})/({m1} + {m2}) = {mu:.4f} amu",
        f"mu = {mu:.4f} x 1.6605e-27 kg = {mu_kg:.4e} kg",
        f"nu = (1/(2*pi*c)) * sqrt(k/mu) = (1/(2 x 3.1416 x 2.9979e10)) x sqrt({g.k:g} / {mu_kg:.4e})",
        f"   = {pre:.4e} x {root:.4e} = {nu:.0f} cm-1 (predicted)",
        f"Observed {observed:.0f} cm-1; difference = {diff:+.0f} cm-1 ({100*diff/nu:+.1f} %)",
    ]
    if g.shift_note and abs(diff) > 30:
        lines.append(f"Reason for shift: {g.shift_note}.")
    return lines


def pick_peaks(grid: np.ndarray, corrected: np.ndarray, max_peaks: int = 12) -> list[dict]:
    """Strongest well-separated bands of a baseline-corrected spectrum."""
    y = corrected
    idx, props = find_peaks(y, prominence=0.04 * y.max(), distance=8)  # >=16 cm-1 apart
    order = np.argsort(props["prominences"])[::-1][:max_peaks]
    out = []
    for i in sorted(idx[order], key=lambda j: -grid[j]):
        if 1850 < grid[i] < 2700:
            continue                      # CO2 / ATR window, not analysed
        out.append({"wavenumber": float(grid[i]), "absorbance": float(y[i]),
                    "relative": float(y[i] / y.max())})
    return out


def allowed_groups(smiles_list: list[str]) -> set[str] | None:
    """Group keys whose substructure occurs in at least one identified compound.

    Returns None if RDKit is unavailable or nothing can be parsed, in which
    case every range match is shown (unfiltered).
    """
    try:
        from rdkit import Chem
    except ImportError:
        return None
    mols = [Chem.MolFromSmiles(s) for s in smiles_list if s]
    mols = [m for m in mols if m is not None]
    if not mols:
        return None
    keep = set()
    for g in GROUPS:
        patt = Chem.MolFromSmarts(g.smarts)
        if any(m.HasSubstructMatch(patt) for m in mols):
            keep.add(g.key)
    return keep


def assign(peaks: list[dict], allowed: set[str] | None) -> list[dict]:
    for p in peaks:
        wn = p["wavenumber"]
        cands = [g for g in GROUPS if g.lo <= wn <= g.hi]
        if allowed is not None:
            consistent = [g for g in cands if g.key in allowed]
        else:
            consistent = cands
        p["groups"] = consistent
        p["other_candidates"] = [g for g in cands if g not in consistent]
    return peaks
