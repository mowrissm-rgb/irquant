"""Identification accuracy on independent real spectra.

For every library compound that NIST holds more than one solid-state spectrum
of, the extra spectra (other laboratory / other method, listed in
scripts/build_library.py VALIDATION) are treated as unknown samples. They are
never part of the library. Each is identified three ways:

  data   - the spectrum data itself (as a CSV/JCAMP upload would be)
  nist   - NIST's own plot picture of that spectrum (a typical web image)
  paper  - a picture redrawn in a journal style: black line, grid, peak labels

Run:  python validation/validate_identification.py
"""
from __future__ import annotations

import io
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_library import RAW, VALIDATION, fetch_cached  # noqa: E402
from irquant.digitize import digitize_image  # noqa: E402
from irquant.io import parse_jcamp_text  # noqa: E402
from irquant.pipeline import analyse  # noqa: E402

IMG = "https://webbook.nist.gov/cgi/cbook.cgi?Spec={cid}&Index={idx}&Type=IR&Large=on"


def nist_picture(cid: str, idx: int) -> bytes:
    f = RAW / f"{cid}_{idx}_plot.png"
    if not f.exists():
        req = urllib.request.Request(IMG.format(cid=cid, idx=idx),
                                     headers={"User-Agent": "IRQuant-validation"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
        time.sleep(3)
    return f.read_bytes()


def paper_picture(x: np.ndarray, pct_t: np.ndarray) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, pct_t, color="black", lw=0.9)
    ax.set_xlim(4000, 400)
    ax.set_ylim(0, 105)
    ax.grid(True, color="#bbbbbb", lw=0.5)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Transmittance (%)")
    sel = (x > 600) & (x < 3800)
    order = np.argsort(pct_t[sel])[:6]
    for i in order:
        ax.annotate(f"{x[sel][i]:.0f}", (x[sel][i], pct_t[sel][i]), fontsize=7,
                    xytext=(0, -10), textcoords="offset points", ha="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _samples():
    """(true compound, label, group, spectrum, library spectrum id to leave out,
    NIST picture key or None)."""
    from build_library import ENTRIES, SWGDRUG_SAME, swgdrug_spectra
    out = []
    # 1) extra NIST spectra, never in the library
    for true_id, items in VALIDATION.items():
        for cid, idx in items:
            spec = parse_jcamp_text(fetch_cached(cid, idx), f"{cid}_{idx}")
            group = "reflectance" if spec.y_kind == "reflectance" else "transmission"
            out.append((true_id, f"{cid}_{idx}", group, spec, None, (cid, idx)))
    # 2) cross-technique leave-one-out: compounds with a NIST spectrum and a
    #    SWGDRUG ATR spectrum. Each one is the unknown while the library keeps
    #    only the other technique's spectrum of that compound.
    nist = {e[0]: (e[3], e[4]) for e in ENTRIES}
    texts = swgdrug_spectra({n for _, n in SWGDRUG_SAME})
    for comp, num in SWGDRUG_SAME:
        atr = parse_jcamp_text(texts[num], f"SWGDRUG #{num}")
        out.append((comp, f"SWG#{num}", "ATR vs NIST", atr, f"{comp}_atr", None))
        cid, idx = nist[comp]
        spec = parse_jcamp_text(fetch_cached(cid, idx), f"{cid}_{idx}")
        if spec.y_kind != "reflectance":
            out.append((comp, f"{cid}_{idx}", "NIST vs ATR", spec, comp, (cid, idx)))
    return out


def evaluate(verbose: bool = True) -> dict:
    from irquant.library import load_library
    lib = load_library()
    rows = []
    for true_id, label, group, spec, leave_out, pic in _samples():
        refs = tuple(r for r in lib if r.id != leave_out)
        state = spec.header.get("STATE", spec.header.get("SPECTROMETER/DATA SYSTEM", ""))[:28]
        y = np.clip(spec.absorbance / max(spec.absorbance.max(), 1e-9) * 1.2, 0, 4)
        pct = 100 * 10 ** (-y)
        inputs = {"data": spec}
        makers = [("paper", lambda: paper_picture(spec.x, pct))]
        if pic:
            makers.insert(0, ("nist", lambda: nist_picture(*pic)))
        for mode, maker in makers:
            try:
                inputs[mode] = digitize_image(maker(), f"{mode}.png")
            except Exception as e:  # noqa: BLE001
                inputs[mode] = e
        for mode, s in inputs.items():
            if isinstance(s, Exception):
                rows.append((true_id, label, "", state, mode, None, 0, "error", str(s)[:40], group))
                continue
            an = analyse(s, refs=refs)
            ranked = [h["ref"].compound for h in an.hits]
            rank = ranked.index(true_id) + 1 if true_id in ranked else 99
            called = an.main.compound if an.verdict != "none" else "none"
            rows.append((true_id, label, "", state, mode, rank, an.hits[0]["hqi"],
                         an.verdict, called, group))
    if verbose:
        print(f"{'compound':20s} {'spectrum':12s} {'state':28s} {'mode':5s} rank  top-HQI  verdict     called")
        for r in rows:
            print(f"{r[0]:20s} {r[1]:12s} {r[3]:28s} {r[4]:5s} {str(r[5]):4s}  "
                  f"{r[6]:6.1f}  {r[7]:10s}  {r[8]}")
    summary = {}
    labels = {"transmission": " (other NIST KBr / mull spectra)",
              "ATR vs NIST": " (SWGDRUG ATR unknown, NIST reference only)",
              "NIST vs ATR": " (NIST KBr / mull unknown, SWGDRUG ATR reference only)",
              "reflectance": " (PNNL diffuse reflectance)", "all": ""}
    for group in ("transmission", "ATR vs NIST", "NIST vs ATR", "reflectance", "all"):
        print(f"--- {group} samples{labels[group]}")
        for mode in ("data", "nist", "paper"):
            rs = [r for r in rows if r[4] == mode and group in ("all", r[9])]
            n = len(rs)
            if not n:
                continue
            top1 = sum(r[5] == 1 for r in rs)
            top3 = sum(r[5] is not None and r[5] <= 3 for r in rs)
            correct_call = sum(r[8] == r[0] for r in rs)
            summary[(group, mode)] = (n, top1, top3, correct_call)
            print(f"  {mode:5s}: top-1 {top1}/{n} ({100*top1/n:.0f} %), top-3 {top3}/{n} "
                  f"({100*top3/n:.0f} %), app's final answer correct {correct_call}/{n} "
                  f"({100*correct_call/n:.0f} %)")
    return summary


if __name__ == "__main__":
    evaluate()
