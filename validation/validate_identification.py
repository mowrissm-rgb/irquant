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


def evaluate(verbose: bool = True) -> dict:
    rows = []
    for true_id, items in VALIDATION.items():
        for cid, idx in items:
            spec = parse_jcamp_text(fetch_cached(cid, idx), f"{cid}_{idx}")
            state = spec.header.get("STATE", "")[:28]
            group = "reflectance" if spec.y_kind == "reflectance" else "transmission"
            pct = 100 * 10 ** (-np.clip(spec.absorbance, 0, 4))
            inputs = {"data": spec}
            for mode, maker in (("nist", lambda: nist_picture(cid, idx)),
                                ("paper", lambda: paper_picture(spec.x, pct))):
                try:
                    inputs[mode] = digitize_image(maker(), f"{mode}.png")
                except Exception as e:  # noqa: BLE001
                    inputs[mode] = e
            for mode, s in inputs.items():
                if isinstance(s, Exception):
                    rows.append((true_id, cid, idx, state, mode, None, 0, "error", str(s)[:40], group))
                    continue
                an = analyse(s)
                ranked = [h["ref"].id for h in an.hits]
                rank = ranked.index(true_id) + 1 if true_id in ranked else 99
                called = an.main.id if an.verdict != "none" else "none"
                rows.append((true_id, cid, idx, state, mode, rank, an.hits[0]["hqi"],
                             an.verdict, called, group))
    if verbose:
        print(f"{'compound':20s} {'spectrum':12s} {'state':28s} {'mode':5s} rank  top-HQI  verdict     called")
        for r in rows:
            print(f"{r[0]:20s} {r[1]+'_'+str(r[2]):12s} {r[3]:28s} {r[4]:5s} {str(r[5]):4s}  "
                  f"{r[6]:6.1f}  {r[7]:10s}  {r[8]}")
    summary = {}
    for group in ("transmission", "reflectance", "all"):
        print(f"--- {group} samples" + (" (KBr / mull, like a college FTIR)" if group == "transmission"
                                       else " (PNNL diffuse reflectance)" if group == "reflectance" else ""))
        for mode in ("data", "nist", "paper"):
            rs = [r for r in rows if r[4] == mode and group in ("all", r[9])]
            n = len(rs)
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
