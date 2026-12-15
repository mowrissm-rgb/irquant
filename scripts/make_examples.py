"""Create the example inputs shown in the app's "Try an example" list.

* Simulated tablets: library spectra mixed by known mass fractions, written
  as an FTIR-style %T CSV, plus one rendered as a graph picture. They check
  the software and arithmetic (the answer is known), not real tablets.
* paracetamol_PNNL_independent.jdx: a real paracetamol spectrum from a
  different laboratory and method (PNNL diffuse reflectance, public domain)
  than the library's paracetamol (Coblentz Nujol mull) - an independent test.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irquant.pipeline import simulate_mixture  # noqa: E402

OUT = ROOT / "examples"
MIXES = {
    "simulated_tablet_paracetamol65_lactose20_cellulose15.csv":
        {"paracetamol": 65, "lactose": 20, "cellulose": 15},
    "simulated_aspirin80_mannitol20.csv": {"aspirin": 80, "mannitol": 20},
    "simulated_paracetamol50_caffeine30_talc20.csv":
        {"paracetamol": 50, "caffeine": 30, "talc": 20},
}


def write_csv(path: Path, x, y) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("Wavenumber (cm-1),%T\n")
        for a, b in sorted(zip(x, y), key=lambda t: -t[0]):
            f.write(f"{a:.2f},{b:.3f}\n")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for i, (fname, mix) in enumerate(MIXES.items()):
        x, y = simulate_mixture(mix, noise=0.003, seed=i)
        write_csv(OUT / fname, x, y)
        if i == 0:   # also as a picture, like a printed IR report
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(x, y, color="#0033aa", lw=1)
            ax.set_xlim(4000, 400)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Wavenumber (cm-1)")
            ax.set_ylabel("%T")
            fig.savefig(OUT / "simulated_tablet_graph.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
    url = "https://webbook.nist.gov/cgi/cbook.cgi?JCAMP=C103902&Index=2&Type=IR"
    req = urllib.request.Request(url, headers={"User-Agent": "IRQuant-examples"})
    with urllib.request.urlopen(req, timeout=60) as r:
        (OUT / "paracetamol_PNNL_independent.jdx").write_bytes(r.read())
    print("examples written to", OUT)


if __name__ == "__main__":
    main()
