"""Build the demo reference library from the NIST Chemistry WebBook.

Downloads solid-state IR spectra (JCAMP-DX) and stores each as a two-column
CSV (wavenumber_cm-1, absorbance) plus one metadata record in library.json.

Sources (both served by the NIST Chemistry WebBook, SRD 69):
  * Coblentz Society evaluated spectra: solids as KBr discs or mulls,
    measured in transmission (preferred, closest to a student's FTIR).
  * PNNL / IARPA solid-phase diffuse-reflectance set (public domain), used
    only where no transmission spectrum exists (caffeine, cellulose, talc).

This is a DEMO library. The long-term plan is to replace it with spectra the
team records on its own FTIR, under the same conditions as the samples.

Run:  python scripts/build_library.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irquant.io import parse_jcamp_text  # noqa: E402

OUT = ROOT / "data" / "library"
NIST = "https://webbook.nist.gov/cgi/cbook.cgi?JCAMP={cid}&Index={idx}&Type=IR"
PAGE = "https://webbook.nist.gov/cgi/cbook.cgi?ID={cid}&Type=IR-SPEC&Index={idx}"

# id, name, role, NIST id, index, SMILES (None for polymers / minerals)
ENTRIES = [
    ("paracetamol", "Paracetamol (Acetaminophen)", "API", "C103902", 1,
     "CC(=O)Nc1ccc(O)cc1"),
    ("caffeine", "Caffeine", "API", "C58082", 1,
     "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("aspirin", "Aspirin (Acetylsalicylic acid)", "API", "C50782", 1,
     "CC(=O)Oc1ccccc1C(=O)O"),
    ("salicylic_acid", "Salicylic acid", "API / impurity", "C69727", 2,
     "OC(=O)c1ccccc1O"),
    ("lactose", "Lactose", "Excipient (diluent)", "C63423", 0,
     "OC[C@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)C(O)O[C@@H]2CO)[C@H](O)[C@@H](O)[C@H]1O"),
    ("cellulose", "Cellulose (microcrystalline)", "Excipient (diluent/binder)",
     "C9004346", 0, None),
    ("sucrose", "Sucrose", "Excipient (sweetener/diluent)", "C57501", 0,
     "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O"),
    ("mannitol", "D-Mannitol", "Excipient (diluent)", "C69658", 0,
     "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
    ("stearic_acid", "Stearic acid", "Excipient (lubricant)", "C57114", 4,
     "CCCCCCCCCCCCCCCCCC(=O)O"),
    ("talc", "Talc", "Excipient (glidant)", "C14807966", 0, None),
    ("calcium_carbonate", "Calcium carbonate", "Excipient (diluent)", "C471341", 0,
     "[Ca+2].[O-]C([O-])=O"),
]

FORMULA_TEXT = {
    "cellulose": "(C6H10O5)n - polymer of beta-1,4-linked D-glucose",
    "talc": "Mg3Si4O10(OH)2 - hydrated magnesium silicate (mineral)",
}


RAW = ROOT / "data" / "raw"          # downloaded JCAMP files, kept so a retry resumes
SPACING_S = 3.0                       # pause between requests
MAX_TRIES = 6


def fetch(url: str, attempts: int = MAX_TRIES) -> str:
    """GET with retries. NIST answers 429 (Too Many Requests) to busy shared
    cloud IPs; wait as long as it asks (Retry-After) or back off 5, 10, 20... s."""
    import urllib.error
    for n in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": "IRQuant-library-builder"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("latin-1")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or n == attempts - 1:
                raise
            wait = e.headers.get("Retry-After")
            wait = float(wait) if wait and wait.isdigit() else min(5 * 2 ** n, 60)
        except urllib.error.URLError:
            if n == attempts - 1:
                raise
            wait = min(5 * 2 ** n, 60)
        print(f"  retry in {wait:.0f} s: {url}")
        time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch_cached(cid: str, idx: int) -> str:
    """Download once; later runs (or a retry after an error) reuse the file."""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{cid}_{idx}.jdx"
    if f.exists() and f.stat().st_size > 1000:
        return f.read_text(encoding="latin-1")
    text = fetch(NIST.format(cid=cid, idx=idx))
    if "##XYDATA" not in text and "##PEAK TABLE" not in text:
        raise RuntimeError(f"NIST returned no spectrum for {cid} index {idx}")
    f.write_text(text, encoding="latin-1")
    time.sleep(SPACING_S)             # be polite to NIST
    return text


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for key, name, role, cid, idx, smiles in ENTRIES:
        text = fetch_cached(cid, idx)
        spec = parse_jcamp_text(text)
        x, a = spec.x, spec.absorbance
        keep = (x >= 600) & (x <= 4000)
        x, a = x[keep], a[keep]
        np.savetxt(OUT / f"{key}.csv", np.column_stack([x, a]), delimiter=",",
                   header="wavenumber_cm-1,absorbance", comments="", fmt="%.5f")
        h = spec.header
        meta.append({
            "id": key, "name": name, "role": role, "smiles": smiles,
            "formula_text": FORMULA_TEXT.get(key) or h.get("MOLFORM", ""),
            "cas": h.get("CAS REGISTRY NO", ""),
            "state": h.get("STATE", ""),
            "original_y_units": h.get("YUNITS", ""),
            "origin": h.get("ORIGIN") or h.get("OWNER", ""),
            "owner": h.get("OWNER", ""),
            "source": "NIST Chemistry WebBook, NIST Standard Reference Database 69",
            "url": PAGE.format(cid=cid, idx=idx),
            "n_points": int(len(x)),
        })
        print(f"{key:18s} {len(x):5d} pts  {h.get('STATE','')[:40]:40s} {h.get('YUNITS','')}")
    (OUT / "library.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(meta)} spectra to {OUT}")


if __name__ == "__main__":
    main()
