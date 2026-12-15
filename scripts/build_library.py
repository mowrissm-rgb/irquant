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
    # ---------------- active ingredients
    ("paracetamol", "Paracetamol (Acetaminophen)", "API", "C103902", 1, "CC(=O)Nc1ccc(O)cc1"),
    ("caffeine", "Caffeine", "API", "C58082", 1, "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("aspirin", "Aspirin (Acetylsalicylic acid)", "API", "C50782", 1, "CC(=O)Oc1ccccc1C(=O)O"),
    ("salicylic_acid", "Salicylic acid", "API / impurity", "C69727", 2, "OC(=O)c1ccccc1O"),
    ("phenacetin", "Phenacetin", "API", "C62442", 0, "CCOc1ccc(NC(C)=O)cc1"),
    ("acetanilide", "Acetanilide", "API / impurity", "C103844", 1, "CC(=O)Nc1ccccc1"),
    ("benzocaine", "Benzocaine", "API", "C94097", 3, "CCOC(=O)c1ccc(N)cc1"),
    ("sulfadiazine", "Sulfadiazine", "API", "C68359", 0, "Nc1ccc(cc1)S(=O)(=O)Nc1ncccn1"),
    ("sulfamethoxazole", "Sulfamethoxazole", "API", "C723466", 0,
     "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"),
    ("nicotinamide", "Nicotinamide", "API", "C98920", 1, "NC(=O)c1cccnc1"),
    ("nicotinic_acid", "Nicotinic acid (Niacin)", "API", "C59676", 1, "OC(=O)c1cccnc1"),
    ("barbital", "Barbital", "API", "C57443", 1, "CCC1(CC)C(=O)NC(=O)NC1=O"),
    ("phenobarbital", "Phenobarbital", "API", "C50066", 1, "CCC1(c2ccccc2)C(=O)NC(=O)NC1=O"),
    ("chloramphenicol", "Chloramphenicol", "API", "C56757", 0,
     "OC[C@@H](NC(=O)C(Cl)Cl)[C@H](O)c1ccc(cc1)[N+]([O-])=O"),
    ("chlorpropamide", "Chlorpropamide", "API", "C94202", 0, "CCCNC(=O)NS(=O)(=O)c1ccc(Cl)cc1"),
    ("hydrocortisone", "Hydrocortisone", "API", "C50237", 0,
     "C[C@]12CCC(=O)C=C1CC[C@@H]1[C@@H]2[C@@H](O)C[C@@]2(C)[C@H]1CC[C@]2(O)C(=O)CO"),
    ("testosterone", "Testosterone", "API", "C58220", 1,
     "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O"),
    ("hydrochlorothiazide", "Hydrochlorothiazide", "API", "C58935", 1,
     "NS(=O)(=O)c1cc2c(NCNS2(=O)=O)cc1Cl"),
    ("griseofulvin", "Griseofulvin", "API", "C126078", 0,
     "COC1=CC(=O)C[C@@H](C)[C@]12Oc1c(Cl)c(OC)cc(OC)c1C2=O"),
    ("diazepam", "Diazepam", "API", "C439145", 1, "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12"),
    ("warfarin", "Warfarin", "API", "C81812", 1, "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("dapsone", "Dapsone", "API", "C80080", 0, "Nc1ccc(cc1)S(=O)(=O)c1ccc(N)cc1"),
    ("primidone", "Primidone", "API", "C125337", 1, "CCC1(c2ccccc2)C(=O)NCNC1=O"),
    ("meprobamate", "Meprobamate", "API", "C57534", 0, "CCCC(C)(COC(N)=O)COC(N)=O"),
    ("nitrofurantoin", "Nitrofurantoin", "API", "C67209", 0,
     "O=C1CN(N=Cc2ccc(o2)[N+]([O-])=O)C(=O)N1"),
    ("guaifenesin", "Guaifenesin", "API", "C93141", 0, "COc1ccccc1OCC(O)CO"),
    # ---------------- excipients
    ("lactose", "Lactose", "Excipient (diluent)", "C63423", 0,
     "OC[C@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)C(O)O[C@@H]2CO)[C@H](O)[C@@H](O)[C@H]1O"),
    ("cellulose", "Cellulose (microcrystalline)", "Excipient (diluent/binder)",
     "C9004346", 0, None),
    ("sucrose", "Sucrose", "Excipient (sweetener/diluent)", "C57501", 0,
     "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O"),
    ("mannitol", "D-Mannitol", "Excipient (diluent)", "C69658", 0,
     "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
    ("sorbitol", "D-Sorbitol", "Excipient (diluent/sweetener)", "C50704", 0,
     "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
    ("stearic_acid", "Stearic acid", "Excipient (lubricant)", "C57114", 4,
     "CCCCCCCCCCCCCCCCCC(=O)O"),
    ("talc", "Talc", "Excipient (glidant)", "C14807966", 0, None),
    ("silica", "Silicon dioxide (colloidal silica)", "Excipient (glidant)", "C7631869", 1, None),
    ("calcium_carbonate", "Calcium carbonate", "Excipient (diluent)", "C471341", 0,
     "[Ca+2].[O-]C([O-])=O"),
    ("citric_acid", "Citric acid", "Excipient (acidifier)", "C77929", 0,
     "OC(=O)CC(O)(CC(=O)O)C(=O)O"),
    ("tartaric_acid", "Tartaric acid", "Excipient (acidifier)", "C87694", 0,
     "OC(C(O)C(=O)O)C(=O)O"),
    ("benzoic_acid", "Benzoic acid", "Excipient (preservative)", "C65850", 4, "OC(=O)c1ccccc1"),
    ("propylparaben", "Propylparaben", "Excipient (preservative)", "C94133", 0,
     "CCCOC(=O)c1ccc(O)cc1"),
    ("saccharin", "Saccharin", "Excipient (sweetener)", "C81072", 0, "O=C1NS(=O)(=O)c2ccccc12"),
    ("vanillin", "Vanillin", "Excipient (flavour)", "C121335", 2, "COc1cc(C=O)ccc1O"),
    ("urea", "Urea", "Excipient / API (topical)", "C57136", 0, "NC(N)=O"),
    ("glycine", "Glycine", "Excipient (buffer)", "C56406", 1, "NCC(=O)O"),
]

# Other solid-state spectra of library compounds, from other laboratories or
# methods. Never put in the library: used only to validate identification
# on independent real spectra (validation/validate_identification.py).
VALIDATION = {
    "paracetamol": [("C103902", 2)], "salicylic_acid": [("C69727", 1)],
    "acetanilide": [("C103844", 2)], "benzocaine": [("C94097", 4)],
    "nicotinic_acid": [("C59676", 2)],
    "hydrochlorothiazide": [("C58935", 0), ("C58935", 2), ("C58935", 3)],
    "warfarin": [("C81812", 2)], "meprobamate": [("C57534", 1)],
    "lactose": [("C63423", 1)], "sucrose": [("C57501", 1), ("C57501", 2)],
    "mannitol": [("C69658", 1)], "stearic_acid": [("C57114", 1)],
    "saccharin": [("C81072", 1)], "urea": [("C57136", 1)], "vanillin": [("C121335", 1)],
    "silica": [("C7631869", 2), ("C7631869", 3), ("C7631869", 4)],
}

FORMULA_TEXT = {
    "cellulose": "(C6H10O5)n - polymer of beta-1,4-linked D-glucose",
    "talc": "Mg3Si4O10(OH)2 - hydrated magnesium silicate (mineral)",
    "silica": "SiO2 - amorphous silicon dioxide",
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
