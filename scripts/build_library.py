"""Build the demo reference library from the NIST Chemistry WebBook and the
SWGDRUG IR Library (FTIR-ATR).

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


# SWGDRUG IR Library v3.1 (15 May 2024): FTIR-ATR spectra of structurally
# confirmed reference materials (Nicolet iS10), https://www.swgdrug.org/ir.htm.
# (id, name, role, SWGDRUG number, SMILES). Not redistributed: downloaded at
# build time from swgdrug.org like the NIST spectra.
SWGDRUG_NEW = [
    ('ibuprofen', 'Ibuprofen', 'API', 347,
     'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O'),
    ('naproxen', 'Naproxen', 'API', 368,
     'C[C@@H](C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)O'),
    ('diclofenac_sodium', 'Diclofenac sodium', 'API', 478,
     'C1=CC=C(C(=C1)CC(=O)[O-])NC2=C(C=CC=C2Cl)Cl.[Na+]'),
    ('diphenhydramine_hcl', 'Diphenhydramine HCl', 'API', 353,
     'CN(C)CCOC(C1=CC=CC=C1)C2=CC=CC=C2.Cl'),
    ('quinine_hcl', 'Quinine HCl dihydrate', 'API', 355,
     'COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O.Cl'),
    ('levamisole_hcl', 'Levamisole HCl', 'API', 358,
     'C1CSC2=N[C@H](CN21)C3=CC=CC=C3.Cl'),
    ('sildenafil_citrate', 'Sildenafil citrate', 'API', 363,
     'CCCC1=NN(C2=C1N=C(NC2=O)C3=C(C=CC(=C3)S(=O)(=O)N4CCN(CC4)C)OCC)C.C(C(=O)O)C(CC(=O)O)(C(=O)O)O'),
    ('aminopyrine', 'Aminopyrine (Aminophenazone)', 'API', 370,
     'CC1=C(C(=O)N(N1C)C2=CC=CC=C2)N(C)C'),
    ('hydroxyzine_hcl', 'Hydroxyzine dihydrochloride', 'API', 372,
     'C1CN(CCN1CCOCCO)C(C2=CC=CC=C2)C3=CC=C(C=C3)Cl.Cl.Cl'),
    ('diltiazem_hcl', 'Diltiazem HCl', 'API', 373,
     'CC(=O)O[C@@H]1[C@@H](SC2=CC=CC=C2N(C1=O)CCN(C)C)C3=CC=C(C=C3)OC.Cl'),
    ('procaine_hcl', 'Procaine HCl', 'API', 374,
     'CCN(CC)CCOC(=O)C1=CC=C(C=C1)N.Cl'),
    ('lidocaine_hcl', 'Lidocaine HCl monohydrate', 'API', 375,
     'CCN(CC)CC(=O)NC1=C(C=CC=C1C)C.Cl'),
    ('lidocaine', 'Lidocaine (base)', 'API', 508,
     'CCN(CC)CC(=O)NC1=C(C=CC=C1C)C'),
    ('tetracaine_hcl', 'Tetracaine HCl', 'API', 376,
     'CCCCNC1=CC=C(C=C1)C(=O)OCCN(C)C.Cl'),
    ('promethazine_hcl', 'Promethazine HCl', 'API', 377,
     'CC(CN1C2=CC=CC=C2SC3=CC=CC=C31)N(C)C.Cl'),
    ('chlorpheniramine_maleate', 'Chlorpheniramine maleate ((S)-isomer)', 'API', 381,
     'CN(C)CC[C@@H](C1=CC=C(C=C1)Cl)C2=CC=CC=N2.C(=C\\C(=O)O)\\C(=O)O'),
    ('tadalafil', 'Tadalafil', 'API', 384,
     'CN1CC(=O)N2[C@@H](C1=O)CC3=C([C@H]2C4=CC5=C(C=C4)OCO5)NC6=CC=CC=C36'),
    ('carbamazepine', 'Carbamazepine', 'API', 386,
     'C1=CC=C2C(=C1)C=CC3=CC=CC=C3N2C(=O)N'),
    ('dextromethorphan_hbr', 'Dextromethorphan HBr', 'API', 404,
     'CN1CC[C@@]23CCCC[C@@H]2[C@@H]1CC4=C3C=C(C=C4)OC.Br'),
    ('metamizole', 'Metamizole (Dipyrone)', 'API', 415,
     'CC1=C(C(=O)N(N1C)C2=CC=CC=C2)N(C)CS(=O)(=O)[O-].[Na+]'),
    ('antipyrine', 'Antipyrine (Phenazone)', 'API', 452,
     'CC1=CC(=O)N(N1C)C2=CC=CC=C2'),
    ('theophylline', 'Theophylline', 'API', 512,
     'CN1C2=C(C(=O)N(C1=O)C)NC=N2'),
    ('codeine_phosphate', 'Codeine phosphate hemihydrate', 'API', 649,
     'CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)O[C@H]3[C@H](C=C4)O.OP(=O)(O)O'),
    ('morphine_sulfate', 'Morphine sulfate pentahydrate', 'API', 618,
     'CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O.CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O.OS(=O)(=O)O'),
    ('tramadol_hcl', 'Tramadol HCl', 'API', 213,
     'CN(C)C[C@H]1CCCC[C@@]1(C2=CC(=CC=C2)OC)O.Cl'),
    ('ketamine_hcl', 'Ketamine HCl', 'API', 433,
     'CNC1(CCCCC1=O)C2=CC=CC=C2Cl.Cl'),
    ('alprazolam', 'Alprazolam', 'API', 440,
     'CC1=NN=C2N1C3=C(C=C(C=C3)Cl)C(=NC2)C4=CC=CC=C4'),
    ('clonazepam', 'Clonazepam', 'API', 446,
     'C1C(=O)NC2=C(C=C(C=C2)[N+](=O)[O-])C(=N1)C3=CC=CC=C3Cl'),
    ('lorazepam', 'Lorazepam', 'API', 541,
     'C1=CC=C(C(=C1)C2=NC(C(=O)NC3=C2C=C(C=C3)Cl)O)Cl'),
    ('methadone_hcl', 'Methadone HCl', 'API', 448,
     'CCC(=O)C(CC(C)N(C)C)(C1=CC=CC=C1)C2=CC=CC=C2.Cl'),
    ('pseudoephedrine_hcl', 'Pseudoephedrine HCl', 'API', 490,
     'C[C@@H]([C@H](C1=CC=CC=C1)O)NC.Cl'),
    ('ephedrine_hcl', 'Ephedrine HCl', 'API', 502,
     'C[C@@H]([C@@H](C1=CC=CC=C1)O)NC.Cl'),
    ('inositol', 'myo-Inositol', 'Excipient (diluent)', 367,
     'C1(C(C(C(C(C1O)O)O)O)O)O'),
    ('dextrose', 'Dextrose (anhydrous glucose)', 'Excipient (diluent/sweetener)', 457,
     'C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O'),
    ('fumaric_acid', 'Fumaric acid', 'Excipient (acidifier)', 464,
     'C(=C/C(=O)O)\\C(=O)O'),
]
# Second spectra (ATR) of compounds already in the library: (compound id, number).
# A compound is scored by whichever of its spectra matches the sample best.
SWGDRUG_SAME = [
    ('paracetamol', 354), ('aspirin', 345), ('salicylic_acid', 389), ('caffeine', 357), ('nicotinamide', 348), ('benzocaine', 350),
    ('phenacetin', 352), ('guaifenesin', 382), ('diazepam', 751), ('phenobarbital', 822), ('mannitol', 366),
    ('lactose', 388), ('sucrose', 390), ('citric_acid', 458), ('talc', 463), ('benzoic_acid', 466),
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


SWGDRUG_ZIP = "https://www.swgdrug.org/IR/JCAMP_051524.zip"
SWGDRUG_PAGE = "https://www.swgdrug.org/ir.htm"


def swgdrug_spectra(numbers: set[int]) -> dict[int, str]:
    """JCAMP text of the requested SWGDRUG spectra, by library number. The
    8 MB zip is downloaded once and kept in data/raw/; only text members whose
    names start with "#<number> - " are read."""
    import io
    import re
    import zipfile
    RAW.mkdir(parents=True, exist_ok=True)
    z = RAW / "swgdrug_JCAMP_051524.zip"
    if not z.exists() or z.stat().st_size < 1_000_000:
        import urllib.request
        req = urllib.request.Request(SWGDRUG_ZIP, headers={"User-Agent": "IRQuant-library-builder"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        zipfile.ZipFile(io.BytesIO(data)).testzip()
        z.write_bytes(data)
    out = {}
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            m = re.match(r"#(\d+) - .*\.jdx$", Path(info.filename).name, re.I)
            if m and int(m.group(1)) in numbers and info.file_size < 2_000_000:
                out[int(m.group(1))] = zf.read(info).decode("latin-1")
    missing = numbers - set(out)
    if missing:
        raise RuntimeError(f"SWGDRUG zip lacks spectra {sorted(missing)}")
    return out


def library_ids() -> set[str]:
    """Every spectrum id the library should contain (used by the app to see
    whether the stored library is out of date)."""
    return ({e[0] for e in ENTRIES} | {e[0] for e in SWGDRUG_NEW}
            | {f"{c}_atr" for c, _ in SWGDRUG_SAME})


def _save(key: str, x: np.ndarray, a: np.ndarray) -> np.ndarray:
    keep = (x >= 600) & (x <= 4000)
    np.savetxt(OUT / f"{key}.csv", np.column_stack([x[keep], a[keep]]), delimiter=",",
               header="wavenumber_cm-1,absorbance", comments="", fmt="%.6g")
    return x[keep]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for key, name, role, cid, idx, smiles in ENTRIES:
        text = fetch_cached(cid, idx)
        spec = parse_jcamp_text(text)
        x = _save(key, spec.x, spec.absorbance)
        h = spec.header
        meta.append({
            "id": key, "compound": key, "technique": "transmission", "name": name,
            "role": role, "smiles": smiles,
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
    # ---- SWGDRUG FTIR-ATR spectra
    by_id = {m["id"]: m for m in meta}
    texts = swgdrug_spectra({e[3] for e in SWGDRUG_NEW} | {n for _, n in SWGDRUG_SAME})
    jobs = [(k, k, n, r, num, smi) for k, n, r, num, smi in SWGDRUG_NEW] + \
           [(f"{c}_atr", c, by_id[c]["name"], by_id[c]["role"], num, by_id[c]["smiles"])
            for c, num in SWGDRUG_SAME]
    for key, compound, name, role, num, smiles in jobs:
        spec = parse_jcamp_text(texts[num])
        x = _save(key, spec.x, spec.absorbance)
        h = spec.header
        meta.append({
            "id": key, "compound": compound, "technique": "ATR", "name": name,
            "role": role, "smiles": smiles,
            "formula_text": FORMULA_TEXT.get(compound, ""),
            "cas": "", "state": "solid (FTIR-ATR, " + h.get("SPECTROMETER/DATA SYSTEM", "") + ")",
            "original_y_units": h.get("YUNITS", ""),
            "origin": f"SWGDRUG IR Library v3.1, no. {num}: {h.get('TITLE', '')}",
            "owner": "SWGDRUG (all rights reserved; downloaded from swgdrug.org, not redistributed)",
            "source": "SWGDRUG Infrared Library (FTIR-ATR), version 3.1, 15 May 2024",
            "url": SWGDRUG_PAGE,
            "n_points": int(len(x)),
        })
        print(f"{key:24s} {len(x):5d} pts  SWGDRUG #{num} ATR")
    (OUT / "library.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(meta)} spectra to {OUT}")


if __name__ == "__main__":
    main()
