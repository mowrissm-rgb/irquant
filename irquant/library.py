"""Reference library: pure-compound spectra with their source records."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .preprocess import prepare

LIB_DIR = Path(__file__).resolve().parents[1] / "data" / "library"
# In-house reference spectra (your own FTIR measurements), stored in the repo.
USER_DIR = Path(__file__).resolve().parents[1] / "data" / "user_library"


@dataclass
class Reference:
    id: str
    name: str
    role: str
    smiles: str | None
    formula_text: str
    meta: dict
    x: np.ndarray
    absorbance: np.ndarray
    prep: dict

    @property
    def is_api(self) -> bool:
        return self.role.upper().startswith("API")

    @property
    def low_quality(self) -> bool:
        """Diffuse-reflectance references (PNNL) are distorted compared with the
        transmission / ATR spectra users measure: saturated and partly inverted
        bands. They may suggest a compound but never confirm it on their own."""
        return "reflect" in str(self.meta.get("original_y_units", "")).lower()

    @property
    def compound(self) -> str:
        """Several spectra (e.g. NIST KBr and SWGDRUG ATR) can belong to one compound."""
        return self.meta.get("compound") or self.id

    @property
    def is_atr(self) -> bool:
        return str(self.meta.get("technique", "")).upper() == "ATR"


def _prep_ref(x: np.ndarray, a: np.ndarray, technique: str) -> dict:
    """ATR references are compared in ATR-corrected form, like transmission ones."""
    from .preprocess import atr_correct
    return prepare(x, atr_correct(x, a) if str(technique).upper() == "ATR" else a)


@lru_cache(maxsize=1)
def load_library(lib_dir: str = str(LIB_DIR)) -> tuple[Reference, ...]:
    d = Path(lib_dir)
    meta = json.loads((d / "library.json").read_text(encoding="utf-8"))
    refs = []
    for m in meta:
        arr = np.loadtxt(d / f"{m['id']}.csv", delimiter=",", skiprows=1)
        refs.append(Reference(
            id=m["id"], name=m["name"], role=m["role"], smiles=m.get("smiles"),
            formula_text=m.get("formula_text", ""), meta=m,
            x=arr[:, 0], absorbance=arr[:, 1],
            prep=_prep_ref(arr[:, 0], arr[:, 1], m.get("technique", ""))))
    user = load_user_library()
    ids = {u.id for u in user}
    return tuple([r for r in refs if r.id not in ids] + user)


def load_user_library(user_dir: Path = USER_DIR) -> list[Reference]:
    """Spectra listed in data/user_library/user_library.json.

    Each entry: {"id", "name", "role" ("API" or "Excipient (...)"), "smiles",
    "file" (CSV/TXT/DPT/JDX exported from the instrument), optional
    "y_units" ("percent_transmittance" | "absorbance" | ...), "technique"
    ("ATR" or "transmission"), "state", "source"}. A user entry with the same
    id as a library one replaces it; give it "compound": "<id>" to add it as
    one more spectrum of an existing compound instead.
    """
    from .io import load_bytes
    idx = user_dir / "user_library.json"
    if not idx.exists():
        return []
    out = []
    for m in json.loads(idx.read_text(encoding="utf-8")):
        spec = load_bytes((user_dir / m["file"]).read_bytes(), m["file"], m.get("y_units"))
        meta = {"source": m.get("source", "In-house FTIR measurement"),
                "origin": m.get("origin", ""), "owner": "", "state": m.get("state", ""),
                "url": m.get("file"), **m}
        out.append(Reference(
            id=m["id"], name=m["name"], role=m["role"], smiles=m.get("smiles"),
            formula_text=m.get("formula_text", ""), meta=meta, x=spec.x,
            absorbance=spec.absorbance,
            prep=_prep_ref(spec.x, spec.absorbance, m.get("technique", ""))))
    return out
