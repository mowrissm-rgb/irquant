"""Reference library: pure-compound spectra with their source records."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .preprocess import prepare

LIB_DIR = Path(__file__).resolve().parents[1] / "data" / "library"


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
            x=arr[:, 0], absorbance=arr[:, 1], prep=prepare(arr[:, 0], arr[:, 1])))
    return tuple(refs)
