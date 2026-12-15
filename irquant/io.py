"""Read IR spectra from instrument exports: CSV/TXT/DPT tables and JCAMP-DX.

Every reader returns a ``Spectrum`` whose y-values are converted to
absorbance, because Beer-Lambert (A = e*b*c) is linear in absorbance, not in
transmittance. The conversion used is recorded so the report can show it.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np

# y-unit kinds
PCT_T = "percent_transmittance"
FRAC_T = "fraction_transmittance"
ABS = "absorbance"
REFL = "reflectance"

CONVERSION_FORMULA = {
    PCT_T: "A = 2 - log10(%T)",
    FRAC_T: "A = -log10(T)",
    ABS: "A = A (already absorbance)",
    REFL: "A = log10(1/R)  (pseudo-absorbance of diffuse reflectance)",
}


@dataclass
class Spectrum:
    x: np.ndarray                 # wavenumber, cm-1, ascending
    absorbance: np.ndarray        # converted y
    raw_y: np.ndarray             # y as supplied (same order as x)
    y_kind: str                   # one of PCT_T, FRAC_T, ABS, REFL
    name: str = "sample"
    header: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def conversion(self) -> str:
        return CONVERSION_FORMULA[self.y_kind]


def to_absorbance(y: np.ndarray, kind: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if kind == PCT_T:
        return 2.0 - np.log10(np.clip(y, 1e-3, None))
    if kind == FRAC_T:
        return -np.log10(np.clip(y, 1e-5, None))
    if kind == REFL:
        return -np.log10(np.clip(y, 1e-5, None))
    return y.copy()


def detect_y_kind(y: np.ndarray, hint: str = "") -> str:
    """Guess the y-unit from a header hint, else from the value range."""
    h = hint.lower()
    if "reflect" in h:
        return REFL
    if "%t" in h or "% t" in h or "percent" in h or "%" in h and "trans" in h:
        return PCT_T
    if "trans" in h:
        return PCT_T if np.nanmax(y) > 1.5 else FRAC_T
    if "abs" in h:
        return ABS
    ymax, ymed = np.nanmax(y), np.nanmedian(y)
    if ymax > 5:            # values like 20-100 can only be %T
        return PCT_T
    if ymax <= 1.05 and ymed > 0.4:
        return FRAC_T       # mostly near 1: transmittance as a fraction
    return ABS


def _finish(x, y, kind, name, header, notes) -> Spectrum:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    # merge duplicate x values
    x, idx = np.unique(x, return_index=True)
    y = y[idx]
    if len(x) < 20:
        raise ValueError("Fewer than 20 data points were found in the file.")
    if x.min() > 3000 or x.max() < 1000:
        raise ValueError(
            f"The x-values run from {x.min():.0f} to {x.max():.0f}; an IR spectrum "
            "should cover roughly 4000-400 cm-1.")
    return Spectrum(x=x, absorbance=to_absorbance(y, kind), raw_y=y, y_kind=kind,
                    name=name, header=header, notes=notes)


def parse_jcamp_text(text: str, name: str = "sample", y_kind: str | None = None) -> Spectrum:
    import jcamp
    import contextlib
    import sys
    with contextlib.redirect_stdout(io.StringIO()):   # jcamp prints X-check noise
        d = jcamp.read(text.splitlines())
    header = {}
    for line in text.splitlines():
        m = re.match(r"##([^=]+)=(.*)", line)
        if m and m.group(1).strip().upper() not in ("XYDATA", "PEAK TABLE", "END"):
            header.setdefault(m.group(1).strip().upper(), m.group(2).strip())
    x = np.asarray(d["x"], float)
    xunits = str(d.get("xunits", "")).lower()
    if "micro" in xunits or xunits.strip() in ("um", "µm"):
        x = 1e4 / x                       # micrometres -> cm-1
    y = np.asarray(d["y"], float)
    kind = y_kind or detect_y_kind(y, str(d.get("yunits", "")))
    return _finish(x, y, kind, name, header, [f"JCAMP-DX, y-units: {d.get('yunits','?')}"])




def parse_table_text(text: str, name: str = "sample", y_kind: str | None = None) -> Spectrum:
    """Two-column numeric table with any delimiter; header lines are skipped."""
    rows, header_lines = [], []
    semicolon = ";" in text and text.count(";") >= text.count("\n") // 2
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if semicolon:                        # European export: ';' delimiter, decimal comma
            tokens = re.split(r"[;\t ]+", s.replace(",", "."))
        else:
            tokens = re.split(r"[,\t ]+", s)
        vals = []
        for t in tokens:
            if not t:
                continue
            try:
                vals.append(float(t.strip('"')))
            except ValueError:
                vals = None
                break
        if vals and len(vals) >= 2:
            rows.append(vals[:2])
        elif not rows:
            header_lines.append(s)
    if not rows:
        raise ValueError("No numeric two-column data was found in the file.")
    arr = np.asarray(rows, float)
    # whichever column looks like wavenumbers is x
    def looks_like_wn(c):
        return 300 <= np.nanmin(c) and np.nanmax(c) <= 8000 and np.ptp(c) > 500
    if not looks_like_wn(arr[:, 0]) and looks_like_wn(arr[:, 1]):
        arr = arr[:, ::-1]
    hint = " ".join(header_lines[-3:])
    kind = y_kind or detect_y_kind(arr[:, 1], hint)
    notes = [f"Table with {len(arr)} rows"]
    if header_lines:
        notes.append("Header: " + header_lines[-1][:80])
    return _finish(arr[:, 0], arr[:, 1], kind, name, {}, notes)


TABLE_EXT = (".csv", ".txt", ".tsv", ".dpt", ".prn", ".dat", ".asc")
JCAMP_EXT = (".jdx", ".dx", ".jcamp", ".jcm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_bytes(data: bytes, filename: str, y_kind: str | None = None) -> Spectrum:
    low = filename.lower()
    text = data.decode("utf-8", errors="ignore") if not low.endswith(IMAGE_EXT) else ""
    if low.endswith(JCAMP_EXT) or text.lstrip().startswith("##"):
        return parse_jcamp_text(text, filename, y_kind)
    if low.endswith(TABLE_EXT):
        return parse_table_text(text, filename, y_kind)
    raise ValueError(f"Unsupported file type: {filename}")
