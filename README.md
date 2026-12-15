---
title: IRQuant
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Identify compounds and estimate their % content from an IR spectrum
---

<!-- The YAML block above configures the Hugging Face Space (Docker SDK).
     Harmless on GitHub; required by HF - keep it first in the file. -->

# IRQuant: IR-based identification and quantitative estimation

Upload an FTIR spectrum (CSV/TXT export, JCAMP-DX, or a picture of the graph) and
IRQuant reports, in lab-notebook form (formula → substituted values → answer):

1. **Observation:** the spectrum, the picked peaks, and the %T → absorbance conversion
   (`A = 2 − log10(%T)`) worked out at the strongest band.
2. **Identification:** library match (Pearson r, hit-quality index) and the structure of
   each detected compound (RDKit).
3. **Functional groups:** each band assigned to a group that actually exists in the
   identified structure, with the Hooke's-law calculation
   `ν̄ = (1/2πc)·√(k/μ)`, its substituted values, and the reason for the observed shift.
4. **Quantitative estimation:**
   * **CLS unmixing** (Beer–Lambert additivity): `A_sample = Σ cᵢ·Aᵢ`, solved by
     non-negative least squares; `% i = cᵢ / Σc × 100`, with R², closure and ± error.
   * **Single-band check** with the pharmacopoeial formula `% = A_test / A_std × 100` on
     the API band least overlapped by excipients.
5. **Result:** e.g. *Paracetamol 64.7 % w/w; other components 35.3 % (lactose 19.7 %,
   cellulose 15.6 %)*, plus assumptions, warnings and data sources.

## Status: feasibility demo (v0.1)

| Test | Result |
|---|---|
| Simulated tablets (known mixtures of library spectra, CSV) | recovered within 0.6 % w/w, R² ≥ 0.999 |
| Same tablet as a **graph picture** (digitised) | 62.9 % vs 65 % true |
| **Real** paracetamol spectrum from another lab and method (PNNL diffuse reflectance) | correctly **identified** as paracetamol; quantitation **fails** (35 %, R² 0.71), and the app flags it |

The last row is the key finding: identification transfers between instruments, but
quantitation needs reference spectra recorded **on the same instrument and method as
the samples**. That is the next step (see Roadmap). The simulated tests check the
software and arithmetic, not real tablets.

## Reference library (demo)

From the [NIST Chemistry WebBook (SRD 69)](https://webbook.nist.gov/chemistry/):
Coblentz Society evaluated solid-state transmission spectra (KBr disc / mull) where
available, otherwise the PNNL/IARPA solid-phase reflectance set (public domain).

| Compound | Role | Spectrum |
|---|---|---|
| Paracetamol | API | Coblentz, Nujol mull |
| Aspirin | API | Coblentz, KBr disc |
| Salicylic acid | API / impurity | Coblentz, KBr pellet |
| Caffeine | API | PNNL, reflectance |
| Lactose | diluent | Coblentz, KBr disc (1 mg/200 mg) |
| D-Mannitol | diluent | Coblentz, Nujol mull |
| Sucrose | diluent / sweetener | Coblentz, split mull |
| Stearic acid | lubricant | Coblentz, solid |
| Calcium carbonate | diluent | Coblentz, CsI pellet |
| Cellulose (MCC) | diluent / binder | PNNL, reflectance |
| Talc | glidant | PNNL, reflectance |

The spectra are **not stored in this repository** (the Coblentz collection is
© NIST, all rights reserved): `python scripts/build_library.py` downloads them, and the
app runs it automatically on first start (about 30 s). Every spectrum's source URL is in
`data/library/library.json` and printed in each report.

## Your own reference spectra (in-house library)

Compounds that are not in the NIST demo set (e.g. fluconazole) are reported as
**"Not in the reference library"**: no structure or percentage is guessed. To add one,
export the pure compound's spectrum from the instrument software and list it in
`data/user_library/user_library.json` (instructions in `data/user_library/README.md`).

## Identification rule

* **identified** – library fit R² ≥ 0.95 or HQI ≥ 70
* **possible match** – R² ≥ 0.80 or HQI ≥ 40 (to be verified)
* **not in library** – otherwise
* a percentage is given only when the compound is not "not in library" and R² ≥ 0.90

## Graph pictures

Pictures are read automatically: the plot frame, the curve (by its colour, so peak
markers, labels and logos are ignored) and the axis numbers (OCR of the tick labels,
e.g. an OPUS printout running 4000→690 cm⁻¹ and 99.5–100 %T). Exported data files
(CSV/DPT/JCAMP) are still more accurate than pictures.

## Assumptions and limits

* **Semi-quantitative** until an in-house library exists: each pure reference acts as
  a one-point standard, and equal integrated absorptivity per unit mass is assumed.
* Only compounds in the library can be detected; a low R² warns of unexplained components.
* IR identifies a compound by matching; it cannot solve an unknown structure on its own.
* Excluded from fitting: 1850–2700 cm⁻¹ (CO₂, ATR artefacts) and the Nujol bands
  (2800–3000, 1450–1475, 1365–1385 cm⁻¹).

## Roadmap (thesis)

1. Record the in-house library on the college FTIR: each pure drug and excipient at a
   fixed loading (e.g. 1 % w/w in KBr), same settings as the samples.
2. Validation: physical mixtures of paracetamol + excipients at known ratios (e.g. 50–90 %),
   measured in triplicate → accuracy, linearity (R²), precision, LOD/LOQ (ICH Q2(R2)).
3. Commercial tablets vs label claim (and vs the UV assay of the IP/BP monograph).
4. Optional calibration mode for users who have standards.

## Deploy

* **Streamlit Community Cloud (free):** share.streamlit.io → *Create app* → repository
  `mowrissm-rgb/irquant`, branch `main`, main file `app.py`.
* **Hugging Face Spaces:** the YAML header and `Dockerfile` are ready for a Docker Space
  (needs a Hugging Face PRO plan on the free CPU tier).

## Run locally

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt pytest   # Windows; use .venv/bin on Linux/macOS
.venv/Scripts/python scripts/build_library.py          # download the reference library
.venv/Scripts/python scripts/make_examples.py          # create the demo inputs
.venv/Scripts/python -m pytest -q
.venv/Scripts/streamlit run app.py
```

## Layout

```
app.py                  Streamlit front end (upload → report)
irquant/io.py           CSV/TXT/JCAMP readers, %T/T/R → absorbance
irquant/digitize.py     curve extraction from a graph picture
irquant/preprocess.py   common grid, rubber-band baseline, area normalisation
irquant/library.py      reference spectra + metadata
irquant/quantify.py     library match, CLS (NNLS) unmixing, marker band
irquant/hooke.py        peak picking, structure-consistent group assignment, Hooke's law
irquant/report.py       lab-notebook report (screen + downloadable HTML)
scripts/                library builder, example generator
examples/               demo inputs (generated by scripts/make_examples.py)
tests/                  pytest suite
```
