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

## Status: feasibility demo (v0.2)

### Identification on independent real spectra

`python validation/validate_identification.py`: for library compounds that NIST holds
more than one solid spectrum of, the extra spectra (another laboratory or method, never
part of the library) are identified as unknowns, as a data file, as NIST's own plot
picture, and as a redrawn journal-style picture.

| Unknown samples | Input | Correct compound ranked 1st | App's final answer correct |
|---|---|---|---|
| 14 transmission spectra (KBr / mull, like a college FTIR) | data file | 93 % | 86 % |
| | NIST plot picture | 93 % | 79 % |
| | journal-style picture | 93 % | 86 % |
| 7 PNNL diffuse-reflectance spectra | data file | 29 % | 29 % |

Diffuse reflectance of neat powders distorts the bands (saturation, inverted bands), so
those spectra do not match transmission references; ordinary KBr / ATR measurements are
not affected. "Final answer correct" counts "identified" and "possible match" with the
right name; a "not in library" answer for a library compound counts as wrong.

### Quantitation

| Test | Result |
|---|---|
| Simulated tablets (known mixtures of library spectra, CSV) | recovered within 2 % w/w, R² ≥ 0.99 |
| Same tablet as a **graph picture** (digitised) | 60 % vs 65 % true (part goes to phenacetin, paracetamol's near-twin) |
| **Real** paracetamol spectrum from another lab and method (PNNL diffuse reflectance) | named as a possible match; quantity **not reported** (R² too low) |

Identification transfers between instruments; quantitation needs reference spectra
recorded **on the same instrument and method as the samples** (see Roadmap). The
simulated tests check the software and arithmetic, not real tablets.

## Reference library (demo): 43 compounds

From the [NIST Chemistry WebBook (SRD 69)](https://webbook.nist.gov/chemistry/):
Coblentz Society evaluated solid-state transmission spectra (KBr disc / mull) where
available, otherwise the PNNL/IARPA solid-phase reflectance set (public domain).

* **Active ingredients (26):** paracetamol, aspirin, salicylic acid, caffeine*, phenacetin,
  acetanilide, benzocaine, sulfadiazine, sulfamethoxazole, nicotinamide, nicotinic acid,
  barbital, phenobarbital, chloramphenicol, chlorpropamide, hydrocortisone, testosterone,
  hydrochlorothiazide, griseofulvin, diazepam, warfarin, dapsone, primidone, meprobamate,
  nitrofurantoin, guaifenesin
* **Excipients (17):** lactose, cellulose*, sucrose, mannitol, sorbitol, stearic acid,
  talc*, colloidal silica, calcium carbonate, citric acid, tartaric acid, benzoic acid,
  propylparaben, saccharin, vanillin, urea, glycine

\* only a PNNL diffuse-reflectance spectrum exists in NIST: these can be reported as a
"possible match" but never "identified", and rank below an equally good transmission match.

Many common drugs (ibuprofen, diclofenac, metformin, fluconazole, ...) have no solid
spectrum in NIST; add them from your own instrument (next section).

The spectra are **not stored in this repository** (the Coblentz collection is
© NIST, all rights reserved): `python scripts/build_library.py` downloads them, and the
app runs it automatically on first start (about 3 minutes). Every spectrum's source URL
is in `data/library/library.json` and printed in each report.

## Your own reference spectra (in-house library)

Compounds that are not in the NIST demo set (e.g. fluconazole) are reported as
**"Not in the reference library"**: no structure or percentage is guessed. To add one,
export the pure compound's spectrum from the instrument software and list it in
`data/user_library/user_library.json` (instructions in `data/user_library/README.md`).

## Identification rule

The identity comes from the library match; the CLS unmixing gives the composition.
The match score r is 70 % the correlation over the fingerprint region (700–1850 cm⁻¹)
and 30 % over the whole analysed range, because the broad O–H / N–H region changes with
moisture and sample preparation; HQI = 100·r².

* **identified** – HQI ≥ 70, or HQI ≥ 40 with library fit R² ≥ 0.95
* **possible match** – HQI ≥ 40, or HQI ≥ 25 with R² ≥ 0.90 (to be verified)
* **not in library** – otherwise
* a percentage is given only when the compound is not "not in library" and R² ≥ 0.95
  (a pure compound measured in another laboratory fits only to R² ≈ 0.90; a percentage
  from such a fit would be a misleading "purity")
* if the best match is an excipient but a drug in the fit matches nearly as well
  (HQI ≥ 40 and ≥ 75 % of the best), the drug is reported (a tablet's API)

## Graph pictures

Pictures are read automatically: the plot frame, the curve (by its colour, so peak
markers, labels and logos are ignored) and the axis numbers (OCR of the tick labels,
e.g. an OPUS printout running 4000→690 cm⁻¹ and 99.5–100 %T). Wavelength axes in
micrometres (older spectra) are converted with ν̄ = 10 000/λ; transmittance drawn as
0–1 and absorbance plots (bands pointing up) are recognised. Exported data files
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
