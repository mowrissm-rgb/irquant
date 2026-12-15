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

## Status: feasibility demo (v0.3)

### Identification on independent real spectra

`python validation/validate_identification.py`: each unknown is a real spectrum that is
**not** in the library, identified as a data file, as NIST's own plot picture (where one
exists) and as a redrawn %T picture.

| Unknown samples | Input | Correct compound ranked 1st | App's final answer correct |
|---|---|---|---|
| 14 KBr / mull spectra from another NIST lab | data file | 93 % | 93 % |
| | NIST plot picture | 86 % | 86 % |
| | %T picture | 93 % | 86 % |
| 16 SWGDRUG **ATR** spectra, library holding only NIST KBr/mull spectra of them | data file | 81 % | 81 % |
| | %T picture | 81 % | 81 % |
| 14 NIST KBr/mull spectra, library holding only SWGDRUG ATR spectra of them | data file | 86 % | 86 % |
| | NIST plot picture | 57 % | 50 % |
| | %T picture | 57 % (93 % in top 3) | 57 % |
| 7 PNNL diffuse-reflectance spectra | data file | 14 % | 14 % |

* The cross-technique rows remove the compound's own technique from the library, which is
  harder than real use: the app holds NIST *and* SWGDRUG spectra wherever both exist.
* Most remaining errors are chemical near-twins: phenobarbital / barbital, citric /
  tartaric acid, benzocaine / procaine, mannitol / sorbitol, caffeine / theophylline. When
  two compounds score within 5 HQI points the app answers "possible match" and names both.
* Confident wrong answers ("identified" but wrong): 4 of 137 tests, all from pictures
  (phenobarbital → barbital twice, benzoic acid → stearic acid, caffeine → theophylline).
* Diffuse reflectance of neat powders distorts bands (saturation, inversion); ordinary
  KBr / ATR measurements are not affected.

### Quantitation

| Test | Result |
|---|---|
| Simulated tablets (known mixtures of library spectra, CSV) | recovered within 2 % w/w, R² ≥ 0.99 |
| Same tablet as a **graph picture** (digitised) | 64 % vs 65 % true |
| Pure caffeine / diclofenac / paracetamol ATR spectra drawn as %T pictures | 100 / 100 / 92 % (ibuprofen: identified, quantity not reported, R² 0.90) |
| Pure benzocaine KBr spectrum from another laboratory | identified; quantity **not reported** (R² 0.90 < 0.95) |

Identification transfers between instruments; quantitation needs reference spectra
recorded **on the same instrument and method as the samples** (see Roadmap). The
simulated tests check the software and arithmetic, not real tablets.

## Reference library (demo): 78 compounds, 94 spectra

Two sources, both downloaded when the app first starts (about 3 minutes):

1. [NIST Chemistry WebBook (SRD 69)](https://webbook.nist.gov/chemistry/): Coblentz
   Society evaluated solid-state transmission spectra (KBr disc / mull), otherwise the
   PNNL/IARPA solid-phase reflectance set (public domain). 43 spectra.
2. [SWGDRUG IR Library v3.1](https://www.swgdrug.org/ir.htm) (Scientific Working Group for
   the Analysis of Seized Drugs, 15 May 2024): **FTIR-ATR** spectra of structurally
   confirmed reference materials (Thermo Nicolet iS10), the technique of most college
   FTIRs. 51 spectra: 35 new compounds and a second (ATR) spectrum of 16 NIST compounds.

* **Active ingredients (58):** acetanilide, alprazolam, aminopyrine, antipyrine, aspirin, barbital,
  benzocaine, caffeine, carbamazepine, chloramphenicol, chlorpheniramine, chlorpropamide,
  clonazepam, codeine phosphate, dapsone, dextromethorphan, diazepam, diclofenac sodium,
  diltiazem, diphenhydramine, ephedrine, griseofulvin, guaifenesin, hydrochlorothiazide,
  hydrocortisone, hydroxyzine, ibuprofen, ketamine, levamisole, lidocaine (base and HCl),
  lorazepam, meprobamate, metamizole, methadone, morphine sulfate, naproxen, nicotinamide,
  nicotinic acid, nitrofurantoin, paracetamol, phenacetin, phenobarbital, primidone,
  procaine, promethazine, pseudoephedrine, quinine, salicylic acid, sildenafil citrate,
  sulfadiazine, sulfamethoxazole, tadalafil, testosterone, tetracaine, theophylline,
  tramadol, warfarin
* **Excipients (20):** benzoic acid, calcium carbonate, cellulose*, citric acid, colloidal
  silica, dextrose, fumaric acid, glycine, lactose, mannitol, myo-inositol, propylparaben,
  saccharin, sorbitol, stearic acid, sucrose, talc, tartaric acid, urea, vanillin

\* cellulose has only a PNNL diffuse-reflectance spectrum (distorted bands): it can be
reported as a "possible match" but never "identified".

A compound with two spectra (e.g. paracetamol: NIST Nujol mull + SWGDRUG ATR) is scored by
whichever matches the sample better and listed once; in the unmixing all its spectra take
part and their shares are added. Metformin, fluconazole and many other drugs are in neither
source: add them from your own instrument (next section).

**Licences.** Neither data set is stored in this repository: the Coblentz spectra are
© NIST and the SWGDRUG library is © SWGDRUG, all rights reserved. `python
scripts/build_library.py` downloads them from nist.gov and swgdrug.org (the app does this
itself). Each spectrum's source is in `data/library/library.json` and in every report.

### ATR or transmission?

The app cannot know how a spectrum was recorded, so it matches it both as recorded and
ATR-corrected and keeps the better form (the report says which). The correction
`A_corr = A_ATR × ν̄ / 1000 cm⁻¹` removes the wavelength dependence of the ATR penetration
depth, which makes low-wavenumber bands look too strong. SWGDRUG ATR references are
compared in the same corrected form. On the 14 compounds with both kinds of spectra it
raised the HQI between an ATR and a KBr spectrum of the same compound from 60 to 70 on
average.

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
* if another compound scores within 5 HQI points, the verdict is at most **possible
  match** and both are named ("could also be …"): near-twins such as barbital /
  phenobarbital, citric / tartaric acid or mannitol / sorbitol cannot be told apart
  reliably, least of all from a picture
* if the best match is an excipient but a drug makes up ≥ 25 % of the fit and matches
  nearly as well (HQI ≥ 40 and ≥ 90 % of the best), the drug is reported (a tablet's API)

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
