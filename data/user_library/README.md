# In-house reference library

Put spectra measured on **your own FTIR** here. Unlike the NIST demo spectra, these are
committed to the repository and used by the app automatically.

1. Measure the **pure** compound (API or excipient). Aim for a strong spectrum: the main
   bands should reach 20–60 %T (absorbance 0.2–1.5). Record the method (ATR / KBr, scans,
   resolution).
2. Export the data, not a picture: in Bruker OPUS use *File → Save As → Data Point Table*
   (`.dpt`) or CSV.
3. Copy the file into this folder and add an entry to `user_library.json`:

```json
[
  {
    "id": "fluconazole",
    "name": "Fluconazole",
    "role": "API",
    "smiles": "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F",
    "file": "fluconazole_ATR.dpt",
    "y_units": "percent_transmittance",
    "state": "solid, ATR (diamond), 32 scans, 4 cm-1",
    "source": "In-house FTIR measurement, <college name>, <date>"
  }
]
```

`role` must start with `API` for active ingredients. `y_units` can be left out (detected
automatically) or set to `percent_transmittance`, `fraction_transmittance`, `absorbance`.
An entry whose `id` equals a NIST one (e.g. `paracetamol`) replaces the NIST spectrum.
