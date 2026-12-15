"""IRQuant - Streamlit front end."""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
EXAMPLES = ROOT / "examples"

# Streamlit Cloud re-runs app.py after a push but keeps the irquant modules it
# imported earlier (and the library they built). A fingerprint of the source
# files detects a new version; the modules are then reloaded in dependency
# order and the cached library is rebuilt.
CODE_FILES = sorted((ROOT / "irquant").glob("*.py")) + [ROOT / "scripts" / "build_library.py"]
CODE_VERSION = hashlib.sha1(b"".join(f.read_bytes() for f in CODE_FILES)).hexdigest()[:12]
if st.session_state.get("_code_seen") != CODE_VERSION and "irquant" in sys.modules:
    if getattr(sys.modules["irquant"], "_code_version", None) != CODE_VERSION:
        for name in ("irquant", "irquant.io", "irquant.preprocess", "irquant.library",
                     "irquant.hooke", "irquant.quantify", "irquant.pipeline",
                     "irquant.digitize", "irquant.report"):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
st.session_state["_code_seen"] = CODE_VERSION

import irquant  # noqa: E402
from irquant import io as irio  # noqa: E402
from irquant import report  # noqa: E402
from irquant.digitize import digitize_image  # noqa: E402
from irquant.library import load_library  # noqa: E402
from irquant.pipeline import analyse  # noqa: E402

irquant._code_version = CODE_VERSION

st.set_page_config(page_title="IRQuant - IR quantitative estimation", page_icon="🧪",
                   layout="centered")


@st.cache_resource(show_spinner="First start: downloading the reference library from NIST and SWGDRUG (about 3 minutes, once)...")
def ensure_data(code_version: str) -> bool:
    """The NIST spectra are not stored in the repo; fetch them once per server."""
    import json
    import runpy
    script = str(ROOT / "scripts" / "build_library.py")
    wanted = runpy.run_path(script, run_name="entries_only")["library_ids"]()
    lib_json = ROOT / "data" / "library" / "library.json"
    have = {m["id"] for m in json.loads(lib_json.read_text(encoding="utf-8"))} \
        if lib_json.exists() else set()
    if have != wanted:        # first start, or the compound list changed in the code
        runpy.run_path(script, run_name="__main__")
    load_library.cache_clear()        # spectra built by this code version
    if not (EXAMPLES / "hydrochlorothiazide_other_lab_KBr.jdx").exists():
        try:   # examples are optional; never block the app on them
            runpy.run_path(str(ROOT / "scripts" / "make_examples.py"), run_name="__main__")
        except Exception as e:  # noqa: BLE001
            print("examples not created:", e)
    return True


try:
    ensure_data(CODE_VERSION)
except Exception as e:
    st.error(f"Could not download the reference library from NIST: {e}. Please reload later.")
    st.stop()
st.title("IRQuant")
st.markdown("**Identification and quantitative estimation of compounds from an IR spectrum.**")

up = st.file_uploader(
    "Upload the IR graph or CSV from the IR result",
    type=["csv", "txt", "tsv", "dpt", "prn", "dat", "asc", "jdx", "dx", "jcamp",
          "png", "jpg", "jpeg", "bmp", "tif", "tiff"])
st.caption("Accepted: CSV/TXT exported by the FTIR software (wavenumber, %T or absorbance), "
           "JCAMP-DX (.jdx/.dx), or a picture of the IR graph (PNG/JPG).")

with st.expander("Options (only if the result looks wrong)"):
    y_choice = st.selectbox("y-axis of the uploaded data",
                            ["Detect automatically", "% Transmittance", "Transmittance (0-1)",
                             "Absorbance"])
    auto_axes = st.checkbox("For graph pictures: read the axis values from the picture "
                            "automatically", value=True)
    st.markdown("Used if automatic reading is off or fails: axis values at the edges "
                "of the plot frame")
    c1, c2, c3, c4 = st.columns(4)
    x_left = c1.number_input("x at left", value=4000.0)
    x_right = c2.number_input("x at right", value=400.0)
    y_bottom = c3.number_input("%T at bottom", value=0.0)
    y_top = c4.number_input("%T at top", value=100.0)

examples = sorted(p.name for p in EXAMPLES.glob("*") if p.is_file() and p.suffix != ".md")
ex = st.selectbox("No file? Try an example", ["—"] + examples)

kind = {"% Transmittance": irio.PCT_T, "Transmittance (0-1)": irio.FRAC_T,
        "Absorbance": irio.ABS}.get(y_choice)

name = data = None
if up is not None:
    name, data = up.name, up.getvalue()
elif ex != "—":
    name, data = ex, (EXAMPLES / ex).read_bytes()

if data is None:
    lib = load_library()
    first = {}
    for r in lib:
        first.setdefault(r.compound, r)
    apis = sorted(r.name.split(" (")[0] for r in first.values() if r.is_api)
    excs = sorted(r.name.split(" (")[0] for r in first.values() if not r.is_api)
    st.info(f"**Reference library: {len(first)} compounds, {len(lib)} spectra** (NIST "
            "Chemistry WebBook KBr/mull spectra and SWGDRUG FTIR-ATR spectra)."
            f"  \n**Drugs ({len(apis)}):** " + ", ".join(apis)
            + f"  \n**Excipients ({len(excs)}):** " + ", ".join(excs)
            + "  \nA drug that is not listed is reported as \"not in the library\".")
    st.stop()

try:
    with st.spinner("Reading the spectrum, matching the library, unmixing..."):
        if name.lower().endswith(irio.IMAGE_EXT):
            spec = digitize_image(data, name, x_left, x_right, y_bottom, y_top,
                                  auto_axes=auto_axes)
        else:
            spec = irio.load_bytes(data, name, kind)
        an = analyse(spec)
        blocks = report.build(an)
except Exception as e:  # show a readable message instead of a traceback
    st.error(f"Could not analyse **{name}**: {e}")
    st.stop()

st.markdown(f"<style>{report.CARD_CSS}</style>", unsafe_allow_html=True)
for n in spec.notes:
    st.caption(n)

for b in blocks:
    k, v = b["kind"], b["content"]
    if k == "title":
        st.header(v)
    elif k == "h2":
        st.subheader(v)
    elif k == "h3":
        st.markdown(f"**{v}**")
    elif k == "text":
        st.markdown(v)
    elif k == "result":
        st.success(v.replace("<br>", "  \n"))
    elif k == "warning":
        st.warning(v)
    elif k == "summary":
        st.markdown(report.card_html(v), unsafe_allow_html=True)
    elif k == "key":
        st.markdown(report.key_html(v), unsafe_allow_html=True)
    elif k == "calc":
        if b.get("title"):
            st.markdown(f"*{b['title']}*")
        st.code("\n".join(v), language=None)
    elif k == "table":
        st.dataframe(v, hide_index=True, use_container_width=True)
    elif k == "image":
        st.image(v, caption=b.get("caption"))
    elif k == "structure":
        st.image(v, caption=b.get("caption"), width=320)
    elif k == "note":
        st.markdown("\n".join(f"- {x}" for x in v))

st.download_button("Download report (HTML, printable to PDF)", report.to_html(blocks),
                   file_name=Path(name).stem + "_IRQuant_report.html", mime="text/html")
