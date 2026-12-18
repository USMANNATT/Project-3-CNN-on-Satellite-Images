from base64 import b64encode
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Prism · EuroSAT", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
header[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{max-width:none;padding:0}
[data-testid="stVerticalBlock"]{gap:0}
iframe{display:block;border:0;width:100%;height:100dvh!important}
</style>""", unsafe_allow_html=True)


def read(name):
    return (ROOT / name).read_text(encoding="utf8")


def encoded(name):
    return b64encode((ROOT / name).read_bytes()).decode("ascii")


st.markdown('<div id="prism-loading" style="text-align:center;padding:2rem">Loading Prism…</div><style>body:has(iframe[title*="iframe"]) #prism-loading,body:has([data-testid="stMain"] iframe) #prism-loading{display:none}</style>', unsafe_allow_html=True)
results = read("results.html").replace("__REPORT__", read("results.json"))
results = results.replace("__PNG__", "data:image/png;base64," + encoded("matrix.png"))
page = read("prism.html").replace("__RESULTS__", results)
if (ROOT / "static/tuned.bin").is_file():
    inference = read("inference.js")
else:
    inference = ""
    page = page.replace("Use a square, overhead satellite image", "Prediction unavailable until the tuned model is installed. Use a square, overhead satellite image")
    page = page.replace("run.disabled=false", "run.disabled=true")
st.iframe(page.replace("__INFERENCE__", inference), height=850, width="stretch")
