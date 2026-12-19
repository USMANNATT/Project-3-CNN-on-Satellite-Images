import json
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component
from cnn import load_weights, predict

ROOT = Path(__file__).parent
st.set_page_config(page_title="Prism · EuroSAT", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
header[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{max-width:none;padding:0}
[data-testid="stVerticalBlock"]{gap:0}
iframe{display:block;border:0;width:100%;height:100dvh!important}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def weights(model_digest):
    return load_weights()


model_digest = json.loads((ROOT / 'results.json').read_text())['weights_sha256']
weights(model_digest)
prism = declare_component("prism", path=str(ROOT / "frontend"))
last = st.session_state.get("prism_result")
request = prism(result=last, key="prism_view", default=None)
if isinstance(request, dict):
    token = request.get("id")
    if isinstance(token, str) and len(token) == 36 and (not last or last["id"] != token):
        try:
            scores = predict(request.get("pixels"), weights(model_digest))
        except (ValueError, OSError, TypeError):
            scores = None
        st.session_state.prism_result = {"id": token, "scores": scores}
        st.rerun()
