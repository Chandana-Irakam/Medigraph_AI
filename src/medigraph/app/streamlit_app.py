"""Streamlit demo.   streamlit run src/medigraph/app/streamlit_app.py"""
import os, sys
import numpy as np
import streamlit as st
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from medigraph.inference import MediGraphPredictor
from medigraph.agent import run_agent
from medigraph.kg.seed_data import SYMPTOMS, counts

st.set_page_config(page_title="MediGraph-AI", layout="wide")
st.title("MediGraph-AI")
st.caption("Explainable multi-disease chest X-ray decision support: See -> Show -> Ground -> Explain. "
           "Research prototype - not a medical device; a clinician must confirm every finding.")

with st.sidebar:
    st.header("Setup")
    model_dir = st.text_input("Model folder (best.pt + calibration.json)", "models/run")
    unet_path = st.text_input("Lung U-Net", "models/lung_unet.pt")
    use_llm = st.checkbox("Use local LLM (Ollama llama3.1:8b) if running", True)
    use_neo = st.checkbox("Use Neo4j if running", False)
    st.write(f"Seed KG: {counts()}")


@st.cache_resource(show_spinner="Loading models...")
def load(model_dir, unet_path):
    return MediGraphPredictor(model_dir, unet_path)


try:
    pred = load(model_dir, unet_path)
except Exception as e:
    st.error(f"Could not load models: {e}\n\nCopy best.pt, calibration.json and lung_unet.pt from your Kaggle bundle into `models/`.")
    st.stop()

up = st.file_uploader("Chest X-ray (PNG / JPG)", type=["png", "jpg", "jpeg"])
symptoms = st.multiselect("Patient-reported symptoms (optional)", SYMPTOMS)

if up is not None:
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    res = pred.predict(img)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Input (CLAHE-enhanced)")
        st.image(res["canvas"], use_container_width=True)
        if not res["seg_ok"]:
            st.warning("Lung segmentation check failed - the whole image was used; treat the result as unreliable.")
    with c2:
        st.subheader("Calibrated probabilities")
        for c, p in res["probs"].items():
            st.progress(min(max(p, 0.0), 1.0), text=f"{c}: {p:.2f}")
    if res["overlays"]:
        st.subheader("Grad-CAM (restricted to the lungs)")
        cols = st.columns(len(res["overlays"]))
        for col, (c, ov) in zip(cols, res["overlays"].items()):
            col.image(ov, caption=f"{c}  (lung focus {res['lung_focus'][c] * 100:.0f}%)", use_container_width=True)
    with st.spinner("Agent reasoning over the knowledge graph..."):
        st_ = run_agent(res["probs"], symptoms, res["seg_ok"], res["lung_focus"], use_llm=use_llm, prefer_neo4j=use_neo,
                        cand_thr=pred.cfg.candidate_threshold)
    st.subheader("Knowledge-grounded report")
    if st_["uncertain"]:
        st.warning("Low-confidence or ambiguous result - human review required.")
    st.text(st_["report"])
    st.caption(f"Report source: {st_['report_source']}"
               + (f" | LLM output rejected by the grounding guard: {st_['validation']}" if st_["validation"] else ""))
    with st.expander("Every fact the report is allowed to use"):
        for k, v in st_["facts"].items():
            st.write(f"**{k}** {v}")
