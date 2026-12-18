from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Baho bashorati", page_icon="🎓")

MODEL_PATH = Path(__file__).resolve().parent.parent / "Model" / "model.joblib"
FEATURES = ["a1", "a2", "a3", "a4"]
MAX_SCORE = 31
MARGIN = 5.0


@st.cache_resource
def load():
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict):
        return artifact
    return {
        "model": artifact,
        "features": FEATURES,
        "max_score": MAX_SCORE,
        "margin": MARGIN,
    }


artifact = load()
model = artifact["model"]
FEATURES = artifact["features"]
MAX_SCORE = artifact["max_score"]
MARGIN = artifact["margin"]

st.title("🎓 Umumiy bahoni bashorat qilish")
st.write(
    "Talabaning dastlabki 4 ta amaliyot bahosini kiriting. "
    f"Model 15 ta amaliyot bo'yicha umumiy ballni ({MAX_SCORE} dan) taxmin qiladi."
)

with st.form("baholar"):
    cols = st.columns(4)
    vals = [
        col.number_input(
            f"{i}-amaliyot", min_value=0.0, max_value=2.0, value=2.0, step=0.5
        )
        for i, col in enumerate(cols, start=1)
    ]
    st.caption("Topshirmagan bo'lsa 0 qoldiring.")
    submitted = st.form_submit_button("Bashorat qilish", type="primary")

if submitted:
    x = pd.DataFrame([vals], columns=FEATURES)
    pred = float(np.clip(model.predict(x)[0], 0, MAX_SCORE))
    low, high = max(pred - MARGIN, 0), min(pred + MARGIN, MAX_SCORE)

    st.metric("Taxminiy umumiy ball", f"{pred:.1f} / {MAX_SCORE}")
    st.progress(pred / MAX_SCORE)
    st.info(f"Ehtimoliy oraliq (taxminan 80%): **{low:.1f} – {high:.1f}**")

st.divider()
st.caption(
    "Eslatma: bu taxminiy natija. Model 22 ta talaba ma'lumotida o'qitilgan, "
    f"o'rtacha xatosi taxminan ±{MARGIN:.0f} ball."
)
