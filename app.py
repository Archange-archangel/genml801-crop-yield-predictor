import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DEFAULT_MODEL_PATH = Path(__file__).with_name("crop_yield_model.joblib")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌱")
st.title("Crop Yield Prediction")
st.write("Estimate crop yield from temperature using the saved group model.")
st.caption("Enter a temperature within the range in the training data.")

if not MODEL_PATH.is_file():
    st.error("Model file not found. Place crop_yield_model.joblib beside app.py.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

temperature_c = st.number_input(
    "Temperature (°C)",
    min_value=15.15,
    max_value=34.85,
    value=24.6,
    step=0.1,
)

if st.button("Predict crop yield"):
    input_data = pd.DataFrame({"Temperature_C": [temperature_c]})
    predicted_yield = model.predict(input_data)[0]
    st.success(f"Predicted crop yield: {predicted_yield:.2f} tonnes/ha")
