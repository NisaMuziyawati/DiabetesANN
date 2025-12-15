import streamlit as st
import numpy as np
from joblib import load
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Prediksi Diabetes - ANN",
    page_icon="🧠",
    layout="centered"
)

# LOAD MODEL & SCALER
model = load_model("ann_diabetes_model.keras")
scaler = load("scaler_diabetes.joblib")

# UI
st.title("🧠 Prediksi Diabetes (ANN)")
st.markdown("Aplikasi prediksi risiko diabetes menggunakan Artificial Neural Network")

st.markdown("### 📋 Data Pasien")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.slider("🤰 Pregnancies", 0, 20, 1)
    glucose = st.slider("🩸 Glucose", 50, 300, 120)
    blood_pressure = st.slider("💓 Blood Pressure", 40, 200, 80)
    skin_thickness = st.slider("📏 Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.slider("💉 Insulin", 0, 900, 80)
    bmi = st.slider("⚖️ BMI", 10.0, 60.0, 25.0)
    dpf = st.slider("🧬 Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.slider("🎂 Age", 10, 100, 30)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Prediksi Risiko Diabetes", use_container_width=True):

    input_data = np.array([[pregnancies, glucose, blood_pressure,
                             skin_thickness, insulin, bmi, dpf, age]])

    input_scaled = scaler.transform(input_data)
    prob = model.predict(input_scaled)[0][0]

    st.markdown("---")
    st.subheader("📊 Hasil Prediksi")

    st.metric("Probabilitas Diabetes", f"{prob*100:.2f} %")

    if prob > 0.5:
        st.error("⚠️ Risiko Diabetes Tinggi")
    else:
        st.success("✅ Risiko Diabetes Rendah")

    st.info("Hasil ini bersifat prediktif dan bukan diagnosis medis.")
