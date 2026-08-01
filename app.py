import joblib
import pandas as pd
import streamlit as st

# Page Title
st.set_page_config(
    page_title="Diabetes Risk Prediction", page_icon="🩺", layout="centered"
)

st.title("🩺 Diabetes Risk Prediction App")
st.write(
    "Enter the patient's medical details below to predict the likelihood of diabetes."
)

# Load saved models
try:
    model = joblib.load("diabetes_model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
except Exception as e:
    st.error("Model files not found! Please run 'train_model.py' first.")
    st.stop()

# User Inputs
st.subheader("Patient Health Metrics")

pregnancies = st.number_input(
    "Pregnancies", min_value=0, max_value=20, value=1, step=1
)
glucose = st.number_input(
    "Glucose Level (mg/dL)", min_value=0, max_value=300, value=120
)
bp = st.number_input(
    "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70
)
skin_thickness = st.number_input(
    "Skin Thickness (mm)", min_value=0, max_value=100, value=20
)
insulin = st.number_input(
    "Insulin Level (mu U/ml)", min_value=0, max_value=900, value=80
)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
dpf = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5,
    format="%.3f",
)
age = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)

# Predict Button
if st.button("Predict Outcome"):
    input_data = pd.DataFrame(
        [[pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age]],
        columns=columns,
    )
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(
            f"⚠️ **Result:** High Risk of Diabetes (Probability: {prediction_proba:.2%})"
        )
    else:
        st.success(
            f"✅ **Result:** Low Risk of Diabetes (Probability of Diabetes: {prediction_proba:.2%})"
        )