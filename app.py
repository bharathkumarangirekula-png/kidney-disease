import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

DATA_FILE = "monitoring_records.csv"
MODEL_FILE = "best_ckd_model.pkl"
SCALER_FILE = "scaler.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    return model, scaler


def normalize_probability(value):
    try:
        probability = float(value)
    except Exception:
        probability = 0.5
    return float(np.clip(probability, 0.0, 1.0))


def classify_risk(probability):
    if probability < 0.35:
        return "LOW"
    if probability < 0.70:
        return "MODERATE"
    return "HIGH"


def build_diagnostic_recommendations(inputs, risk):
    core = []
    flags = []

    if risk == "LOW":
        core.append("Maintain your current lifestyle, stay hydrated, and continue routine checkups.")
    elif risk == "MODERATE":
        core.append("Speak with a healthcare provider soon and monitor your kidney-related lab values.")
    else:
        core.append("Seek a nephrologist consultation immediately and order a full renal function evaluation.")

    if inputs["bp"] >= 140:
        flags.append("Elevated blood pressure increases kidney stress and should be controlled.")
    elif inputs["bp"] >= 130:
        flags.append("Blood pressure is above optimal; monitor and manage it closely.")

    if inputs["sc"] > 1.3:
        flags.append("Serum creatinine is elevated, which may indicate reduced kidney filtration.")

    if inputs["bgr"] > 180:
        flags.append("High random blood glucose suggests reviewing diabetes management.")

    if inputs["bu"] > 50:
        flags.append("Elevated blood urea may point to impaired renal clearance.")

    if inputs["hemo"] < 12:
        flags.append("Low hemoglobin can occur with kidney dysfunction and warrants evaluation.")

    if inputs["sod"] < 135 or inputs["sod"] > 145:
        flags.append("Sodium is outside the normal range and may reflect electrolyte imbalance.")

    if inputs["pot"] < 3.5 or inputs["pot"] > 5.2:
        flags.append("Potassium is abnormal and should be reviewed for kidney and cardiac health.")

    if inputs["htn"]:
        flags.append("Hypertension is a risk factor for kidney disease; keep it under control.")

    if inputs["dm"]:
        flags.append("Diabetes increases kidney disease risk; maintain glycemic control.")

    if inputs["cad"]:
        flags.append("Coronary artery disease raises cardiovascular risk that can affect the kidneys.")

    if not flags:
        flags.append("No strong risk flags were detected in the entered values.")

    recommendation = "\n".join(core + flags)
    return recommendation


def create_record(inputs, prediction_label, risk, probability, recommendation):
    record = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Patient Name": inputs["patient_name"] or "Unknown",
        "Age": inputs["age"],
        "Gender": "Male" if inputs["gender"] == 1 else "Female",
        "Blood Pressure": inputs["bp"],
        "Specific Gravity": inputs["sg"],
        "Albumin": inputs["al"],
        "Sugar": inputs["su"],
        "Red Blood Cells": "normal" if inputs["rbc"] == 1 else "abnormal",
        "Pus Cell": "normal" if inputs["pc"] == 1 else "abnormal",
        "Pus Cell Clumps": "present" if inputs["pcc"] == 1 else "notpresent",
        "Bacteria": "present" if inputs["ba"] == 1 else "notpresent",
        "Blood Glucose Random": inputs["bgr"],
        "Blood Urea": inputs["bu"],
        "Serum Creatinine": inputs["sc"],
        "Sodium": inputs["sod"],
        "Potassium": inputs["pot"],
        "Hemoglobin": inputs["hemo"],
        "Packed Cell Volume": inputs["pcv"],
        "White Blood Cell Count": inputs["wc"],
        "Red Blood Cell Count": inputs["rc"],
        "Hypertension": "yes" if inputs["htn"] else "no",
        "Diabetes Mellitus": "yes" if inputs["dm"] else "no",
        "Coronary Artery Disease": "yes" if inputs["cad"] else "no",
        "Appetite": "good" if inputs["appet"] == 1 else "poor",
        "Pedal Edema": "yes" if inputs["pe"] else "no",
        "Anemia": "yes" if inputs["ane"] else "no",
        "Prediction": prediction_label,
        "Risk Level": risk,
        "Risk Probability": f"{probability * 100:.2f}%",
        "Recommendation": recommendation.replace("\n", " ")
    }
    return record


def save_record(record):
    df = pd.DataFrame([record])
    if os.path.exists(DATA_FILE):
        df.to_csv(DATA_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(DATA_FILE, index=False)


def load_history():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    return pd.DataFrame()


model, scaler = load_artifacts()

st.set_page_config(page_title="Phase 2 Kidney Health Agent",
                   page_icon="🩺",
                   layout="wide")

st.title("🩺 Phase 2: Intelligent Kidney Health Monitoring Agent")

st.markdown(
    "Use this agent to assess kidney disease risk, generate evidence-based diagnostic guidance, "
    "and maintain a secure patient monitoring history."
)

with st.sidebar:
    st.header("Agent Summary")
    st.write(
        "Enter patient details and clinical measurements, then click Predict to generate a kidney disease risk assessment and personalized recommendations."
    )
    st.write("---")
    st.write("**What it does:**")
    st.write("- Predicts CKD risk with a trained model")
    st.write("- Generates diagnostic and lifestyle recommendations")
    st.write("- Saves patient monitoring records to CSV")
    st.write("- Displays historical records and download option")

with st.expander("About this phase 2 agent"):
    st.write(
        "This intelligent agent interprets patient vitals, lab ratios, and comorbidities to classify kidney disease risk and provide tailored next-step guidance."
    )

st.header("Patient Information")

col1, col2 = st.columns(2)
with col1:
    patient_name = st.text_input("Patient Name")
    age = st.number_input("Age", min_value=1, max_value=120, value=40, step=1)
    gender_label = st.selectbox("Gender", ["Male", "Female"])
    gender = 1 if gender_label == "Male" else 0

with col2:
    htn = st.selectbox("Hypertension", ["yes", "no"]) == "yes"
    dm = st.selectbox("Diabetes Mellitus", ["yes", "no"]) == "yes"
    cad = st.selectbox("Coronary Artery Disease", ["yes", "no"]) == "yes"
    apet = st.selectbox("Appetite", ["good", "poor"]) == "good"
    pe = st.selectbox("Pedal Edema", ["yes", "no"]) == "yes"
    ane = st.selectbox("Anemia", ["yes", "no"]) == "yes"

st.header("Clinical Measurements")

col1, col2, col3 = st.columns(3)
with col1:
    bp = st.number_input("Blood Pressure (mm Hg)", min_value=60, max_value=250, value=120)
    sg = st.number_input("Specific Gravity", min_value=1.005, max_value=1.025, value=1.015, format="%.3f")
    al = st.number_input("Albumin", min_value=0, max_value=5, value=0, step=1)
    su = st.number_input("Sugar", min_value=0, max_value=5, value=0, step=1)
    rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
    pc = st.selectbox("Pus Cell", ["normal", "abnormal"])

with col2:
    pcc = st.selectbox("Pus Cell Clumps", ["present", "notpresent"])
    ba = st.selectbox("Bacteria", ["present", "notpresent"])
    bgr = st.number_input("Blood Glucose Random (mg/dL)", min_value=40, max_value=500, value=100)
    bu = st.number_input("Blood Urea (mg/dL)", min_value=5, max_value=200, value=30)
    sc = st.number_input("Serum Creatinine (mg/dL)", min_value=0.1, max_value=20.0, value=1.0, format="%.2f")
    sod = st.number_input("Sodium (mEq/L)", min_value=90, max_value=180, value=140)

with col3:
    pot = st.number_input("Potassium (mEq/L)", min_value=2.0, max_value=8.0, value=4.2, format="%.1f")
    hemo = st.number_input("Hemoglobin (g/dL)", min_value=3.0, max_value=20.0, value=13.5, format="%.1f")
    pcv = st.number_input("Packed Cell Volume (%)", min_value=10, max_value=70, value=40)
    wc = st.number_input("White Blood Cell Count", min_value=2000, max_value=30000, value=8500, step=100)
    rc = st.number_input("Red Blood Cell Count (millions/cu mm)", min_value=1.0, max_value=10.0, value=4.5, format="%.1f")

rbc_encoded = 1 if rbc == "normal" else 0
pc_encoded = 1 if pc == "normal" else 0
pcc_encoded = 1 if pcc == "present" else 0
ba_encoded = 1 if ba == "present" else 0
appet_encoded = 1 if apet else 0

inputs = {
    "patient_name": patient_name,
    "age": age,
    "gender": gender,
    "bp": bp,
    "sg": sg,
    "al": al,
    "su": su,
    "rbc": rbc_encoded,
    "pc": pc_encoded,
    "pcc": pcc_encoded,
    "ba": ba_encoded,
    "bgr": bgr,
    "bu": bu,
    "sc": sc,
    "sod": sod,
    "pot": pot,
    "hemo": hemo,
    "pcv": pcv,
    "wc": wc,
    "rc": rc,
    "htn": int(htn),
    "dm": int(dm),
    "cad": int(cad),
    "appet": appet_encoded,
    "pe": int(pe),
    "ane": int(ane),
}

if st.button("Predict Kidney Disease"):
    feature_array = np.array([[
        inputs["age"],
        inputs["bp"],
        inputs["sg"],
        inputs["al"],
        inputs["su"],
        inputs["rbc"],
        inputs["pc"],
        inputs["pcc"],
        inputs["ba"],
        inputs["bgr"],
        inputs["bu"],
        inputs["sc"],
        inputs["sod"],
        inputs["pot"],
        inputs["hemo"],
        inputs["pcv"],
        inputs["wc"],
        inputs["rc"],
        inputs["htn"],
        inputs["dm"],
        inputs["cad"],
        inputs["appet"],
        inputs["pe"],
        inputs["ane"],
    ]])

    scaled_data = scaler.transform(feature_array)
    prediction_value = int(model.predict(scaled_data)[0])

    probability = 0.5
    try:
        probability = normalize_probability(model.predict_proba(scaled_data)[0][1])
    except Exception:
        try:
            raw_score = model.decision_function(scaled_data)[0]
            probability = normalize_probability(1 / (1 + np.exp(-raw_score)))
        except Exception:
            st.warning("Probability estimate unavailable; using default confidence level.")

    risk = classify_risk(probability)
    prediction_label = "Kidney Disease Detected" if prediction_value == 1 else "No Kidney Disease Detected"
    recommendation = build_diagnostic_recommendations(inputs, risk)

    st.subheader(prediction_label)
    st.metric("Risk Probability", f"{probability * 100:.2f}%")
    st.info(f"Risk Level: {risk}")
    st.markdown("### Diagnostic Recommendations")
    st.info(recommendation)

    record = create_record(inputs, prediction_label, risk, probability, recommendation)
    save_record(record)
    st.success("Patient monitoring record saved successfully.")

st.header("Patient Monitoring Records")

history = load_history()
if not history.empty:
    st.dataframe(history.sort_values(by="Date", ascending=False).reset_index(drop=True))
    csv_data = history.to_csv(index=False).encode("utf-8")
    st.download_button("Download Monitoring History", csv_data, file_name="monitoring_records.csv", mime="text/csv")
else:
    st.write("No monitoring records available yet.")
