import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("eda/heart_model.joblib")

# --- Page setup ---
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

# --- Background gradient ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #fff0f5;
        background-image: linear-gradient(to bottom right, #ffe6eb, #ffd1dc);
        color: #2b2b2b;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Title ---
st.title("❤️ Heart Disease Prediction App")
st.write("Enter the patient details below to predict the likelihood of Heart Disease.")

# --- Input Fields ---
age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex", ("M", "F"))
cp = st.selectbox("Chest Pain Type", ("ATA", "NAP", "ASY", "TA"))
trtbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ("Y", "N"))
restecg = st.selectbox("Resting ECG", ("Normal", "ST", "LVH"))
thalachh = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
exng = st.selectbox("Exercise Induced Angina", ("Y", "N"))
oldpeak = st.number_input("Oldpeak (ST Depression)", -2.0, 6.0, 1.0, step=0.1)
slp = st.selectbox("ST Slope", ("Up", "Flat", "Down"))

# --- Encode categorical values ---
sex_map = {"M": 1, "F": 0}
cp_map = {"TA": 0, "ATA": 1, "NAP": 2, "ASY": 3}
restecg_map = {"Normal": 0, "ST": 1, "LVH": 2}
exng_map = {"Y": 1, "N": 0}
slp_map = {"Up": 0, "Flat": 1, "Down": 2}

# --- Create DataFrame for model ---
input_data = pd.DataFrame({
    'Age': [age],
    'Sex': [sex_map[sex]],
    'ChestPainType': [cp_map[cp]],
    'RestingBP': [trtbps],
    'Cholesterol': [chol],
    'FastingBS': [1 if fbs == "Y" else 0],
    'RestingECG': [restecg_map[restecg]],
    'MaxHR': [thalachh],
    'ExerciseAngina': [exng_map[exng]],
    'Oldpeak': [oldpeak],
    'ST_Slope': [slp_map[slp]]
})

# --- Prediction Button ---
if st.button("🔍 Predict"):
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]

    # Result Display
    if prediction == 1:
        st.error("💔 The model predicts that the patient is **likely to have Heart Disease.**")
    else:
        st.success("💖 The model predicts that the patient is **not likely to have Heart Disease.**")

    # Probability Chart
    st.subheader("📊 Prediction Probability")
    st.bar_chart({"No Heart Disease": [prob[0]], "Heart Disease": [prob[1]]})

    # Show input summary
    st.subheader("🩺 Patient Input Summary")
    st.write(input_data)
