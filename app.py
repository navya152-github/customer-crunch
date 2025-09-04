import streamlit as st
import pandas as pd
import joblib
import os

# Load trained model
MODEL_PATH = "models/churn_pipeline.pkl"
model = joblib.load(MODEL_PATH)

st.title("📊 Customer Churn Prediction App")
st.write("Fill in the details below to predict if a customer will churn.")

# --- Input fields ---
gender = st.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, step=1)
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, step=0.1)
total_charges = st.number_input("Total Charges", min_value=0.0, step=0.1)

# --- Prepare input data ---
data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [senior_citizen],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phone_service],
    "MultipleLines": [multiple_lines],
    "InternetService": [internet_service],
    "OnlineSecurity": [online_security],
    "OnlineBackup": [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport": [tech_support],
    "StreamingTV": [streaming_tv],
    "StreamingMovies": [streaming_movies],
    "Contract": [contract],
    "PaperlessBilling": [paperless_billing],
    "PaymentMethod": [payment_method],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges],
})

# --- Prediction ---
if st.button("🔍 Predict"):
    try:
        preds = model.predict(data)[0]
        pred_prob = model.predict_proba(data)[0][1]

        if preds == 1:
            st.error(f"⚠️ The customer is likely to **churn** (probability {pred_prob:.2f})")
        else:
            st.success(f"✅ The customer is likely to **stay** (probability {1 - pred_prob:.2f})")

    except Exception as e:
        st.error(f"Error while predicting: {e}")

# --- Show Model Insights ---
st.subheader("📈 Model Insights")

# Confusion Matrix
if os.path.exists("models/confusion_matrix.png"):
    st.write("### Confusion Matrix")
    st.image("models/confusion_matrix.png")

# Feature Importance
if os.path.exists("models/feature_importance.png"):
    st.write("### Top Predictors of Churn")
    st.image("models/feature_importance.png")
