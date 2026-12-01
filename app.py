import streamlit as st
import pandas as pd
import joblib
import os
st.set_page_config(
    page_title="Bank Fraud Detector",
    page_icon="🏦",
    layout="centered"
)
if not os.path.exists("fraud_model.pkl"):
    st.error("Model not found. Please run train_model.py first.")
    st.stop()
model = joblib.load("fraud_model.pkl")
st.title("🏦 Bank Fraud Detection System")
st.write(
    "Enter transaction details to check "
    "whether a bank transaction is suspicious."
)
st.divider()
st.subheader("Transaction Details")
amount = st.number_input(
    "Transaction Amount (₹)",
    min_value=100,
    max_value=1000000,
    value=5000
)
hour = st.slider(
    "Transaction Hour",
    0, 23, 12
)
international = st.selectbox(
    "International Transaction?",
    ["No", "Yes"]
)
online = st.selectbox(
    "Online Transaction?",
    ["No", "Yes"]
)
merchant_risk = st.slider(
    "Merchant Risk (0-10)",
    0, 10, 2
)
device_risk = st.slider(
    "Device Risk (0-10)",
    0, 10, 2
)
ip_risk = st.slider(
    "IP Address Risk (0-10)",
    0, 10, 2
)
failed_attempts = st.slider(
    "Previous Failed Attempts",
    0, 5, 0
)
transaction = pd.DataFrame([{
    "amount": amount,
    "hour": hour,
    "international": 1 if international == "Yes" else 0,
    "online": 1 if online == "Yes" else 0,
    "merchant_risk": merchant_risk,
    "device_risk": device_risk,
    "ip_risk": ip_risk,
    "failed_attempts": failed_attempts
}])
if st.button("Check Transaction", type="primary"):
    prediction = model.predict(transaction)[0]
    probability = model.predict_proba(transaction)[0][1]
    st.divider()
    st.subheader("Prediction Result")
    st.metric(
        "Estimated Fraud Probability",
        f"{probability * 100:.2f}%"
    )
    if prediction == 1:
        st.error("⚠️ Suspicious Transaction Detected!")
        st.warning("This transaction requires further review.")
    else:
        st.success("✅ Transaction Classified as Normal")
    st.caption(
        "This is an educational ML prediction, "
        "not a real banking security decision."
    )