import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Default Risk Demo", page_icon="💳", layout="wide")
st.title("💳 Credit Card Default Prediction")
st.caption("Academic capstone demonstration – not a credit approval system.")

MODEL_PATH = "credit_card_default_model.joblib"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Run all cells in Credit_Card_Default_Capstone.ipynb "
        "and execute the final save-model cell first."
    )
    st.stop()

model = load_model(MODEL_PATH)

st.warning(
    "This prototype is for educational use only. Do not use its output as the sole "
    "basis for lending, credit-limit, or customer eligibility decisions."
)

st.subheader("Enter customer information")
st.write("Enter the same feature fields used in the training dataset. ID is not required.")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        limit_bal = st.number_input("Credit limit (LIMIT_BAL)", min_value=0.0, value=50000.0, step=5000.0)
        sex = st.selectbox("Sex (SEX)", [1, 2], format_func=lambda x: "1 – Male" if x == 1 else "2 – Female")
        education = st.selectbox("Education (EDUCATION)", [1, 2, 3, 4, 5, 6], index=1)
        marriage = st.selectbox("Marital status (MARRIAGE)", [1, 2, 3], index=1)
        age = st.number_input("Age (AGE)", min_value=18, max_value=100, value=30)
    with c2:
        pay_0 = st.number_input("Repayment status September (PAY_0)", min_value=-2, max_value=9, value=0)
        pay_2 = st.number_input("Repayment status August (PAY_2)", min_value=-2, max_value=9, value=0)
        pay_3 = st.number_input("Repayment status July (PAY_3)", min_value=-2, max_value=9, value=0)
        pay_4 = st.number_input("Repayment status June (PAY_4)", min_value=-2, max_value=9, value=0)
        pay_5 = st.number_input("Repayment status May (PAY_5)", min_value=-2, max_value=9, value=0)
        pay_6 = st.number_input("Repayment status April (PAY_6)", min_value=-2, max_value=9, value=0)
    with c3:
        bill_amt1 = st.number_input("Bill amount September (BILL_AMT1)", value=0.0)
        bill_amt2 = st.number_input("Bill amount August (BILL_AMT2)", value=0.0)
        bill_amt3 = st.number_input("Bill amount July (BILL_AMT3)", value=0.0)
        bill_amt4 = st.number_input("Bill amount June (BILL_AMT4)", value=0.0)
        bill_amt5 = st.number_input("Bill amount May (BILL_AMT5)", value=0.0)
        bill_amt6 = st.number_input("Bill amount April (BILL_AMT6)", value=0.0)

    st.markdown("#### Previous payment amounts")
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    with p1: pay_amt1 = st.number_input("PAY_AMT1", min_value=0.0, value=0.0)
    with p2: pay_amt2 = st.number_input("PAY_AMT2", min_value=0.0, value=0.0)
    with p3: pay_amt3 = st.number_input("PAY_AMT3", min_value=0.0, value=0.0)
    with p4: pay_amt4 = st.number_input("PAY_AMT4", min_value=0.0, value=0.0)
    with p5: pay_amt5 = st.number_input("PAY_AMT5", min_value=0.0, value=0.0)
    with p6: pay_amt6 = st.number_input("PAY_AMT6", min_value=0.0, value=0.0)

    threshold = st.slider("Demonstration probability threshold", 0.05, 0.95, 0.50, 0.05)
    submitted = st.form_submit_button("Predict default risk", type="primary")

if submitted:
    row = pd.DataFrame([{
        "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education,
        "MARRIAGE": marriage, "AGE": age, "PAY_0": pay_0, "PAY_2": pay_2,
        "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
        "BILL_AMT1": bill_amt1, "BILL_AMT2": bill_amt2, "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4, "BILL_AMT5": bill_amt5, "BILL_AMT6": bill_amt6,
        "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6
    }])

    # Align input columns exactly to the fitted model's training feature order.
    expected = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else list(row.columns)
    row = row.reindex(columns=expected)
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= threshold)

    st.subheader("Prediction result")
    st.metric("Estimated default probability", f"{probability:.1%}")
    if prediction == 1:
        st.error(f"Model flag at threshold {threshold:.0%}: Potential default")
    else:
        st.success(f"Model flag at threshold {threshold:.0%}: No default flag")
    st.info(
        "This is a statistical estimate from a historical dataset. It is not a certainty, "
        "does not explain the cause of risk, and should not determine a real credit decision."
    )
