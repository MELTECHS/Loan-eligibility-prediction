import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Eligibility Predictor")

@st.cache_resource
def load_model():
    return joblib.load("model/loan_model.joblib")

st.title("Loan Eligibility Predictor")
st.caption("Student project. Predictions are estimates, not a real lending decision.")

with st.form("applicant"):
    left, right = st.columns(2)
    married = left.selectbox("Married", ["No", "Yes"])
    dependents = left.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = left.selectbox("Education", ["Graduate", "Not Graduate"])
    self_emp = left.selectbox("Self employed", ["No", "Yes"])
    area = left.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
    income = right.number_input("Applicant monthly income", min_value=0, value=5000, step=500)
    co_income = right.number_input("Co-applicant monthly income", min_value=0, value=0, step=500)
    amount = right.number_input("Loan amount (in thousands)", min_value=1, value=128)
    term = right.selectbox("Loan term (months)", [360, 480, 300, 240, 180, 120, 84, 60, 36, 12])
    history = right.selectbox("Credit history", ["Meets guidelines", "Does not meet guidelines"])
    submitted = st.form_submit_button("Check eligibility")

if submitted:
    if income + co_income == 0:
        st.error("Enter an income for the applicant or co-applicant.")
    else:
        row = pd.DataFrame([{
            "Married": married, "Dependents": dependents, "Education": education,
            "Self_Employed": self_emp, "ApplicantIncome": income,
            "CoapplicantIncome": co_income, "LoanAmount": amount,
            "Loan_Amount_Term": term, "Credit_History": float(history == "Meets guidelines"),
            "Property_Area": area}])
        model = load_model()
        chance = model.predict_proba(row)[0, 1]
        if model.predict(row)[0] == 1:
            st.success(f"Likely eligible. Estimated approval probability: {chance:.0%}")
        else:
            st.error(f"Likely not eligible (higher risk). Estimated approval probability: {chance:.0%}")
