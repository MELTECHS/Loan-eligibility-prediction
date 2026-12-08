"""Feature engineering shared by the notebook and the app."""
import numpy as np

NUMERIC = ["LogTotalIncome", "LogLoanAmount", "LogEMI", "LoanToIncome",
           "Loan_Amount_Term", "Credit_History"]
CATEGORICAL = ["Married", "Dependents", "Education", "Self_Employed", "Property_Area"]

def add_features(df):
    df = df.copy()
    income = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["LogTotalIncome"] = np.log1p(income)
    df["LogLoanAmount"] = np.log1p(df["LoanAmount"])
    df["LogEMI"] = np.log1p(df["LoanAmount"] * 1000 / df["Loan_Amount_Term"])
    df["LoanToIncome"] = df["LoanAmount"] * 1000 / income.clip(lower=1)
    return df[NUMERIC + CATEGORICAL]
