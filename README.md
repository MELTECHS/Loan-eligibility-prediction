# Intelligent Loan Eligibility and Credit Risk Prediction System

A machine learning app that predicts whether a loan application is likely to be approved.
**Live app:** https://loan-eligibility-prediction-napp3qrtkzfbco7pghqdqku.streamlit.app/
## Project structure
| Path | Purpose |
|---|---|
| `Loan_status_prediction_model.ipynb` | EDA, preprocessing, training, evaluation |
| `features.py` | Feature engineering used by notebook and app |
| `app.py` | Streamlit interface |
| `model/loan_model.joblib` | Saved pipeline |
| `reports/` | Charts and metrics |
| `data/loan_data.csv` | Dataset |

## Run it
    pip install -r requirements.txt
    streamlit run app.py

Use Python 3.12.

## Dataset
614 applications, 13 columns; target `Loan_Status` (422 approved, 192 rejected). Source: Provided by the course instructor.

## Method
1. **Cleaning:** checked duplicates (none). Missing values are filled (median for numbers, most frequent for categories) instead of dropping rows.
2. **Feature engineering:** total income, loan amount and estimated instalment (log-transformed), loan-to-income ratio. The instalment ignores interest.
3. **Encoding and scaling:** one-hot encoding and standard scaling.
4. **Split:** 80/20, stratified. Imputation and scaling are fitted on training data only.
5. **Models:** Logistic Regression, Decision Tree, Random Forest, compared with 5-fold cross-validation.

## Evaluation report
| Model | CV F1 | Train acc | Test acc | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.873 | 0.811 | 0.805 | 0.796 | 0.965 | 0.872 | 0.787 |
| Decision Tree | 0.874 | 0.845 | 0.821 | 0.818 | 0.953 | 0.880 | 0.748 |
| Random Forest | 0.875 | 0.859 | 0.821 | 0.825 | 0.941 | 0.879 | 0.815 |

**Chosen model: Random Forest.** It had the highest cross-validation F1, though the three are very close. It also had the best test ROC AUC. Always predicting "approved" would score 0.691 accuracy.

![Exploratory analysis](reports/eda.png)
![Confusion matrices](reports/confusion_matrices.png)

## Limitations
- The model finds only about 55% of rejected applications in the test set, so it approves many risky applicants.
- The dataset is small, and the test set has 123 rows.
- It predicts past approval decisions, not actual repayment, and may repeat past bias.
- Gender is excluded, but other fields can still act as proxies.
- Not suitable for real lending decisions.

## Future work
More data, repayment outcomes, threshold tuning, class weighting and fairness checks.
