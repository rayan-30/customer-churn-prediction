# Customer Churn Prediction

End-to-end churn prediction on the IBM Telco Customer Churn dataset (7,043 customers): exploratory analysis, leakage-safe feature engineering, four-model comparison, SHAP explainability, ROI-based campaign targeting, and a local Streamlit dashboard.

## Headline results

| Item | Result |
|---|---|
| Overall churn rate | 26.5% |
| Best model (XGBoost) test AUC | 0.843 |
| Top-decile lift | 2.91x (top 10% of customers churn at 77.3%) |
| Campaign at optimal threshold | Contacts 36% of customers, reaches 74% of churners |
| High-risk segment | New, month-to-month, fiber, no tech support: 11.8% of customers, 71.1% churn, 31.7% of all churners |

## Business case (held-out test set, 1,409 customers)

Assumptions (illustrative, not from the dataset): customer value Rs. 10,000, offer cost Rs. 1,000 per customer contacted, 30% retention success rate.

| Strategy | Net campaign value |
|---|---|
| Do nothing | Rs. 0 |
| Contact everyone | -Rs. 2.87 lakh |
| **Model-targeted (threshold 0.58)** | **+Rs. 3.25 lakh** |

The threshold was chosen on out-of-fold predictions from the training data, not on the test set. A sensitivity table shows the campaign breaks even at roughly an 18% success rate and stays profitable in 7 of 9 tested scenarios.

## Model comparison

| Model | Test AUC | 5-fold CV AUC (mean ± std) | Train-test gap |
|---|---|---|---|
| Logistic Regression | 0.842 | 0.845 ± 0.012 | 0.008 |
| Random Forest | 0.844 | 0.848 ± 0.011 | 0.048 |
| XGBoost | 0.843 | 0.846 ± 0.011 | 0.047 |
| LightGBM | 0.841 | 0.846 ± 0.013 | 0.046 |

The four models are statistically tied (differences are smaller than the fold-to-fold spread). XGBoost was chosen for SHAP compatibility and deployment, not because it won.

## Key findings

- **Tenure:** churn falls from 47.4% (0-12 months) to 9.5% (49-72 months).
- **Contract:** month-to-month 42.7%, one-year 11.3%, two-year 2.8%; the effect persists within every tenure group.
- **Internet service:** fiber churns at 41.9% vs 19.0% for DSL, across all contract types. Price is not the driver (fiber churners pay less than stayers).
- **Add-ons:** online security and tech support are associated with about 27 points lower churn among fiber customers (association, not proven causation).
- **Payment method:** electronic-check customers churn at 43.5% vs about 18% for other methods (verify).

## Risk tiers (test set)

| Tier | Customers | Observed churn rate | Suggested action |
|---|---|---|---|
| High | 506 | 54.7% | Priority retention offer |
| Medium | 193 | 24.4% | Low-cost nudge only (below about Rs. 700) |
| Low | 710 | 7.0% | No campaign |

## Repository structure

```
customer-churn-prediction/
├── data/raw/                original dataset (never edited)
├── data/processed/          cleaned data, features, train/test splits
├── notebooks/               01 to 05 (run in order)
├── app/06_streamlit_app.py  interactive dashboard
├── models/                  final model, scaler, config, comparison tables
├── images/                  screenshots
└── requirements.txt
```

| Notebook | Purpose |
|---|---|
| 01_data_collection | Load, inspect, clean (TotalCharges fix), save |
| 02_eda | Hypothesis-driven analysis of churn drivers and segments |
| 03_feature_engineering | Engineered features, encoding, stratified split, scaling |
| 04_modelling | Four models, cross-validation, ROI threshold, lift, final model |
| 05_explainability | SHAP global and individual explanations, risk tiers, recommendations |

## Run the dashboard locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/06_streamlit_app.py
```

The processed data and trained model are included, so the notebooks do not need to be re-run first.

## Limitations

- The ROI figures depend on assumed customer value, offer cost and success rate; the dataset contains none of these.
- The risk score is used for ranking and tiering. It is not a calibrated probability because class weighting inflates it.
- SHAP and the add-on analysis show association, not causation. Contract and add-on effects should be validated with a randomised pilot.
- Single public dataset, one snapshot in time; no seasonality, competitor or network-quality data.

## Data

IBM Telco Customer Churn sample dataset (available on Kaggle).