import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")

BASE = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "models" / "final_model.joblib")
    with open(BASE / "models" / "config.json") as f:
        config = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, config, explainer


model, config, explainer = load_artifacts()
FEATURES = config["feature_columns"]
THRESHOLD = config["threshold"]
TIER_CUT_LOW = config["tier_cut_low"]

st.title("Customer Churn Risk Dashboard")
st.caption("Telco customer churn model (XGBoost) with SHAP explanations and ROI-based risk tiers.")

st.sidebar.header("Customer profile")

st.sidebar.subheader("Account")
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment = st.sidebar.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
paperless = st.sidebar.checkbox("Paperless billing", value=True)
monthly = st.sidebar.number_input("Monthly charges", min_value=15.0, max_value=125.0, value=70.0, step=0.5)
st.sidebar.caption("Total charges are estimated as tenure x monthly charges.")

st.sidebar.subheader("Services")
phone = st.sidebar.checkbox("Phone service", value=True)
multiple_lines = st.sidebar.checkbox("Multiple lines") if phone else False
internet = st.sidebar.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

ADDON_LABELS = {
    "Online security": "OnlineSecurity",
    "Online backup": "OnlineBackup",
    "Device protection": "DeviceProtection",
    "Tech support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming movies": "StreamingMovies",
}
addons = {col: False for col in ADDON_LABELS.values()}
if internet != "No":
    for label, col in ADDON_LABELS.items():
        addons[col] = st.sidebar.checkbox(label)

st.sidebar.subheader("Demographics")
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.checkbox("Senior citizen")
partner = st.sidebar.checkbox("Has partner")
dependents = st.sidebar.checkbox("Has dependents")

def build_features():
    total = monthly * tenure
    avg_spend = total / tenure if tenure > 0 else monthly
    fiber = internet == "Fiber optic"

    row = {
        "SeniorCitizen": int(senior),
        "Partner": int(partner),
        "Dependents": int(dependents),
        "tenure": tenure,
        "PhoneService": int(phone),
        "MultipleLines": int(multiple_lines),
        "OnlineSecurity": int(addons["OnlineSecurity"]),
        "OnlineBackup": int(addons["OnlineBackup"]),
        "DeviceProtection": int(addons["DeviceProtection"]),
        "TechSupport": int(addons["TechSupport"]),
        "StreamingTV": int(addons["StreamingTV"]),
        "StreamingMovies": int(addons["StreamingMovies"]),
        "PaperlessBilling": int(paperless),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        # engineered features, same definitions as Notebook 3
        "NumAddons": sum(int(v) for v in addons.values()),
        "HasProtection": int(addons["OnlineSecurity"] or addons["TechSupport"]),
        "NewCustomer": int(tenure <= 12),
        "FiberMonthToMonth": int(fiber and contract == "Month-to-month"),
        "AvgMonthlySpend": avg_spend,
        "PriceChange": monthly - avg_spend,
        "IsMale": int(gender == "Male"),
        # one-hot columns (first category of each is the dropped baseline)
        "InternetService_Fiber optic": int(fiber),
        "InternetService_No": int(internet == "No"),
        "Contract_One year": int(contract == "One year"),
        "Contract_Two year": int(contract == "Two year"),
        "PaymentMethod_Credit card (automatic)": int(payment == "Credit card (automatic)"),
        "PaymentMethod_Electronic check": int(payment == "Electronic check"),
        "PaymentMethod_Mailed check": int(payment == "Mailed check"),
    }

    X = pd.DataFrame([row]).reindex(columns=FEATURES)
    if X.isna().any().any():
        missing = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Feature mismatch with training columns: {missing}")
    return X


X_new = build_features()

score = float(model.predict_proba(X_new)[0, 1])

if score >= THRESHOLD:
    tier = "High"
elif score >= TIER_CUT_LOW:
    tier = "Medium"
else:
    tier = "Low"

# Observed churn rate per tier on the held-out test set (Notebook 5)
TIER_STATS = {"High": 54.7, "Medium": 24.4, "Low": 7.0}

TIER_ACTION = {
    "High": "Priority retention offer: contract-upgrade incentive, tech support / security trial, or a personal call. Offer cost is justified at this risk level.",
    "Medium": "Low-cost nudge only (keep cost below about Rs. 700): auto-pay cashback or an email. A full discount does not pay back at this risk level.",
    "Low": "No campaign. Offers here mostly go to customers who would have stayed anyway.",
}

st.subheader("Prediction")
c1, c2, c3 = st.columns(3)
c1.metric("Risk score", f"{score:.2f}")
c2.metric("Risk tier", tier)
c3.metric("Observed churn rate in this tier", f"{TIER_STATS[tier]}%")

if tier == "High":
    st.error(TIER_ACTION[tier])
elif tier == "Medium":
    st.warning(TIER_ACTION[tier])
else:
    st.success(TIER_ACTION[tier])

st.caption(
    "The risk score is used for ranking and tiering. It is not a calibrated probability "
    "(class weighting inflates it), so the observed tier churn rate is the honest reference."
)

st.subheader("Why this score? Top drivers")

sv = explainer(X_new)
impact = pd.Series(sv.values[0], index=FEATURES)
top = impact.loc[impact.abs().nlargest(6).index].sort_values()

labels = [f"{name} = {X_new.iloc[0][name]:g}" for name in top.index]
colors = ["#D9534F" if v > 0 else "#4C9F70" for v in top.values]

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(labels, top.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Impact on risk score (red raises risk, green lowers it)")
plt.tight_layout()
st.pyplot(fig)

with st.expander("Assumptions and limitations"):
    a = config["assumptions"]
    st.write(
        f"Business case assumptions (illustrative, not from the dataset): customer value Rs. {a['clv']:,}, "
        f"offer cost Rs. {a['offer_cost']:,}, retention success rate {a['success_rate']:.0%}. "
        f"High-risk threshold {THRESHOLD}, medium cut-off {TIER_CUT_LOW}."
    )
    st.write(
        "SHAP shows what drove the model's score, which is association and not proof of cause. "
        "Total charges are estimated from tenure and monthly charges. "
        "The model was trained on a single public telecom dataset (7,043 customers)."
    )