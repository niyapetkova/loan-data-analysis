
# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment: Final Project
Loan Approval + Lender Routing
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval", layout="wide")


@st.cache_resource
def load_artifacts():
    # The tree was trained on STANDARDIZED numeric features, so we need the fitted scaler too
    with open("my_model.pkl", "rb") as file:
        model = pickle.load(file)
    with open("my_model.pkl", "rb") as file:
        scaler = pickle.load(file)
    return model, scaler


model, scaler = load_artifacts()

# Business settings taken from the notebook
THRESHOLD = 0.20                                   # approve if P(Approved) >= 0.20
PAYOUTS = {"A": 250, "B": 350, "C": 150}           # payout per approved loan, by lender
NUMERIC_FEATURES = list(scaler.feature_names_in_)  # the 4 columns the scaler was fit on

st.title("Loan Approval Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
# Labels shown to the user -> exact category values used in the training data
# (note: "debt_conslidation" is spelled that way in the dataset)
REASONS = {
    "Cover an unexpected cost": "cover_an_unexpected_cost",
    "Credit card refinancing": "credit_card_refinancing",
    "Debt consolidation": "debt_conslidation",
    "Home improvement": "home_improvement",
    "Major purchase": "major_purchase",
    "Other": "other",
}
STATUSES = {"Full-time": "full_time", "Part-time": "part_time", "Unemployed": "unemployed"}
SECTORS = [
    "communication_services", "consumer_discretionary", "consumer_staples", "energy",
    "financials", "health_care", "industrials", "information_technology",
    "materials", "real_estate", "utilities",
]


def fico_group(score):
    """Standard FICO bands (matches the Fico_Score_group column in the data)."""
    if score < 580:
        return "poor"
    if score < 670:
        return "fair"
    if score < 740:
        return "good"
    if score < 800:
        return "very_good"
    return "excellent"


st.subheader("Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan & Housing")
    loan_amount = st.number_input("Requested Loan Amount ($)", min_value=5000, max_value=750000, value=44000, step=1000)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=12000, value=1670, step=50)
    reason_label = st.selectbox("Reason for Loan", list(REASONS.keys()))

with col2:
    st.markdown("##### Employment & Income")
    status_label = st.selectbox("Employment Status", list(STATUSES.keys()))
    sector = st.selectbox("Employment Sector", SECTORS, format_func=lambda s: s.replace("_", " ").title())
    income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=20000, value=5150, step=100)

with col3:
    st.markdown("##### Credit History")
    fico = st.slider("FICO Score", min_value=300, max_value=850, value=634, step=1)
    st.caption(f"FICO tier: **{fico_group(fico).replace('_', ' ').title()}**")
    bankrupt_label = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

# ---------------------------------------------------------
# 3. DATA PREPROCESSING (mirrors the notebook)
# ---------------------------------------------------------
def build_features(lender):
    """Build the 1-row model input for this applicant, as if sent to the given lender."""
    row = pd.DataFrame({
        "Requested_Loan_Amount": [float(loan_amount)],
        "FICO_score": [float(fico)],
        "Monthly_Gross_Income": [float(income)],
        "Monthly_Housing_Payment": [float(housing)],
        "Ever_Bankrupt_or_Foreclose": [1.0 if bankrupt_label == "Yes" else 0.0],
        "Reason": [REASONS[reason_label]],
        "Fico_Score_group": [fico_group(fico)],
        "Employment_Status": [STATUSES[status_label]],
        "Employment_Sector": [sector],
    })

    # Standardize the same 4 numeric columns the scaler was fit on
    row[NUMERIC_FEATURES] = scaler.transform(row[NUMERIC_FEATURES])

    # One-hot encode, then align to the exact training columns.
    # Training used drop_first=True, so baseline categories (Lender A, full_time, etc.)
    # have no column; reindex drops them, and any missing dummy is filled with 0.
    row = pd.get_dummies(row, columns=["Reason", "Fico_Score_group", "Employment_Status", "Employment_Sector"], dtype=float)
    row["Lender_B"] = 1.0 if lender == "B" else 0.0
    row["Lender_C"] = 1.0 if lender == "C" else 0.0
    return row.reindex(columns=model.feature_names_in_, fill_value=0.0)


# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Loan Application", type="primary"):
    # Simulate sending this applicant to each lender and compute expected payout
    rows = []
    for lender, payout in PAYOUTS.items():
        prob = model.predict_proba(build_features(lender))[0][1]  # class 1 = Approved
        rows.append({"Lender": lender, "Approval Probability": prob, "Payout": payout, "Expected Payout": prob * payout})
    results = pd.DataFrame(rows)

    best = results.loc[results["Expected Payout"].idxmax()]
    best_prob = best["Approval Probability"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended Lender", f"Lender {best['Lender']}")
    m2.metric("Approval Probability", f"{best_prob * 100:.1f}%")
    m3.metric("Expected Payout", f"${best['Expected Payout']:,.2f}")

    # Apply the 0.20 business threshold (the default 0.50 would approve almost nobody)
    if best_prob >= THRESHOLD:
        st.success(f"The prediction is: **Approved** 💲 Route to **Lender {best['Lender']}** (approval probability ≥ {THRESHOLD:.0%})")
    else:
        st.error(f"The prediction is: **Denied** 🚫 Even the best lender is below the {THRESHOLD:.0%} approval cutoff")

    st.markdown("##### Expected payout by lender")
    display = results.copy()
    display["Approval Probability"] = (display["Approval Probability"] * 100).map("{:.1f}%".format)
    display["Payout"] = display["Payout"].map("${:,.0f}".format)
    display["Expected Payout"] = display["Expected Payout"].map("${:,.2f}".format)
    st.dataframe(display, hide_index=True)

