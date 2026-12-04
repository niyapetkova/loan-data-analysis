# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment: Loan Approval & Lender Routing
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval", page_icon="🏦", layout="wide")

# Updated way to load for performance (Essential for GitHub/Streamlit Cloud deployment)
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.title("Loan Approval Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# Business settings from the notebook
THRESHOLD = 0.20                           # approve if P(Approved) >= 0.20
PAYOUTS = {"A": 250, "B": 350, "C": 150}   # payout per approved loan, by lender

# The notebook standardized these 4 columns (StandardScaler) before training the tree,
# so the app applies the same mean / standard deviation (taken from the training set).
SCALER_MEAN = {
    "Requested_Loan_Amount": 52076.88891211203,
    "FICO_score": 632.3656076915038,
    "Monthly_Gross_Income": 5625.425233827987,
    "Monthly_Housing_Payment": 1643.5718465879402,
}
SCALER_SCALE = {
    "Requested_Loan_Amount": 33190.13929354462,
    "FICO_score": 76.62664291743329,
    "Monthly_Gross_Income": 2412.056287597024,
    "Monthly_Housing_Payment": 623.4751183952455,
}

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
    """FICO tier, using the same cutoffs as the Fico_Score_group column in the data."""
    if score <= 580:
        return "poor"
    if score <= 670:
        return "fair"
    if score <= 740:
        return "good"
    if score <= 800:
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
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Assemble the live user inputs into a 1-row DataFrame
input_data = pd.DataFrame({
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

# Standardize the numeric columns exactly like the notebook
for col in SCALER_MEAN:
    input_data[col] = (input_data[col] - SCALER_MEAN[col]) / SCALER_SCALE[col]

# One-hot encode categorical variables
input_data_encoded = pd.get_dummies(
    input_data,
    columns=["Reason", "Fico_Score_group", "Employment_Status", "Employment_Sector"],
    dtype=float,
)

# Align columns to match the exact schema the model saw during training.
# (Training used drop_first=True, so baseline categories have no column, and the
# Lender_B / Lender_C columns start at 0, which means Lender A.)
model_columns = model.feature_names_in_
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0.0

# Reorder columns to match training order exactly
input_data_encoded = input_data_encoded[model_columns]

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Loan Application", type="primary"):
    # Simulate sending this applicant to each lender and compute the expected payout
    rows = []
    for lender, payout in PAYOUTS.items():
        applicant = input_data_encoded.copy()
        applicant["Lender_B"] = 1.0 if lender == "B" else 0.0
        applicant["Lender_C"] = 1.0 if lender == "C" else 0.0

        # probabilities[1] is the exact probability of Approved (Class 1)
        approval_prob = model.predict_proba(applicant)[0][1]
        rows.append({
            "Lender": lender,
            "Approval Probability": approval_prob,
            "Payout": payout,
            "Expected Payout": approval_prob * payout,
        })
    results = pd.DataFrame(rows)

    # Recommend the lender with the highest expected payout
    best = results.loc[results["Expected Payout"].idxmax()]
    best_prob = best["Approval Probability"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended Lender", f"Lender {best['Lender']}")
    m2.metric("Approval Probability", f"{best_prob * 100:.1f}%")
    m3.metric("Expected Payout", f"${best['Expected Payout']:,.2f}")

    # Apply business threshold logic (the notebook's 20% cutoff instead of the rigid 50% default)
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
