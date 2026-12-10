import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix

st.set_page_config(page_title="AI Credit Card Fraud Detector", page_icon="🛡️", layout="wide")

# Realistic imbalanced banking dataset generate & train karna
@st.cache_resource
def build_fraud_model():
    np.random.seed(42)
    n_samples = 4000

    amount = np.random.exponential(scale=3500, size=n_samples)
    hour = np.random.randint(0, 24, n_samples)
    distance_km = np.random.exponential(scale=18, size=n_samples)
    is_foreign = np.random.choice([0, 1], size=n_samples, p=[0.92, 0.08])
    failed_attempts = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.85, 0.10, 0.03, 0.02])
    online_txn = np.random.choice([0, 1], size=n_samples, p=[0.55, 0.45])

    # Fraud risk score logic (realistic anomaly patterns)
    risk_score = (
        (amount > 12000).astype(int) * 2.2
        + ((hour >= 1) & (hour <= 4)).astype(int) * 1.8
        + (distance_km > 80).astype(int) * 2.0
        + (is_foreign == 1).astype(int) * 2.5
        + (failed_attempts >= 2).astype(int) * 3.0
        + (online_txn == 1).astype(int) * 0.6
        + np.random.normal(0, 1.1, n_samples)
    )

    is_fraud = (risk_score > 4.6).astype(int)

    df = pd.DataFrame({
        "amount": np.round(amount, 2),
        "hour": hour,
        "distance_km": np.round(distance_km, 1),
        "is_foreign": is_foreign,
        "failed_attempts": failed_attempts,
        "online_txn": online_txn,
        "is_fraud": is_fraud
    })

    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # Balanced class_weight imbalanced fraud data ke liye crucial hai
    model = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, y_prob) * 100, 2),
        "precision": round(precision_score(y_test, y_pred) * 100, 2),
        "recall": round(recall_score(y_test, y_pred) * 100, 2),
        "cm": confusion_matrix(y_test, y_pred),
        "feature_importance": pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
    }
    return model, metrics

model, metrics = build_fraud_model()

# Header
st.title("🛡️ AI Credit Card Fraud Detection System")
st.write("Real-time **FinTech Anomaly & Risk Detection** powered by **Balanced Random Forest Classification**.")

# Top Model Performance KPIs
k1, k2, k3 = st.columns(3)
k1.metric("ROC-AUC Score", f"{metrics['roc_auc']}%", "High Discrimination")
k2.metric("Fraud Recall (Catch Rate)", f"{metrics['recall']}%", "Imbalanced-Tuned")
k3.metric("Precision", f"{metrics['precision']}%", "Low False Alarms")

st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Single Transaction Check", "📂 Batch CSV Audit", "📊 Model Insights"])

# TAB 1: Single Transaction Check
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        amount = st.number_input("💳 Transaction Amount (₹)", min_value=10.0, max_value=500000.0, value=18500.0, step=500.0)
        hour = st.slider("🕒 Hour of Transaction (0 - 23)", min_value=0, max_value=23, value=2)
        distance_km = st.slider("📍 Distance from Home Location (km)", min_value=0.0, max_value=500.0, value=120.0)
    with c2:
        is_foreign = 1 if st.selectbox("🌍 International / Foreign Transaction?", ["No", "Yes"]) == "Yes" else 0
        failed_attempts = st.selectbox("🔐 Previous Failed PIN/OTP Attempts", [0, 1, 2, 3], index=2)
        online_txn = 1 if st.selectbox("🛒 Transaction Channel", ["In-Store / POS", "Online / E-Commerce"]) == "Online / E-Commerce" else 0

    if st.button("Analyze Transaction Risk 🚨", use_container_width=True):
        txn_df = pd.DataFrame([{
            "amount": amount,
            "hour": hour,
            "distance_km": distance_km,
            "is_foreign": is_foreign,
            "failed_attempts": failed_attempts,
            "online_txn": online_txn
        }])

        fraud_prob = model.predict_proba(txn_df)[0][1] * 100

        st.subheader(f"Fraud Risk Probability: **{fraud_prob:.1f}%**")
        st.progress(min(int(fraud_prob), 100))

        if fraud_prob >= 65:
            st.error("🚨 **HIGH FRAUD ALERT:** Block transaction immediately and trigger 2FA / customer verification!")
        elif fraud_prob >= 35:
            st.warning("⚠️ **MODERATE RISK:** Flag for step-up OTP verification before approval.")
        else:
            st.success("✅ **LEGITIMATE TRANSACTION:** Normal spending pattern detected. Safe to approve.")

# TAB 2: Batch CSV Upload & Audit
with tab2:
    st.write("Upload a CSV file containing columns: `amount, hour, distance_km, is_foreign, failed_attempts, online_txn`")
    
    # Sample CSV download button for easy testing
    sample_data = pd.DataFrame([
        {"amount": 850, "hour": 14, "distance_km": 3.5, "is_foreign": 0, "failed_attempts": 0, "online_txn": 0},
        {"amount": 45000, "hour": 3, "distance_km": 210.0, "is_foreign": 1, "failed_attempts": 2, "online_txn": 1},
        {"amount": 2200, "hour": 19, "distance_km": 8.0, "is_foreign": 0, "failed_attempts": 0, "online_txn": 1},
        {"amount": 29000, "hour": 2, "distance_km": 150.0, "is_foreign": 1, "failed_attempts": 3, "online_txn": 1}
    ])
    st.download_button("⬇️ Download Sample Transactions CSV", sample_data.to_csv(index=False), "sample_transactions.csv", "text/csv")

    uploaded_csv = st.file_uploader("Upload Transactions CSV", type=["csv"])
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        probs = model.predict_proba(batch_df)[:, 1] * 100
        batch_df["Fraud_Risk_%"] = np.round(probs, 1)
        batch_df["Status"] = np.where(probs >= 50, "🚨 FRAUD", "✅ SAFE")
        st.dataframe(batch_df, use_container_width=True)

# TAB 3: Model Feature Importance
with tab3:
    st.subheader("Top Fraud Indicators (Feature Importance)")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    metrics["feature_importance"].plot(kind="barh", color="#ef4444", ax=ax)
    ax.set_xlabel("Relative Importance Score")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)