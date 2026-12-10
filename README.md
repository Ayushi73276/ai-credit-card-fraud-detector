# 🛡️ AI Credit Card Fraud Detection System

**AI Credit Card Fraud Detection System** is a FinTech Machine Learning web application built to identify suspicious and fraudulent financial transactions in real time. Because real-world banking datasets are heavily imbalanced, the system uses a **Class-Weighted Random Forest Classifier** evaluated on **ROC-AUC, Recall, and Precision** rather than raw accuracy alone.

Users can test individual transactions with interactive risk sliders, audit bulk transaction logs via CSV upload, and inspect key fraud indicators through built-in feature importance charts.

## ✨ Key Features
- **Real-Time Risk Scoring:** Calculates exact fraud probability (%) and triggers actionable alerts (Approve, OTP Verify, or Block).
- **Bulk CSV Transaction Audit:** Upload transaction batches to flag suspicious entries automatically (includes a downloadable sample CSV).
- **Imbalanced ML Metrics:** Displays ROC-AUC, Recall, Precision, and feature importance visualizations.

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Launch the app: `streamlit run app.py`