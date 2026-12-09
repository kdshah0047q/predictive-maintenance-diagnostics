# ⚙️ Industrial Predictive Maintenance & Failure Diagnostics

An end-to-end machine learning diagnostic system and interactive web application designed to predict CNC milling machine failure modes from real-time sensor telemetry.

🔗 **Live Application:** [Open Predictive Maintenance Dashboard](https://predictive-maintenance-diagnostics.streamlit.app/)

---

## 📌 Project Overview

Unplanned equipment downtime in industrial manufacturing leads to costly production halts and accelerated component degradation. This project implements a multi-class classification pipeline that analyzes physical machine telemetry—temperature, rotational speed, torque, and tool wear—alongside domain-engineered thermodynamic and mechanical features to detect impending failures and recommend targeted maintenance actions.

### Supported Failure Classifications
* **No Failure:** Nominal machine operation within safe thermal and mechanical limits.
* **Overstrain Failure (OSF):** Excessive product of cutting torque and tool wear exceeding product-variant thresholds.
* **Heat Dissipation Failure (HDF):** Insufficient air-to-process temperature differential combined with low spindle rotational speed.
* **Power Failure (PWF):** Mechanical power draw falling outside the nominal `[3,500 W, 9,000 W]` operating envelope.
* **Tool Wear Failure (TWF):** Cumulative cutting tool degradation reaching critical wear thresholds.
* **Random Failures (RNF):** Non-deterministic electrical or mechanical anomalies.

---

## 🛠️ Tech Stack & Architecture

* **Modeling & Pipeline Optimization:** Automated Machine Learning (XGBoost & LightGBM multi-class classifiers with automated feature engineering and hyperparameter optimization)
* **Frontend Web Application:** Streamlit (`app.py`)
* **Backend Inference:** Cloud REST API Scoring Endpoint with automatic local physics-informed fallback
* **Cloud Deployment:** Streamlit Community Cloud

### Feature Engineering
In addition to raw sensor telemetry (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`), the pipeline computes two domain-specific features in real time:
1. **`Temp_Diff_K` ($\Delta T$):** $\text{Process Temperature} - \text{Air Temperature}$
2. **`Mechanical_Power_W` ($P$):** $\text{Torque} \times \left(\frac{2\pi \times \text{RPM}}{60}\right)$

---

## 📂 Repository Structure

```text
predictive-maintenance-diagnostics/
├── app.py                                           # Streamlit web application & inference client
├── requirements.txt                                 # Python dependencies for deployment
├── Data.csv                                         # Industrial milling telemetry dataset (10,000 records)
├── Predictive_Maintenance_Failure_Diagnostics.ipynb # Exported AutoML training & evaluation notebook
└── README.md                                        # Project documentation
