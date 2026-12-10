# Industrial Predictive Maintenance & Failure Diagnostics

An end-to-end machine learning diagnostic system built with **IBM watsonx.ai Studio (AutoAI)**, **IBM Cloud**, and **Streamlit** to classify CNC milling machine failure modes in real time from operational sensor telemetry.

🔗 **Live Interactive Web Dashboard:** [predictive-maintenance-diagnostics.streamlit.app](https://predictive-maintenance-diagnostics.streamlit.app/)

---

## 📌 Problem Statement
Unplanned breakdowns in industrial CNC milling machines halt production lines, damage expensive spindle and cutting hardware, and delay deliveries. Relying on reactive repairs happens too late, while fixed calendar maintenance replaces healthy components prematurely. Across **10,000 operational telemetry records**, checking individual sensor thresholds fails to detect coupled thermal and mechanical stress.

This project implements a **multi-class classification model** that predicts the exact machine operating state across **6 categories**:
1. **No Failure** *(Nominal operating state)*
2. **Overstrain Failure (OSF)**
3. **Heat Dissipation Failure (HDF)**
4. **Power Failure (PWF)**
5. **Tool Wear Failure (TWF)**
6. **Random Failures (RNF)**

---

## ⚙️ Physics-Informed Feature Engineering
To capture coupled thermodynamic and mechanical load behavior beyond raw sensor inputs, two domain-specific features are engineered prior to model training and real-time inference:

* **Temperature Differential (`Temp_Diff_K`):**
  $$\Delta T = \text{Process temperature [K]} - \text{Air temperature [K]}$$
  Captures heat dissipation efficiency across the machining zone.
* **Mechanical Spindle Power (`Mechanical_Power_W`):**
  $$P = \text{Torque [Nm]} \times \left(\frac{2\pi \times \text{Rotational speed [rpm]}}{60}\right)$$
  Quantifies real-time mechanical power draw on the drive system.

---

## 🏆 Model Training & AutoAI Results
* **Platform:** IBM watsonx.ai Studio – AutoAI (`Failure_Mode_AutoAI`)
* **Dataset:** `Data.csv` (10,000 records, 8 input features, target column: `Failure Type`)
* **Winning Pipeline:** **Pipeline 2 – LGBM Classifier** (LightGBM)
* **Cross-Validation Accuracy:** **98.5% (`0.985`)**
* **Enhancements Applied:** Hyperparameter Optimization Stage 1 (`HPO-1`)
* **Cloud Deployment:** Deployed as an online REST API (`PdM_Live_Endpoint`) on IBM watsonx.ai Runtime

---

## 🧪 Verified End-to-End Test Case
Passing the following sensor telemetry into either the **IBM Cloud Online Endpoint (`PdM_Live_Endpoint`)** or the **Streamlit Web App** yields **Heat Dissipation Failure** with **100% confidence**:

| Feature | Input Value |
| :--- | :--- |
| `Type` | `L` |
| `Air temperature [K]` | `302.5` |
| `Process temperature [K]` | `310.1` |
| `Rotational speed [rpm]` | `1365` |
| `Torque [Nm]` | `54.0` |
| `Tool wear [min]` | `215` |
| `Temp_Diff_K` *(Computed)* | `7.6 K` |
| `Mechanical_Power_W` *(Computed)* | `7,718.89 W` |

---

## 📂 Repository Structure

```text
predictive-maintenance-diagnostics/
├── Data.csv                                          # 10,000-record CNC telemetry dataset
├── _P2 - LGBM Classifier_ Failure_Mode_AutoAI.ipynb  # Python notebook exported from IBM Cloud
├── Predictive Maintenance.pptx                       # Final AICTE–IBM project presentation
├── problemstatement.pdf                              # Formal project problem statement document
├── app.py                                            # Streamlit interactive diagnostic web app
├── requirements.txt                                  # Python dependencies for Streamlit Cloud
└── README.md                                         # Project documentation
