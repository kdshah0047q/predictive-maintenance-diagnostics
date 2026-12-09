import math
import requests
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predictive Maintenance & Failure Diagnostics",
    page_icon="⚙️",
    layout="wide",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">⚙️ Industrial Predictive Maintenance & Failure Diagnostics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Real-time CNC Milling Telemetry Analysis & Multi-Class Fault Classification</div>',
    unsafe_allow_html=True,
)

# --- Sidebar: Endpoint Configuration & Quick Presets ---
saved_url = st.secrets.get("SCORING_URL", "")
saved_key = st.secrets.get("IAM_API_KEY", "")

with st.sidebar:
    st.header("🔌 Model Endpoint Settings")
    mode = st.radio(
        "Inference Mode",
        ["Live Cloud REST API", "Local Physics-Informed Fallback"],
        help="Auto-uses saved cloud credentials when configured in Streamlit Secrets.",
    )

    if mode == "Live Cloud REST API":
        if saved_url and saved_key:
            scoring_url = saved_url
            api_key = saved_key
            st.success("✅ Cloud endpoint & API key loaded from Secrets")
        else:
            scoring_url = st.text_input(
                "Scoring Endpoint URL",
                placeholder="https://us-south.ml.cloud.ibm.com/ml/v4/deployments/.../predictions?version=2021-05-01",
            )
            api_key = st.text_input(
                "Cloud IAM API Key",
                type="password",
                placeholder="Paste your IAM API key here",
            )
    else:
        scoring_url = ""
        api_key = ""

    st.divider()
    st.subheader("🧪 Quick Test Scenarios")
    preset = st.selectbox(
        "Load Sample Telemetry",
        [
            "Custom Input",
            "Normal Operation",
            "Overstrain Failure (OSF)",
            "Heat Dissipation Failure (HDF)",
            "Power Failure (PWF)",
            "Tool Wear Failure (TWF)",
        ],
    )

# --- Preset Values ---
presets = {
    "Normal Operation": ("M", 298.5, 309.0, 1550, 38.0, 45),
    "Overstrain Failure (OSF)": ("L", 302.5, 310.1, 1365, 54.0, 215),
    "Heat Dissipation Failure (HDF)": ("M", 303.8, 311.2, 1320, 49.5, 110),
    "Power Failure (PWF)": ("H", 300.1, 310.5, 2450, 42.0, 90),
    "Tool Wear Failure (TWF)": ("L", 299.2, 309.4, 1490, 41.0, 232),
}

default_vals = presets.get(preset, ("L", 302.5, 310.1, 1365, 54.0, 215))

# --- Helper Functions ---
@st.cache_data(ttl=3000)
def get_iam_token(iam_api_key: str) -> str:
    token_url = "https://iam.cloud.ibm.com/identity/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        "apikey": iam_api_key.strip(),
    }
    response = requests.post(token_url, headers=headers, data=data, timeout=15)
    response.raise_for_status()
    return response.json()["access_token"]


def predict_via_cloud(url: str, iam_api_key: str, row_values: list) -> dict:
    if "version=" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}version=2021-05-01"

    token = get_iam_token(iam_api_key)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    payload = {
        "input_data": [
            {
                "fields": [
                    "Type",
                    "Air temperature [K]",
                    "Process temperature [K]",
                    "Rotational speed [rpm]",
                    "Torque [Nm]",
                    "Tool wear [min]",
                    "Temp_Diff_K",
                    "Mechanical_Power_W",
                ],
                "values": [row_values],
            }
        ]
    }
    res = requests.post(url.strip(), json=payload, headers=headers, timeout=20)
    res.raise_for_status()
    return res.json()


def local_fallback_diagnostic(p_type, temp_diff, rpm, torque, wear, power):
    overstrain_limit = {"L": 11000, "M": 12000, "H": 13000}[p_type]
    if torque * wear > overstrain_limit:
        return "Overstrain Failure", 0.96
    if temp_diff < 8.6 and rpm < 1380:
        return "Heat Dissipation Failure", 0.94
    if power < 3500 or power > 9000:
        return "Power Failure", 0.95
    if wear >= 200:
        return "Tool Wear Failure", 0.91
    return "No Failure", 0.98


# --- Main Layout: Sensor Telemetry Form ---
col_input, col_output = st.columns([1.25, 1], gap="large")

with col_input:
    st.subheader("📡 Machine Sensor Inputs")
    c1, c2 = st.columns(2)
    with c1:
        product_type = st.selectbox(
            "Product Quality Variant (`Type`)",
            ["L", "M", "H"],
            index=["L", "M", "H"].index(default_vals[0]),
            help="L = Low (50%), M = Medium (30%), H = High (20%)",
        )
        air_temp = st.number_input(
            "Air Temperature [K]",
            min_value=290.0,
            max_value=315.0,
            value=float(default_vals[1]),
            step=0.1,
        )
        process_temp = st.number_input(
            "Process Temperature [K]",
            min_value=300.0,
            max_value=325.0,
            value=float(default_vals[2]),
            step=0.1,
        )

    with c2:
        rpm = st.number_input(
            "Rotational Speed [rpm]",
            min_value=1000,
            max_value=3000,
            value=int(default_vals[3]),
            step=5,
        )
        torque = st.number_input(
            "Torque [Nm]",
            min_value=3.0,
            max_value=85.0,
            value=float(default_vals[4]),
            step=0.5,
        )
        tool_wear = st.number_input(
            "Tool Wear [min]",
            min_value=0,
            max_value=260,
            value=int(default_vals[5]),
            step=1,
        )

    # Real-Time Feature Engineering
    temp_diff_k = round(process_temp - air_temp, 2)
    mechanical_power_w = round(torque * (2 * math.pi * rpm / 60.0), 2)

    st.markdown("#### 🧮 Engineered Features (Computed Automatically)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Temp_Diff_K (ΔT)", f"{temp_diff_k} K")
    m2.metric("Mechanical_Power_W", f"{mechanical_power_w:,.2f} W")
    m3.metric("Overstrain Index (Nm·min)", f"{torque * tool_wear:,.0f}")

    run_btn = st.button("🔍 Run Failure Diagnostic", type="primary", use_container_width=True)

# --- Diagnostic Result Panel ---
with col_output:
    st.subheader("🩺 Diagnostic Assessment")

    remediation_map = {
        "No Failure": ("Nominal operating envelope. Continue standard scheduled telemetry monitoring.", "success"),
        "Overstrain Failure": ("Reduce feed rate / cutting torque immediately and inspect spindle load.", "error"),
        "Heat Dissipation Failure": ("Inspect coolant circulation, thermal vents, and increase spindle RPM.", "error"),
        "Power Failure": ("Check motor drive power draw; current mechanical power is outside [3.5 kW, 9.0 kW].", "error"),
        "Tool Wear Failure": ("Schedule immediate cutting insert replacement before catastrophic breakage.", "warning"),
        "Random Failures": ("Run full vibration and electrical subsystem diagnostic check.", "warning"),
    }

    if run_btn:
        row_payload = [
            product_type,
            air_temp,
            process_temp,
            rpm,
            torque,
            tool_wear,
            temp_diff_k,
            mechanical_power_w,
        ]

        try:
            if mode == "Live Cloud REST API":
                if not scoring_url or not api_key:
                    st.warning("Enter both your Scoring Endpoint URL and Cloud IAM API Key in the sidebar.")
                    st.stop()

                with st.spinner("Querying deployed ML model endpoint..."):
                    raw_response = predict_via_cloud(scoring_url, api_key, row_payload)

                pred_block = raw_response["predictions"][0]
                predicted_label = str(pred_block["values"][0][0])
                probs = pred_block["values"][0][1] if len(pred_block["values"][0]) > 1 else None
                confidence = max(probs) if isinstance(probs, list) else 0.99
            else:
                predicted_label, confidence = local_fallback_diagnostic(
                    product_type, temp_diff_k, rpm, torque, tool_wear, mechanical_power_w
                )
                probs = None

            advice, status_type = remediation_map.get(
                predicted_label,
                ("Inspect machine subsystem immediately.", "warning"),
            )

            if status_type == "success":
                st.success(f"### Status: {predicted_label}")
            elif status_type == "warning":
                st.warning(f"### Alert: {predicted_label}")
            else:
                st.error(f"### Critical Fault Predicted: {predicted_label}")

            st.metric("Model Prediction Confidence", f"{confidence * 100:.2f}%")
            st.info(f"**Recommended Maintenance Action:** {advice}")

            if isinstance(probs, list):
                classes = [
                    "Heat Dissipation Failure",
                    "No Failure",
                    "Overstrain Failure",
                    "Power Failure",
                    "Random Failures",
                    "Tool Wear Failure",
                ]
                if len(probs) == len(classes):
                    prob_df = pd.DataFrame({"Failure Mode": classes, "Probability": probs})
                    st.bar_chart(prob_df.set_index("Failure Mode"))

        except Exception as exc:
            st.error(f"Endpoint request failed: {exc}")
    else:
        st.info("Configure sensor values on the left or pick a preset in the sidebar, then click **Run Failure Diagnostic**.")
