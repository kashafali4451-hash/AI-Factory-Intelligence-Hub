import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Factory Intelligence Hub",
    page_icon="🏭",
    layout="wide"
)


# ==========================================
# LOAD TRAINED ML MODEL
# ==========================================

MODEL_PATH = "factory_failure_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    model_loaded = True
except Exception:
    model = None
    model_loaded = False


# ==========================================
# PAGE TITLE
# ==========================================

st.title("🏭 AI Factory Intelligence Hub")
st.caption(
    "Autonomous Manufacturing Intelligence & Predictive Maintenance"
)


# ==========================================
# SYSTEM STATUS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    if model_loaded:
        st.success("🟢 ML Model Online")
    else:
        st.error("🔴 ML Model Not Found")

with col2:
    st.info("🟢 Sensor System Online")

with col3:
    st.info("🟢 Multi-Agent System Ready")


st.divider()


# ==========================================
# FACTORY TELEMETRY INPUT
# ==========================================

st.header("📡 Live Factory Telemetry")

col1, col2 = st.columns(2)

with col1:

    temperature = st.slider(
        "🌡️ Temperature (°C)",
        min_value=60.0,
        max_value=110.0,
        value=85.0,
        step=0.5
    )

    vibration = st.slider(
        "📳 Vibration (mm/s)",
        min_value=1.0,
        max_value=8.0,
        value=3.0,
        step=0.1
    )


with col2:

    pressure = st.slider(
        "💨 Pressure",
        min_value=20.0,
        max_value=100.0,
        value=50.0,
        step=1.0
    )

    machine_age = st.slider(
        "⚙️ Machine Age (Years)",
        min_value=1,
        max_value=15,
        value=5,
        step=1
    )


st.divider()


# ==========================================
# PREDICTIVE MAINTENANCE
# ==========================================

st.header("🤖 Predictive Maintenance AI")


if model_loaded:

    features = np.array([
        [
            temperature,
            vibration,
            pressure,
            machine_age
        ]
    ])

    probabilities = model.predict_proba(features)[0]

    failure_probability = float(probabilities[1])

    if failure_probability >= 0.70:

        machine_health = "CRITICAL"
        health_message = "⚠️ Immediate maintenance recommended."

    elif failure_probability >= 0.40:

        machine_health = "WARNING"
        health_message = "🟡 Preventive inspection recommended."

    else:

        machine_health = "STABLE"
        health_message = "🟢 Machine operating within predicted safe range."


    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Failure Probability",
            f"{failure_probability * 100:.1f}%"
        )

    with col2:
        st.metric(
            "Machine Health",
            machine_health
        )

    with col3:
        st.metric(
            "Temperature",
            f"{temperature:.1f} °C"
        )


    st.info(health_message)


else:

    st.error(
        "factory_failure_model.pkl not found. "
        "Please run train.py first."
    )


st.divider()


# ==========================================
# MULTI-AGENT ANALYSIS
# ==========================================

st.header("🧠 Multi-Agent Factory Intelligence")

try:

    from agents_system import run_multi_agent_system

    agent_results = run_multi_agent_system(
        temperature,
        vibration
    )

    # --------------------------------------
    # Predictive Agent
    # --------------------------------------

    st.subheader("🔧 Predictive Maintenance Agent")

    predictive = agent_results["predictive"]

    st.write(
        f"**Machine Health:** {predictive['machine_health']}"
    )

    st.write(
        f"**Failure Probability:** "
        f"{predictive['failure_probability'] * 100:.1f}%"
    )

    st.write(
        f"**Forecast:** {predictive['forecast']}"
    )

    st.caption(
        f"Model: {predictive['model']}"
    )


    # --------------------------------------
    # Vision Agent
    # --------------------------------------

    st.subheader("👁️ Vision Agent")

    vision = agent_results["vision"]

    st.write(
        f"**Status:** {vision['status']}"
    )

    st.write(
        f"**Severity:** {vision['severity']}"
    )


    # --------------------------------------
    # Knowledge Agent
    # --------------------------------------

    st.subheader("📚 Knowledge / SOP Agent")

    knowledge = agent_results["knowledge"]

    st.write(
        f"**Recommended Procedure:** "
        f"{knowledge['procedure']}"
    )

    st.caption(
        f"Source: {knowledge['source']}"
    )


except Exception as e:

    st.error(
        f"Multi-Agent System Error: {e}"
    )


st.divider()


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.header("📊 Model Feature Importance")

if model_loaded:

    feature_names = [
        "Temperature",
        "Vibration",
        "Pressure",
        "Machine Age"
    ]

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Feature")
    )

    st.caption(
        "Feature importance shows which factory variables "
        "the Random Forest model relied on most during prediction."
    )


st.divider()


# ==========================================
# DIGITAL TWIN
# ==========================================

st.header("🧪 Digital Twin — What-If Simulation")

st.write(
    "Simulate a change in operating conditions and "
    "observe how the ML model's predicted failure risk changes."
)

scenario_temperature = st.slider(
    "Scenario Temperature (°C)",
    min_value=60.0,
    max_value=110.0,
    value=float(temperature),
    step=0.5
)

scenario_vibration = st.slider(
    "Scenario Vibration (mm/s)",
    min_value=1.0,
    max_value=8.0,
    value=float(vibration),
    step=0.1
)

scenario_pressure = st.slider(
    "Scenario Pressure",
    min_value=20.0,
    max_value=100.0,
    value=float(pressure),
    step=1.0
)


if model_loaded:

    scenario_features = np.array([
        [
            scenario_temperature,
            scenario_vibration,
            scenario_pressure,
            machine_age
        ]
    ])

    scenario_probability = float(
        model.predict_proba(scenario_features)[0][1]
    )

    st.subheader("Digital Twin Prediction")

    st.metric(
        "Scenario Failure Probability",
        f"{scenario_probability * 100:.1f}%"
    )

    if scenario_probability >= 0.70:

        st.error(
            "⚠️ Digital Twin predicts a high-risk operating condition."
        )

    elif scenario_probability >= 0.40:

        st.warning(
            "🟡 Digital Twin predicts a warning-level condition."
        )

    else:

        st.success(
            "🟢 Digital Twin predicts a relatively stable condition."
        )


st.divider()


# ==========================================
# HUMAN-IN-THE-LOOP
# ==========================================

st.header("👨‍🔧 Human Supervisor Decision")

human_decision = st.radio(
    "Supervisor Action:",
    [
        "Approve AI Recommendation",
        "Reject AI Recommendation",
        "Request Further Inspection"
    ]
)


if st.button("Submit Supervisor Decision"):

    st.success(
        f"Supervisor decision recorded: {human_decision}"
    )

    st.write(
        "The human supervisor remains the final decision-maker."
    )


st.divider()


# ==========================================
# FACTORY DATA TABLE
# ==========================================

st.header("📋 Current Factory State")

factory_state = pd.DataFrame({
    "Parameter": [
        "Temperature",
        "Vibration",
        "Pressure",
        "Machine Age"
    ],
    "Current Value": [
        f"{temperature:.1f} °C",
        f"{vibration:.1f} mm/s",
        f"{pressure:.1f}",
        f"{machine_age} years"
    ]
})

st.dataframe(
    factory_state,
    use_container_width=True,
    hide_index=True
)


st.divider()


# ==========================================
# FOOTER
# ==========================================

st.caption(
    "AI Factory Intelligence Hub | "
    "Predictive Maintenance + Multi-Agent Intelligence + Digital Twin"
)