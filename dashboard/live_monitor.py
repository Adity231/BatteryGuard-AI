
import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from mqtt_service import get_mqtt_service


# ==========================================
# DASHBOARD THEME
# ==========================================

TEAL = "#2DD4BF"
BLUE = "#60A5FA"
PURPLE = "#A78BFA"
YELLOW = "#FACC15"
RED = "#EF4444"
ORANGE = "#F97316"

PANEL = "#142033"
BACKGROUND = "#0B1220"


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_value(value, decimals=3, unit=""):

    if value is None:
        return "N/A"

    try:
        if pd.isna(value):
            return "N/A"

        return f"{float(value):.{decimals}f}{unit}"

    except (ValueError, TypeError):
        return "N/A"


def model_status(value, pending_text):

    if value is True:
        return "Integrated"

    if value is False:
        return pending_text

    return "Unknown"


def style_chart(fig, ylabel, height=350):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        xaxis_title="Simulation Time (s)",
        yaxis_title=ylabel,
        paper_bgcolor=PANEL,
        plot_bgcolor=BACKGROUND,
        margin=dict(
            l=40,
            r=20,
            t=30,
            b=40
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        )
    )

    return fig


def add_trace(
    fig,
    df,
    column,
    name,
    color,
    dash="solid"
):

    if column not in df.columns:
        return

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    if not values.notna().any():
        return

    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=values,
            name=name,
            mode="lines",
            line=dict(
                color=color,
                width=2,
                dash=dash
            )
        )
    )


# ==========================================
# MAIN LIVE MONITORING PAGE
# ==========================================

def render_live_monitor():

    st.title("Live ESP32 Monitoring")

    st.caption(
        "Real-time virtual battery telemetry "
        "and Edge AI integration through MQTT."
    )

    service = get_mqtt_service()

    st.info(
        "Virtual battery demonstration. "
        "No physical battery is connected."
    )

    # ======================================
    # REMOTE FAULT INJECTION
    # ======================================

    st.subheader("Remote Fault Injection")

    st.caption(
        "Send fault simulation commands "
        "to the virtual ESP32."
    )

    def send_fault(command, name):

        if service.send_command(command):

            st.toast(
                f"Command submitted: {name}",
                icon="📡"
            )

        else:

            st.error(
                "Unable to send command. "
                "Check MQTT connection."
            )

    with st.container(border=True):

        c1, c2, c3 = st.columns(3)

        with c1:

            if st.button(
                "🟢 Healthy Battery",
                width="stretch"
            ):
                send_fault("0", "Healthy Battery")

            if st.button(
                "⚡ Sensor Glitch",
                width="stretch"
            ):
                send_fault("3", "Sensor Glitch")

        with c2:

            if st.button(
                "🟡 Self Discharge",
                width="stretch"
            ):
                send_fault("1", "Self Discharge")

            if st.button(
                "🔴 Overvoltage",
                width="stretch"
            ):
                send_fault("4", "Overvoltage")

        with c3:

            if st.button(
                "🚨 Internal Short Circuit",
                width="stretch"
            ):
                send_fault(
                    "2",
                    "Internal Short Circuit"
                )

            if st.button(
                "🔄 Reset ESP32",
                width="stretch"
            ):
                send_fault("R", "Reset ESP32")

    st.caption(
        "Command submission does not guarantee "
        "execution. Confirm the injected scenario "
        "in the incoming telemetry."
    )

    st.divider()

    # ======================================
    # AUTO-REFRESHING LIVE DASHBOARD
    # ======================================

    @st.fragment(run_every=1)
    def live_dashboard():

        connected, last_received, history = (
            service.get_snapshot()
        )

        age = (
            time.time() - last_received
            if last_received > 0
            else None
        )

        online = (
            connected
            and age is not None
            and age <= 10
        )

        # ==================================
        # CONNECTION STATUS
        # ==================================

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MQTT Broker",
            "Connected"
            if connected
            else "Disconnected"
        )

        c2.metric(
            "ESP32 Device",
            "Online"
            if online
            else "Offline"
        )

        c3.metric(
            "Last Packet",
            format_value(age, 1, " s ago")
        )

        if online:

            st.success(
                "● ESP32 ONLINE — "
                "Receiving live telemetry"
            )

        elif connected:

            st.warning(
                "MQTT connected — "
                "Waiting for fresh telemetry"
            )

        else:

            st.error(
                "MQTT broker disconnected"
            )

        if not history:

            st.info(
                "Start your Wokwi simulation "
                "to receive battery telemetry."
            )

            return

        if not online:

            st.warning(
                "Displaying last received data. "
                "Measurements are not live."
            )

        data = history[-1]

        df = pd.DataFrame(history)

        status = data["status"]

        soc = max(
            0,
            min(100, data["soc"])
        )

        colors = {
            "NORMAL": TEAL,
            "WARNING": YELLOW,
            "ANOMALY": RED
        }

        color = colors.get(
            status,
            "#94A3B8"
        )

        safe_status = (
            status
            if status in colors
            else "UNKNOWN"
        )

        # ==================================
        # GRAPHICAL BATTERY INDICATOR
        # ==================================

        st.markdown(f"""
<div style="
background:#142033;
border:1px solid #334155;
border-radius:18px;
padding:25px;
text-align:center;">

<p style="
color:#94a3b8;
letter-spacing:3px;">
LITHIUM-ION BATTERY
</p>

<div style="
position:relative;
width:85%;
max-width:480px;
height:100px;
border:3px solid #64748b;
border-radius:12px;
margin:20px auto;
padding:6px;">

<div style="
width:{soc}%;
height:100%;
background:{color};
border-radius:6px;">
</div>

<div style="
position:absolute;
right:-12px;
top:30px;
width:10px;
height:35px;
background:#64748b;
border-radius:3px;">
</div>

<div style="
position:absolute;
inset:0;
display:flex;
align-items:center;
justify-content:center;
font-size:32px;
font-weight:bold;
color:white;
text-shadow:0 2px 5px black;">
{soc:.1f}%
</div>

</div>

<p style="
color:{color};
font-weight:bold;">
{safe_status}
</p>

<p style="color:#94a3b8;">
ESTIMATED STATE OF CHARGE
</p>

</div>
""", unsafe_allow_html=True)

        # ==================================
        # LIVE BATTERY TELEMETRY
        # ==================================

        st.subheader("Live Battery Telemetry")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Cell Voltage",
            format_value(
                data["voltage"], 3, " V"
            )
        )

        c2.metric(
            "Discharge Current",
            format_value(
                data["current"], 2, " A"
            )
        )

        c3.metric(
            "Temperature",
            format_value(
                data["temperature"], 1, " °C"
            )
        )

        c4.metric(
            "State of Charge",
            f"{soc:.2f}%"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Battery Cycle",
            format_value(
                data.get("cycle"), 0
            )
        )

        c2.metric(
            "Battery Capacity",
            format_value(
                data.get("capacity"), 3, " Ah"
            )
        )

        c3.metric(
            "Simulation Time",
            format_value(
                data["time"], 0, " s"
            )
        )

        c4.metric(
            "Samples Received",
            len(history)
        )

        st.caption(
            "Samples received refers to the "
            "current history buffer."
        )

        # ==================================
        # MODEL INTEGRATION STATUS
        # ==================================

        st.subheader("Edge AI Integration Status")

        ml_ready = data.get(
            "ml_model_ready"
        )

        physics_ready = data.get(
            "physics_model_ready"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Physics Model",
            model_status(
                physics_ready,
                "Preliminary"
            )
        )

        c2.metric(
            "ML Model",
            model_status(
                ml_ready,
                "Placeholder"
            )
        )

        timing_label = (
            "ML Execution Time"
            if ml_ready is True
            else "Placeholder Execution"
            if ml_ready is False
            else "Reported Execution Time"
        )

        c3.metric(
            timing_label,
            format_value(
                data.get("inference_time_us"),
                0,
                " µs"
            )
        )

        if ml_ready is not True:

            st.warning(
                "Trained ML inference is not "
                "yet confirmed. Current correction "
                "may be a placeholder."
            )

        if physics_ready is not True:

            st.caption(
                "Final fitted physics model "
                "integration is pending."
            )

        if (
            ml_ready is True
            and physics_ready is True
        ):

            st.success(
                "ESP32 reports both models "
                "as integrated."
            )

        # ==================================
        # HYBRID MODEL PREDICTIONS
        # ==================================

        st.subheader(
            "Physics-Informed Voltage Prediction"
        )

        ecm_voltage = data.get(
            "ecm_voltage"
        )

        if ecm_voltage is None:

            ecm_voltage = data.get(
                "predicted_voltage"
            )

        ml_correction = data.get(
            "ml_correction"
        )

        hybrid_voltage = data.get(
            "hybrid_voltage"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Measured Voltage",
            format_value(
                data["voltage"], 4, " V"
            )
        )

        c2.metric(
            "ECM Prediction",
            format_value(
                ecm_voltage, 4, " V"
            )
        )

        c3.metric(
            "ML Correction",
            format_value(
                ml_correction, 4, " V"
            )
        )

        c4.metric(
            "Hybrid Prediction",
            format_value(
                hybrid_voltage, 4, " V"
            )
        )

        st.latex(
            r"V_{hybrid} = "
            r"V_{ECM} + \Delta V_{ML}"
        )

        if (
            ecm_voltage is not None
            and ml_correction is not None
            and hybrid_voltage is not None
        ):

            st.code(
                f"{ecm_voltage:.4f} V "
                f"+ ({ml_correction:.4f} V) "
                f"= {hybrid_voltage:.4f} V",
                language="text"
            )

        # ==================================
        # FAULT DETECTION
        # ==================================

        st.subheader("Fault Detection Engine")

        warning_threshold = data.get(
            "warning_threshold"
        )

        fault_threshold = data.get(
            "fault_threshold"
        )

        # Legacy firmware defaults

        if warning_threshold is None:
            warning_threshold = 0.04

        if fault_threshold is None:
            fault_threshold = 0.08

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Signed ECM Residual",
            format_value(
                data.get("ecm_residual"),
                4,
                " V"
            )
        )

        c2.metric(
            "Detection Residual",
            format_value(
                data["residual"],
                4,
                " V"
            )
        )

        c3.metric(
            "Warning Threshold",
            format_value(
                warning_threshold,
                4,
                " V"
            )
        )

        c4.metric(
            "Anomaly Threshold",
            format_value(
                fault_threshold,
                4,
                " V"
            )
        )

        if status == "ANOMALY":

            st.error(
                "Battery anomaly detected!"
            )

        elif status == "WARNING":

            st.warning(
                "Abnormal battery behavior "
                "detected."
            )

        elif status == "NORMAL":

            st.success(
                "Battery operating normally "
                "under the demonstration rules."
            )

        else:

            st.warning(
                "Unknown battery status."
            )

        st.caption(
            f"Injected scenario: {data['fault']}"
        )

        if ml_ready is not True:

            st.caption(
                "Thresholds are preliminary "
                "demonstration settings, not "
                "validated ML detection limits."
            )

        # ==================================
        # RESIDUAL GAUGE
        # ==================================

        if (
            warning_threshold > 0
            and fault_threshold >
            warning_threshold
        ):

            gauge_max = max(
                0.4,
                data["residual"] * 1.2,
                fault_threshold * 1.2
            )

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",

                    value=data["residual"],

                    number={
                        "suffix": " V",
                        "valueformat": ".4f"
                    },

                    title={
                        "text": "Voltage Residual"
                    },

                    gauge={

                        "axis": {
                            "range": [
                                0,
                                gauge_max
                            ]
                        },

                        "bar": {
                            "color": color
                        },

                        "steps": [

                            {
                                "range": [
                                    0,
                                    warning_threshold
                                ],
                                "color": "#134E4A"
                            },

                            {
                                "range": [
                                    warning_threshold,
                                    fault_threshold
                                ],
                                "color": "#713F12"
                            },

                            {
                                "range": [
                                    fault_threshold,
                                    gauge_max
                                ],
                                "color": "#7F1D1D"
                            }
                        ],

                        "threshold": {

                            "line": {
                                "color": RED,
                                "width": 4
                            },

                            "value": fault_threshold
                        }
                    }
                )
            )

            gauge.update_layout(
                template="plotly_dark",
                height=280,
                paper_bgcolor=PANEL,
                margin=dict(
                    l=30,
                    r=30,
                    t=60,
                    b=20
                )
            )

            st.plotly_chart(
                gauge,
                width="stretch",
                key="live_residual_gauge"
            )

        # ==================================
        # ML FEATURE VECTOR
        # ==================================

        st.subheader(
            "Real-Time ML Feature Extraction"
        )

        st.caption(
            "Feature order matches the existing "
            "Python Random Forest model."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Raw Current",
            format_value(
                data.get("raw_current"),
                4,
                " A"
            )
        )

        c2.metric(
            "Temperature",
            format_value(
                data["temperature"],
                2,
                " °C"
            )
        )

        c3.metric(
            "Rolling Current Mean",
            format_value(
                data.get("current_roll_mean"),
                4,
                " A"
            )
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Rolling Temperature Mean",
            format_value(
                data.get("temp_roll_mean"),
                2,
                " °C"
            )
        )

        c2.metric(
            "Cycle",
            format_value(
                data.get("cycle"), 0
            )
        )

        c3.metric(
            "Capacity",
            format_value(
                data.get("capacity"),
                4,
                " Ah"
            )
        )

        feature_names = [

            "current",
            "temperature",
            "current_roll_mean",
            "temp_roll_mean",
            "cycle",
            "capacity"
        ]

        feature_values = [

            data.get("raw_current"),
            data.get("temperature"),
            data.get("current_roll_mean"),
            data.get("temp_roll_mean"),
            data.get("cycle"),
            data.get("capacity")
        ]

        feature_df = pd.DataFrame({

            "Index": range(6),

            "Feature": feature_names,

            "Value": feature_values
        })

        st.dataframe(
            feature_df,
            width="stretch",
            hide_index=True
        )

        feature_vector = [
            format_value(value, 4)
            for value in feature_values
        ]

        st.code(
            "[" + ", ".join(feature_vector) + "]",
            language="text"
        )

        st.caption(
            "Negative raw current represents "
            "discharge in the NASA dataset. "
            "Rolling window: five samples."
        )

        # ==================================
        # LIVE VOLTAGE GRAPH
        # ==================================

        st.subheader("Live Voltage Monitoring")

        fig = go.Figure()

        add_trace(
            fig, df,
            "voltage",
            "Measured Voltage",
            TEAL
        )

        add_trace(
            fig, df,
            "predicted_voltage",
            "ECM Prediction",
            BLUE,
            "dash"
        )

        add_trace(
            fig, df,
            "hybrid_voltage",
            "Hybrid Prediction",
            PURPLE,
            "dot"
        )

        style_chart(
            fig,
            "Voltage (V)",
            400
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="live_voltage_chart"
        )

        # ==================================
        # LIVE RESIDUAL GRAPH
        # ==================================

        st.subheader("Live Anomaly Detection")

        fig2 = go.Figure()

        add_trace(
            fig2, df,
            "residual",
            "Detection Residual",
            TEAL
        )

        if "ecm_residual" in df.columns:

            df["absolute_ecm_residual"] = (
                pd.to_numeric(
                    df["ecm_residual"],
                    errors="coerce"
                ).abs()
            )

            add_trace(
                fig2, df,
                "absolute_ecm_residual",
                "Absolute ECM Residual",
                BLUE,
                "dot"
            )

        fig2.add_hline(
            y=warning_threshold,
            line_dash="dash",
            line_color=YELLOW,
            annotation_text="Warning Threshold"
        )

        fig2.add_hline(
            y=fault_threshold,
            line_dash="dash",
            line_color=RED,
            annotation_text="Anomaly Threshold"
        )

        style_chart(
            fig2,
            "Residual (V)",
            400
        )

        st.plotly_chart(
            fig2,
            width="stretch",
            key="live_residual_chart"
        )

        st.caption(
            "Threshold lines represent the "
            "latest received settings."
        )

        # ==================================
        # ML CORRECTION TREND
        # ==================================

        st.subheader("ML Correction Trend")

        fig3 = go.Figure()

        add_trace(
            fig3, df,
            "ml_correction",
            "ML Voltage Correction",
            PURPLE
        )

        style_chart(
            fig3,
            "Correction (V)",
            300
        )

        st.plotly_chart(
            fig3,
            width="stretch",
            key="live_ml_correction"
        )

        # ==================================
        # TEMPERATURE AND CURRENT FEATURES
        # ==================================

        left, right = st.columns(2)

        with left:

            st.subheader(
                "Temperature Features"
            )

            fig4 = go.Figure()

            add_trace(
                fig4, df,
                "temperature",
                "Instantaneous",
                ORANGE
            )

            add_trace(
                fig4, df,
                "temp_roll_mean",
                "Rolling Mean",
                TEAL,
                "dash"
            )

            style_chart(
                fig4,
                "Temperature (°C)",
                320
            )

            st.plotly_chart(
                fig4,
                width="stretch",
                key="live_temperature"
            )

        with right:

            st.subheader("Current Features")

            fig5 = go.Figure()

            add_trace(
                fig5, df,
                "raw_current",
                "Raw Current",
                BLUE
            )

            add_trace(
                fig5, df,
                "current_roll_mean",
                "Rolling Mean",
                PURPLE,
                "dash"
            )

            style_chart(
                fig5,
                "Current (A)",
                320
            )

            st.plotly_chart(
                fig5,
                width="stretch",
                key="live_current"
            )

        # ==================================
        # SOC AND EXECUTION TIME
        # ==================================

        left, right = st.columns(2)

        with left:

            st.subheader("SOC Trend")

            fig6 = go.Figure()

            add_trace(
                fig6, df,
                "soc",
                "State of Charge",
                TEAL
            )

            style_chart(
                fig6,
                "SOC (%)",
                320
            )

            st.plotly_chart(
                fig6,
                width="stretch",
                key="live_soc"
            )

        with right:

            st.subheader(
                "Model Execution Time"
            )

            fig7 = go.Figure()

            add_trace(
                fig7, df,
                "inference_time_us",
                "Reported Execution Time",
                PURPLE
            )

            style_chart(
                fig7,
                "Execution Time (µs)",
                320
            )

            st.plotly_chart(
                fig7,
                width="stretch",
                key="live_execution_time"
            )

            if ml_ready is not True:

                st.caption(
                    "Currently measures the "
                    "placeholder function, not "
                    "trained ML inference."
                )

        # ==================================
        # RAW TELEMETRY AND EXPORT
        # ==================================

        with st.expander(
            "Raw ESP32 Telemetry"
        ):

            st.dataframe(
                df.tail(20),
                width="stretch",
                hide_index=True
            )

            st.json(data)

        st.download_button(

            label="Download Telemetry CSV",

            data=df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                "batteryguard_live_telemetry.csv"
            ),

            mime="text/csv",

            width="stretch",

            key="download_live_telemetry"
        )

    live_dashboard()
