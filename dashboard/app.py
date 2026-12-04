import time
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from simulation import simulate_battery
from components import battery_indicator, gauge


st.set_page_config(
    page_title="BatteryGuard AI",
    page_icon="🔋",
    layout="wide"
)


# Website styling
st.markdown("""
<style>

.stApp {
    background-color: #0b1220;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

[data-testid="stMetric"] {
    background-color: #172438;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #304158;
}

[data-testid="stMetricValue"] {
    color: #38d9a9;
}

h1, h2, h3 {
    color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)


# Sidebar
st.sidebar.title("🔋 BatteryGuard AI")

st.sidebar.caption(
    "Intelligent EV Battery Monitoring"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Interactive Simulation",
        "Dataset Explorer",
        "Model Analytics",
        "Edge AI Lab",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Development Mode: Synthetic Simulation"
)


# Reusable plotting function
def create_chart(df, columns, title, ylabel):

    fig = go.Figure()

    colors = [
        "#38d9a9",
        "#60a5fa",
        "#fbbf24",
        "#ef4444"
    ]

    for i, column in enumerate(columns):

        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df[column],
                mode="lines",
                name=column.replace("_", " ").title(),
                line=dict(
                    color=colors[i % len(colors)],
                    width=2
                )
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title=ylabel,
        template="plotly_dark",
        paper_bgcolor="#111c2e",
        plot_bgcolor="#111c2e",
        height=350,
        hovermode="x unified",
        margin=dict(
            l=40, r=20, t=60, b=40
        ),
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    return fig


# HOME PAGE
if page == "Home":

    st.title("🔋 BatteryGuard AI")

    st.subheader(
        "Physics-Informed Edge AI-Based "
        "Battery Fault Detection System"
    )

    st.write(
        "An interactive platform for intelligent "
        "electric vehicle battery monitoring, "
        "fault simulation and embedded anomaly detection."
    )

    st.info(
        "This prototype currently uses synthetic "
        "battery measurements and placeholder correction."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Battery Model", "1-RC ECM")
    c2.metric("Fault Scenarios", "4")
    c3.metric("Edge Device", "ESP32")
    c4.metric("ML Architecture", "RF Planned")

    st.divider()

    st.subheader("System Architecture")

    st.code(
        """
Battery Measurements
        |
        v
Thevenin Equivalent Circuit Model
        |
        v
Machine Learning Residual Correction
        |
        v
Anomaly Detection
        |
        +----> Interactive Web Dashboard
        |
        +----> Virtual ESP32 Edge AI
        """,
        language="text"
    )

    st.subheader("Project Features")

    st.write("""
    - Interactive battery fault simulation
    - Physics-based voltage prediction
    - State of charge estimation
    - Dynamic monitoring graphs
    - Residual-based anomaly detection
    - Virtual ESP32 inference (planned)
    """)


# INTERACTIVE SIMULATION PAGE
elif page == "Interactive Simulation":

    st.title("Interactive Battery Simulation")

    st.caption(
        "Configure operating conditions and "
        "observe battery behaviour."
    )

    st.warning(
        "Demonstration parameters and placeholder "
        "ML correction are currently in use."
    )

    with st.expander(
        "Simulation Control Panel",
        expanded=True
    ):

        left, right = st.columns(2)

        with left:

            fault = st.selectbox(
                "Battery Fault Scenario",
                [
                    "Healthy Battery",
                    "Self-Discharge",
                    "Internal Short Circuit",
                    "Sensor Glitch",
                    "Overvoltage"
                ]
            )

            severity = st.slider(
                "Fault Severity (%)",
                0, 100, 50,
                disabled=(fault == "Healthy Battery")
            )

            current = st.slider(
                "Discharge Current (A)",
                0.0, 5.0, 2.0, 0.1
            )

        with right:

            temperature = st.slider(
                "Initial Temperature (°C)",
                15, 65, 28
            )

            soc = st.slider(
                "Initial SOC (%)",
                10, 100, 80
            )

            duration = st.slider(
                "Simulation Duration (s)",
                100, 1000, 300, 50
            )

            onset = st.slider(
                "Fault Onset (s)",
                0, duration - 1,
                min(100, duration - 1)
            )

    df = simulate_battery(
        fault_type=fault,
        severity=severity,
        current=current,
        temperature=temperature,
        initial_soc=soc,
        fault_onset=onset,
        duration=duration
    )

    st.session_state["simulation_data"] = df


    # =====================================
    # AUTOMATIC SIMULATION PLAYBACK
    # =====================================

    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False

    if "sim_position" not in st.session_state:
        st.session_state.sim_position = 0

    if "sim_speed" not in st.session_state:
        st.session_state.sim_speed = 5

    # Reset playback when parameters change
    sim_config = (
        fault, severity, current,
        temperature, soc, onset, duration
    )

    if st.session_state.get("sim_config") != sim_config:
        st.session_state.sim_config = sim_config
        st.session_state.sim_position = 0
        st.session_state.sim_running = False

   
    max_position = len(df) - 1

    if "_next_position" in st.session_state:
        st.session_state.sim_position = (
            st.session_state.pop("_next_position")
        )

    st.session_state.sim_position = min(
        st.session_state.sim_position,
        max_position
    )


    # Playback functions
    def start_simulation():
        if st.session_state.sim_position >= max_position:
            st.session_state.sim_position = 0

        st.session_state.sim_running = True

    def pause_simulation():
        st.session_state.sim_running = False

    def reset_simulation():
        st.session_state.sim_running = False
        st.session_state.sim_position = 0

    def advance_simulation():
        st.session_state.sim_position = min(
            max_position,
            st.session_state.sim_position + 1
        )

    # Control panel
    st.subheader("Simulation Control Centre")

    with st.container(border=True):

        c1, c2, c3, c4 = st.columns(4)

        c1.button(
            "▶ Start / Resume",
            on_click=start_simulation,
            disabled=st.session_state.sim_running,
            width="stretch"
        )

        c2.button(
            "⏸ Pause",
            on_click=pause_simulation,
            disabled=not st.session_state.sim_running,
            width="stretch"
        )

        c3.button(
            "↻ Reset",
            on_click=reset_simulation,
            width="stretch"
        )

        c4.button(
            "⏭ Step",
            on_click=advance_simulation,
            disabled=st.session_state.sim_running,
            width="stretch"
        )

        speed = st.select_slider(
            "Simulation Playback Speed",
            options=[1, 2, 5, 10, 20],
            key="sim_speed",
            format_func=lambda x: f"{x}x"
        )

        sample = st.slider(
            "Simulation Timeline (seconds)",
            min_value=0,
            max_value=max_position,
            key="sim_position",
            disabled=st.session_state.sim_running
        )

        st.progress(
            sample / max(max_position, 1),
            text=f"Elapsed: {sample} / {max_position} seconds"
        )

        if st.session_state.sim_running:
            st.success("● SIMULATION RUNNING")

        elif sample >= max_position:
            st.info("● SIMULATION COMPLETED")

        elif sample == 0:
            st.info("● READY TO START")

        else:
            st.warning("● SIMULATION PAUSED")


    visible_df = df.iloc[:sample + 1]
    latest = visible_df.iloc[-1]

   
    st.subheader("Live Battery Monitoring")

    battery_indicator(
        latest["soc"],
        latest["status"]
    )

    st.markdown("### Battery Telemetry")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.plotly_chart(
            gauge(
                latest["voltage"],
                "Cell Voltage",
                "V",
                0, 5,
                "#38bdf8"
            ),
            width="stretch"
        )

    with c2:

        st.plotly_chart(
            gauge(
                latest["current"],
                "Discharge Current",
                "A",
                0, 5,
                "#2dd4bf"
            ),
            width="stretch"
        )

    with c3:

        temperature_color = (
            "#ef4444"
            if latest["temperature"] > 50
            else "#fbbf24"
            if latest["temperature"] > 40
            else "#2dd4bf"
        )

        st.plotly_chart(
            gauge(
                latest["temperature"],
                "Cell Temperature",
                "°C",
                0, 90,
                temperature_color
            ),
            width="stretch"
        )

    # Anomaly warning
    if latest["status"] == "Anomaly":

        st.error(
            "🔴 Battery anomaly detected!"
        )

    elif latest["status"] == "Warning":

        st.warning(
            "🟡 Battery anomaly warning!"
        )

    else:

        st.success(
            "🟢 No anomaly detected at this sample"
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Voltage Residual",
        f"{latest['residual']:.4f} V"
    )

    c2.metric(
        "Detection Threshold",
        f"{latest['threshold']:.3f} V"
    )

    c3.metric(
        "Alarm Samples",
        int(visible_df["fault_detected"].sum())
    )

    # Monitoring graphs
    st.subheader("Battery Voltage Analysis")

    st.plotly_chart(
        create_chart(
            visible_df,
            ["voltage", "ecm_pred", "hybrid_pred"],
            "Measured vs Predicted Voltage",
            "Voltage (V)"
        ),
        width="stretch"
    )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            create_chart(
                visible_df,
                ["residual", "threshold"],
                "Anomaly Detection",
                "Residual (V)"
            ),
            width="stretch"
        )

    with right:

        st.plotly_chart(
            create_chart(
                visible_df,
                ["temperature"],
                "Battery Temperature",
                "Temperature (°C)"
            ),
            width="stretch"
        )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            create_chart(
                visible_df,
                ["current"],
                "Battery Current",
                "Current (A)"
            ),
            width="stretch"
        )

    with right:

        st.plotly_chart(
            create_chart(
                visible_df,
                ["soc"],
                "State of Charge",
                "SOC (0-1)"
            ),
            width="stretch"
        )

    st.subheader("Simulation Data")

    st.dataframe(
        visible_df,
        width="stretch"
    )

    st.download_button(
        "Download Simulation Results",
        df.to_csv(index=False),
        file_name="battery_simulation.csv",
        mime="text/csv"
    )

    # =====================================
    # FAULT DETECTION EVENT LOG
    # =====================================

    st.subheader("Fault Detection Event Log")

    alarm = visible_df["fault_detected"].astype(bool)

    # Record the beginning of each alarm episode
    alarm_start = alarm & ~alarm.shift(
        1, fill_value=False
    )

    events = visible_df.loc[
        alarm_start,
        [
            "time",
            "voltage",
            "temperature",
            "residual",
            "status"
        ]
    ].copy()

    if events.empty:

        st.success(
            "No anomaly events recorded so far."
        )

    else:

        events.columns = [
            "Time (s)",
            "Voltage (V)",
            "Temperature (°C)",
            "Residual (V)",
            "Status"
        ]

        st.error(
            f"{len(events)} anomaly event(s) recorded"
        )

        st.dataframe(
            events.round(3),
            width="stretch",
            hide_index=True
        )

        first_detection = events["Time (s)"].iloc[0]

        st.metric(
            "First Anomaly Detection",
            f"{first_detection:.0f} s"
        )

        st.download_button(
            "Download Fault Event Log",
            events.to_csv(index=False),
            file_name="fault_events.csv",
            mime="text/csv"
        )

    # =====================================
    # AUTOMATIC PLAYBACK ENGINE
    # =====================================

    if st.session_state.sim_running:

        if sample >= max_position:

            st.session_state.sim_running = False
            st.rerun()

        else:

            time.sleep(0.5)

            next_position = min(
                max_position,
                sample + max(1, int(speed / 2))
            )

            # Update timeline on the next rerun
            st.session_state["_next_position"] = (
                next_position
            )

            st.rerun()


# DATASET EXPLORER
elif page == "Dataset Explorer":

    st.title("Battery Dataset Explorer")

    uploaded = st.file_uploader(
        "Upload Battery Dataset",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            st.success("CSV loaded successfully")

            c1, c2 = st.columns(2)

            c1.metric("Total Records", len(df))
            c2.metric("Total Columns", len(df.columns))

            st.dataframe(
                df.head(100),
                width="stretch"
            )

            required = {
                "time",
                "voltage",
                "current",
                "temperature"
            }

            if required.issubset(df.columns):

                plot_df = df.copy()

                for col in required:

                    plot_df[col] = pd.to_numeric(
                        plot_df[col],
                        errors="coerce"
                    )

                plot_df = plot_df.dropna(
                    subset=list(required)
                )

                st.plotly_chart(
                    create_chart(
                        plot_df,
                        ["voltage"],
                        "Uploaded Battery Voltage",
                        "Voltage (V)"
                    ),
                    width="stretch"
                )

            else:

                st.warning(
                    "Missing required monitoring columns: "
                    + ", ".join(required - set(df.columns))
                )

        except Exception as e:

            st.error(f"Unable to load CSV: {e}")


# MODEL ANALYTICS
elif page == "Model Analytics":

    st.title("Model Performance Analytics")

    st.info(
        "Actual held-out model evaluation results "
        "will be integrated from Member 2."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", "Pending")
    c2.metric("Recall", "Pending")
    c3.metric("F1-Score", "Pending")
    c4.metric("Detection Delay", "Pending")


# EDGE AI LAB
elif page == "Edge AI Lab":

    st.title("Virtual ESP32 Edge AI Lab")

    st.write(
        "Embedded battery modelling and "
        "local machine learning inference."
    )

    st.info(
        "ESP32 simulation integration is pending."
    )

    st.link_button(
        "Open Wokwi ESP32 Simulator",
        "https://wokwi.com/projects/new/esp32"
    )

    st.subheader("Embedded Processing Pipeline")

    st.code(
        """
Battery Data
     |
     v
ESP32 Microcontroller
     |
     v
Equivalent Circuit Model
     |
     v
Embedded Random Forest
     |
     v
Residual and Threshold
     |
     v
LED / OLED / Serial Alert
        """,
        language="text"
    )


# ABOUT PAGE
elif page == "About":

    st.title("About BatteryGuard AI")

    st.write(
        "Physics-Informed Edge AI-Based Battery "
        "Fault Detection and Early Warning "
        "System for Electric Vehicles."
    )

    st.subheader("Development Team")

    st.write("""
    - Member 1: Battery Physics and Simulation
    - Member 2: Machine Learning and Analytics
    - Member 3: Edge AI and Website Development
    """)

    st.link_button(
        "View GitHub Repository",
        "https://github.com/Adity231/BatteryGuard-AI"
    )

    st.caption(
        "Academic research prototype. "
        "Not a validated automotive safety system."
    )
