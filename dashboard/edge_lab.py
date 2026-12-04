
import streamlit as st

WOKWI_URL = "https://wokwi.com/projects/482462069210654721"


def render_edge_lab():

    st.title("🔬 Edge AI Laboratory")

    st.markdown(
        "Virtual ESP32-based battery monitoring "
        "and fault detection system."
    )

    st.info(
        "Development Mode: Physics-based simulation. "
        "Trained ML integration is pending."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Processor", "ESP32")
    c2.metric("Battery Model", "1-RC ECM")
    c3.metric("Sampling Interval", "1 s")
    c4.metric("Fault Scenarios", "4")

    st.divider()

    st.subheader("Virtual Hardware Simulator")

    st.link_button(
        "▶ Launch ESP32 Simulation",
        WOKWI_URL,
        width="stretch"
    )

    st.caption(
        "Open the simulator to execute the embedded "
        "battery model directly on the virtual ESP32."
    )

    st.subheader("Interactive Fault Injection")

    st.markdown("""
    Enter the following commands in the
    Wokwi Serial Monitor.
    """)

    st.table({
        "Command": ["0", "1", "2", "3", "4", "R"],
        "Scenario": [
            "Healthy Battery",
            "Self Discharge",
            "Internal Short Circuit",
            "Sensor Glitch",
            "Overvoltage",
            "Reset Simulation"
        ],
        "Expected Response": [
            "Green LED",
            "Yellow LED",
            "Red LED + Buzzer",
            "Intermittent Red LED",
            "Red LED + Buzzer",
            "Initial Healthy State"
        ]
    })

    st.subheader("Embedded Processing Pipeline")

    st.code("""
Synthetic Battery Measurements
            |
            v
1-RC Thevenin Battery Model
            |
            v
ML Residual Correction (Pending)
            |
            v
Voltage Residual Calculation
            |
            v
Anomaly Detection
            |
      +-----+------+
      |     |      |
     OLED  LEDs  Buzzer
    """, language="text")

    st.subheader("Hardware Specifications")

    st.table({
        "Component": [
            "ESP32",
            "SSD1306 OLED",
            "Green LED",
            "Yellow LED",
            "Red LED",
            "Buzzer"
        ],
        "Function": [
            "Embedded processing",
            "Battery telemetry",
            "Normal condition",
            "Warning condition",
            "Anomaly condition",
            "Audible fault alert"
        ]
    })
