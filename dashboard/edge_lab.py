
import time
import pandas as pd
import streamlit as st

from mqtt_service import get_mqtt_service


WOKWI_URL = (
    "https://wokwi.com/projects/482462069210654721"
)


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


def readiness(value, pending):

    if value is True:
        return "Integrated"

    if value is False:
        return pending

    return "Unknown"


# ==========================================
# EDGE AI LABORATORY
# ==========================================

def render_edge_lab():

    st.title("🔬 Edge AI Laboratory")

    st.caption(
        "BatteryGuard AI | Embedded Intelligence "
        "and Virtual Hardware Validation"
    )

    st.markdown(
        "An interactive laboratory for developing "
        "and validating physics-informed battery "
        "fault detection on a virtual ESP32."
    )

    st.info(
        "Virtual hardware demonstration. "
        "No physical EV battery is connected."
    )

    service = get_mqtt_service()

    # ======================================
    # SYSTEM SPECIFICATIONS
    # ======================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Processor", "ESP32")

    c2.metric("Battery Model", "1-RC ECM")

    c3.metric("Nominal Time Step", "1 s")

    c4.metric("Fault Scenarios", "4")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ML Features", "6")

    c2.metric("Rolling Window", "5 samples")

    c3.metric("Communication", "MQTT")

    c4.metric("Platform", "Wokwi")

    st.divider()

    # ======================================
    # VIRTUAL HARDWARE SIMULATOR
    # ======================================

    st.subheader("Virtual Hardware Simulator")

    st.markdown(
        "Execute the embedded battery monitoring "
        "firmware directly on a simulated ESP32 "
        "with OLED, LEDs and buzzer."
    )

    st.link_button(
        "▶ Launch ESP32 Simulation",
        WOKWI_URL,
        width="stretch"
    )

    st.caption(
        "Keep the Wokwi simulation running "
        "to receive live telemetry below."
    )

    # ======================================
    # LIVE EDGE AI STATUS
    # ======================================

    @st.fragment(run_every=2)
    def live_edge_status():

        connected, last_received, history = (
            service.get_snapshot()
        )

        online = (
            connected
            and last_received > 0
            and time.time() - last_received <= 10
        )

        st.subheader("Live Edge Device Status")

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
            "Buffered Samples",
            len(history)
        )

        if not history:

            st.warning(
                "No ESP32 telemetry received. "
                "Launch the Wokwi simulation."
            )

            return

        data = history[-1]

        if not online:

            st.warning(
                "Showing last received telemetry. "
                "Device is not currently online."
            )

        else:

            st.success(
                "ESP32 telemetry is being received."
            )

        # ==================================
        # MODEL READINESS
        # ==================================

        st.subheader("Model Integration Status")

        ml_ready = data.get("ml_model_ready")

        physics_ready = data.get(
            "physics_model_ready"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Physics Model",
            readiness(
                physics_ready,
                "Preliminary"
            )
        )

        c2.metric(
            "ML Model",
            readiness(
                ml_ready,
                "Placeholder"
            )
        )

        c3.metric(
            "Detection Engine",
            "Reporting"
            if online
            else "Offline"
        )

        if ml_ready is not True:

            st.warning(
                "The trained ML model has not "
                "yet been confirmed as integrated."
            )

        if physics_ready is not True:

            st.caption(
                "Final fitted ECM parameters "
                "and OCV curve are pending."
            )

        if (
            ml_ready is True
            and physics_ready is True
        ):

            st.success(
                "ESP32 reports both models "
                "as integrated. Numerical "
                "validation is still required."
            )

        # ==================================
        # EDGE PROCESSING PERFORMANCE
        # ==================================

        st.subheader("Embedded Processing Performance")

        timing_label = (
            "ML Inference Time"
            if ml_ready is True
            else "Reported Execution Time"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            timing_label,
            format_value(
                data.get("inference_time_us"),
                0,
                " µs"
            )
        )

        c2.metric(
            "ML Correction",
            format_value(
                data.get("ml_correction"),
                6,
                " V"
            )
        )

        c3.metric(
            "Detection Residual",
            format_value(
                data.get("residual"),
                4,
                " V"
            )
        )

        if ml_ready is not True:

            st.caption(
                "The execution time currently "
                "measures a placeholder function, "
                "not trained ML inference."
            )

        st.caption(
            "Timing is reported by the virtual "
            "ESP32 and is not a physical hardware "
            "benchmark."
        )

        # ==================================
        # LIVE FEATURE VECTOR
        # ==================================

        st.subheader("Live ML Feature Vector")

        features = [

            (
                "current",
                data.get("raw_current"),
                "A"
            ),

            (
                "temperature",
                data.get("temperature"),
                "°C"
            ),

            (
                "current_roll_mean",
                data.get("current_roll_mean"),
                "A"
            ),

            (
                "temp_roll_mean",
                data.get("temp_roll_mean"),
                "°C"
            ),

            (
                "cycle",
                data.get("cycle"),
                "-"
            ),

            (
                "capacity",
                data.get("capacity"),
                "Ah"
            )
        ]

        feature_df = pd.DataFrame([

            {
                "Index": i,
                "Feature": name,
                "Value": format_value(value, 4),
                "Unit": unit
            }

            for i, (name, value, unit)
            in enumerate(features)

        ])

        st.dataframe(
            feature_df,
            hide_index=True,
            width="stretch"
        )

        vector = [

            format_value(value, 4)

            for name, value, unit in features
        ]

        st.code(
            "[" + ", ".join(vector) + "]",
            language="text"
        )

        st.caption(
            "Feature ordering follows the "
            "existing Python residual regression "
            "model. Cycle and capacity are "
            "currently simulated inputs."
        )

        # ==================================
        # LIVE MODEL OUTPUTS
        # ==================================

        st.subheader("Embedded Model Outputs")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Measured Voltage",
            format_value(
                data.get("voltage"),
                4,
                " V"
            )
        )

        c2.metric(
            "ECM Prediction",
            format_value(
                data.get(
                    "ecm_voltage",
                    data.get("predicted_voltage")
                ),
                4,
                " V"
            )
        )

        c3.metric(
            "Hybrid Prediction",
            format_value(
                data.get("hybrid_voltage"),
                4,
                " V"
            )
        )

        status = data.get("status")

        if status == "NORMAL":

            st.success("Battery Status: NORMAL")

        elif status == "WARNING":

            st.warning("Battery Status: WARNING")

        elif status == "ANOMALY":

            st.error("Battery Status: ANOMALY")

        else:

            st.info("Battery Status: UNKNOWN")

        st.caption(
            f"Injected scenario: "
            f"{data.get('fault', 'Unknown')}"
        )

    live_edge_status()

    st.divider()

    # ======================================
    # SYSTEM ARCHITECTURE
    # ======================================

    st.subheader("Embedded Processing Architecture")

    st.graphviz_chart("""
    digraph BatteryGuard {

        rankdir=TB;

        bgcolor="transparent";

        graph [
            fontname="Arial",
            nodesep=0.4,
            ranksep=0.5
        ];

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#142033",
            color="#2DD4BF",
            fontcolor="white",
            fontname="Arial",
            margin="0.18,0.12"
        ];

        edge [
            color="#94A3B8",
            fontcolor="#94A3B8",
            fontname="Arial"
        ];

        sensors [
            label="Synthetic Battery Measurements"
        ];

        physics [
            label="1-RC Thevenin ECM"
        ];

        features [
            label="Six-Feature Extraction"
        ];

        ml [
            label="ML Residual Correction"
        ];

        hybrid [
            label="Hybrid Voltage Prediction"
        ];

        residual [
            label="Voltage Residual Calculation"
        ];

        detection [
            label="Threshold-Based Anomaly Detection"
        ];

        oled [label="OLED"];

        leds [label="LED Indicators"];

        buzzer [label="Buzzer"];

        mqtt [label="MQTT Telemetry"];

        dashboard [
            label="Streamlit Dashboard",
            fillcolor="#134E4A"
        ];

        sensors -> physics;

        sensors -> features;

        features -> ml;

        physics -> hybrid;

        ml -> hybrid;

        sensors -> residual;

        hybrid -> residual;

        residual -> detection;

        detection -> oled;

        detection -> leds;

        detection -> buzzer;

        detection -> mqtt;

        mqtt -> dashboard;

        {rank=same; physics; features;}

        {rank=same; oled; leds; buzzer;}
    }
    """)

    st.caption(
        "The architecture represents the intended "
        "hybrid system. ML correction currently "
        "uses a placeholder until integration."
    )

    # ======================================
    # MATHEMATICAL MODEL
    # ======================================

    st.subheader("Physics-Informed Detection Logic")

    with st.expander(
        "1. Thevenin Equivalent Circuit Model",
        expanded=True
    ):

        st.latex(
            r"V_{ECM}=OCV(SOC)-IR_0-V_1"
        )

        st.latex(
            r"\frac{dV_1}{dt}="
            r"-\frac{V_1}{R_1C_1}+\frac{I}{C_1}"
        )

        st.latex(
            r"\frac{dSOC}{dt}="
            r"-\frac{I}{3600Q_{Ah}}"
        )

        st.markdown(
            "The physics model estimates terminal "
            "voltage using state of charge, "
            "internal resistance and polarization."
        )

    with st.expander(
        "2. Machine Learning Residual Correction"
    ):

        st.latex(
            r"\mathbf{x}=[I,T,\bar{I},"
            r"\bar{T},cycle,capacity]"
        )

        st.latex(
            r"\Delta V_{ML}=f_{\theta}(\mathbf{x})"
        )

        st.latex(
            r"V_{hybrid}=V_{ECM}+\Delta V_{ML}"
        )

        st.markdown(
            "The intended trained regression "
            "model estimates the signed voltage "
            "error of the physics-based model."
        )

    with st.expander(
        "3. Residual-Based Anomaly Detection"
    ):

        st.latex(
            r"r=|V_{measured}-V_{hybrid}|"
        )

        st.latex(
            r"Status="
            r"\begin{cases}"
            r"Normal,&r<0.04\\"
            r"Warning,&0.04\leq r<0.08\\"
            r"Anomaly,&r\geq0.08"
            r"\end{cases}"
        )

        st.caption(
            "These are preliminary demonstration "
            "thresholds. Final thresholds must "
            "be calibrated and validated."
        )

    st.divider()

    # ======================================
    # FAULT INJECTION LABORATORY
    # ======================================

    st.subheader("Interactive Fault Injection")

    st.markdown(
        "Enter the following commands in the "
        "Wokwi Serial Monitor, or use the "
        "remote controls on the Live ESP32 "
        "Monitoring page."
    )

    fault_df = pd.DataFrame({

        "Command": [
            "0", "1", "2", "3", "4", "R"
        ],

        "Scenario": [

            "Healthy Battery",
            "Self Discharge",
            "Internal Short Circuit",
            "Sensor Glitch",
            "Overvoltage",
            "Reset Simulation"
        ],

        "Synthetic Behavior": [

            "Normal voltage with noise",
            "Voltage offset: -0.06 V",
            "Voltage: -0.25 V; Temp: +12 C",
            "Intermittent +0.35 V spike",
            "Voltage offset: +0.30 V",
            "Restore initial state"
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

    st.dataframe(
        fault_df,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Expected responses apply to the "
        "current placeholder model and "
        "demonstration thresholds. The injected "
        "scenario is known ground truth, not "
        "an ML-predicted fault class."
    )

    # ======================================
    # HARDWARE SPECIFICATIONS
    # ======================================

    st.subheader("Virtual Hardware Configuration")

    hardware_df = pd.DataFrame({

        "Component": [

            "ESP32",
            "SSD1306 OLED",
            "Green LED",
            "Yellow LED",
            "Red LED",
            "Buzzer"
        ],

        "Interface / GPIO": [

            "Embedded processor",
            "I2C: SDA 21, SCL 22",
            "GPIO 25",
            "GPIO 26",
            "GPIO 27",
            "GPIO 23"
        ],

        "Function": [

            "Local battery processing",
            "Battery telemetry display",
            "Normal condition",
            "Warning condition",
            "Anomaly condition",
            "Audible fault alert"
        ]
    })

    st.dataframe(
        hardware_df,
        hide_index=True,
        width="stretch"
    )

    # ======================================
    # COMMUNICATION ARCHITECTURE
    # ======================================

    st.subheader("IoT Communication Architecture")

    st.graphviz_chart("""
    digraph Communication {

        rankdir=TB;

        bgcolor="transparent";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#142033",
            color="#2DD4BF",
            fontcolor="white"
        ];

        edge [
            color="#94A3B8",
            fontcolor="#94A3B8"
        ];

        esp32 [label="Virtual ESP32"];

        broker [label="MQTT Broker"];

        service [label="Python MQTT Service"];

        website [label="Streamlit Website"];

        esp32 -> broker [
            label="JSON Telemetry"
        ];

        broker -> service [
            label="Subscribe"
        ];

        service -> website [
            label="Live Data"
        ];

        website -> service [
            label="Fault Command"
        ];

        service -> broker [
            label="Publish"
        ];

        broker -> esp32 [
            label="Command"
        ];
    }
    """)

    with st.expander("MQTT Configuration"):

        st.code(
            "Broker: test.mosquitto.org\n"
            "Port: 1883\n\n"
            "Telemetry Topic:\n"
            "batteryguard/adity231/esp32/telemetry\n\n"
            "Command Topic:\n"
            "batteryguard/adity231/esp32/command",
            language="text"
        )

        st.warning(
            "The public MQTT broker is "
            "unauthenticated and unencrypted. "
            "Use it only for virtual demonstrations."
        )

    st.divider()

    # ======================================
    # MODEL INTEGRATION INTERFACES
    # ======================================

    st.subheader("Team Integration Interfaces")

    with st.expander(
        "Member 1 — Physics Model Integration"
    ):

        st.markdown("""
        **Required deliverables**

        - Fitted R0, R1 and C1 parameters
        - OCV-SOC polynomial coefficients
        - SOC initialization convention
        - Current sign convention
        - ECM update equations and time-step convention
        - Python reference predictions
        - Numerical validation samples
        """)

        st.code("""
float calculateOCV(float socValue);

float predictPhysicsVoltage();
        """, language="cpp")

    with st.expander(
        "Member 2 — Machine Learning Integration"
    ):

        st.markdown("""
        **Required deliverables**

        - Lightweight trained residual regressor
        - Exported C++ model header
        - Exact feature ordering
        - Preprocessing requirements
        - Model size and evaluation metrics
        - Python reference predictions
        - Validation test vectors
        """)

        st.code("""
float predict_residual(
    const float features[6]
);
        """, language="cpp")

    with st.expander(
        "Member 3 — Edge AI and Website"
    ):

        st.markdown("""
        **Responsibilities**

        - ESP32 firmware development
        - Embedded feature extraction
        - Physics and ML model integration
        - OLED, LEDs and buzzer
        - MQTT communication
        - Interactive website
        - Live telemetry visualization
        - Remote fault injection
        - Online deployment
        - End-to-end integration testing
        """)

    # ======================================
    # VALIDATION CHECKLIST
    # ======================================

    st.subheader("System Validation Checklist")

    st.caption(
        "Manually record successful tests. "
        "These checkboxes do not execute tests."
    )

    tests = [

        "ESP32 firmware compiles successfully",
        "Wi-Fi connection established",
        "MQTT telemetry published",
        "Website receives live telemetry",
        "Healthy battery activates green LED",
        "Self discharge activates yellow LED",
        "Short circuit activates red LED",
        "Sensor glitch produces intermittent alerts",
        "Overvoltage activates red LED",
        "Remote fault injection works",
        "Reset command works",
        "Six ML features match Python implementation",
        "Final physics model integrated",
        "Trained ML model integrated",
        "C++ predictions match Python test vectors",
        "Final detection thresholds validated",
        "Online website deployment verified"
    ]

    completed = 0

    for i, test in enumerate(tests):

        checked = st.checkbox(
            test,
            key=f"edge_validation_{i}"
        )

        completed += int(checked)

    progress = completed / len(tests)

    st.progress(progress)

    st.caption(
        f"{completed}/{len(tests)} "
        "validation checks completed."
    )

    if completed == len(tests):

        st.success(
            "All manual validation checks "
            "have been marked complete."
        )
