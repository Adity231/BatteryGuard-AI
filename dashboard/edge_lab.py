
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

    c1.metric("ML Features", "5")

    c2.metric("ML Model", "Random Forest")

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

        names = ["current", "temperature", "soc", "ecm_pred", "v_rc"]
        units = ["A", "°C", "fraction", "V", "V"]
        vector = data.get("ml_features")
        if isinstance(vector, list) and len(vector) == 5 and data.get("feature_schema") == ",".join(names):
            st.dataframe(pd.DataFrame({"Index": range(5), "Feature": names,
                "Value": [format_value(v, 6) for v in vector], "Unit": units}),
                hide_index=True, width="stretch")
            st.code("[" + ", ".join(format_value(v, 6) for v in vector) + "]")
        else:
            st.warning("Five-feature telemetry unavailable or schema mismatch.")
        st.caption("Negative current denotes discharge; SOC is a fraction. Rolling means, cycle and capacity are diagnostic only.")

        st.subheader("Live Dual-Path Detection")
        c1, c2, c3 = st.columns(3)
        c1.metric("Voltage deficit", format_value(data.get("voltage_deficit"), 4, " V"))
        c2.metric("Detection method", data.get("detection_method", "Unavailable"))
        c3.metric("Hybrid validation", readiness(data.get("hybrid_validated"), "Pending"))
        count = data.get("persistent_count")
        limit = data.get("persistent_fault_count")
        if isinstance(count, (int, float)) and isinstance(limit, (int, float)) and limit > 0:
            st.progress(max(0.0, min(1.0, count / limit)))
            st.caption(f"Persistence: {count}/{limit} samples; warning at {data.get('persistent_warning_count', 'N/A')}")
        else:
            st.info("Persistence telemetry unavailable.")
        st.caption("Deficit threshold: " + format_value(data.get("persistent_threshold"), 4, " V") +
                   " | Instantaneous anomaly threshold: " + format_value(data.get("fault_threshold"), 9, " V"))
        st.caption("Persistence and warning settings are provisional.")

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

    st.subheader("Recorded Embedded ML Validation")
    timings = [358, 409, 387, 387, 408, 387, 387, 232, 247, 402]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tests passed", "10/10")
    c2.metric("Mean inference", "360.40 µs")
    c3.metric("Max error", "14 nV")
    c4.metric("Mean error", "3 nV")
    validation = pd.DataFrame({"Test": range(1, 11), "Inference (µs)": timings, "Result": ["PASS"] * 10})
    st.bar_chart(validation.set_index("Test")[["Inference (µs)"]])
    st.dataframe(validation, hide_index=True, width="stretch")
    st.caption("Recorded Wokwi Python/C++ parity test; tolerance 10 µV. Not a physical hardware benchmark or final hybrid validation.")

    st.subheader("Interactive Detection Logic")
    st.caption("Offline decision-rule demonstration, not live ML inference or a remote command.")
    measured = st.slider("Measured voltage (V)", 2.0, 4.5, 3.739, 0.001, key="lab_measured")
    ecm = st.slider("ECM voltage (V)", 2.0, 4.5, 3.803, 0.001, key="lab_ecm")
    correction = st.slider("Assumed ML correction (V)", -0.5, 0.5, -0.0055, 0.0005, key="lab_correction")
    n = st.slider("Consecutive qualifying samples (including current sample)", 1, 10, 10, key="lab_count")
    hybrid = ecm + correction
    deficit = hybrid - measured
    residual = abs(deficit)
    n = n if deficit > 0.035 else 0
    instant = 2 if residual > 0.1437726083 else 1 if residual >= 0.10 else 0
    persistent = 2 if n >= 10 else 1 if n >= 5 else 0
    severity = max(instant, persistent)
    method = "NONE" if severity == 0 else "BOTH" if instant == persistent else "INSTANTANEOUS" if instant > persistent else "PERSISTENT"
    if severity == 1:
        method += " WARNING"
    c1, c2, c3 = st.columns(3)
    c1.metric("Hybrid voltage", format_value(hybrid, 4, " V"))
    c2.metric("Absolute residual", format_value(residual, 4, " V"))
    c3.metric("Signed deficit", format_value(deficit, 4, " V"))
    st.progress(n / 10)
    st.caption(f"Persistence: {n}/10 | Detection: {method}")
    [st.success, st.warning, st.error][severity](["NORMAL", "WARNING", "ANOMALY"][severity])
    st.caption("Correction is manually supplied; this control does not execute the trained forest. Use Wokwi for actual inference.")
    st.divider()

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
            label="Five-Feature Extraction"
        ];

        ml [
            label="Trained Random Forest Correction"
        ];

        hybrid [
            label="Hybrid Voltage Prediction"
        ];

        residual [
            label="Voltage Residual Calculation"
        ];

        detection [
            label="Dual-Path Anomaly Detection"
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
        physics -> features;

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



        {rank=same; oled; leds; buzzer;}
    }
    """)

    st.caption(
        "Trained ML is deployed; the ECM remains preliminary. Final hybrid validation is pending."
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
            r"\mathbf{x}=[I_{raw},T,SOC,V_{ECM},V_1]"
        )

        st.latex(
            r"\Delta V_{ML}=f_{\theta}(\mathbf{x})"
        )

        st.latex(
            r"V_{hybrid}=V_{ECM}+\Delta V_{ML}"
        )

        st.markdown(
            "The trained regression "
            "model estimates the signed voltage "
            "error of the physics-based model."
        )

    with st.expander(
        "3. Residual-Based Anomaly Detection"
    ):

        st.latex(
            r"r=|V_{measured}-V_{hybrid}|"
        )

        st.latex(r"d=V_{hybrid}-V_{measured}")
        st.latex(r"n_k=\begin{cases}\min(n_{k-1}+1,10),&d_k>0.035\\0,&\text{otherwise}\end{cases}")
        st.latex(r"Status=\begin{cases}\text{Anomaly},&r>0.1437726083\ \lor\ n_k\geq10\\\text{Warning},&r\geq0.10\ \lor\ n_k\geq5\\\text{Normal},&\text{otherwise}\end{cases}")
        st.caption("Anomaly takes precedence. Instantaneous anomaly threshold is from the trained model; warning and persistence settings are provisional.")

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
            "Green → yellow → red LED + buzzer",
            "Yellow → red LED + buzzer",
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
        "current trained model with preliminary ECM and "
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
        android [label="Android App (runtime verification pending)"];
        broker -> android [label="Telemetry"];
        android -> broker [label="Commands"];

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
        - Exported C++ model header (received)
        - Exact feature ordering
        - Preprocessing requirements
        - Model size and evaluation metrics
        - Python reference predictions
        - Validation test vectors
        """)

        st.code("""
float predict_residual(
    const float features[5]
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
        "Self discharge warns at 5 and detects at 10 qualifying samples",
        "Short circuit activates red LED",
        "Sensor glitch produces intermittent alerts",
        "Overvoltage activates red LED",
        "Remote fault injection works",
        "Reset command works",
        "Five ML features match Python implementation",
        "Final physics model integrated",
        "Trained ML model integrated",
        "C++ predictions match Python test vectors",
        "Final detection thresholds validated",
        "Extended MQTT persistence fields received",
        "Android application runtime verified",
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
