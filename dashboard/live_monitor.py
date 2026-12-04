
import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from mqtt_service import get_mqtt_service


def render_live_monitor():

    st.title("Live ESP32 Monitoring")

    st.caption(
        "Live synthetic battery telemetry "
        "received from Wokwi through MQTT."
    )

    service = get_mqtt_service()


    st.subheader("Remote Fault Injection")

    st.caption(
        "Control the virtual ESP32 directly "
        "through MQTT communication."
    )

    def send_fault(command, name):

        if service.send_command(command):

            st.toast(
                f"Command sent: {name}",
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
                send_fault("2", "Internal Short Circuit")

            if st.button(
                "🔄 Reset ESP32",
                width="stretch"
            ):
                send_fault("R", "Reset ESP32")

    st.divider()


    @st.fragment(run_every=1)
    def live_dashboard():

        connected, last_received, history = (
            service.get_snapshot()
        )

        online = (
            connected
            and last_received > 0
            and time.time() - last_received < 5
        )

        if online:
            st.success("● ESP32 ONLINE — Receiving live telemetry")

        elif connected:
            st.warning("MQTT connected — Waiting for fresh telemetry")

        else:
            st.error("MQTT broker disconnected")

        if not history:
            st.info("Start your Wokwi simulation.")
            return

        if not online:
            st.caption("Displaying last received measurements.")

        data = history[-1]
        df = pd.DataFrame(history)

        status = data["status"]
        soc = max(0, min(100, data["soc"]))

        colors = {
            "NORMAL": "#2DD4BF",
            "WARNING": "#FACC15",
            "ANOMALY": "#EF4444"
        }

        color = colors.get(status, "#94A3B8")

        # Graphical battery indicator
        st.markdown(f"""
<div style="background:#142033;
border:1px solid #334155;
border-radius:18px;padding:25px;
text-align:center;">

<p style="color:#94a3b8;letter-spacing:3px;">
LITHIUM-ION BATTERY
</p>

<div style="position:relative;
width:85%;max-width:480px;height:100px;
border:3px solid #64748b;
border-radius:12px;margin:20px auto;
padding:6px;">

<div style="width:{soc}%;height:100%;
background:{color};border-radius:6px;">
</div>

<div style="position:absolute;
right:-12px;top:30px;
width:10px;height:35px;
background:#64748b;border-radius:3px;">
</div>

<div style="position:absolute;inset:0;
display:flex;align-items:center;
justify-content:center;
font-size:32px;font-weight:bold;
color:white;text-shadow:0 2px 5px black;">
{soc:.1f}%
</div>

</div>

<p style="color:{color};font-weight:bold;">
{status}
</p>

<p style="color:#94a3b8;">
ESTIMATED STATE OF CHARGE
</p>

</div>
""", unsafe_allow_html=True)

        st.subheader("Live Battery Telemetry")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Cell Voltage",
            f"{data['voltage']:.3f} V"
        )

        c2.metric(
            "Current",
            f"{data['current']:.2f} A"
        )

        c3.metric(
            "Temperature",
            f"{data['temperature']:.1f} °C"
        )

        c4.metric(
            "State of Charge",
            f"{soc:.2f}%"
        )

        st.subheader("Fault Detection")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Voltage Residual",
            f"{data['residual']:.4f} V"
        )

        c2.metric(
            "ECM Prediction",
            f"{data['predicted_voltage']:.3f} V"
        )

        c3.metric(
            "Simulation Time",
            f"{data['time']:.0f} s"
        )

        if status == "ANOMALY":
            st.error("Battery anomaly detected!")

        elif status == "WARNING":
            st.warning("Abnormal battery behavior detected.")

        else:
            st.success("Battery operating normally.")

        st.caption(
            f"Injected scenario: {data['fault']}"
        )

        # Voltage graph
        st.subheader("Live Voltage Monitoring")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=df["time"],
            y=df["voltage"],
            name="Measured Voltage",
            line=dict(color="#2DD4BF", width=3)
        ))

        fig.add_trace(go.Scatter(
            x=df["time"],
            y=df["predicted_voltage"],
            name="ECM Prediction",
            line=dict(color="#60A5FA", dash="dash")
        ))

        fig.update_layout(
            template="plotly_dark",
            height=350,
            xaxis_title="Time (s)",
            yaxis_title="Voltage (V)",
            paper_bgcolor="#142033",
            plot_bgcolor="#0B1220"
        )

        st.plotly_chart(fig, width="stretch")

        # Residual graph
        st.subheader("Live Anomaly Detection")

        fig2 = go.Figure()

        fig2.add_trace(go.Scatter(
            x=df["time"],
            y=df["residual"],
            name="Voltage Residual",
            line=dict(color="#2DD4BF")
        ))

        fig2.add_hline(
            y=0.04,
            line_dash="dash",
            line_color="#FACC15",
            annotation_text="Warning Threshold"
        )

        fig2.add_hline(
            y=0.08,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text="Anomaly Threshold"
        )

        fig2.update_layout(
            template="plotly_dark",
            height=350,
            xaxis_title="Time (s)",
            yaxis_title="Residual (V)",
            paper_bgcolor="#142033",
            plot_bgcolor="#0B1220"
        )

        st.plotly_chart(fig2, width="stretch")

        # Temperature and SOC graphs
        left, right = st.columns(2)

        with left:
            st.subheader("Temperature Trend")
            st.line_chart(
                df.set_index("time")["temperature"],
                color="#F97316"
            )

        with right:
            st.subheader("SOC Trend")
            st.line_chart(
                df.set_index("time")["soc"],
                color="#2DD4BF"
            )

        with st.expander("Raw ESP32 Telemetry"):
            st.dataframe(
                df.tail(20),
                width="stretch"
            )

    live_dashboard()
