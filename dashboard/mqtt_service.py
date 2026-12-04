
import json
import time
import math
import threading
from collections import deque

import streamlit as st
import paho.mqtt.client as mqtt


# ==========================================
# MQTT CONFIGURATION
# ==========================================

MQTT_SERVER = "test.mosquitto.org"
MQTT_PORT = 1883

MQTT_TOPIC = (
    "batteryguard/adity231/esp32/telemetry"
)

MQTT_COMMAND_TOPIC = (
    "batteryguard/adity231/esp32/command"
)


# ==========================================
# TELEMETRY CONFIGURATION
# ==========================================

REQUIRED_NUMERIC_FIELDS = [
    "time",
    "voltage",
    "predicted_voltage",
    "current",
    "temperature",
    "soc",
    "residual"
]

REQUIRED_TEXT_FIELDS = [
    "fault",
    "status"
]

EDGE_NUMERIC_FIELDS = [
    "ecm_voltage",
    "ml_correction",
    "hybrid_voltage",
    "ecm_residual",
    "raw_current",
    "current_roll_mean",
    "temp_roll_mean",
    "cycle",
    "capacity",
    "inference_time_us",
    "warning_threshold",
    "fault_threshold"
]

EDGE_BOOLEAN_FIELDS = [
    "ml_model_ready",
    "physics_model_ready",
    "simulation_mode"
]


# ==========================================
# MQTT SERVICE
# ==========================================

class MQTTService:

    def __init__(self):

        self.connected = False
        self.last_received = 0

        self.history = deque(maxlen=600)

        self.lock = threading.Lock()

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2
        )

        self.client.on_connect = self.on_connect

        self.client.on_disconnect = (
            self.on_disconnect
        )

        self.client.on_message = self.on_message

        self.client.reconnect_delay_set(
            min_delay=1,
            max_delay=30
        )

        self.client.connect_async(
            MQTT_SERVER,
            MQTT_PORT,
            60
        )

        self.client.loop_start()


    # ======================================
    # CONNECTION CALLBACK
    # ======================================

    def on_connect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties
    ):

        with self.lock:

            self.connected = reason_code == 0

        if reason_code == 0:

            client.subscribe(MQTT_TOPIC)


    # ======================================
    # DISCONNECTION CALLBACK
    # ======================================

    def on_disconnect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties
    ):

        with self.lock:

            self.connected = False


    # ======================================
    # TELEMETRY PROCESSING
    # ======================================

    def on_message(
        self,
        client,
        userdata,
        message
    ):

        try:

            data = json.loads(
                message.payload.decode("utf-8")
            )

            if not isinstance(data, dict):
                return

            # Verify device identity

            if data.get("device") != (
                "BatteryGuard-ESP32-01"
            ):
                return

            # Validate required fields

            required = (
                REQUIRED_NUMERIC_FIELDS
                + REQUIRED_TEXT_FIELDS
            )

            if not all(
                key in data for key in required
            ):
                return

            # Convert required numerical fields

            for key in REQUIRED_NUMERIC_FIELDS:

                data[key] = float(data[key])

                if not math.isfinite(data[key]):
                    return

            # Validate required text fields

            for key in REQUIRED_TEXT_FIELDS:

                if not isinstance(data[key], str):
                    return

            # Convert new Edge AI fields
            # Older firmware remains supported.

            for key in EDGE_NUMERIC_FIELDS:

                if key in data:

                    try:

                        value = float(data[key])

                        data[key] = (
                            value
                            if math.isfinite(value)
                            else None
                        )

                    except (ValueError, TypeError):

                        data[key] = None

                else:

                    data[key] = None

            # Validate model readiness flags

            for key in EDGE_BOOLEAN_FIELDS:

                value = data.get(key)

                data[key] = (
                    value
                    if isinstance(value, bool)
                    else None
                )

            # Legacy firmware compatibility

            if data["ecm_voltage"] is None:

                data["ecm_voltage"] = (
                    data["predicted_voltage"]
                )

            # Store actual reception timestamp

            data["received_at"] = time.time()

            # Store telemetry history

            with self.lock:

                if self.history:

                    if (
                        data["time"]
                        < self.history[-1]["time"]
                    ):

                        self.history.clear()

                self.history.append(data)

                self.last_received = (
                    data["received_at"]
                )

        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError
        ):

            pass


    # ======================================
    # REMOTE FAULT INJECTION
    # ======================================

    def send_command(self, command):

        command = str(command).upper()

        if command not in [
            "0", "1", "2", "3", "4", "R"
        ]:

            return False

        if not self.client.is_connected():

            return False

        result = self.client.publish(

            MQTT_COMMAND_TOPIC,

            payload=command,

            qos=0,

            retain=False
        )

        return (
            result.rc == mqtt.MQTT_ERR_SUCCESS
        )


    # ======================================
    # DASHBOARD SNAPSHOT
    # ======================================

    def get_snapshot(self):

        with self.lock:

            return (

                self.connected,

                self.last_received,

                list(self.history)
            )


    # ======================================
    # LATEST TELEMETRY
    # ======================================

    def get_latest(self):

        with self.lock:

            if not self.history:

                return None

            return dict(self.history[-1])


    # ======================================
    # DEVICE CONNECTION STATUS
    # ======================================

    def is_device_online(
        self,
        timeout=10
    ):

        with self.lock:

            return (

                self.connected

                and self.last_received > 0

                and (
                    time.time()
                    - self.last_received
                ) <= timeout
            )


# ==========================================
# STREAMLIT CACHED MQTT SERVICE
# ==========================================

@st.cache_resource
def get_mqtt_service():

    return MQTTService()
