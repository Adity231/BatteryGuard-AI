
import json
import time
import threading
from collections import deque

import streamlit as st
import paho.mqtt.client as mqtt

MQTT_SERVER = "test.mosquitto.org"
MQTT_PORT = 1883
MQTT_TOPIC = "batteryguard/adity231/esp32/telemetry"
MQTT_COMMAND_TOPIC = (
    "batteryguard/adity231/esp32/command"
)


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
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message

        self.client.connect_async(
            MQTT_SERVER,
            MQTT_PORT,
            60
        )

        self.client.loop_start()

    def on_connect(
        self, client, userdata, flags,
        reason_code, properties
    ):

        with self.lock:
            self.connected = reason_code == 0

        if reason_code == 0:
            client.subscribe(MQTT_TOPIC)

    def on_disconnect(
        self, client, userdata, flags,
        reason_code, properties
    ):

        with self.lock:
            self.connected = False

    def on_message(self, client, userdata, message):

        try:
            data = json.loads(
                message.payload.decode("utf-8")
            )

            required = [
                "time", "voltage", "predicted_voltage",
                "current", "temperature", "soc",
                "residual", "fault", "status"
            ]

            if not all(key in data for key in required):
                return

            if data.get("device") != "BatteryGuard-ESP32-01":
                return

            for key in required[:7]:
                data[key] = float(data[key])

            with self.lock:

                if self.history:
                    if data["time"] < self.history[-1]["time"]:
                        self.history.clear()

                self.history.append(data)
                self.last_received = time.time()

        except (ValueError, TypeError, KeyError):
            pass


    def send_command(self, command):

        command = str(command)

        if command not in ["0", "1", "2", "3", "4", "R"]:
            return False

        if not self.client.is_connected():
            return False

        result = self.client.publish(
            MQTT_COMMAND_TOPIC,
            payload=command,
            qos=0,
            retain=False
        )

        return result.rc == mqtt.MQTT_ERR_SUCCESS


    def get_snapshot(self):

        with self.lock:

            return (
                self.connected,
                self.last_received,
                list(self.history)
            )


@st.cache_resource
def get_mqtt_service():

    return MQTTService()
