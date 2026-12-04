
import json
import paho.mqtt.client as mqtt

# MQTT configuration
MQTT_SERVER = "test.mosquitto.org"
MQTT_PORT = 1883

MQTT_TOPIC = "batteryguard/adity231/esp32/telemetry"


def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:
        print("\nMQTT Broker Connected!")
        client.subscribe(MQTT_TOPIC)
        print("Subscribed to:", MQTT_TOPIC)
        print("Waiting for ESP32 telemetry...\n")

    else:
        print("Connection failed:", reason_code)


def on_message(client, userdata, message):

    try:
        data = json.loads(message.payload.decode("utf-8"))

        print("=" * 50)

        print("BATTERYGUARD AI - LIVE TELEMETRY")
        print("Device:", data["device"])
        print("Time:", data["time"], "s")

        print(f"Voltage: {data['voltage']:.3f} V")
        print(f"Predicted Voltage: {data['predicted_voltage']:.3f} V")
        print(f"Current: {data['current']:.2f} A")
        print(f"Temperature: {data['temperature']:.1f} C")
        print(f"SOC: {data['soc']:.2f}%")
        print(f"Residual: {data['residual']:.4f} V")

        print("Fault:", data["fault"])
        print("Status:", data["status"])

        print("=" * 50)

    except Exception as error:
        print("Telemetry processing error:", error)


def main():

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2
    )

    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting to MQTT Broker...")

    client.connect(MQTT_SERVER, MQTT_PORT, 60)

    try:
        client.loop_forever()

    except KeyboardInterrupt:
        client.disconnect()
        print("\nMQTT Subscriber stopped.")


if __name__ == "__main__":
    main()
