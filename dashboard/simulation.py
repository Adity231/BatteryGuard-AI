
import numpy as np
import pandas as pd


def simulate_battery(
    fault_type="Healthy Battery",
    severity=50,
    current=2.0,
    temperature=28.0,
    initial_soc=80,
    fault_onset=100,
    duration=300
):
    # Temporary demonstration parameters
    R0 = 0.05
    R1 = 0.02
    C1 = 2000
    capacity = 2.0
    threshold = 0.08

    dt = 1.0
    time = np.arange(duration)

    soc = np.zeros(duration)
    v_rc = np.zeros(duration)
    ecm_pred = np.zeros(duration)

    soc[0] = initial_soc / 100

    a = np.exp(-dt / (R1 * C1))

    for k in range(duration):

        if k > 0:
            soc[k] = np.clip(
                soc[k - 1] -
                current * dt / (3600 * capacity),
                0, 1
            )

            v_rc[k] = (
                a * v_rc[k - 1]
                + R1 * current * (1 - a)
            )

        ocv = 3.0 + 1.2 * soc[k]

        ecm_pred[k] = (
            ocv - current * R0 - v_rc[k]
        )

    # Synthetic healthy measurements
    rng = np.random.default_rng(42)

    healthy_error = (
        0.025 * np.sin(time / 35)
    )

    voltage = (
        ecm_pred
        + healthy_error
        + rng.normal(0, 0.005, duration)
    )

    temp = np.full(
        duration, temperature, dtype=float
    )

    fault_label = np.zeros(
        duration, dtype=int
    )

    fault_names = np.full(
        duration, "none", dtype=object
    )

    strength = severity / 100

    onset = int(
        np.clip(fault_onset, 0, duration - 1)
    )

    # Synthetic fault injection
    if fault_type != "Healthy Battery" and strength > 0:

        n = duration - onset
        t = np.arange(n)

        progress = t / max(n - 1, 1)

        if fault_type == "Self-Discharge":

            voltage[onset:] -= (
                0.6 * strength * progress
            )

            fault_label[onset:] = 1
            fault_names[onset:] = "self_discharge"

        elif fault_type == "Internal Short Circuit":

            voltage[onset:] -= (
                1.0 * strength * progress**2
            )

            temp[onset:] += (
                20 * strength * progress
            )

            fault_label[onset:] = 1
            fault_names[onset:] = "isc"

        elif fault_type == "Sensor Glitch":

            end = min(onset + 20, duration)

            voltage[onset:end] *= (
                1 - strength
            )

            fault_label[onset:end] = 1
            fault_names[onset:end] = "sensor_glitch"

        elif fault_type == "Overvoltage":

            end = min(onset + 50, duration)

            voltage[onset:end] += (
                0.6 * strength
            )

            fault_label[onset:end] = 1
            fault_names[onset:end] = "overvoltage"

    # Placeholder correction, NOT a trained ML model
    ml_correction = healthy_error

    hybrid_pred = ecm_pred + ml_correction

    residual = np.abs(
        voltage - hybrid_pred
    )

    fault_detected = residual > threshold

    status = np.where(
        residual > 2 * threshold,
        "Anomaly",
        np.where(
            residual > threshold,
            "Warning",
            "Normal"
        )
    )

    return pd.DataFrame({

        "time": time,
        "dt": np.full(duration, dt),
        "voltage": voltage,
        "current": np.full(duration, current),
        "temperature": temp,
        "soc": soc,
        "v_rc": v_rc,
        "ecm_pred": ecm_pred,
        "ecm_residual": voltage - ecm_pred,
        "ml_correction": ml_correction,
        "hybrid_pred": hybrid_pred,
        "residual": residual,
        "threshold": threshold,
        "fault_label": fault_label,
        "fault_type": fault_names,
        "fault_detected": fault_detected,
        "status": status
    })
