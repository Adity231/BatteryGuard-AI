
#include <iostream>
#include <cmath>
#include <iomanip>

#include "../include/ml_model.h"
#include "../include/thresholds.h"

int main() {

    // Sample input features in the required order:
    // current, temperature, soc, ecm_pred, v_rc

    float x[5] = {
        -0.002115662f,
        24.1748787f,
        1.0f,
        4.0623679f,
        0.0f
    };

    // Predict residual using the exported Random Forest
    float predicted_residual =
        batteryguard::predict_residual(x);

    // ECM predicted voltage
    float ecm_pred = x[3];

    // Simulated measured voltage for demonstration
    float measured_voltage = 4.20f;

    // Correct the ECM prediction
    float hybrid_voltage = ecm_pred + predicted_residual;

    // Calculate absolute prediction error
    float error = std::fabs(measured_voltage - hybrid_voltage);

    // Fault detection
    bool fault_detected =
        error > batteryguard::FAULT_THRESHOLD;

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "BatteryGuard-AI Fault Detection\n";
    std::cout << "--------------------------------\n";

    std::cout << "Predicted residual: " << predicted_residual << " V\n";
    std::cout << "ECM voltage:        " << ecm_pred << " V\n";
    std::cout << "Hybrid voltage:     " << hybrid_voltage << " V\n";
    std::cout << "Measured voltage:   " << measured_voltage << " V\n";
    std::cout << "Prediction error:   " << error << " V\n";
    std::cout << "Fault threshold:    "
              << batteryguard::FAULT_THRESHOLD << " V\n";

    if (fault_detected) {
        std::cout << "\nRESULT: FAULT DETECTED\n";
    } else {
        std::cout << "\nRESULT: BATTERY HEALTHY\n";
    }

    return 0;
}
