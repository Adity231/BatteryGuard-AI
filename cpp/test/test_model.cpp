
#include <iostream>
#include <iomanip>
#include <cmath>

#include "../include/ml_model.h"
#include "../include/thresholds.h"
#include "test_vectors.h"

int main() {

    std::cout << std::fixed << std::setprecision(10);

    std::cout << "BatteryGuard-AI C++ Model Verification\n";
    std::cout << "--------------------------------------\n";

    std::cout << "Fault threshold: "
              << batteryguard::FAULT_THRESHOLD
              << " V\n\n";

    double max_difference = 0.0;

    for (int i = 0; i < 10; i++) {

        float prediction =
            batteryguard::predict_residual(
                batteryguard_test::test_inputs[i]
            );

        double expected =
            batteryguard_test::expected[i];

        double difference =
            std::fabs(prediction - expected);

        if (difference > max_difference) {
            max_difference = difference;
        }

        std::cout << "Sample " << i << "\n";

        std::cout << "Python prediction: "
                  << expected << "\n";

        std::cout << "C++ prediction:    "
                  << prediction << "\n";

        std::cout << "Difference:        "
                  << difference << "\n\n";
    }

    std::cout << "Maximum difference: "
              << max_difference << "\n";

    if (max_difference < 0.00001) {
        std::cout << "\nRESULT: PASS - C++ model matches Python.\n";
        return 0;
    }

    std::cout << "\nRESULT: CHECK - Predictions differ.\n";
    return 1;
}
