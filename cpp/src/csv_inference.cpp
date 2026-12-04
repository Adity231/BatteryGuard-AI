
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <iomanip>

#include "../include/ml_model.h"
#include "../include/thresholds.h"

using namespace std;

vector<string> splitCSVLine(const string& line) {
    vector<string> values;
    string value;
    stringstream ss(line);

    while (getline(ss, value, ',')) {
        values.push_back(value);
    }

    return values;
}

int main() {

    ifstream file("data/processed/fault_sensor_glitch_with_ecm.csv");
    if (!file.is_open()) {
        cerr << "Error: Could not open CSV file.\n";
        return 1;
    }

    string line;

    // Read CSV header
    if (!getline(file, line)) {
        cerr << "Error: CSV file is empty.\n";
        return 1;
    }

    vector<string> headers = splitCSVLine(line);
    unordered_map<string, int> column;

    for (int i = 0; i < (int)headers.size(); i++) {
        column[headers[i]] = i;
    }

    // Required columns
    const char* required[] = {
        "current", "temperature", "soc",
        "ecm_pred", "v_rc", "voltage", "fault_label"
    };

    for (const char* name : required) {
        if (column.find(name) == column.end()) {
            cerr << "Missing CSV column: " << name << endl;
            return 1;
        }
    }

    int TP = 0, FP = 0, TN = 0, FN = 0;
    int row_count = 0;

    cout << fixed << setprecision(6);

    while (getline(file, line)) {

        if (line.empty()) continue;

        vector<string> values = splitCSVLine(line);

        if (values.size() != headers.size()) {
            cerr << "Invalid CSV row: " << row_count + 2 << endl;
            return 1;
        }

        try {
            // Maintain exact model feature order
            float x[5] = {
                stof(values[column["current"]]),
                stof(values[column["temperature"]]),
                stof(values[column["soc"]]),
                stof(values[column["ecm_pred"]]),
                stof(values[column["v_rc"]])
            };

            float measured_voltage =
                stof(values[column["voltage"]]);

            int actual_fault =
                stoi(values[column["fault_label"]]);

            // ML residual prediction
            float predicted_residual =
                batteryguard::predict_residual(x);

            // Hybrid voltage prediction
            float hybrid_voltage =
                x[3] + predicted_residual;

            // Absolute prediction error
            float error =
                fabs(measured_voltage - hybrid_voltage);

            // Fault decision
            int predicted_fault =
                (error > batteryguard::FAULT_THRESHOLD) ? 1 : 0;

            // Update confusion matrix
            if (actual_fault == 1 && predicted_fault == 1)
                TP++;
            else if (actual_fault == 0 && predicted_fault == 1)
                FP++;
            else if (actual_fault == 0 && predicted_fault == 0)
                TN++;
            else
                FN++;

            row_count++;

            // Display first 10 predictions
            if (row_count <= 10) {
                cout << "Row: " << row_count
                     << " | Actual: " << actual_fault
                     << " | Predicted: " << predicted_fault
                     << " | Error: " << error << " V\n";
            }

        } catch (...) {
            cerr << "Error parsing CSV row: "
                 << row_count + 2 << endl;
            return 1;
        }
    }

    file.close();

    // Calculate evaluation metrics
    double precision = (TP + FP) ?
        (double)TP / (TP + FP) : 0.0;

    double recall = (TP + FN) ?
        (double)TP / (TP + FN) : 0.0;

    double f1 = (precision + recall) ?
        2.0 * precision * recall / (precision + recall) : 0.0;

    double false_alarm_fraction = (FP + TN) ?
        (double)FP / (FP + TN) : 0.0;

    cout << "\n========== FAULT DETECTION RESULTS ==========\n";

    cout << "Total rows: " << row_count << endl;

    cout << "\nConfusion Matrix:\n";
    cout << "True Positive  (TP): " << TP << endl;
    cout << "False Positive (FP): " << FP << endl;
    cout << "True Negative  (TN): " << TN << endl;
    cout << "False Negative (FN): " << FN << endl;

    cout << "\nEvaluation Metrics:\n";
    cout << "Precision: " << precision << endl;
    cout << "Recall: " << recall << endl;
    cout << "F1 Score: " << f1 << endl;
    cout << "False Alarm Fraction: "
         << false_alarm_fraction << endl;

    return 0;
}
