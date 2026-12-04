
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

struct Metrics {
    int TP = 0, FP = 0, TN = 0, FN = 0;
    int total = 0;
};

vector<string> splitCSVLine(const string& line) {
    vector<string> values;
    string value;
    stringstream ss(line);

    while (getline(ss, value, ',')) {
        values.push_back(value);
    }

    return values;
}

Metrics evaluateDataset(const string& path) {
    Metrics m;

    ifstream file(path);

    if (!file.is_open()) {
        throw runtime_error("Cannot open: " + path);
    }

    string line;
    getline(file, line);

    vector<string> headers = splitCSVLine(line);
    unordered_map<string, int> column;

    for (int i = 0; i < (int)headers.size(); i++) {
        column[headers[i]] = i;
    }

    const char* required[] = {
        "current", "temperature", "soc",
        "ecm_pred", "v_rc", "voltage", "fault_label"
    };

    for (const char* name : required) {
        if (column.find(name) == column.end()) {
            throw runtime_error("Missing column: " + string(name));
        }
    }

    while (getline(file, line)) {
        if (line.empty()) continue;

        vector<string> values = splitCSVLine(line);

        if (values.size() != headers.size()) {
            throw runtime_error("Invalid CSV row in: " + path);
        }

        float x[5] = {
            stof(values[column["current"]]),
            stof(values[column["temperature"]]),
            stof(values[column["soc"]]),
            stof(values[column["ecm_pred"]]),
            stof(values[column["v_rc"]])
        };

        float measured = stof(values[column["voltage"]]);
        int actual = stoi(values[column["fault_label"]]);

        float correction = batteryguard::predict_residual(x);
        float hybrid = x[3] + correction;
        float error = fabs(measured - hybrid);

        int predicted = error > batteryguard::FAULT_THRESHOLD ? 1 : 0;

        if (actual == 1 && predicted == 1) m.TP++;
        else if (actual == 0 && predicted == 1) m.FP++;
        else if (actual == 0 && predicted == 0) m.TN++;
        else m.FN++;

        m.total++;
    }

    return m;
}

int main() {

    const string files[4] = {
        "data/processed/fault_isc_with_ecm.csv",
        "data/processed/fault_self_discharge_with_ecm.csv",
        "data/processed/fault_overvoltage_with_ecm.csv",
        "data/processed/fault_sensor_glitch_with_ecm.csv"
    };

    const string names[4] = {
        "ISC",
        "Self-discharge",
        "Overvoltage",
        "Sensor glitch"
    };

    ofstream report("results/cpp_fault_detection_metrics.csv");

    if (!report.is_open()) {
        cerr << "Cannot create evaluation report.\n";
        return 1;
    }

    report << "Fault Type,Total,TP,FP,TN,FN,"
              "Precision,Recall,F1,False Alarm Fraction\n";

    cout << fixed << setprecision(6);

    cout << "BatteryGuard-AI: Consolidated C++ Evaluation\n";
    cout << "=============================================\n";

    for (int i = 0; i < 4; i++) {

        try {
            Metrics m = evaluateDataset(files[i]);

            double precision = (m.TP + m.FP) ?
                (double)m.TP / (m.TP + m.FP) : 0.0;

            double recall = (m.TP + m.FN) ?
                (double)m.TP / (m.TP + m.FN) : 0.0;

            double f1 = (precision + recall) ?
                2.0 * precision * recall /
                (precision + recall) : 0.0;

            double falseAlarm = (m.FP + m.TN) ?
                (double)m.FP / (m.FP + m.TN) : 0.0;

            cout << "\nFault Type: " << names[i] << endl;
            cout << "Total: " << m.total << endl;
            cout << "TP: " << m.TP << " | FP: " << m.FP
                 << " | TN: " << m.TN << " | FN: " << m.FN << endl;
            cout << "Precision: " << precision << endl;
            cout << "Recall: " << recall << endl;
            cout << "F1 Score: " << f1 << endl;
            cout << "False Alarm Fraction: " << falseAlarm << endl;

            report << names[i] << ","
                   << m.total << ","
                   << m.TP << ","
                   << m.FP << ","
                   << m.TN << ","
                   << m.FN << ","
                   << precision << ","
                   << recall << ","
                   << f1 << ","
                   << falseAlarm << "\n";

        } catch (const exception& e) {
            cerr << "\nEvaluation failed for " << names[i]
                 << ": " << e.what() << endl;
            report.close();
            return 1;
        }
    }

    report.close();

    cout << "\n=============================================\n";
    cout << "All four datasets evaluated successfully.\n";
    cout << "Report saved: results/cpp_fault_detection_metrics.csv\n";

    return 0;
}
