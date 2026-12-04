
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# Project paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Dashboard colours
TEAL = "#2DD4BF"
GREEN = "#22C55E"
RED = "#EF4444"
ORANGE = "#F59E0B"
BLUE = "#60A5FA"
PURPLE = "#A78BFA"
BACKGROUND = "#131D2D"


@st.cache_data
def load_results(filename):
    return pd.read_csv(RESULTS / filename)


@st.cache_data
def load_report():
    with open(
        RESULTS / "mendeley_test_report.json",
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BACKGROUND,
        font=dict(color="#E2E8F0"),
        height=height,
        margin=dict(l=40, r=30, t=50, b=40),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        )
    )

    fig.update_xaxes(gridcolor="#263449")
    fig.update_yaxes(gridcolor="#263449")

    return fig


def show_result_image(filename, caption):

    path = RESULTS / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )
    else:
        st.warning(f"Missing result: {filename}")


def render_model_analytics():

    st.title("📊 Model Analytics")

    st.write(
        "Performance evaluation of physics-informed "
        "battery fault detection and machine learning models."
    )

    try:
        nasa = load_results(
            "physics_informed_summary.csv"
        )

        external = load_results(
            "mendeley_external_validation_summary.csv"
        )

        report = load_report()

    except (FileNotFoundError, ValueError) as error:
        st.error(f"Unable to load model results: {error}")
        return

    # Format dataset and model names
    external["Dataset_Name"] = external["Dataset"].map({
        "Mendeley_Multiple_Classification":
            "Multiple Classification",
        "Mendeley_Simple_Classification":
            "Simple Classification"
    })

    external["Model_Name"] = external["Model"].apply(
        lambda x: "Baseline RF"
        if "Baseline" in x
        else "Physics-Informed RF"
    )

    physics = external[
        external["Model_Name"] == "Physics-Informed RF"
    ]

    multiple = physics[
        physics["Dataset_Name"] == "Multiple Classification"
    ].iloc[0]

    simple = physics[
        physics["Dataset_Name"] == "Simple Classification"
    ].iloc[0]

    # Performance overview
    st.subheader("Model Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Multiple Classification",
        f"{multiple['Accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Simple Classification",
        f"{simple['Accuracy'] * 100:.2f}%"
    )

    c3.metric(
        "Best Mendeley Macro F1",
        f"{physics['Macro_F1'].max():.4f}"
    )

    c4.metric(
        "Lowest False Alarm Rate",
        f"{physics['False_Alarm_Rate'].min() * 100:.2f}%"
    )

    st.caption(
        "Overview metrics are taken from the "
        "Mendeley validation summary CSV."
    )

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "NASA Fault Detection",
        "Mendeley Validation",
        "Confusion Matrix",
        "Physics & ML Analysis",
        "Model Limitations"
    ])

    # =====================================
    # TAB 1: NASA FAULT DETECTION
    # =====================================

    with tab1:

        st.subheader("NASA Battery Fault Detection")

        fault_names = {
            "self_discharge": "Self Discharge",
            "isc": "Internal Short Circuit",
            "sensor_glitch": "Sensor Glitch",
            "overvoltage": "Overvoltage"
        }

        nasa["Fault_Name"] = nasa["fault"].map(
            fault_names
        ).fillna(nasa["fault"])

        nasa["F1_Percent"] = nasa["f1"] * 100

        nasa["Lead_Time_Hours"] = (
            nasa["lead_time_sec"] / 3600
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Best F1-Score",
            f"{nasa['f1'].max():.4f}"
        )

        c2.metric(
            "Mean Fault-wise F1",
            f"{nasa['f1'].mean():.4f}"
        )

        c3.metric(
            "Fault Scenarios",
            len(nasa)
        )

        st.subheader("Fault-wise Detection Performance")

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=nasa["Fault_Name"],
            y=nasa["F1_Percent"],
            marker_color=[
                GREEN if score >= 80 else RED
                for score in nasa["F1_Percent"]
            ],
            text=[
                f"{score:.2f}%"
                for score in nasa["F1_Percent"]
            ],
            textposition="outside"
        ))

        fig.update_yaxes(
            title="F1-Score (%)",
            range=[0, 110]
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        st.subheader("Reported Lead Time")

        fig = go.Figure(go.Bar(
            x=nasa["Fault_Name"],
            y=nasa["Lead_Time_Hours"],
            marker_color=BLUE,
            text=[
                f"{value:.2f} h"
                for value in nasa["Lead_Time_Hours"]
            ],
            textposition="outside"
        ))

        fig.update_yaxes(title="Reported Time (hours)")

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        st.warning(
            "Reported lead times require verification "
            "against actual fault onset and false alarms "
            "before claiming early-warning performance."
        )

        st.dataframe(
            nasa[[
                "Fault_Name",
                "f1",
                "lead_time_sec",
                "Lead_Time_Hours"
            ]],
            hide_index=True,
            width="stretch"
        )

        show_result_image(
            "physics_informed_detection.png",
            "Physics-informed battery fault detection"
        )

    # =====================================
    # TAB 2: MENDELEY VALIDATION
    # =====================================

    with tab2:

        st.subheader("Mendeley Dataset Validation")

        st.write(
            "Comparison of conventional Random Forest "
            "and physics-informed Random Forest using "
            "OCV and thermal residual features."
        )

        metric = st.selectbox(
            "Select Performance Metric",
            [
                "Accuracy",
                "Macro_Precision",
                "Macro_Recall",
                "Macro_F1",
                "False_Alarm_Rate"
            ],
            key="analytics_metric"
        )

        fig = go.Figure()

        for model, color in [
            ("Baseline RF", BLUE),
            ("Physics-Informed RF", TEAL)
        ]:

            subset = external[
                external["Model_Name"] == model
            ]

            values = subset[metric] * 100

            fig.add_trace(go.Bar(
                name=model,
                x=subset["Dataset_Name"],
                y=values,
                marker_color=color,
                text=[
                    f"{value:.2f}%"
                    for value in values
                ],
                textposition="outside"
            ))

        fig.update_layout(barmode="group")

        fig.update_yaxes(
            title=metric.replace("_", " ") + " (%)",
            range=[0, 110]
        )

        st.plotly_chart(
            style_chart(fig, 450),
            width="stretch"
        )

        st.subheader("Accuracy Improvement")

        for dataset in external["Dataset_Name"].unique():

            subset = external[
                external["Dataset_Name"] == dataset
            ]

            baseline = subset[
                subset["Model_Name"] == "Baseline RF"
            ].iloc[0]

            proposed = subset[
                subset["Model_Name"] ==
                "Physics-Informed RF"
            ].iloc[0]

            accuracy_gain = (
                proposed["Accuracy"]
                - baseline["Accuracy"]
            ) * 100

            far_reduction = (
                1 - proposed["False_Alarm_Rate"]
                / baseline["False_Alarm_Rate"]
            ) * 100

            st.markdown(f"#### {dataset}")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Baseline Accuracy",
                f"{baseline['Accuracy'] * 100:.2f}%"
            )

            c2.metric(
                "Physics-Informed Accuracy",
                f"{proposed['Accuracy'] * 100:.2f}%",
                f"+{accuracy_gain:.2f} pp"
            )

            c3.metric(
                "Relative False Alarm Reduction",
                f"{far_reduction:.2f}%"
            )

        st.subheader("Complete Performance Summary")

        display_df = external[[
            "Dataset_Name",
            "Model_Name",
            "Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1",
            "False_Alarm_Rate"
        ]].copy()

        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Performance Results",
            external.to_csv(index=False),
            file_name="model_performance.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Five-Fold Cross-Validation")

        cv_rows = []

        for dataset, values in report.items():

            cv = values["cv_5fold"]

            cv_rows.append({
                "Dataset": dataset.replace("_", " "),
                "Accuracy": cv["accuracy"],
                "Precision": cv["precision_macro"],
                "Recall": cv["recall_macro"],
                "F1-Score": cv["f1_macro"]
            })

        st.dataframe(
            pd.DataFrame(cv_rows),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Cross-validation and summary CSV results "
            "are reported separately because their "
            "numerical values differ."
        )

    # =====================================
    # TAB 3: CONFUSION MATRIX
    # =====================================

    with tab3:

        st.subheader("Classification Confusion Matrix")

        selected = st.selectbox(
            "Select Classification Dataset",
            [
                "Multiple_Classification",
                "Simple_Classification"
            ],
            format_func=lambda x: x.replace("_", " ")
        )

        holdout = report[selected]["holdout_20pct"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Test Samples",
            holdout["test_samples"]
        )

        c2.metric(
            "Holdout Accuracy",
            f"{holdout['accuracy'] * 100:.2f}%"
        )

        c3.metric(
            "Macro F1-Score",
            f"{holdout['macro_f1']:.4f}"
        )

        c4.metric(
            "False Alarm Rate",
            f"{holdout['false_alarm_rate'] * 100:.2f}%"
        )

        matrix = holdout["confusion_matrix"]

        labels = [
            f"Class {i}"
            for i in range(len(matrix))
        ]

        fig = px.imshow(
            matrix,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale=[
                "#131D2D",
                "#0F766E",
                "#2DD4BF"
            ],
            aspect="auto"
        )

        fig.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class"
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

        st.caption(
            "Numeric class labels are used because "
            "the JSON report does not specify class order."
        )

        st.subheader("Holdout Evaluation Details")

        st.dataframe(
            pd.DataFrame({
                "Metric": [
                    "Accuracy",
                    "Macro Precision",
                    "Macro Recall",
                    "Macro F1",
                    "False Alarm Rate",
                    "Healthy Training OCV R²"
                ],
                "Value": [
                    holdout["accuracy"],
                    holdout["macro_precision"],
                    holdout["macro_recall"],
                    holdout["macro_f1"],
                    holdout["false_alarm_rate"],
                    holdout["ocv_healthy_train_r2"]
                ]
            }),
            hide_index=True,
            width="stretch"
        )

        show_result_image(
            "mendeley_confusion_matrix.png",
            "Saved Mendeley confusion matrix"
        )

    # =====================================
    # TAB 4: PHYSICS AND ML ANALYSIS
    # =====================================

    with tab4:

        st.subheader("Physics-Informed Model Architecture")

        st.latex(
            r"V_{ECM}=OCV(SOC)-IR_0-V_1"
        )

        st.latex(
            r"\frac{dV_1}{dt}="
            r"-\frac{V_1}{R_1C_1}+\frac{I}{C_1}"
        )

        st.latex(
            r"\frac{dSOC}{dt}=-\frac{I}{3600Q_{Ah}}"
        )

        st.latex(
            r"V_{hybrid}=V_{ECM}+\Delta V_{ML}"
        )

        st.latex(
            r"r=|V_{measured}-V_{hybrid}|"
        )

        st.info(
            "The equations above describe the hybrid "
            "voltage correction approach. The Mendeley "
            "classifier separately uses OCV and thermal "
            "residual features with Random Forest."
        )

        st.subheader("Equivalent Circuit Model Fitting")

        show_result_image(
            "ecm_fit_check.png",
            "Measured voltage versus ECM prediction"
        )

        st.subheader("Machine Learning Correction")

        show_result_image(
            "correction_improvement.png",
            "Voltage correction performance"
        )

        st.subheader("ECM Residual Analysis")

        show_result_image(
            "ecm_residual_full.png",
            "Equivalent circuit model residuals"
        )

        st.subheader("Feature Importance")

        show_result_image(
            "mendeley_feature_importance.png",
            "Random Forest feature importance"
        )

        st.subheader("Residual Distributions")

        show_result_image(
            "mendeley_residual_distributions.png",
            "Physics-informed residual distributions"
        )

    # =====================================
    # TAB 5: MODEL LIMITATIONS
    # =====================================

    with tab5:

        st.subheader("Current Model Strengths")

        st.success(
            "Strong reported detection performance "
            "for self-discharge and internal short circuit."
        )

        st.success(
            "Improved reported Mendeley classification "
            "accuracy using physics-informed features."
        )

        st.subheader("Areas Requiring Improvement")

        st.warning(
            "NASA sensor glitch and overvoltage "
            "detection currently have low F1-scores."
        )

        st.markdown("""
        - Improve detection of transient sensor glitches.
        - Introduce adaptive residual thresholds.
        - Verify fault onset and detection delay.
        - Verify training and testing data separation.
        - Validate on independent battery units.
        - Integrate the trained model into ESP32 firmware.
        - Compare embedded and Python model predictions.
        - Perform physical battery laboratory validation.
        """)

        st.subheader("Deployment Status")

        st.info(
            "The virtual ESP32 currently demonstrates "
            "physics-based battery simulation, residual "
            "threshold detection and MQTT communication. "
            "Trained ML inference integration is pending "
            "unless the exported model has been added."
        )
