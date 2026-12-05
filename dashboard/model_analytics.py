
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

    st.title("Model Analytics")

    st.write(
        "Performance evaluation of physics-informed "
        "battery fault detection and machine learning models."
    )

    try:
        external = load_results(
            "mendeley_external_validation_summary.csv"
        )

        report = load_report()

    except (FileNotFoundError, ValueError) as error:
        st.warning(f"Mendeley results unavailable: {error}")
        external = None
        report = None

    if external is not None and report is not None:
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

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "NASA Fault Detection",
        "Mendeley Validation",
        "Confusion Matrix",
        "Physics & ML Analysis",
        "Model Limitations",
        "Embedded Validation"
    ])

    # =====================================
    # TAB 1: NASA FAULT DETECTION
    # =====================================

    with tab1:
        render_nasa_latest()

    # =====================================
    # TAB 2: MENDELEY VALIDATION
    # =====================================

    with tab2:
        if external is None or report is None:
            st.info("Import the existing Mendeley result files to enable this section.")
        else:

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
        if external is None or report is None:
            st.info("Import the existing Mendeley result files to enable this section.")
        else:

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
        - Integrate the final fitted ECM into ESP32 firmware.
        - Calibrate and evaluate the persistence rule on independent data.
        - Perform physical battery laboratory validation.
        """)

        st.subheader("Deployment Status")

        st.info(
            "The virtual ESP32 currently demonstrates "
            "physics-based battery simulation, residual "
            "threshold detection and MQTT communication. "
            "Trained ML inference has been integrated and numerically tested in Wokwi. "
            "Final physics integration and physical validation remain pending."
        )

    with tab6:
        render_embedded_validation()


# Recorded Member 2 evaluation snapshot; not automatically refreshed from Git.
# Counts are from separate injected-fault datasets, not a multiclass matrix.
FAULT_ROWS = [
    ("Self Discharge", "ECM", 700, 55, 32501, 17029, 902, 8462.218),
    ("Self Discharge", "Hybrid", 12024, 107, 32449, 5705, 274, 2568.921),
    ("Internal Short Circuit", "ECM", 32072, 39, 17582, 592, 153, 1434.984),
    ("Internal Short Circuit", "Hybrid", 32486, 51, 17570, 178, 153, 1434.984),
    ("Sensor Glitch", "ECM", 21, 393, 49871, 0, 0, 0),
    ("Sensor Glitch", "Hybrid", 21, 303, 49961, 0, 0, 0),
    ("Overvoltage", "ECM", 0, 393, 49841, 51, None, None),
    ("Overvoltage", "Hybrid", 51, 303, 49931, 0, 0, 0),
]


def render_nasa_latest():
    st.subheader("NASA — Hybrid Voltage Correction")
    st.caption("Recorded Member 2 evaluation snapshot. Not a live read of the latest branch. Fault evaluations use separate injected datasets; held-out status of these fault evaluations is not established.")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Test MAE reduction", "47.91%")
    c2.metric("Healthy test false alarms", f"{96/7814:.2%}")
    c3.metric("Hybrid anomaly threshold", "143.77 mV")
    c4.metric("Healthy test samples", "7,814")
    perf = pd.DataFrame([
        ("Train",34752,.0497343657,.0952758983,.0253832332,.0338446480),
        ("Validation",7719,.1124238428,.1604767728,.0532989470,.0617214722),
        ("Test",7814,.1376172636,.1830049195,.0716910943,.0789285549),
    ], columns=["Split","Samples","ECM MAE","ECM RMSE","Hybrid MAE","Hybrid RMSE"])
    split = st.selectbox("Evaluation split", perf["Split"], index=2, key="nasa_split")
    row = perf.loc[perf.Split == split].iloc[0]
    fig = go.Figure()
    for model,color in [("ECM",BLUE),("Hybrid",TEAL)]:
        fig.add_bar(name=model,x=["MAE","RMSE"],y=[row[model+" MAE"],row[model+" RMSE"]],marker_color=color)
    fig.update_layout(barmode="group",yaxis_title="Voltage error (V)")
    st.plotly_chart(style_chart(fig),width="stretch",key="nasa_error")
    st.dataframe(perf,hide_index=True,width="stretch")
    st.subheader("Fault-wise anomaly detection")
    df = pd.DataFrame(FAULT_ROWS,columns=["Fault","Model","TP","FP","TN","FN","Delay samples","Delay seconds"])
    df["Precision"] = (df.TP/(df.TP+df.FP)).fillna(0)
    df["Recall"] = (df.TP/(df.TP+df.FN)).fillna(0)
    df["F1"] = (2*df.TP/(2*df.TP+df.FP+df.FN)).fillna(0)
    df["False alarm rate"] = df.FP/(df.FP+df.TN)
    metric = st.selectbox("Fault metric",["F1","Precision","Recall","False alarm rate"],key="nasa_fault_metric")
    fig = px.bar(df,x="Fault",y=metric,color="Model",barmode="group",color_discrete_map={"ECM":BLUE,"Hybrid":TEAL})
    fig.update_yaxes(tickformat=".0%",range=[0,1.05])
    st.plotly_chart(style_chart(fig),width="stretch",key="nasa_fault_comparison")
    st.dataframe(df,hide_index=True,width="stretch")
    st.subheader("Binary confusion matrix")
    c1,c2 = st.columns(2)
    fault = c1.selectbox("Fault scenario",df.Fault.unique(),key="nasa_cm_fault")
    model = c2.selectbox("Detector",["ECM","Hybrid"],index=1,key="nasa_cm_model")
    r = df[(df.Fault==fault)&(df.Model==model)].iloc[0]
    matrix = [[int(r.TN),int(r.FP)],[int(r.FN),int(r.TP)]]
    fig = px.imshow(matrix,x=["Normal","Anomaly"],y=["Normal","Fault"],text_auto=True,aspect="auto",color_continuous_scale="Teal")
    fig.update_layout(xaxis_title="Predicted",yaxis_title="Actual")
    st.plotly_chart(style_chart(fig),width="stretch",key="nasa_cm")
    st.subheader("Reported detection delay")
    fig = px.bar(df.dropna(subset=["Delay seconds"]),x="Fault",y="Delay seconds",color="Model",barmode="group",color_discrete_map={"ECM":BLUE,"Hybrid":TEAL})
    st.plotly_chart(style_chart(fig),width="stretch",key="nasa_delay")
    st.caption("Missing ECM overvoltage delay means no detection. Zero means reported immediate detection. Delay is not early-warning lead time.")
    st.subheader("Threshold calibration")
    st.dataframe(pd.DataFrame({"Detector":["ECM","Hybrid"],"Reported p99 threshold (V)":[.46452903371773235,.1437726083491991]}),hide_index=True,width="stretch")
    st.warning("The 0.10 V warning and 0.035 V persistence threshold (5/10 samples) are provisional Wokwi rules, not part of these dataset metrics. Rare sensor glitches and overvoltage have low precision despite full recall.")
    st.download_button("Download recorded fault metrics",df.to_csv(index=False),"nasa_fault_metrics_snapshot.csv","text/csv",key="nasa_export")


def render_embedded_validation():
    st.subheader("Python vs ESP32 — Recorded Wokwi validation")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Tests passed","10/10")
    c2.metric("Maximum error","14 nV")
    c3.metric("Mean error","3 nV")
    c4.metric("Mean inference time","360.40 µs")
    times=[358,409,387,387,408,387,387,232,247,402]
    fig=go.Figure(go.Bar(x=list(range(1,11)),y=times,marker_color=TEAL))
    fig.update_layout(xaxis_title="Test vector",yaxis_title="Simulated inference time (µs)")
    st.plotly_chart(style_chart(fig),width="stretch",key="embedded_times")
    st.caption("Recorded tolerance: 10 µV. Timing is simulated, not a physical hardware benchmark. Numerical agreement validates model export, not fault detection accuracy.")
    st.subheader("Embedded model interface")
    st.code("[current, temperature, soc, ecm_pred, v_rc]",language="text")
    st.caption("Current is negative during discharge; SOC is a fraction. The ECM uses positive discharge current internally.")
    st.subheader("Dual-path demonstration")
    st.write("Self-discharge injection at step 55: warning at step 59 (5 qualifying samples), anomaly at step 64 (10 qualifying samples). Voltage deficit at detection: 58.5 mV.")
    st.info("Final fitted physics integration, dataset-based persistence calibration and physical battery validation are pending.")
