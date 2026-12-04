from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

DATASETS = {
    "Healthy Battery": "clean_baseline.csv",
    "Physics-Based Battery Data": "clean_with_ecm.csv",
    "ML Feature Dataset": "clean_with_ecm_features.csv",
    "Clean Fault Reference": "fault_clean.csv",
    "Self Discharge": "fault_self_discharge.csv",
    "Internal Short Circuit": "fault_isc.csv",
    "Sensor Glitch": "fault_sensor_glitch.csv",
    "Overvoltage": "fault_overvoltage.csv"
}


@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


def get_fault_mask(df):

    if "fault_label" not in df.columns:
        return pd.Series(False, index=df.index)

    return (
        pd.to_numeric(
            df["fault_label"], errors="coerce"
        ).fillna(0) > 0
    )


def render_dataset_explorer():

    st.title("Battery Dataset Explorer")

    st.write(
        "Explore recorded battery measurements, "
        "physics-based features and injected fault scenarios."
    )

    st.info(
        "Recorded battery datasets with synthetic "
        "fault injection. This is not live ESP32 telemetry."
    )

    # Dataset selection
    st.subheader("Dataset Configuration")

    selected_dataset = st.selectbox(
        "Select Battery Dataset",
        list(DATASETS.keys())
    )

    path = DATA_DIR / DATASETS[selected_dataset]

    if not path.exists():
        st.error(f"Dataset not found: {path.name}")
        return

    df = load_dataset(path)

    if df.empty:
        st.warning("The selected dataset is empty.")
        return

    required = [
        "battery_id", "cycle", "time",
        "voltage", "current", "temperature"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        st.warning(f"Missing columns: {missing}")
        st.dataframe(df.head(100))
        return

    # Overall dataset statistics
    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Samples", f"{len(df):,}")

    c2.metric(
        "Battery Units",
        df["battery_id"].nunique()
    )

    c3.metric(
        "Battery Cycles",
        len(df[["battery_id", "cycle"]].drop_duplicates())
    )

    c4.metric(
        "Injected Fault Samples",
        f"{get_fault_mask(df).sum():,}"
        if "fault_label" in df.columns
        else "Not labelled"
    )

    st.divider()

    # Battery and cycle filters
    st.subheader("Battery Selection")

    c1, c2 = st.columns(2)

    battery_id = c1.selectbox(
        "Battery ID",
        df["battery_id"].dropna().unique()
    )

    battery_df = df[
        df["battery_id"] == battery_id
    ]

    cycles = sorted(battery_df["cycle"].dropna().unique())
    affected = sorted(battery_df.loc[get_fault_mask(battery_df), "cycle"].dropna().unique())
    if not cycles:
        st.warning("No cycles available.")
        return
    only_faults = st.checkbox("Show only fault-affected cycles", value=bool(affected),
                              disabled=not bool(affected), key=f"filter_{selected_dataset}_{battery_id}")
    options = affected if only_faults and affected else cycles
    default_cycle = affected[-1] if affected else options[0]
    cycle = c2.selectbox("Discharge Cycle", options,
                         index=list(options).index(default_cycle),
                         key=f"cycle_{selected_dataset}_{battery_id}_{only_faults}")
    st.caption(f"Fault-labelled cycles: {len(affected)} / {len(cycles)}")

    filtered = battery_df[
        battery_df["cycle"] == cycle
    ].copy()

    filtered["time"] = pd.to_numeric(
        filtered["time"], errors="coerce"
    )

    filtered = (
        filtered.dropna(subset=["time"])
        .sort_values("time")
        .reset_index(drop=True)
    )

    if filtered.empty:
        st.warning("No valid samples available.")
        return

    fault_mask = get_fault_mask(filtered)
    fault_points = filtered[fault_mask]

    st.subheader("Selected Cycle Fault Summary")
    c1, c2, c3 = st.columns(3)
    labelled = "fault_label" in filtered.columns
    c1.metric("Fault-labelled samples", int(fault_mask.sum()) if labelled else "Unavailable")
    c2.metric("Fault-labelled percentage", f"{100 * fault_mask.mean():.2f}%" if labelled else "Unavailable")
    c3.metric("First labelled fault", f"{fault_points['time'].iloc[0]:.2f} s" if not fault_points.empty else "None labelled")
    # Each contiguous run is separate, including intermittent sensor glitches.
    regions = []
    start = None
    for i, flag in enumerate(fault_mask):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(filtered)-1):
            end = i if flag else i-1
            regions.append((float(filtered.iloc[start]['time']), float(filtered.iloc[end]['time'])))
            start = None

    def shade_faults(chart, row=None):
        kwargs = {} if row is None else dict(row=row, col=1)
        for left, right in regions:
            if left == right:
                chart.add_vline(x=left, line_color="#EF4444", opacity=0.5, **kwargs)
            else:
                chart.add_vrect(x0=left, x1=right, fillcolor="#EF4444", opacity=0.13, line_width=0, **kwargs)
        if regions:
            chart.add_vline(x=regions[0][0], line_color="#EF4444", line_dash="dot", **kwargs)

    # Interactive recorded sample
    st.subheader("Recorded Battery Telemetry")

    if len(filtered) > 1:
        position = st.slider(
            "Select Recorded Sample",
            min_value=0,
            max_value=len(filtered) - 1,
            value=int(fault_points.index[0]) if not fault_points.empty else 0,
            key=f"sample_{selected_dataset}_{battery_id}_{cycle}"
        )
    else:
        position = 0

    sample = filtered.iloc[position]

    st.caption(
        f"Recorded time: {sample['time']:.2f} s"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Cell Voltage",
        f"{sample['voltage']:.3f} V"
    )

    c2.metric(
        "Current",
        f"{sample['current']:.3f} A"
    )

    c3.metric(
        "Temperature",
        f"{sample['temperature']:.2f} °C"
    )

    if "capacity" in filtered.columns:
        c4.metric(
            "Capacity",
            f"{sample['capacity']:.3f} Ah"
        )
    else:
        c4.metric("Capacity", "Unavailable")

    if "fault_label" not in filtered.columns:
        st.info("Fault labels are unavailable.")

    elif fault_mask.iloc[position]:
        st.error(
            "Injected fault present at selected sample."
        )

    else:
        st.success(
            "No injected fault labelled at this sample."
        )

    st.divider()

    # Battery waveform visualization
    st.subheader("Battery Signal Analysis")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Terminal Voltage",
            "Battery Current",
            "Battery Temperature"
        )
    )

    signals = [
        ("voltage", "#2DD4BF", "Voltage (V)"),
        ("current", "#38BDF8", "Current (A)"),
        ("temperature", "#F59E0B", "Temperature (°C)")
    ]

    for row, (column, color, label) in enumerate(
        signals, start=1
    ):

        fig.add_trace(
            go.Scatter(
                x=filtered["time"],
                y=filtered[column],
                mode="lines",
                name=label,
                line=dict(color=color, width=2)
            ),
            row=row,
            col=1
        )

        if not fault_points.empty:

            fig.add_trace(
                go.Scatter(
                    x=fault_points["time"],
                    y=fault_points[column],
                    mode="markers",
                    name="Injected Fault",
                    marker=dict(
                        color="#EF4444",
                        size=5
                    ),
                    showlegend=(row == 1)
                ),
                row=row,
                col=1
            )

        shade_faults(fig, row)

        fig.update_yaxes(
            title_text=label,
            row=row,
            col=1
        )

        fig.add_vline(
            x=float(sample["time"]),
            line_dash="dash",
            line_color="#94A3B8",
            row=row,
            col=1
        )

    fig.update_xaxes(
        title_text="Time (s)",
        row=3,
        col=1
    )

    fig.update_layout(
        height=700,
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#142033",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    st.plotly_chart(fig, width="stretch")

    # Healthy versus faulty comparison
    st.subheader("Healthy vs Selected Battery")

    reference_path = DATA_DIR / "clean_baseline.csv"

    if reference_path.exists():

        reference = load_dataset(reference_path)

        if set(required).issubset(reference.columns):

            reference = reference[
                (reference["battery_id"] == battery_id)
                & (reference["cycle"] == cycle)
            ].copy()

            reference["time"] = pd.to_numeric(
                reference["time"], errors="coerce"
            )

            reference = (
                reference.dropna(subset=["time"])
                .sort_values("time")
            )

            if not reference.empty:

                comparison = go.Figure()

                comparison.add_trace(
                    go.Scatter(
                        x=reference["time"],
                        y=reference["voltage"],
                        name="Healthy Reference",
                        line=dict(
                         color="#22C55E",
                        width=3
)
                    )
                )

                comparison.add_trace(
                    go.Scatter(
                        x=filtered["time"],
                        y=filtered["voltage"],
                        name=selected_dataset,
line=dict(
    color="#F59E0B",
    width=2.5,
    dash="dash"
)
                    )
                )

                shade_faults(comparison)
                comparison.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0B1220",
                    plot_bgcolor="#142033",
                    xaxis_title="Time (s)",
                    yaxis_title="Voltage (V)",
                    height=400
                )

                st.plotly_chart(
                    comparison, width="stretch"
                )

                st.subheader("Voltage Deviation Analysis")
                # Exact timestamp matching; never compare unrelated samples by row position.
                left = reference[["time", "voltage"]].copy()
                right = filtered[["time", "voltage"]].copy()
                for frame in (left, right):
                    frame["voltage"] = pd.to_numeric(frame["voltage"], errors="coerce")
                if left["time"].duplicated().any() or right["time"].duplicated().any():
                    st.warning("Duplicate timestamps: deviation analysis skipped to avoid ambiguous matching.")
                else:
                    matched = left.merge(right, on="time", suffixes=("_healthy", "_selected"), validate="one_to_one").dropna()
                    if matched.empty:
                        st.warning("No matching valid timestamps for deviation analysis.")
                    else:
                        matched["deviation"] = (matched["voltage_healthy"] - matched["voltage_selected"]).abs()
                        d = matched["deviation"]
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Maximum deviation", f"{d.max():.4f} V")
                        m2.metric("Mean absolute deviation", f"{d.mean():.4f} V")
                        m3.metric("RMS deviation", f"{(d.pow(2).mean())**0.5:.4f} V")
                        st.caption(f"Matched valid samples: {len(matched):,} / {len(filtered):,}. Deviation is relative to the healthy reference, not an ML prediction error.")
                        deviation_fig = go.Figure(go.Scatter(x=matched["time"], y=d, mode="lines", name="Absolute voltage deviation", line=dict(color="#F59E0B", width=2)))
                        shade_faults(deviation_fig)
                        deviation_fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1220", plot_bgcolor="#142033", xaxis_title="Time (s)", yaxis_title="Absolute deviation (V)", height=350)
                        st.plotly_chart(deviation_fig, width="stretch")

            else:
                st.info(
                    "No matching healthy reference "
                    "for this battery and cycle."
                )

    # Capacity degradation
    if "capacity" in battery_df.columns:

        st.subheader("Battery Capacity Across Cycles")

        capacity = (
            battery_df.groupby("cycle")["capacity"]
            .median()
            .reset_index()
            .sort_values("cycle")
        )

        capacity_fig = go.Figure(
            go.Scatter(
                x=capacity["cycle"],
                y=capacity["capacity"],
                mode="lines+markers",
                line=dict(
                    color="#A78BFA",
                    width=2
                ),
                name="Capacity"
            )
        )

        capacity_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1220",
            plot_bgcolor="#142033",
            xaxis_title="Cycle Number",
            yaxis_title="Capacity (Ah)",
            height=350
        )

        st.plotly_chart(
            capacity_fig, width="stretch"
        )

    # Dataset preview
    st.subheader("Dataset Preview")

    st.dataframe(
        filtered,
        width="stretch",
        height=350
    )

    st.download_button(
        label="Download Selected Battery Data",
        data=filtered.to_csv(index=False),
        file_name=f"{path.stem}_{battery_id}_cycle_{cycle}.csv",
        mime="text/csv",
        width="stretch"
    )

    with st.expander("Dataset Column Information"):

        st.dataframe(
            pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values
            }),
            width="stretch"
        )