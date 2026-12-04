
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go


def battery_indicator(soc, status="Normal"):

    percentage = max(0, min(100, float(soc) * 100))

    colors = {
        "Normal": "#2dd4bf",
        "Warning": "#fbbf24",
        "Anomaly": "#ef4444"
    }

    color = colors.get(status, "#2dd4bf")

    segments = ""

    for i in range(10):

        fill = max(0, min(100, (percentage - i * 10) * 10))

        segments += f"""
        <div class="segment">
            <div class="segment-fill"
                 style="width:{fill}%;">
            </div>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>

        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            font-family: Arial, sans-serif;
            background: transparent;
            color: #e2e8f0;
        }}

        .panel {{
            background: #142033;
            border: 1px solid #304158;
            border-radius: 18px;
            padding: 25px 20px;
            text-align: center;
        }}

        .heading {{
            font-size: 13px;
            letter-spacing: 3px;
            color: #94a3b8;
            margin-bottom: 22px;
        }}

        .battery {{
            position: relative;
            width: 85%;
            max-width: 550px;
            height: 125px;
            margin: auto;
            border: 3px solid #64748b;
            border-radius: 16px;
            padding: 9px;
            background: #0b1220;
            display: flex;
            gap: 5px;
        }}

        .terminal {{
            position: absolute;
            right: -17px;
            top: 33%;
            width: 13px;
            height: 34%;
            background: #64748b;
            border-radius: 0 5px 5px 0;
        }}

        .segment {{
            flex: 1;
            height: 100%;
            background: #263449;
            border-radius: 5px;
            overflow: hidden;
        }}

        .segment-fill {{
            height: 100%;
            background: linear-gradient(
                180deg, {color}, {color}88
            );
            border-radius: 4px;
        }}

        .percentage {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: #0b1220ee;
            border: 1px solid #475569;
            padding: 10px 22px;
            border-radius: 12px;
            color: white;
            font-size: 36px;
            font-weight: bold;
        }}

        .caption {{
            margin-top: 20px;
            color: #94a3b8;
            font-size: 12px;
            letter-spacing: 2px;
        }}

        .status {{
            display: inline-block;
            margin-top: 15px;
            padding: 9px 22px;
            border-radius: 25px;
            background: {color}18;
            border: 1px solid {color}55;
            color: {color};
            font-size: 14px;
            font-weight: bold;
        }}

    </style>
    </head>

    <body>

        <div class="panel">

            <div class="heading">
                LITHIUM-ION BATTERY
            </div>

            <div class="battery">

                {segments}

                <div class="terminal"></div>

                <div class="percentage">
                    {percentage:.1f}%
                </div>

            </div>

            <div class="caption">
                ESTIMATED STATE OF CHARGE
            </div>

            <div class="status">
                ● {status.upper()}
            </div>

        </div>

    </body>
    </html>
    """

    components.html(html, height=310, scrolling=False)


def gauge(value, title, unit, minimum,
          maximum, color="#2dd4bf"):

    fig = go.Figure(go.Indicator(

        mode="gauge+number",

        value=float(value),

        number={
            "suffix": f" {unit}",
            "valueformat": ".2f",
            "font": {
                "size": 28,
                "color": "#f1f5f9"
            }
        },

        title={
            "text": title,
            "font": {
                "size": 16,
                "color": "#94a3b8"
            }
        },

        gauge={
            "axis": {
                "range": [minimum, maximum],
                "tickcolor": "#94a3b8",
                "tickfont": {"size": 10}
            },

            "bar": {
                "color": color,
                "thickness": 0.3
            },

            "bgcolor": "#263449",
            "borderwidth": 0
        }
    ))

    fig.update_layout(
        height=230,
        paper_bgcolor="#142033",
        plot_bgcolor="#142033",
        font={"color": "#e2e8f0"},
        margin=dict(l=30, r=30, t=55, b=20)
    )

    return fig
