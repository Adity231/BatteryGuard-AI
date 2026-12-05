import time
import math
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from mqtt_service import get_mqtt_service

TEAL = '#2DD4BF'
BLUE = '#60A5FA'
PURPLE = '#A78BFA'
YELLOW = '#FACC15'
RED = '#EF4444'
ORANGE = '#F97316'
PANEL = '#142033'
BACKGROUND = '#0B1220'


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def format_value(value, decimals=3, unit=''):
    value = number(value)
    return 'N/A' if value is None else f'{value:.{decimals}f}{unit}'


def model_status(value, pending_text):
    return 'Integrated' if value is True else pending_text if value is False else 'Unknown'


def metrics(items, columns=4):
    for start in range(0, len(items), columns):
        for col, (label, value) in zip(st.columns(columns), items[start:start+columns]):
            col.metric(label, value)


def chart(df, traces, ylabel, key, thresholds=(), height=350):
    fig = go.Figure()
    for column, name, color, dash in traces:
        if column not in df or 'time' not in df:
            continue
        values = pd.to_numeric(df[column], errors='coerce')
        if values.notna().any():
            fig.add_trace(go.Scatter(x=df['time'], y=values, name=name,
                mode='lines', connectgaps=False, line=dict(color=color, width=2, dash=dash)))
    for value, label, color in thresholds:
        if value is not None:
            fig.add_hline(y=value, line_dash='dash', line_color=color, annotation_text=label)
    fig.update_layout(template='plotly_dark', height=height,
        xaxis_title='Simulation step (nominal 1 s)', yaxis_title=ylabel,
        paper_bgcolor=PANEL, plot_bgcolor=BACKGROUND, hovermode='x unified',
        margin=dict(l=40,r=25,t=50,b=40), legend=dict(orientation='h',y=1.12,x=0))
    st.plotly_chart(fig, width='stretch', key=key)


def render_live_monitor():
    st.title('Live ESP32 Monitoring')
    st.caption('BatteryGuard AI | Physics-informed Edge AI via MQTT')
    service = get_mqtt_service()
    st.info('Virtual battery demonstration. No physical battery is connected.')
    st.subheader('Remote Fault Injection')
    st.caption('Commands control the shared virtual ESP32. Confirm execution in incoming telemetry.')
    with st.container(border=True):
        cols = st.columns(3)
        for i, (command, name) in enumerate([
            ('0','🟢 Healthy Battery'), ('1','🟡 Self Discharge'),
            ('2','🚨 Internal Short Circuit'), ('3','⚡ Sensor Glitch'),
            ('4','🔴 Overvoltage'), ('R','🔄 Reset ESP32')]):
            if cols[i%3].button(name, key=f'live_cmd_{command}', width='stretch'):
                if service.send_command(command):
                    st.toast(f'Command submitted: {name}', icon='📡')
                else:
                    st.error('Unable to send command. Check MQTT connection.')
    st.divider()

    @st.fragment(run_every=1)
    def live_dashboard():
        connected, last_received, history = service.get_snapshot()
        age = max(0, time.time()-last_received) if last_received and last_received > 0 else None
        online = connected and age is not None and age <= 10
        metrics([('MQTT Broker','Connected' if connected else 'Disconnected'),
                 ('ESP32 Device','Online' if online else 'Offline'),
                 ('Last Packet',format_value(age,1,' s ago'))],3)
        if online:
            st.success('ESP32 ONLINE — Receiving live telemetry')
        elif connected:
            st.warning('MQTT connected — Waiting for fresh telemetry')
        else:
            st.error('MQTT broker disconnected')
        if not history:
            st.info('Start your Wokwi simulation to receive battery telemetry.')
            return
        if not online:
            st.warning('Displaying last received data. Measurements are not live.')
        data = history[-1]
        full_df = pd.DataFrame(history)
        df = full_df.copy()
        # Plot only the latest run to avoid connecting across simulation resets.
        if 'time' in df:
            steps = pd.to_numeric(df['time'], errors='coerce')
            resets = [i for i, flag in enumerate(steps.diff().lt(0)) if flag]
            if resets:
                df = df.iloc[resets[-1]:].copy()
        status = data.get('status','UNKNOWN')
        colors = {'NORMAL':TEAL,'WARNING':YELLOW,'ANOMALY':RED}
        color = colors.get(status,'#94A3B8')
        safe_status = status if status in colors else 'UNKNOWN'
        soc = number(data.get('soc'))
        fill = max(0,min(100,soc)) if soc is not None else 0
        soc_text = format_value(soc,1,'%')
        st.markdown(f'''<div style="background:{PANEL};border:1px solid #334155;border-radius:18px;padding:24px;text-align:center">
        <p style="color:#94a3b8;letter-spacing:3px">LITHIUM-ION BATTERY</p>
        <div style="position:relative;width:85%;max-width:480px;height:100px;border:3px solid #64748b;border-radius:12px;margin:20px auto;padding:6px">
        <div style="width:{fill}%;height:100%;background:{color};border-radius:6px"></div>
        <div style="position:absolute;right:-12px;top:30px;width:10px;height:35px;background:#64748b;border-radius:3px"></div>
        <div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:32px;font-weight:bold;color:white;text-shadow:0 2px 5px black">{soc_text}</div></div>
        <p style="color:{color};font-weight:bold">{safe_status}</p><p style="color:#94a3b8">ESTIMATED STATE OF CHARGE</p></div>''',unsafe_allow_html=True)
        st.subheader('Live Battery Telemetry')
        metrics([(label,format_value(data.get(field),decimals,unit)) for label,field,decimals,unit in [
            ('Cell Voltage','voltage',3,' V'),('Discharge Current','current',2,' A'),
            ('Temperature','temperature',1,' °C'),('State of Charge','soc',2,'%'),
            ('Battery Cycle','cycle',0,''),('Battery Capacity','capacity',3,' Ah'),
            ('Simulation Step','time',0,'')]] + [('Buffered Samples',len(history))])
        st.caption('Cycle and capacity are reported simulation parameters. History is a bounded buffer.')
        st.subheader('Edge AI Integration Status')
        ml_ready = data.get('ml_model_ready')
        physics_ready = data.get('physics_model_ready')
        validated = data.get('hybrid_validated')
        metrics([('Physics Model',model_status(physics_ready,'Preliminary')),
                 ('ML Model',model_status(ml_ready,'Placeholder')),
                 ('Hybrid Validation','Reported validated' if validated is True else 'Pending' if validated is False else 'Unknown'),
                 ('Reported Execution',format_value(data.get('inference_time_us'),0,' µs'))])
        st.caption('Wokwi execution timing is simulated, not a physical ESP32 benchmark.')
        if ml_ready is not True:
            st.warning('Trained ML inference is not confirmed.')
        if physics_ready is not True or validated is not True:
            st.warning('Final fitted physics integration and hybrid validation are pending.')
        st.subheader('Physics-Informed Voltage Prediction')
        ecm = number(data.get('ecm_voltage'))
        if ecm is None:
            ecm = number(data.get('predicted_voltage'))
        correction = number(data.get('ml_correction'))
        hybrid = number(data.get('hybrid_voltage'))
        metrics([('Measured Voltage',format_value(data.get('voltage'),4,' V')),
                 ('ECM Prediction',format_value(ecm,4,' V')),
                 ('ML Correction',format_value(correction,4,' V')),
                 ('Hybrid Prediction',format_value(hybrid,4,' V'))])
        st.latex(r'V_{hybrid}=V_{ECM}+\Delta V_{ML}')
        if all(v is not None for v in (ecm,correction,hybrid)):
            st.code(f'{ecm:.4f} V + ({correction:.4f} V) = {hybrid:.4f} V',language='text')
        st.subheader('Dual-Path Fault Detection Engine')
        dual = data.get('dual_path_enabled') is True
        residual = number(data.get('residual'))
        warning = number(data.get('warning_threshold'))
        fault = number(data.get('fault_threshold'))
        deficit = number(data.get('voltage_deficit'))
        count = number(data.get('persistent_count'))
        pthreshold = number(data.get('persistent_threshold'))
        pwarn = number(data.get('persistent_warning_count'))
        pfault = number(data.get('persistent_fault_count'))
        metrics([('Injected Scenario',str(data.get('fault','Unknown'))),('Detected Status',safe_status),
                 ('Detection Method',str(data.get('detection_method','Not reported')))],3)
        if status == 'ANOMALY':
            st.error('Battery anomaly reported by ESP32.')
        elif status == 'WARNING':
            st.warning('Abnormal battery behavior reported by ESP32.')
        elif status == 'NORMAL':
            st.success('Normal under the current demonstration rules.')
        else:
            st.warning('Unknown battery status.')
        st.caption('Injected scenario is simulation ground truth, not an independently predicted fault class.')
        if not dual:
            st.info('Dual-path telemetry is not confirmed. Check firmware and MQTT field forwarding.')
        left,right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown('**Path 1 — Instantaneous detection**')
                st.latex(r'e=|V_{meas}-V_{hybrid}|')
                metrics([('Absolute Residual',format_value(residual,4,' V')),
                         ('ECM Signed Residual',format_value(data.get('ecm_residual'),4,' V')),
                         ('Warning Threshold',format_value(warning,4,' V')),
                         ('Anomaly Threshold',format_value(fault,9,' V'))],2)
                if residual is not None and warning is not None and fault is not None and 0 < warning < fault and residual >= 0:
                    gmax = max(.4,residual*1.2,fault*1.2)
                    barcolor = RED if residual > fault else YELLOW if residual >= warning else TEAL
                    gauge = go.Figure(go.Indicator(mode='gauge+number',value=residual,
                        number=dict(suffix=' V',valueformat='.4f'),gauge=dict(axis=dict(range=[0,gmax]),
                        bar=dict(color=barcolor),steps=[dict(range=[0,warning],color='#134E4A'),
                        dict(range=[warning,fault],color='#713F12'),dict(range=[fault,gmax],color='#7F1D1D')],
                        threshold=dict(line=dict(color=RED,width=4),value=fault))))
                    gauge.update_layout(template='plotly_dark',height=230,paper_bgcolor=PANEL,margin=dict(l=25,r=25,t=25,b=15))
                    st.plotly_chart(gauge,width='stretch',key='live_residual_gauge')
                    st.caption('Anomaly threshold exceeded' if residual > fault else 'Instantaneous warning threshold reached' if residual >= warning else 'Instantaneous thresholds not reached')
                else:
                    st.info('Waiting for valid instantaneous threshold telemetry.')
        with right:
            with st.container(border=True):
                st.markdown('**Path 2 — Persistent voltage deficit**')
                st.latex(r'd=V_{hybrid}-V_{meas}')
                metrics([('Voltage Deficit',format_value(deficit,4,' V')),
                         ('Deficit Threshold',format_value(pthreshold,4,' V')),
                         ('Warning Samples',format_value(pwarn,0)),('Anomaly Samples',format_value(pfault,0))],2)
                if dual and all(v is not None for v in (count,pwarn,pfault,pthreshold)) and 0 < pwarn <= pfault and count >= 0:
                    st.progress(max(0.,min(1.,count/pfault)),text=f'Consecutive qualifying samples: {count:.0f}/{pfault:.0f}')
                    if count >= pfault:
                        st.error('Persistent anomaly threshold reached')
                    elif count >= pwarn:
                        st.warning('Persistent warning threshold reached')
                    else:
                        st.info('Accumulating evidence' if count > 0 else 'No persistent deficit')
                else:
                    st.info('Waiting for persistence telemetry.')
                st.caption('Counter advances only while signed deficit exceeds the reported threshold.')
        st.caption('Warning and persistence thresholds are provisional demo settings. The instantaneous anomaly threshold comes from the trained model calibration when the latest firmware is used; integrated hybrid performance is not yet validated.')
        st.subheader('Real-Time ML Feature Extraction')
        expected = ['current','temperature','soc','ecm_pred','v_rc']
        schema = data.get('feature_schema')
        vector = data.get('ml_features')
        if schema == ','.join(expected) and number(data.get('ml_feature_count')) == 5 and isinstance(vector,(list,tuple)) and len(vector)==5:
            units = ['A','°C','fraction','V','V']
            labels = ['Raw Current','Temperature','SOC Fraction','ECM Prediction','RC Voltage']
            metrics([(label,format_value(value,6,' '+unit)) for label,value,unit in zip(labels,vector,units)],5)
            st.dataframe(pd.DataFrame({'Index':range(5),'Feature':expected,'Value':vector,'Unit':units}),width='stretch',hide_index=True)
            st.code('['+', '.join(format_value(v,6) for v in vector)+']',language='text')
            st.caption('Exact transmitted feature order. Negative raw current denotes discharge; SOC is a fraction, not percent.')
        else:
            st.warning('Five-feature vector not confirmed in incoming telemetry. No inferred vector is presented as actual model input.')
        st.subheader('Live Voltage Monitoring')
        if 'ecm_voltage' not in df and 'predicted_voltage' in df:
            df['ecm_voltage'] = df['predicted_voltage']
        chart(df,[('voltage','Measured Voltage',TEAL,'solid'),('ecm_voltage','ECM Prediction',BLUE,'dash'),('hybrid_voltage','Hybrid Prediction',PURPLE,'dot')],'Voltage (V)','live_voltage_chart',height=400)
        st.subheader('Instantaneous Anomaly Detection History')
        if 'ecm_residual' in df:
            df['absolute_ecm_residual'] = pd.to_numeric(df['ecm_residual'],errors='coerce').abs()
        chart(df,[('residual','Absolute Hybrid Residual',TEAL,'solid'),('absolute_ecm_residual','Absolute ECM Residual',BLUE,'dot')],'Residual (V)','live_residual_chart',[(warning,'Warning',YELLOW),(fault,'Anomaly',RED)],400)
        st.subheader('Persistent Detection History')
        left,right = st.columns(2)
        with left:
            chart(df,[('voltage_deficit','Signed Voltage Deficit',TEAL,'solid')],'Deficit (V)','live_deficit',[(pthreshold,'Deficit Threshold',YELLOW)])
        with right:
            chart(df,[('persistent_count','Consecutive Samples',PURPLE,'solid')],'Samples','live_persistence',[(pwarn,'Warning',YELLOW),(pfault,'Anomaly',RED)])
        st.caption('Threshold lines show latest received settings. Charts show the latest simulation run.')
        st.subheader('ML Correction Trend')
        chart(df,[('ml_correction','ML Voltage Correction',PURPLE,'solid')],'Correction (V)','live_ml_correction',height=300)
        left,right = st.columns(2)
        with left:
            st.subheader('Temperature Trends')
            chart(df,[('temperature','Instantaneous',ORANGE,'solid'),('temp_roll_mean','Rolling Mean (diagnostic)',TEAL,'dash')],'Temperature (°C)','live_temperature',height=320)
        with right:
            st.subheader('Current Trends')
            chart(df,[('raw_current','Raw Current',BLUE,'solid'),('current_roll_mean','Rolling Mean (diagnostic)',PURPLE,'dash')],'Current (A)','live_current',height=320)
        st.caption('Rolling means, cycle and capacity are legacy diagnostic telemetry, not inputs to the current five-feature model.')
        left,right = st.columns(2)
        with left:
            st.subheader('SOC Trend')
            chart(df,[('soc','State of Charge',TEAL,'solid')],'SOC (%)','live_soc',height=320)
        with right:
            st.subheader('Model Execution Time')
            chart(df,[('inference_time_us','Reported Execution Time',PURPLE,'solid')],'Execution Time (µs)','live_execution_time',height=320)
        with st.expander('Raw ESP32 Telemetry'):
            st.dataframe(full_df.tail(20),width='stretch',hide_index=True)
            st.json(data)
        st.download_button('Download Telemetry CSV',data=full_df.to_csv(index=False).encode('utf-8'),file_name='batteryguard_live_telemetry.csv',mime='text/csv',width='stretch',key='download_live_telemetry')
    live_dashboard()
