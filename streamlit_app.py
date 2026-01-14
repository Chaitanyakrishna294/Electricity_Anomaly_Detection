import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model=joblib.load("anomaly_model.pkl")
scaler=joblib.load("scaler.pkl")

st.set_page_config(page_title="Electricity Anomaly Detection",layout="centered")

st.title("⚡ Electricity Load Anomaly Detection")
st.write("Detect abnormal electricity usage using Machine Learning")

st.divider()

# Input fields
Global_active_power=st.number_input("Global Active Power (kW)",0.0,10.0,step=0.1)
Global_reactive_power=st.number_input("Global Reactive Power (kW)",0.0,5.0,step=0.01)
Voltage=st.number_input("Voltage (V)",200.0,260.0,step=0.1)
Global_intensity=st.number_input("Global Intensity (A)",0.0,40.0,step=0.1)
Sub_metering_1=st.number_input("Sub Metering 1 (Kitchen)",0.0,50.0,step=1.0)
Sub_metering_2=st.number_input("Sub Metering 2 (Laundry)",0.0,50.0,step=1.0)
Sub_metering_3=st.number_input("Sub Metering 3 (Heater/AC)",0.0,50.0,step=1.0)

# Prediction button
if st.button("🔍 Check Anomaly"):
    X=np.array([[ 
        Global_active_power,
        Global_reactive_power,
        Voltage,
        Global_intensity,
        Sub_metering_1,
        Sub_metering_2,
        Sub_metering_3
    ]])

    X_scaled=scaler.transform(X)
    prediction=model.predict(X_scaled)

    if prediction[0]==-1:
        st.error("⚠️ Anomaly Detected!")
    else:
        st.success("✅ Normal Electricity Usage")

st.divider()
st.caption("Model: Isolation Forest | Dataset: UCI Household Power Consumption")
