from fastapi import FastAPI
import joblib
import numpy as np

app=FastAPI()

model=joblib.load("anomaly_model.pkl")
scaler=joblib.load("scaler.pkl")

@app.post("/predict")
def predict(
    Global_active_power:float,
    Global_reactive_power:float,
    Voltage:float,
    Global_intensity:float,
    Sub_metering_1:float,
    Sub_metering_2:float,
    Sub_metering_3:float
):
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
    pred=model.predict(X_scaled)

    return {"anomaly":int(pred[0]==-1)}
