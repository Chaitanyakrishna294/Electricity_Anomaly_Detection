import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

# Load data
df=pd.read_csv("power_consumption.csv")

# Datetime
df["datetime"]=pd.to_datetime(df["Date"]+" "+df["Time"])

# Convert all numeric columns
cols=[
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

for c in cols:
    df[c]=pd.to_numeric(df[c],errors="coerce")

df=df.dropna()

# Feature matrix
X=df[cols]

# Scale features
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

# Train Isolation Forest
model=IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=42
)

df["anomaly"]=model.fit_predict(X_scaled)
df["anomaly"]=df["anomaly"].map({1:0,-1:1})

# Save model and scaler
joblib.dump(model,"anomaly_model.pkl")
joblib.dump(scaler,"scaler.pkl")

# Visualization (still on active power)
plt.figure(figsize=(12,5))
plt.plot(df["datetime"],df["Global_active_power"])
plt.scatter(
    df[df["anomaly"]==1]["datetime"],
    df[df["anomaly"]==1]["Global_active_power"],
    color="red"
)
plt.show()
