# ⚡ Electricity Anomaly Detection

This project detects abnormal electricity usage using machine learning on real household power consumption data.  
It uses an unsupervised Isolation Forest model and provides an interactive Streamlit web interface for real-time anomaly detection.

---

## 📌 Project Features
- Real-world electricity consumption dataset
- Multivariate anomaly detection
- Unsupervised machine learning (Isolation Forest)
- Interactive Streamlit web application
- Optional FastAPI backend
- Beginner-friendly and interview-ready

---

## 📊 Dataset
**Individual Household Electric Power Consumption**

Source: UCI Machine Learning Repository  
Data recorded at minute-level resolution from a real household.

### Features Used
- Global_active_power
- Global_reactive_power
- Voltage
- Global_intensity
- Sub_metering_1
- Sub_metering_2
- Sub_metering_3

---

## 🧠 Algorithm Used
**Isolation Forest**

- Does not require labeled data
- Efficient for anomaly detection
- Commonly used in real-world monitoring systems

---

## 📂 Project Structure
electricity-anomaly-detection/
│
├── train_model.py # Train the anomaly detection model
├── streamlit_app.py # Streamlit UI
├── app.py # FastAPI API (optional)
├── anomaly_model.pkl # Trained model
├── scaler.pkl # Feature scaler
├── power_consumption.csv # Clean dataset
└── README.md

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies
```bash
pip install pandas scikit-learn matplotlib joblib streamlit fastapi uvicorn numpy
python train_model.py
This step:

Trains the Isolation Forest model

Saves the trained model and scaler

Displays anomaly visualization

3️⃣ Run Streamlit Web App
bash
Copy code
python -m streamlit run streamlit_app.py
Open in browser:

arduino
Copy code
http://localhost:8501
4️⃣ (Optional) Run FastAPI Server
bash
Copy code
python -m uvicorn app:app --reload
API documentation:

arduino
Copy code
http://127.0.0.1:8000/docs
🧪 Example Input (Streamlit / API)
json
Copy code
{
  "Global_active_power": 5.3,
  "Global_reactive_power": 0.42,
  "Voltage": 233.6,
  "Global_intensity": 23,
  "Sub_metering_1": 0,
  "Sub_metering_2": 1,
  "Sub_metering_3": 16
}
📈 Output
🟢 Normal electricity usage

🔴 Anomaly detected for abnormal patterns
