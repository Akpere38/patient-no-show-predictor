import streamlit as st
import pandas as pd
import joblib
from datetime import datetime, timedelta
import shap
import matplotlib.pyplot as plt
import streamlit.components.v1 as components

class Predictor:
    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)
        # Load the CatBoost DataFrame for reference
        self.catboost_df = pd.read_csv("data/catboost_train.csv")

        # Get unique neighbourhoods
        self.unique_neighbourhoods = sorted(self.catboost_df["Neighbourhood"].unique())

    def render(self):
        st.title("🔍 Patient No-Show Predictor")

        with st.form("prediction_form"):
            st.subheader("Patient Appointment Details")

            gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            age = st.number_input("Age", min_value=0, max_value=120, value=35)
            neighbourhood = st.selectbox("Neighbourhood", self.unique_neighbourhoods)
            scholarship = st.selectbox("Scholarship", [0, 1])
            hipertension = st.selectbox("Hypertension", [0, 1])
            diabetes = st.selectbox("Diabetes", [0, 1])
            alcoholism = st.selectbox("Alcoholism", [0, 1])
            handcap = st.selectbox("Handcap", [0, 1, 2, 3, 4])
            sms_received = st.selectbox("SMS Received", [0, 1])
            scheduled_day = st.date_input("Scheduled Day", value=datetime.today())
            appointment_day = st.date_input("Appointment Day", value=datetime.today() + timedelta(days=1),  # Default to tomorrow
                min_value=datetime.today().date()           # Only allow today or future
            )

            submitted = st.form_submit_button("Predict")

        if submitted:
            input_dict = {
                "Gender": gender,
                "Age": age,
                "Neighbourhood": neighbourhood,
                "Scholarship": scholarship,
                "Hipertension": hipertension,
                "Diabetes": diabetes,
                "Alcoholism": alcoholism,
                "Handcap": handcap,
                "SMS_received": sms_received,
                "ScheduledDay": scheduled_day,
                "AppointmentDay": appointment_day
            }

            processed_input = self.preprocess_input(input_dict)
            prediction = self.predict(processed_input)
            probability = self.predict_proba(processed_input)

            st.markdown("---")
            st.subheader("🧾 Prediction Result")
            st.success(f"Prediction: {'❌ No-Show' if prediction == 1 else '✅ Show-Up'}")
            st.info(f"Probability of No-Show: {probability:.2%}")

            # Confidence Bar
            st.markdown("### 📊 Model Confidence")
            st.progress(probability)  # Simple confidence bar

            st.markdown(f"**Model Confidence:** {probability:.2%}")

            # SHAP Explanation
            st.markdown("### 🔍 SHAP Explanation")
           
            st.image("plots/cat_shap_barplot.png", caption="SHAP Bar Plot: Top Features")

        
            st.image("plots/cat_shap_waterfall_plot.png", caption="SHAP Waterfall: Feature Contributions")




            with st.expander("📈 Compare with Other Models"):
                st.markdown("""
                | Model                | Recall | Precision | F1-score | ROC-AUC |
                |---------------------|--------|-----------|----------|---------|
                | Logistic Regression | 0.48   | 0.29      | 0.36     | 0.585   |
                | XGBoost (Tuned)     | 0.54   | 0.36      | 0.43     | 0.610   |
                | CatBoost (Selected) | 0.57   | 0.41      | 0.48     | 0.630   |
                """)
                st.markdown("""The CatBoost model outperforms the others in terms of recall, precision, F1-score, and ROC-AUC, making it the best choice for predicting patient no-shows.
                        """)

    def preprocess_input(self, input_data: dict) -> pd.DataFrame:
        scheduled_day = pd.to_datetime(input_data["ScheduledDay"])
        appointment_day = pd.to_datetime(input_data["AppointmentDay"])

        features = {
            "Gender": input_data["Gender"],
            "Age": input_data["Age"],
            "Neighbourhood": input_data["Neighbourhood"],
            "Scholarship": input_data["Scholarship"],
            "Hipertension": input_data["Hipertension"],
            "Diabetes": input_data["Diabetes"],
            "Alcoholism": input_data["Alcoholism"],
            "Handcap": input_data["Handcap"],
            "SMS_received": input_data["SMS_received"],
            "ScheduledDayOfWeek": scheduled_day.weekday(),
            "AppointmentDayOfWeek": appointment_day.weekday(),
            "AppointmentHour": appointment_day.hour,
            "DaysWaited": max((appointment_day - scheduled_day).days, 0)
        }

        return pd.DataFrame([features])

    def predict(self, X: pd.DataFrame) -> int:
        return int(self.model.predict(X)[0])

    def predict_proba(self, X: pd.DataFrame) -> float:
        return float(self.model.predict_proba(X)[0][1])
