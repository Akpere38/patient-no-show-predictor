# 🏥 Patient No-Show Predictor: Reducing Missed Medical Appointments with ML

A real-world machine learning and data analytics project that predicts whether a patient will show up for their medical appointment. Built using the **Kaggle 'Medical Appointment No-Shows' dataset**, this solution combines exploratory data analysis, multiple classification models, SHAP explainability, and a deployable Streamlit dashboard.

---

## 📌 Project Objectives

- Understand patterns behind patient no-shows.
- Build a predictive model to forecast appointment attendance.
- Interpret predictions using SHAP for transparency.
- Create an interactive web app for healthcare practitioners.

---

## 📊 Exploratory Data Analysis (EDA)

The EDA revealed strong behavioral and scheduling-related trends affecting patient attendance. Key insights:

- **Only ~20%** of the appointments were no-shows.
- **Waiting time** (days between scheduling and appointment) was longer for no-shows.
- **Patients with previous missed appointments** were significantly more likely to no-show again.
- A **radar chart** visualization showed:
  - No-shows were younger on average.
  - More likely to have received a **SMS reminder**, but reminders alone didn’t ensure attendance.
  - Patients with health conditions (e.g. hypertension) were more likely to **attend**.
- **Cramér’s V** was used instead of Pearson correlation to quantify relationships between categorical variables and no-show status.

---

## 🧠 Machine Learning Workflow

### 🔧 Feature Engineering

Final selected features (post encoding and transformation):

- `Gender`, `Age`, `Neighbourhood` (encoded)
- `Scholarship`, `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap`
- `SMS_received`, `ScheduledDayOfWeek`, `AppointmentDayOfWeek`
- `AppointmentHour`, `DaysWaited`, `had_previous_no_show`

### 🧪 Model Benchmarking

Several classification models were trained and compared:

| Model                | ROC-AUC | Accuracy | Comments                          |
|---------------------|---------|----------|-----------------------------------|
| Logistic Regression | Good    | Fast     | Simple and interpretable          |
| Random Forest       | Better  | Strong   | Handles non-linearities well     |
| XGBoost (Tuned)     | Strong  | Best acc.| Slight overfit observed           |
| **CatBoost**        | ⭐ Best  | Balanced | Handles categorical features natively, robust and interpretable |

👉 **Final Model**: `CatBoostClassifier` – chosen for its superior balance of performance and interpretability.

---

## ⚙️ SHAP Explainability

We integrated **SHAP (SHapley Additive Explanations)** to explain:

- **Why a specific patient was predicted to no-show**.
- **Feature importance** across the dataset.
- **Comparison with average patient profiles**.

This enables **trust** in model predictions and allows doctors or schedulers to act on individual insights.

---

## 🖥️ Web Application

The project is deployed as a **Streamlit app**, allowing users to:

- Input new patient appointment data.
- Predict likelihood of a no-show.
- View confidence score and SHAP explanation.
- Explore interactive EDA visuals and segment trends.

🌐 [**Try the App Live**](https://patient-no-show-predictor-akpere38.streamlit.app/)  
🔬 [**Read the Medium Article**](https://medium.com/@akpereraphael/predicting-patient-no-shows-with-catboost-and-streamlit-dashboard-xyz)  
💻 [**View Code on GitHub**](https://github.com/Akpere38/patient-no-show-predictor)

---

## 📦 Tech Stack

- **Python**, **Pandas**, **NumPy**, **Plotly**
- **Scikit-learn**, **CatBoost**, **XGBoost**, **SHAP**
- **Streamlit** for deployment
- **Jupyter Notebook** for development and documentation

---

## 📁 Folder Structure

```bash
├── app.py                   # Streamlit main app
├── predictor.py            # CatBoost predictor logic + SHAP
├── utility/
│   ├── eda.py              # EDA class with all analysis
├── models/
│   ├── catboost_model.cbm  # Trained model
│   ├── catboost_train.csv  # Reference data for SHAP & encodings
├── notebooks/
│   ├── eda.ipynb           # Exploratory analysis
│   ├── modeling.ipynb      # Model training & benchmarking
