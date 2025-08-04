import streamlit as st
from utility.eda import EDA 
from utility.predictor import Predictor
import pandas as pd

st.set_page_config(page_title="Patient No-Show Predictor", layout="wide")
# Load the data
@st.cache_data
def load_data():
    return pd.read_csv("data/processed_data.csv")

df = load_data()

def main():
    st.title("🏥 Patient No-Show Predictor")
    menu = ["EDA", "Prediction"]
    choice = st.sidebar.selectbox("Navigation", menu)

    if choice == "EDA":
        eda = EDA(df)
        eda.run_all()

    elif choice == "Prediction":
        predictor = Predictor(model_path="models/catboost_model.pkl")
        predictor.render()

if __name__ == "__main__":
    main()
# This is the main entry point for the Streamlit app.