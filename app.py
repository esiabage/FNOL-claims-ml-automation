import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv

# Import your custom modules
import overview
import predictions
import visualization as viz 
import retrain_dashboard
import models

# Load environment variables (for your Groq/OpenAI API key)
load_dotenv()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FNOL Insurance Claims Prediction and Analysis",
    page_icon="🛡️",
    layout="wide"
)

# --- GLOBAL STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- DATA LOADING (Cached for performance) ---
@st.cache_data
def load_global_data():
    file_path = "FNOL_data/claims_policy_merged_and_cleaned_without_winsorization.csv" 
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        # Convert date columns to datetime
        for col in df.columns:
            if 'Date' in col or 'date' in col:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        return df
    else:
        st.error(f"⚠️ Error: '{file_path}' not found in the directory.")
        return None

def main():
    # 1. Load Data
    df = load_global_data()
    
    if df is not None:
        # 2. Sidebar Navigation
        st.sidebar.title(" 🏠 FNOL Claims Dashboard")  
        
        selection = st.sidebar.segmented_control(
            "Navigation",
            ["Overview and Insights", "Data Visualization", "Claim Amount Prediction", "Model Retraining"],
            default="Overview and Insights"
        )
        
        st.sidebar.markdown("---")
        st.sidebar.caption("Powered by Gemini & Groq AI")

        # 3. Route to the correct file
        if selection == "Overview and Insights":
            # This calls the overview.py with the 3 tabs (Analytics, Data, AI)
            overview.customer_overview(df)

        elif selection == "Data Visualization":
            viz.show_visuals(df)  # This calls the function in visualization.py

        elif selection == "Claim Amount Prediction":
            # This calls your predictions.py file
            predictions.FNOL_prediction(df)

        elif selection == "Model Retraining":
            # This calls your retrain_dashboard.py file
            retrain_dashboard.show_retraining_ui()

# Run the app
if __name__ == "__main__":
    main()
