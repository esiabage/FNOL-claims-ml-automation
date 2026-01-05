import streamlit as st
import pandas as pd
from models import retrain_model


def show_retraining_ui():
    st.header(" 📊 Retraining Dashboard")
    st.markdown("Upload new claim data to retrain the model.")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")   

    if uploaded_file is not None:
        new_data = pd.read_csv(uploaded_file)
        st.write("New Data Preview:")
        st.dataframe(new_data.head())
        if st.button("Retrain Model"):
            with st.spinner("Retraining the model..."):
                result = retrain_model(new_data)
                st.success("Model retrained successfully!")

                st.write(f"Old RMSE: {result['rmse_old']:.2f}") 
                st.write(f"New RMSE: {result['rmse_new']:.2f}")

                if result.get('improved', False):
                       st.success("✅ Model performance improved! The new model has been promoted.")
                else:
                     st.warning("⚠️ Model did not improve. Keeping the current production model.")


