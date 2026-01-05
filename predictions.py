from models import load_model
import pandas as pd
import numpy as np
import streamlit as st

def FNOL_prediction(df):
    st.title(" 📊 Ultimate Claim Amount Prediction")
    st.markdown("### Predicting Ultimate Claim Amount Based on Customer and Claim Details")

    #Layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Input Customer Claim Details")

        with st.form("prediction_form"):
            col1a, col1b = st.columns(2)

            with col1a:
                claim_type = st.selectbox(
                    "Claim Type", 
                    options=df['Claim_Type'].unique()
                )
                estimated_claim = st.number_input(
                    "Estimated Claim Amount($)", 
                    min_value=0.0, 
                    value=1000.0, 
                    step = 100.0
                )
                traffic_condition = st.selectbox(
                    "Traffic Condition", 
                    options=df['Traffic_Condition'].unique()
                )

                weather_condition = st.selectbox(
                    "Weather Condition", 
                    options=df['Weather_Condition'].unique()
                )

            with col1b:
                vehicle_type = st.selectbox(
                    "Vehicle Type", 
                    options=df['Vehicle_Type'].unique()
                )

                vehicle_year = st.number_input(
                    "Vehicle Year", 
                    min_value=1900, 
                    max_value= 2100, 
                    value=2020
                )

                driver_age = st.number_input(
                    "Driver Age", 
                    min_value=18, 
                    max_value=100, 
                    value=35
                )

                license_age = st.number_input(
                    "License Age (Years)", 
                    min_value=0, 
                    max_value=80, 
                    value=10
                )

            predict_button = st.form_submit_button(
                label="Predict Ultimate Claim Amount",
                use_container_width='stretch'
            )

    with col2:
        st.subheader("Input Summary")   
        st.info(f"""
        **selected paramaters:**
                
        - **Claim Type**: {claim_type}
        - **vehicle Type**: {vehicle_type}
        - **Traffic**: {traffic_condition}
        - **Weather**: {weather_condition}
        - **Driver Age**: {driver_age}
        - **License Age**: {license_age} years
        - **Vehicle Year**: {vehicle_year}
        - **Estimated Claim Amount**: ${estimated_claim:,.2f}
        """)    

    if predict_button:
        st.markdown("---")
        st.subheader("Prediction Results")

        try:
            #load model and feature columns
            model, feature_columns = load_model()

            #raw input data for prediction
            input_data = pd.DataFrame({
                'Claim_Type': [str(claim_type)],
                'Estimated_Claim_Amount': [estimated_claim],
                'Traffic_Condition': [str(traffic_condition)],
                'Weather_Condition': [str(weather_condition)],
                'Vehicle_Type': [str(vehicle_type)],
                'Vehicle_Year': [vehicle_year],
                'Driver_Age': [driver_age],
                'License_Age': [license_age]
            })

            #one-hot encoding for categorical variables
            input_encoded = pd.get_dummies(input_data, drop_first=False)
            
            #Align feature space with training data
            input_encoded = input_encoded.reindex(
                columns=feature_columns, 
                fill_value=0
            )

            with st.spinner("Hold on, making prediction..."):
                prediction = model.predict(input_encoded)
                predicted_amount = np.expm1(prediction[0])
              
            col_result1, col_result2, col_result3 = st.columns(3)

            with col_result1:
                st.metric(
                    "Esimated Claim Amount",
                    f"${estimated_claim:,.2f}"
                )

            with col_result2:
                # Calculate the difference first
                difference = predicted_amount - estimated_claim
        
                st.metric(
                    label="Predicted Ultimate Claim Amount",
                    value=f"${predicted_amount:,.2f}",
                    delta=f"${difference:,.2f}",
                    delta_color="inverse" # Optional: Use 'inverse' if a higher payout is "bad" (red)
                )

            with col_result3:
                variance = (predicted_amount - estimated_claim) / estimated_claim * 100
                st.metric(
                    "Variance",
                    f"{variance:.1f} %"
                )

            st.success("Prediction completed successfully!")

            if predicted_amount > estimated_claim:
                st.warning(
                    "The predicted ultimate claim amount is higher than the estimated claim amount. Further review may be necessary."
                )
            else:
                st.info(
                    "The predicted ultimate claim amount is within or below the estimated claim amount."
                )

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")   
            st.info("Please ensure all input fields are filled out correctly.")

                
                


                  




                
                        
            







