import streamlit as st
import pandas as pd
import numpy as np


def customer_overview(df):
    st.title(" 💡 Customer Claims Overview")
    st.markdown("### A Summary of Insurance Claims Data and Key Metrics")

    # ------------ Top KPIs -----------------
    st.subheader("Key Performance Indicators (KPIs)")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        minimum_claim = df['Ultimate_Claim_Amount'].min()
        st.metric(
            label="Lowest Claim Amount",
            value=f"${minimum_claim:,.2f}"
        )

    with col2:
        maximum_claim = df['Ultimate_Claim_Amount'].max()
        st.metric(
            label="Highest Claim Amount",
            value=f"${maximum_claim:,.2f}"
        )

    with col3:
        minimum_driver_age = df['Driver_Age'].min()
        st.metric(
            label="Youngest Driver Age",
            value=f"{minimum_driver_age:} years"
        )


    with col4:
        maximum_driver_age = df['Driver_Age'].max()
        st.metric(
            label="Oldest Driver Age",
            value=f"{maximum_driver_age:} years"
        )
    st.markdown("""---""")
    # ------------ Claim Type Overview -----------------
    st.subheader("Claim Type Analysis")

    claim_type_analysis = df.groupby("Claim_Type").agg({
        'Estimated_Claim_Amount': ['sum', 'mean', 'count'],
        'Ultimate_Claim_Amount': ['sum', 'mean'],
    }).round(2)

    claim_type_analysis.columns = ['Total_Estimated_Claim', 'Average_Estimated_Claim', 'Claim_Count', 'Total_Ultimate_Claim', 'Average_Ultimate_Claim']
    claim_type_analysis = claim_type_analysis.reset_index()

    #Display in columns
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Claim Type Summary Table")
        st.dataframe(
            claim_type_analysis,
            use_container_width='stretch',
            hide_index=True
            )
        
    with col2:
        st.markdown("#### 🔍 Key Insights")
        highest_claim_type = claim_type_analysis.loc[claim_type_analysis['Total_Ultimate_Claim'].idxmax()]
        lowest_claim_type = claim_type_analysis.loc[claim_type_analysis['Total_Ultimate_Claim'].idxmin()]
        st.markdown(f"- The claim type with the highest total ultimate claim amount is **{highest_claim_type['Claim_Type']}** with a total of **${highest_claim_type['Total_Ultimate_Claim']:,.2f}**.")
        st.markdown(f"- The claim type with the lowest total ultimate claim amount is **{lowest_claim_type['Claim_Type']}** with a total of **${lowest_claim_type['Total_Ultimate_Claim']:,.2f}**." )

        st.info(f"**Highest Cost Type**: {highest_claim_type['Claim_Type']} (${highest_claim_type['Total_Ultimate_Claim']:,.2f})")
        st.warning(f"**Lowest Cost Type**: {lowest_claim_type['Claim_Type']} (${lowest_claim_type['Total_Ultimate_Claim']:,.2f})")

        total_claims = claim_type_analysis['Claim_Count'].sum()
        st.success(f"**Total Number of Claims**: {total_claims:,}")

    st.markdown("""---""")

    # ------------ Traffic and Weather Condition -----------------
    st.subheader("Traffic and Weather Condition Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Traffic Conditions Distribution")
        traffic_condition_counts = df['Traffic_Condition'].value_counts()
        st.dataframe(
            traffic_condition_counts.reset_index().rename(
                columns={'index': 'Traffic_Condition', 'Traffic_Condition': 'Count'}
            ),
            use_container_width='stretch',
            hide_index=True
            )


    with col2:
        st.markdown("#### Weather Conditions Distribution")
        weather_condition_counts = df['Weather_Condition'].value_counts()
        st.dataframe(
            weather_condition_counts.reset_index().rename(
                columns={'index': 'Weather_Condition', 'Weather_Condition': 'Count'}
            ),
            use_container_width='stretch',
            hide_index=True
            )
        

    st.markdown("""---""")
    st.markdown("### Weather Condition impact on Claim Amounts")

    weather_claims = df.groupby("Weather_Condition").agg({
        'Ultimate_Claim_Amount': ['sum', 'mean', 'count'], 
    }).round(2)
    weather_claims.columns = ['Total_Ultimate_Claim', 'Average_Ultimate_Claim', 'Claim_Count']
    weather_claims = weather_claims.reset_index()   
    st.dataframe(
        weather_claims,
        use_container_width='stretch',
        hide_index=True
        )

    st.markdown("""---""")
    st.markdown("### Traffic Condition impact on Claim Amounts")    
    traffic_claims = df.groupby("Traffic_Condition").agg({
        'Ultimate_Claim_Amount': ['sum', 'mean', 'count'], 
    }).round(2)
    traffic_claims.columns = ['Total_Ultimate_Claim', 'Average_Ultimate_Claim', 'Claim_Count']
    traffic_claims = traffic_claims.reset_index()
    st.dataframe(
        traffic_claims,
        use_container_width='stretch',
        hide_index=True
        )

    st.markdown("""---""")