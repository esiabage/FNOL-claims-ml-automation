import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import numpy as np

def show_visuals(df):
    st.title("📊 Claims Data Explorer")
    st.markdown("Use the options below to explore trends and distributions.")

    # --- 1. NAVIGATION ---
    view_option = st.selectbox(
        "Choose a View:",
        ["Target Variable", "Categorical Variables", "Environmental Impact", 
         "Seasonal Trends", "Numerical Variables Distribution", "Heat Map"]
    )

    st.divider()

    # Pre-processing for Seasonal Trends
    df['Accident_Date'] = pd.to_datetime(df['Accident_Date'])
    df['Accident_YearMonth'] = df['Accident_Date'].dt.strftime('%Y-%m')

    # Global Plot Settings - Controlling  charts
    plt.rcParams.update({'figure.max_open_warning': 0}) 
    fig, ax = plt.subplots(figsize=(8, 5))

    # --- 2. INTERACTIVE LOGIC ---

    if view_option == "Target Variable":
        st.subheader("Distribution of Ultimate Claim Amount")
        
        # Using columns to center the chart and stop it from stretching too wide
        c1, padding = st.columns([3, 1])
        with c1:
            sns.histplot(df['Ultimate_Claim_Amount'], bins=30, kde=True, color='#5DADE2', ax=ax)
            ax.set_title("Financial Payout Distribution")
            st.pyplot(fig)
        
        # Displaying the "Real" Max to verify fix
        st.info(f"💡 Statistics: Min: ${df['Ultimate_Claim_Amount'].min():,.2f} | Max: ${df['Ultimate_Claim_Amount'].max():,.2f}")

    elif view_option == "Categorical Variables":
        cat_choice = st.radio("Group By:", ["Claim Type", "Vehicle Type"], horizontal=True)
        
        if cat_choice == "Claim Type":
            claim_counts = df['Claim_Type'].value_counts()
            sns.barplot(x=claim_counts.index, y=claim_counts.values, hue=claim_counts.index, 
                        palette='viridis', legend=False, ax=ax)
            ax.set_title("Frequency of Claims by Type")
        else:
            avg_claims = df.groupby('Vehicle_Type')['Ultimate_Claim_Amount'].mean().reset_index()
            sns.barplot(x='Vehicle_Type', y='Ultimate_Claim_Amount', data=avg_claims, 
                        hue='Vehicle_Type', palette='magma', legend=False, ax=ax)
            ax.set_title("Average Financial Severity by Vehicle")
        
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif view_option == "Environmental Impact":
        col1, col2 = st.columns(2)
        with col1:
            env_choice = st.radio("Select Condition:", ["Weather", "Traffic"], horizontal=True)
        with col2:
            metric_choice = st.radio("Select Metric:", ["Frequency (Count)", "Average Cost ($)"], horizontal=True)
        
        target_col = 'Weather_Condition' if env_choice == "Weather" else 'Traffic_Condition'
        
        if metric_choice == "Frequency (Count)":
            sns.countplot(x=target_col, data=df, hue=target_col, palette='viridis', ax=ax, legend=False)
            ax.set_ylabel("Total Claims")
        else:
            sns.barplot(x=target_col, y='Ultimate_Claim_Amount', data=df, hue=target_col, 
                        palette='magma', ax=ax, legend=False)
            ax.set_ylabel("Average Payout ($)")

        ax.set_title(f"{env_choice} Impact Analysis")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif view_option == "Seasonal Trends":
        st.subheader("Claims Over Time")
        monthly_claims = df.groupby('Accident_YearMonth').size()
        
        # Line Plot with better aesthetics
        ax.plot(monthly_claims.index.astype(str), monthly_claims.values, marker='o', 
                linestyle='-', linewidth=2, color='#2ECC71')
        plt.xticks(rotation=60)
        ax.set_title("Monthly Accident Trends")
        ax.grid(True, linestyle='--', alpha=0.6)
        st.pyplot(fig)

    elif view_option == "Numerical Variables Distribution":
        num_var = st.selectbox(
            "Select Variable:", 
            ['Estimated_Claim_Amount', 'Driver_Age', 'License_Age', 'FNOL_Delay', 'Settlement_Days']
        )
        sns.histplot(df[num_var], bins=30, kde=True, color='salmon', ax=ax)
        ax.set_title(f"Distribution of {num_var.replace('_', ' ')}")
        st.pyplot(fig)

    elif view_option == "Heat Map":
        st.subheader("Feature Correlation Matrix")
        # Ensure only numeric data is used for correlation
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='RdYlGn', square=True, ax=ax)
        st.pyplot(fig)

    plt.close(fig) # Prevent memory leaks