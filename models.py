import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor  
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
import os
from huggingface_hub import hf_hub_download


# Define model and feature path - using / for cross-platform compatibility
MODEL_PATH = os.path.join("models", "best_model.pkl")
FEATURES_PATH = os.path.join("models", "feature_columns.pkl")

# Ensure models directory exists
if not os.path.exists("models"):
    os.makedirs("models")

FEATURES = [
    'Claim_Type', 'Estimated_Claim_Amount',
    'Traffic_Condition', 'Weather_Condition', 'Vehicle_Type', 'Vehicle_Year', 
    'Driver_Age', 'License Age', 'FNOL_Delay', 'Settlement_Days'
]

TARGET = 'Ultimate_Claim_Amount'

#def load_model():
#    """Load the model and feature columns from disk."""
#   if not os.path.exists(MODEL_PATH):
#       return None, None
    
#    with open(MODEL_PATH, 'rb') as f:
#        # FIXED: joblib.load(f) instead of joblib.load(MODEL_PATH)
#        model = joblib.load(f)
#    with open(FEATURES_PATH, 'rb') as f:
#        feature_columns = joblib.load(f)
#    return model, feature_columns

REPO_ID = "esiabage/ultimate_claim_amount_model"
MODEL_FILENAME = "best_model.pkl"
FEATURES_FILENAME = "feature_columns.pkl"

def load_model():
    #download the model and feature columns from Hugging Face
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )
    features_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FEATURES_FILENAME
    )

    #load artifacts
    model = joblib.load(model_path)
    feature_columns = joblib.load(features_path)

    return model, feature_columns
    

def save_model(model, feature_columns, versioned=False):
    """Save the trained model and feature columns to disk."""
    # FIXED: Added 'versioned' to function arguments
    if versioned:
        version = 1
        while os.path.exists(f"models/best_model_v{version}.pkl"):
            version += 1
        model_path = f"models/best_model_v{version}.pkl"    
        features_path = f"models/feature_columns_v{version}.pkl"
    else:
        model_path = MODEL_PATH
        features_path = FEATURES_PATH   
        
    joblib.dump(model, model_path)
    joblib.dump(feature_columns, features_path) 

def winsorize(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[column] = df[column].clip(lower_bound, upper_bound)
    return df

def retrain_model(new_data):
    """Retrain the model with new data and save the updated model."""
    new_data = new_data.copy()

    # Feature Engineering
    new_data["Driver_Age"] = (pd.to_datetime(new_data["Accident_Date"]) - pd.to_datetime(new_data["Date_of_Birth"])).dt.days // 365
    new_data["License_Age"] = (pd.to_datetime(new_data["Accident_Date"]) - pd.to_datetime(new_data["Full_License_Issue_Date"])).dt.days // 365 
    new_data["FNOL_Delay"] = (pd.to_datetime(new_data["FNOL_Date"]) - pd.to_datetime(new_data["Accident_Date"])).dt.days
    new_data["Settlement_Days"] = (pd.to_datetime(new_data["Settlement_Date"]) - pd.to_datetime(new_data["FNOL_Date"])).dt.days
    
    outlier_columns = ['Estimated_Claim_Amount', 'Ultimate_Claim_Amount', 'FNOL_Delay', 'Settlement_Days']
    for col in outlier_columns:
        new_data = winsorize(new_data, col)
    
    new_data['Ultimate_Claim_Amount'] = np.log1p(new_data['Ultimate_Claim_Amount'])

    features = ['Claim_Type', 'Estimated_Claim_Amount', 'Traffic_Condition', 'Weather_Condition', 'Vehicle_Type', 'Vehicle_Year', 'Driver_Age', 'License_Age']
    target = "Ultimate_Claim_Amount"

    categorical_features = ['Claim_Type', 'Traffic_Condition', 'Weather_Condition', 'Vehicle_Type']

    # FIXED: Added missing comma between drop_first=False and dtype=int
    new_data = pd.get_dummies(
        new_data, 
        columns=categorical_features, 
        drop_first=False,
        dtype=int
    )

    prod_model, feature_columns = load_model()
    
    if prod_model is None:
        # If no model exists, train the first one
        X = new_data.drop(columns=[target])
        y = new_data[target]
        new_model = RandomForestRegressor(n_estimators=100, random_state=42)
        new_model.fit(X, y)
        save_model(new_model, X.columns.tolist())
        return {'rmse_old': 0, 'rmse_new': 0, 'promoted': True}

    expected_cols = feature_columns
    new_data = new_data.reindex(columns=expected_cols + [target], fill_value=0)

    X = new_data.drop(columns=[target])
    y = new_data[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

    y_pred_prod = prod_model.predict(X_test)
    rmse_prod = root_mean_squared_error(y_test, y_pred_prod)

    new_model = RandomForestRegressor(**prod_model.get_params())
    new_model.fit(X_train, y_train)

    y_pred_new = new_model.predict(X_test)
    rmse_new = root_mean_squared_error(y_test, y_pred_new)

    promoted = False
    improved = rmse_new < rmse_prod
    if improved:
        save_model(new_model, X.columns.tolist())
        promoted = True

    return {'rmse_old': rmse_prod, 'rmse_new': rmse_new, 'Improved': improved, 'promoted': promoted}