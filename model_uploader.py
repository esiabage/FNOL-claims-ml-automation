from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
login()

# Push your model files
upload_folder(folder_path="C:/Users/EZENWANYI'S/Downloads/FNOL_project/models", repo_id="esiabage/ultimate_claim_amount_model", repo_type="model")
