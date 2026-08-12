import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Load saved aggregated model weights
with open("final_model_weights.pkl", "rb") as f:
    coef, intercept = pickle.load(f)

# 2. Reconstruct Logistic Regression model
model = LogisticRegression()
model.classes_ = np.array([0, 1])
model.coef_ = coef
model.intercept_ = intercept

# 3. Load sample patient features from Hospital A
df = pd.read_csv("data/hospital_a.csv")
target_col = "readmitted_30d"
ignore_cols = [target_col, "hosp_id", "hospital_id"]
feature_cols = [col for col in df.columns if col not in ignore_cols]

sample_patients = df[feature_cols].iloc[:5].values

# 4. Generate Predictions & Probabilities
predictions = model.predict(sample_patients)
probabilities = model.predict_proba(sample_patients)[:, 1]

print("--- Inference Results (First 5 Patients) ---")
for i, (pred, prob) in enumerate(zip(predictions, probabilities), 1):
    print(f"Patient {i}: Readmission Risk = {prob * 100:.2f}% | Predicted Class = {pred}")
