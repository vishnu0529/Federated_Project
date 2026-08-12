import argparse
import time
import pandas as pd
import numpy as np
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score
import flwr as fl

parser = argparse.ArgumentParser()
parser.add_argument("--hospital", type=str, required=True, help="Hospital identifier: a, b, or c")
parser.add_argument("--delay", type=float, default=0.0, help="Simulated network delay in seconds")
args = parser.parse_args()

csv_path = f"data/hospital_{args.hospital.lower()}.csv"
df = pd.read_csv(csv_path)

target_col = "readmitted_30d"
ignore_cols = [target_col, "hosp_id", "hospital_id"]
feature_cols = [col for col in df.columns if col not in ignore_cols]

X = df[feature_cols].values
y = df[target_col].values

model = LogisticRegression(max_iter=1, warm_start=True)
model.classes_ = np.array([0, 1])
model.coef_ = np.zeros((1, X.shape[1]))
model.intercept_ = np.zeros((1,))

class HospitalClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return [model.coef_, model.intercept_]

    def fit(self, parameters, config):
        if args.delay > 0:
            print(f"Hospital {args.hospital.upper()}: Simulating network latency ({args.delay}s delay)...")
            time.sleep(args.delay)
            
        model.coef_ = parameters[0]
        model.intercept_ = parameters[1]
        
        if len(np.unique(y)) > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, y)
        else:
            print(f"Hospital {args.hospital.upper()}: Only 1 class present. Skipping local gradient update.")
            
        print(f"Hospital {args.hospital.upper()} completed local training.")
        return [model.coef_, model.intercept_], len(X), {}

    def evaluate(self, parameters, config):
        model.coef_ = parameters[0]
        model.intercept_ = parameters[1]
        
        preds = model.predict(X)
        proba = model.predict_proba(X)
        
        if proba.shape[1] == 1:
            proba = np.hstack([1 - proba, proba]) if y[0] == 1 else np.hstack([proba, 1 - proba])

        loss = log_loss(y, proba, labels=[0, 1])
        acc = accuracy_score(y, preds)
        
        return float(loss), len(X), {"accuracy": float(acc)}

if __name__ == "__main__":
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=HospitalClient().to_client()
    )
