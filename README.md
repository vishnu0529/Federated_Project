# 🏥 Privacy-Preserving Federated Healthcare Intelligence

A robust horizontal Federated Learning pipeline built using Flower (flwr), Scikit-Learn, and Python to predict 30-day hospital readmissions without centralizing sensitive patient data.

---

## 🚀 Key Features

* Non-IID Edge Case Handling: Resilient strategy handling extreme class imbalances (e.g., Hospital B having only single-class label sets).
* Network Delay Simulation: Tests connection stability under simulated network delays (e.g., 3.5s latency on node C).
* FedAvg Parameter Aggregation: Performs weighted accuracy and loss aggregation across training rounds.
* Model Export & Inference: Saves global model parameters (final_model_weights.pkl) and includes a standalone inference script (predict.py).
* Analytics Visualizations: Plots training loss curves and global accuracy progression (federated_metrics.png).

---

## 📂 Project Architecture

* generate_data.py - Constructs non-IID hospital datasets.
* server.py - Runs the central Flower server with custom parameter extraction and plotting.
* client.py - Hospital client script executing local weight updates.
* predict.py - Reconstructs the global Logistic Regression model for inference.
* federated_metrics.png - Generated plot tracking distributed loss and accuracy.

---

## 💻 Quick Start Guide

1. Setup Virtual Environment
   python3 -m venv .venv
   source .venv/bin/activate
   pip install flwr scikit-learn pandas matplotlib

2. Generate Hospital Datasets
   python3 generate_data.py

3. Launch Federated Training
   Window 1: python3 server.py
   Window 2: python3 client.py --hospital a & python3 client.py --hospital b & python3 client.py --hospital c --delay 3.5 &

4. Run Model Inference
   python3 predict.py
