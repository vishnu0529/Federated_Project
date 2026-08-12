import flwr as fl
import numpy as np
import pickle
import matplotlib.pyplot as plt
from typing import List, Tuple
from flwr.common import Metrics

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    accuracies = [num_samples * m["accuracy"] for num_samples, m in metrics]
    examples = [num_samples for num_samples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}

class CustomFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round: int, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is not None:
            self.latest_weights = fl.common.parameters_to_ndarrays(aggregated_parameters)
        return aggregated_parameters, aggregated_metrics

if __name__ == "__main__":
    strategy = CustomFedAvg(
        min_fit_clients=3,
        min_available_clients=3,
        min_evaluate_clients=3,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    print("Starting Federated Server on port 8080...")
    history = fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )

    # 1. Save Aggregated Weights using Pickle
    if hasattr(strategy, 'latest_weights'):
        with open("final_model_weights.pkl", "wb") as f:
            pickle.dump(strategy.latest_weights, f)
        print("\n[SUCCESS] Final aggregated weights saved to 'final_model_weights.pkl'")

    # 2. Generate and Save Performance Plot
    rounds = list(range(1, len(history.losses_distributed) + 1))
    losses = [loss for _, loss in history.losses_distributed]
    accuracies = [acc for _, acc in history.metrics_distributed.get("accuracy", [])]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = 'tab:red'
    ax1.set_xlabel('Federated Round')
    ax1.set_ylabel('Distributed Loss', color=color)
    ax1.plot(rounds, losses, color=color, marker='o', linewidth=2, label='Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    if accuracies:
        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel('Global Accuracy', color=color)
        ax2.plot(rounds, accuracies, color=color, marker='s', linewidth=2, label='Accuracy')
        ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Federated Model Training Performance Across Rounds')
    fig.tight_layout()
    plt.savefig('federated_metrics.png')
    print("[SUCCESS] Training performance plot saved to 'federated_metrics.png'")
