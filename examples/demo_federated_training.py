"""
Complete demonstration of the federated fraud detection system
"""

import numpy as np
import torch
import logging
import sys
import os
import json
from copy import deepcopy

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.models.fraud_detection_model import FraudDetectionNN
from src.privacy.differential_privacy import DifferentialPrivacy
from src.aggregation.federated_aggregation import FederatedAggregator
from src.security.byzantine_defense import ByzantineDefense
from src.utils.data_utils import generate_synthetic_fraud_data, preprocess_data, create_federated_splits
from src.utils.metrics import compute_metrics, print_metrics, compute_financial_impact

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

LOG_FILE = os.path.join(parent_dir, 'logs', 'simulation_metrics.json')


def simulate_federated_training(
    num_clients: int = 3,
    num_rounds: int = 10,
    local_epochs: int = 5,
    use_dp: bool = True,
    use_byzantine_defense: bool = True
):
    """
    Simulate federated learning training
    
    Args:
        num_clients: Number of participating clients
        num_rounds: Number of federated rounds
        local_epochs: Local training epochs per round
        use_dp: Whether to use differential privacy
        use_byzantine_defense: Whether to use Byzantine defense
    """
    logger.info("="*80)
    logger.info("FEDERATED FRAUD DETECTION SYSTEM - SIMULATION")
    logger.info("="*80)

    # Initialize dashboard log
    if not os.path.exists(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    with open(LOG_FILE, 'w') as f:
        json.dump({"status": "Initializing...", "history": {"accuracy": [], "loss": []}}, f)

    
    # Generate synthetic data
    logger.info("\n[Step 1] Generating synthetic fraud data...")
    X, y = generate_synthetic_fraud_data(n_samples=50000, fraud_ratio=0.02)
    
    # Preprocess
    logger.info("\n[Step 2] Preprocessing data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
        X, y, normalize=True, balance=False
    )
    
    # Create federated splits
    logger.info(f"\n[Step 3] Creating {num_clients} federated client datasets...")
    client_data = create_federated_splits(
        X_train, y_train,
        num_clients=num_clients,
        split_strategy="non_iid",
        alpha=0.5
    )
    
    # Initialize global model
    logger.info("\n[Step 4] Initializing global model...")
    global_model = FraudDetectionNN(
        input_size=30,
        hidden_layers=[128, 64, 32],
        output_size=1
    )
    
    # Initialize privacy mechanism
    privacy = None
    if use_dp:
        logger.info("\n[Step 5] Initializing Differential Privacy (ε=0.5)...")
        privacy = DifferentialPrivacy(epsilon=0.5, delta=1e-5)
    
    # Initialize Byzantine defense
    byzantine_defense = None
    if use_byzantine_defense:
        logger.info("\n[Step 6] Initializing Byzantine Defense (Multi-Krum)...")
        byzantine_defense = ByzantineDefense(method="multi_krum", tolerance=0.2)
    
    # Initialize aggregator
    logger.info("\n[Step 7] Initializing Federated Aggregator...")
    aggregator = FederatedAggregator(strategy="weighted_average")

    history = {"accuracy": [], "loss": []}
    
    # Training simulation
    logger.info(f"\n[Step 8] Starting {num_rounds} rounds of federated training...")
    logger.info("="*80)
    
    for round_num in range(1, num_rounds + 1):
        logger.info(f"\n{'='*80}")
        logger.info(f"Round {round_num}/{num_rounds}")
        logger.info(f"{'='*80}")

        log_data = {
            "status": f"In Progress - Round {round_num}",
            "current_round": round_num,
            "total_rounds": num_rounds,
            "history": history
        }
        with open(LOG_FILE, 'w') as f:
            json.dump(log_data, f)
        
        # Simulate client training
        client_updates = []
        client_weights = []
        
        global_model_weights = deepcopy(list(global_model.parameters()))

        for client_id, (X_client, y_client) in enumerate(client_data):
            logger.info(f"\nClient {client_id} training...")
            
            local_model = deepcopy(global_model)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=0.001)
            criterion = torch.nn.BCELoss()
            
            X_client_tensor = torch.FloatTensor(X_client)
            y_client_tensor = torch.FloatTensor(y_client).view(-1, 1)

            for epoch in range(local_epochs):
                optimizer.zero_grad()
                outputs = local_model(X_client_tensor)
                loss = criterion(outputs, y_client_tensor)
                loss.backward()
                optimizer.step()

            # Calculate model update
            update = [local_param.data - global_param.data for local_param, global_param in zip(local_model.parameters(), global_model_weights)]
            
            # Apply differential privacy if enabled
            if privacy:
                update = privacy.privatize_gradients(update)
            
            client_updates.append(update)
            client_weights.append(len(X_client))
        
        # Normalize weights
        total_weight = sum(client_weights)
        client_weights = [w / total_weight for w in client_weights]
        
        # Apply Byzantine defense if enabled
        if byzantine_defense:
            client_updates, client_weights = byzantine_defense.filter_updates(
                client_updates, client_weights
            )
        
        # Aggregate updates
        logger.info(f"\nAggregating {len(client_updates)} client updates...")
        aggregated = aggregator.aggregate(client_updates, client_weights)
        
        # Update global model
        with torch.no_grad():
            for param, update in zip(global_model.parameters(), aggregated):
                param.add_(update)
        
        # Evaluate global model
        logger.info(f"\nEvaluating global model...")
        metrics = evaluate_model(global_model, X_test, y_test)
        history["accuracy"].append(metrics["accuracy"])
        history["loss"].append(metrics["LogLoss"]) # Assuming LogLoss is part of metrics

    # Final evaluation
    logger.info("\n" + "="*80)
    logger.info("FINAL EVALUATION")
    logger.info("="*80)
    
    metrics = evaluate_model(global_model, X_test, y_test)
    
    # Financial impact
    logger.info("\n[Financial Impact Analysis]")
    financial = compute_financial_impact(metrics, avg_transaction_value=100.0)
    logger.info(f"Prevented Fraud: ${financial['prevented_fraud_amount']:,.2f}")
    logger.info(f"Missed Fraud: ${financial['missed_fraud_amount']:,.2f}")
    logger.info(f"False Alarm Cost: ${financial['false_alarm_cost']:,.2f}")
    logger.info(f"Net Benefit: ${financial['net_benefit']:,.2f}")
    logger.info(f"ROI: {financial['roi']:.2f}x")
    
    # Privacy budget
    privacy_budget_log = {}
    if privacy:
        epsilon_spent, delta = privacy.get_privacy_spent()
        logger.info(f"\n[Privacy Budget]")
        logger.info(f"Epsilon spent: {epsilon_spent:.4f} / {privacy.epsilon:.4f}")
        logger.info(f"Delta: {delta:.2e}")
        logger.info(f"Privacy preserved: {'✓' if epsilon_spent < privacy.epsilon else '✗'}")
        privacy_budget_log = {
            "Epsilon spent": epsilon_spent,
            "Epsilon": privacy.epsilon,
            "Delta": delta,
            "Privacy preserved": '✓' if epsilon_spent < privacy.epsilon else '✗'
        }

    final_log = {
        "status": "Finished",
        "current_round": num_rounds,
        "total_rounds": num_rounds,
        "performance_metrics": metrics,
        "financial_impact": {
            "Prevented Fraud": f"${financial['prevented_fraud_amount']:,.2f}",
            "Net Benefit": f"${financial['net_benefit']:,.2f}",
            "ROI": f"{financial['roi']:.2f}x"
        },
        "privacy_budget": privacy_budget_log,
        "history": history
    }
    with open(LOG_FILE, 'w') as f:
        json.dump(final_log, f)

    
    logger.info("\n" + "="*80)
    logger.info("SIMULATION COMPLETE")
    logger.info("="*80)


def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set"""
    model.eval()
    
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_test)
        y_tensor = torch.FloatTensor(y_test).view(-1, 1)
        predictions = model(X_tensor)
        loss = torch.nn.BCELoss()(predictions, y_tensor).item()
    
    predictions_np = predictions.numpy().flatten()
    
    metrics = compute_metrics(y_test, predictions_np)
    metrics['LogLoss'] = loss
    print_metrics(metrics, "Test Set Evaluation")
    
    return metrics


if __name__ == "__main__":
    # Run simulation
    simulate_federated_training(
        num_clients=3,
        num_rounds=10,
        local_epochs=5,
        use_dp=True,
        use_byzantine_defense=True
    )
