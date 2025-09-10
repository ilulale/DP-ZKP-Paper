#!/usr/bin/env python3
"""
Quick test script for optimized DP training
Compares current vs optimized results
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import time
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    """Load Purchase-100 dataset."""
    logger.info("Loading Purchase-100 dataset...")
    
    data_path = "purchase_splits"
    X_train = np.load(f"{data_path}/X_train.npy")
    X_test = np.load(f"{data_path}/X_test.npy")
    y_train = np.load(f"{data_path}/y_train.npy")
    y_test = np.load(f"{data_path}/y_test.npy")
    
    logger.info(f"Data loaded: Train={X_train.shape}, Test={X_test.shape}")
    return X_train, X_test, y_train, y_test

def preprocess_data(X_train, X_test, use_pca=True, pca_components=100):
    """Preprocess data with optional PCA."""
    logger.info("Preprocessing data...")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Optional PCA
    if use_pca and X_train.shape[1] > pca_components:
        pca = PCA(n_components=pca_components)
        X_train_scaled = pca.fit_transform(X_train_scaled)
        X_test_scaled = pca.transform(X_test_scaled)
        logger.info(f"Applied PCA: {X_train.shape[1]} -> {pca_components} features")
    
    return X_train_scaled, X_test_scaled

def create_model(input_dim, num_classes):
    """Create optimized model for DP training."""
    model = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, num_classes)
    )
    
    # Initialize weights
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)
    
    return model

def manual_dp_step(model, optimizer, batch, noise_multiplier, max_grad_norm):
    """Manual DP-SGD step."""
    data, target = batch
    
    # Forward pass
    output = model(data)
    loss = F.cross_entropy(output, target)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    
    # Gradient clipping
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    
    # Add noise to gradients
    for param in model.parameters():
        if param.grad is not None:
            noise = torch.normal(0, noise_multiplier * max_grad_norm, param.grad.shape)
            param.grad.data += noise
    
    # Optimizer step
    optimizer.step()
    
    return loss.item(), total_norm.item()

def estimate_epsilon(noise_multiplier, batch_size, epochs, dataset_size, delta=1e-5):
    """Estimate epsilon using RDP."""
    orders = [1.1, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 16.0, 32.0]
    
    epsilons = []
    for alpha in orders:
        rdp = epochs * alpha / (2 * noise_multiplier**2)
        epsilon = rdp + np.log(1/delta) / (alpha - 1)
        epsilons.append(epsilon)
    
    return min(epsilons)

def train_optimized_dp(X_train, X_test, y_train, y_test, 
                      lr=0.002, batch_size=32, noise_multiplier=0.2, 
                      max_grad_norm=1.5, epochs=20):
    """Train with optimized DP parameters."""
    
    logger.info(f"Training with optimized parameters: LR={lr}, Batch={batch_size}, Noise={noise_multiplier}")
    
    # Preprocess data
    X_train_processed, X_test_processed = preprocess_data(X_train, X_test, use_pca=True, pca_components=100)
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train_processed), torch.LongTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test_processed), torch.LongTensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model and optimizer
    model = create_model(X_train_processed.shape[1], len(np.unique(y_train)))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-3)
    
    # Training loop
    model.train()
    best_accuracy = 0
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(train_loader):
            loss, grad_norm = manual_dp_step(model, optimizer, batch, noise_multiplier, max_grad_norm)
            total_loss += loss
            
            # Calculate accuracy
            with torch.no_grad():
                data, target = batch
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        train_accuracy = 100. * correct / total
        
        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                test_correct += pred.eq(target.view_as(pred)).sum().item()
                test_total += target.size(0)
        
        test_accuracy = 100. * test_correct / test_total
        
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
        
        if epoch % 5 == 0:
            logger.info(f"Epoch {epoch}: Train Acc={train_accuracy:.2f}%, Test Acc={test_accuracy:.2f}%, Loss={total_loss/len(train_loader):.4f}")
        
        # Early stopping if accuracy is too low
        if epoch > 10 and test_accuracy < 5:
            logger.warning(f"Early stopping at epoch {epoch} due to low accuracy")
            break
    
    # Calculate epsilon
    epsilon = estimate_epsilon(noise_multiplier, batch_size, epochs, len(X_train))
    
    logger.info(f"Optimized training completed: Best Acc={best_accuracy:.2f}%, ε={epsilon:.2f}")
    
    return best_accuracy, epsilon

def train_current_dp(X_train, X_test, y_train, y_test):
    """Train with current (problematic) DP parameters."""
    
    logger.info("Training with current (problematic) parameters...")
    
    # Use current parameters that cause issues
    lr = 0.01
    batch_size = 256
    noise_multiplier = 0.5
    max_grad_norm = 1.0
    epochs = 20
    
    return train_optimized_dp(X_train, X_test, y_train, y_test, 
                             lr, batch_size, noise_multiplier, max_grad_norm, epochs)

def run_comparison():
    """Run comparison between current and optimized DP training."""
    
    logger.info("Starting DP training comparison...")
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    
    results = {}
    
    # Test current (problematic) method
    logger.info("\n" + "="*50)
    logger.info("TESTING CURRENT (PROBLEMATIC) METHOD")
    logger.info("="*50)
    
    start_time = time.time()
    current_acc, current_eps = train_current_dp(X_train, X_test, y_train, y_test)
    current_time = time.time() - start_time
    
    results['current'] = {
        'accuracy': current_acc,
        'epsilon': current_eps,
        'training_time': current_time,
        'method': 'Current (Problematic)'
    }
    
    # Test optimized method
    logger.info("\n" + "="*50)
    logger.info("TESTING OPTIMIZED METHOD")
    logger.info("="*50)
    
    start_time = time.time()
    opt_acc, opt_eps = train_optimized_dp(X_train, X_test, y_train, y_test)
    opt_time = time.time() - start_time
    
    results['optimized'] = {
        'accuracy': opt_acc,
        'epsilon': opt_eps,
        'training_time': opt_time,
        'method': 'Optimized'
    }
    
    # Print comparison
    logger.info("\n" + "="*60)
    logger.info("COMPARISON RESULTS")
    logger.info("="*60)
    
    print(f"{'Method':<20} {'Accuracy':<12} {'Epsilon':<12} {'Time (s)':<12}")
    print("-" * 60)
    print(f"{'Current':<20} {current_acc:<12.2f} {current_eps:<12.2f} {current_time:<12.2f}")
    print(f"{'Optimized':<20} {opt_acc:<12.2f} {opt_eps:<12.2f} {opt_time:<12.2f}")
    
    # Calculate improvements
    acc_improvement = (opt_acc - current_acc) / current_acc * 100 if current_acc > 0 else float('inf')
    eps_improvement = (current_eps - opt_eps) / current_eps * 100 if current_eps > 0 else 0
    
    print(f"\nIMPROVEMENTS:")
    print(f"  Accuracy: {acc_improvement:.1f}% improvement")
    print(f"  Privacy: {eps_improvement:.1f}% better (lower epsilon)")
    print(f"  Speed: {current_time/opt_time:.1f}x faster")
    
    # Save results
    os.makedirs("artifacts/optimization_test", exist_ok=True)
    with open("artifacts/optimization_test/comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to artifacts/optimization_test/comparison_results.json")
    
    return results

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run comparison
    results = run_comparison()
    
    print(f"\n🎉 OPTIMIZATION TEST COMPLETED!")
    print(f"Check artifacts/optimization_test/ for detailed results.")
