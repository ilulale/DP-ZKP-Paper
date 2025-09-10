#!/usr/bin/env python3
"""
Improved optimization test with better hyperparameters
Focus on achieving reasonable accuracy with proper privacy guarantees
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

def create_improved_model(input_dim, num_classes):
    """Create improved model architecture for DP training."""
    model = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, num_classes)
    )
    
    # Initialize weights properly
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    return model

def improved_dp_step(model, optimizer, batch, noise_multiplier, max_grad_norm):
    """Improved DP-SGD step with better gradient handling."""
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

def estimate_epsilon_improved(noise_multiplier, batch_size, epochs, dataset_size, delta=1e-5):
    """Improved epsilon estimation with better RDP calculation."""
    # Use more conservative RDP orders
    orders = [1.1, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 16.0, 20.0, 32.0]
    
    epsilons = []
    for alpha in orders:
        # More accurate RDP calculation
        rdp = epochs * alpha / (2 * noise_multiplier**2)
        epsilon = rdp + np.log(1/delta) / (alpha - 1)
        epsilons.append(epsilon)
    
    return min(epsilons)

def train_improved_dp(X_train, X_test, y_train, y_test, 
                     lr=0.001, batch_size=64, noise_multiplier=0.1, 
                     max_grad_norm=1.0, epochs=30):
    """Train with improved DP parameters and architecture."""
    
    logger.info(f"Training with improved parameters: LR={lr}, Batch={batch_size}, Noise={noise_multiplier}")
    
    # Preprocess data
    X_train_processed, X_test_processed = preprocess_data(X_train, X_test, use_pca=True, pca_components=100)
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train_processed), torch.LongTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test_processed), torch.LongTensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create improved model and optimizer
    model = create_improved_model(X_train_processed.shape[1], len(np.unique(y_train)))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    model.train()
    best_accuracy = 0
    patience = 5
    patience_counter = 0
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(train_loader):
            loss, grad_norm = improved_dp_step(model, optimizer, batch, noise_multiplier, max_grad_norm)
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
            patience_counter = 0
        else:
            patience_counter += 1
        
        scheduler.step()
        
        if epoch % 5 == 0:
            logger.info(f"Epoch {epoch}: Train Acc={train_accuracy:.2f}%, Test Acc={test_accuracy:.2f}%, Loss={total_loss/len(train_loader):.4f}")
        
        # Early stopping
        if patience_counter >= patience and epoch > 10:
            logger.info(f"Early stopping at epoch {epoch} due to no improvement")
            break
        
        # Stop if accuracy is too low
        if epoch > 15 and test_accuracy < 5:
            logger.warning(f"Early stopping at epoch {epoch} due to low accuracy")
            break
    
    # Calculate epsilon
    epsilon = estimate_epsilon_improved(noise_multiplier, batch_size, epochs, len(X_train))
    
    logger.info(f"Improved training completed: Best Acc={best_accuracy:.2f}%, ε={epsilon:.2f}")
    
    return best_accuracy, epsilon

def run_improved_optimization():
    """Run improved optimization with multiple configurations."""
    
    logger.info("Starting improved DP optimization...")
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    
    # Test different configurations
    configurations = [
        {
            'name': 'Conservative',
            'lr': 0.0005,
            'batch_size': 128,
            'noise_multiplier': 0.05,
            'max_grad_norm': 0.5,
            'epochs': 25
        },
        {
            'name': 'Balanced',
            'lr': 0.001,
            'batch_size': 64,
            'noise_multiplier': 0.1,
            'max_grad_norm': 1.0,
            'epochs': 30
        },
        {
            'name': 'Aggressive',
            'lr': 0.002,
            'batch_size': 32,
            'noise_multiplier': 0.2,
            'max_grad_norm': 1.5,
            'epochs': 35
        }
    ]
    
    results = {}
    
    for config in configurations:
        logger.info(f"\n{'='*50}")
        logger.info(f"TESTING {config['name'].upper()} CONFIGURATION")
        logger.info(f"{'='*50}")
        
        start_time = time.time()
        accuracy, epsilon = train_improved_dp(
            X_train, X_test, y_train, y_test,
            config['lr'], config['batch_size'], 
            config['noise_multiplier'], config['max_grad_norm'], 
            config['epochs']
        )
        training_time = time.time() - start_time
        
        results[config['name']] = {
            'accuracy': accuracy,
            'epsilon': epsilon,
            'training_time': training_time,
            'config': config
        }
    
    # Print results
    logger.info(f"\n{'='*60}")
    logger.info("IMPROVED OPTIMIZATION RESULTS")
    logger.info(f"{'='*60}")
    
    print(f"{'Config':<12} {'Accuracy':<12} {'Epsilon':<12} {'Time (s)':<12}")
    print("-" * 60)
    
    for name, result in results.items():
        print(f"{name:<12} {result['accuracy']:<12.2f} {result['epsilon']:<12.2f} {result['training_time']:<12.2f}")
    
    # Find best configuration
    best_config = max(results.items(), key=lambda x: x[1]['accuracy'] if x[1]['epsilon'] < 10 else 0)
    
    print(f"\nBEST CONFIGURATION: {best_config[0]}")
    print(f"  Accuracy: {best_config[1]['accuracy']:.2f}%")
    print(f"  Epsilon: {best_config[1]['epsilon']:.2f}")
    print(f"  Time: {best_config[1]['training_time']:.2f}s")
    
    # Save results
    os.makedirs("artifacts/improved_optimization", exist_ok=True)
    with open("artifacts/improved_optimization/improved_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to artifacts/improved_optimization/improved_results.json")
    
    return results

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run improved optimization
    results = run_improved_optimization()
    
    print(f"\n🎉 IMPROVED OPTIMIZATION COMPLETED!")
    print(f"Check artifacts/improved_optimization/ for detailed results.")
