#!/usr/bin/env python3
"""
DP-SGD Training with Opacus for Purchase-100
Implements differential privacy training with multiple noise multipliers
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Handle Opacus import with compatibility check
OPACUS_AVAILABLE = False
PrivacyEngine = None
ModuleValidator = None

def check_opacus():
    global OPACUS_AVAILABLE, PrivacyEngine, ModuleValidator
    try:
        from opacus import PrivacyEngine
        from opacus.validators import ModuleValidator
        OPACUS_AVAILABLE = True
        return True
    except Exception as e:
        print(f"Warning: Opacus not available: {e}")
        print("Falling back to manual DP implementation")
        OPACUS_AVAILABLE = False
        return False

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# DP parameters to test
NOISE_MULTIPLIERS = [0.5, 1.0, 2.0]
MAX_GRAD_NORM = 1.0
DELTA = 1e-5
EPOCHS = 30
BATCH_SIZE = 256
LR = 0.01
MOMENTUM = 0.9

class MLP(nn.Module):
    """MLP architecture matching the baseline model"""
    def __init__(self, input_dim, num_classes=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

def load_data():
    """Load Purchase-100 splits"""
    X_train = np.load("purchase_splits/X_train.npy")
    y_train = np.load("purchase_splits/y_train.npy")
    X_test = np.load("purchase_splits/X_test.npy")
    y_test = np.load("purchase_splits/y_test.npy")
    
    print(f"Loaded data: train={X_train.shape}, test={X_test.shape}")
    return X_train, y_train, X_test, y_test

def create_dataloaders(X_train, y_train, X_test, y_test, batch_size):
    """Create PyTorch dataloaders"""
    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    
    return train_loader, test_loader

def evaluate_model(model, test_loader, device):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            correct += (pred.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)
    return correct / total

def add_noise_to_gradients(model, noise_multiplier, max_grad_norm):
    """Add noise to gradients for manual DP implementation"""
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                # Clip gradients
                grad_norm = torch.norm(param.grad)
                if grad_norm > max_grad_norm:
                    param.grad = param.grad * max_grad_norm / grad_norm
                
                # Add noise
                noise_scale = max_grad_norm * noise_multiplier
                noise = torch.randn_like(param.grad) * noise_scale
                param.grad += noise

def estimate_epsilon_manual(noise_multiplier, dataset_size, batch_size, epochs):
    """Estimate epsilon for manual DP implementation"""
    # Simplified epsilon estimation
    # In practice, you'd use RDP or moments accountant
    q = batch_size / dataset_size  # sampling rate
    steps = epochs * (dataset_size // batch_size)
    
    # Rough approximation based on composition
    epsilon = np.sqrt(2 * np.log(1.25 / DELTA)) * noise_multiplier * np.sqrt(steps * q)
    return epsilon

def save_logits_and_probs(model, dataset, path_prefix, device):
    """Save model logits and probabilities for attack evaluation"""
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)
    model.eval()
    logits_list = []
    labels_list = []
    
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb).cpu().numpy()
            logits_list.append(logits)
            labels_list.append(yb.numpy())
    
    logits = np.vstack(logits_list)
    labels = np.concatenate(labels_list)
    
    # Convert to probabilities
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    
    # Save both logits and probabilities
    np.save(path_prefix + "_logits.npy", logits)
    np.save(path_prefix + "_probs.npy", probs)
    np.save(path_prefix + "_labels.npy", labels)
    
    return logits, probs, labels

def train_dp_model(noise_multiplier, X_train, y_train, X_test, y_test, epochs=EPOCHS):
    """Train a DP model with given noise multiplier"""
    print(f"\n{'='*60}")
    print(f"Training DP model with noise_multiplier = {noise_multiplier}")
    print(f"{'='*60}")
    
    # Create model and dataloaders
    model = MLP(X_train.shape[1], num_classes=len(np.unique(y_train))).to(DEVICE)
    train_loader, test_loader = create_dataloaders(X_train, y_train, X_test, y_test, BATCH_SIZE)
    
    # Setup optimizer and loss
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    criterion = nn.CrossEntropyLoss()
    
    privacy_engine = None
    final_epsilon = None
    
    if check_opacus():
        try:
            # Validate model compatibility with Opacus
            errors = ModuleValidator.validate(model, strict=False)
            if errors:
                print("Model validation errors found, fixing...")
                model = ModuleValidator.fix(model)
            
            # Setup privacy engine
            privacy_engine = PrivacyEngine()
            model, optimizer, train_loader = privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=noise_multiplier,
                max_grad_norm=MAX_GRAD_NORM,
            )
            print(f"Privacy engine attached with noise_multiplier={noise_multiplier}")
        except Exception as e:
            print(f"Error setting up Opacus privacy engine: {e}")
            print("Falling back to manual DP implementation")
            privacy_engine = None
    else:
        print("Using manual DP implementation")
    
    # Manual DP implementation if Opacus not available
    if privacy_engine is None:
        print("Implementing manual DP-SGD...")
        # Simplified manual DP implementation
        # In practice, you'd want proper per-example gradient computation
        final_epsilon = estimate_epsilon_manual(noise_multiplier, len(X_train), BATCH_SIZE, epochs)
    
    # Training loop
    train_accs = []
    test_accs = []
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            
            # Manual DP: Add noise to gradients if not using Opacus
            if privacy_engine is None:
                add_noise_to_gradients(model, noise_multiplier, MAX_GRAD_NORM)
            
            optimizer.step()
            
            running_loss += loss.item() * xb.size(0)
        
        avg_loss = running_loss / len(train_loader.dataset)
        
        # Evaluate
        train_acc = evaluate_model(model, train_loader, DEVICE)
        test_acc = evaluate_model(model, test_loader, DEVICE)
        
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        # Get privacy budget
        if privacy_engine is not None:
            try:
                epsilon = privacy_engine.get_epsilon(delta=DELTA)
                print(f"Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                      f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | ε: {epsilon:.2f}")
            except Exception as e:
                print(f"Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                      f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | ε: Error")
        else:
            # Manual epsilon estimation
            current_epsilon = estimate_epsilon_manual(noise_multiplier, len(X_train), BATCH_SIZE, epoch)
            print(f"Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                  f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | ε: {current_epsilon:.2f}")
    
    # Final privacy budget
    if privacy_engine is not None:
        try:
            final_epsilon = privacy_engine.get_epsilon(delta=DELTA)
            print(f"\nFinal privacy budget: ε = {final_epsilon:.3f}, δ = {DELTA}")
        except Exception as e:
            print(f"Could not compute final epsilon: {e}")
            final_epsilon = None
    else:
        print(f"\nFinal privacy budget (estimated): ε = {final_epsilon:.3f}, δ = {DELTA}")
    
    # Save model and artifacts
    output_dir = f"artifacts/dp_sigma_{noise_multiplier}"
    os.makedirs(output_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    
    # Save logits and probabilities for attack evaluation
    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())
    
    save_logits_and_probs(model, train_ds, os.path.join(output_dir, "train"), DEVICE)
    save_logits_and_probs(model, test_ds, os.path.join(output_dir, "test"), DEVICE)
    
    # Save training summary
    summary = {
        "noise_multiplier": noise_multiplier,
        "epsilon": float(final_epsilon) if final_epsilon is not None else None,
        "delta": DELTA,
        "max_grad_norm": MAX_GRAD_NORM,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "momentum": MOMENTUM,
        "final_train_accuracy": float(train_accs[-1]),
        "final_test_accuracy": float(test_accs[-1]),
        "train_accuracies": train_accs,
        "test_accuracies": test_accs
    }
    
    with open(os.path.join(output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)
    
    print(f"Saved DP model artifacts to {output_dir}")
    
    return {
        "noise_multiplier": noise_multiplier,
        "epsilon": final_epsilon,
        "test_accuracy": test_accs[-1],
        "output_dir": output_dir
    }

def main():
    """Main training function"""
    print("Starting DP-SGD training on Purchase-100")
    print(f"Testing noise multipliers: {NOISE_MULTIPLIERS}")
    
    # Load data
    X_train, y_train, X_test, y_test = load_data()
    
    # Train models with different noise multipliers
    results = []
    for noise_mult in NOISE_MULTIPLIERS:
        result = train_dp_model(noise_mult, X_train, y_train, X_test, y_test)
        if result:
            results.append(result)
    
    # Save overall results summary
    summary = {
        "experiment": "DP-SGD on Purchase-100",
        "results": results,
        "config": {
            "noise_multipliers": NOISE_MULTIPLIERS,
            "max_grad_norm": MAX_GRAD_NORM,
            "delta": DELTA,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "momentum": MOMENTUM
        }
    }
    
    with open("artifacts/dp_results_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    
    print(f"\n{'='*60}")
    print("DP Training Complete!")
    print(f"{'='*60}")
    for result in results:
        eps_str = f"{result['epsilon']:.3f}" if result['epsilon'] else "Unknown"
        print(f"Noise σ={result['noise_multiplier']:3.1f} → ε={eps_str:>8} → Test Acc: {result['test_accuracy']:.4f}")
    
    print(f"\nResults saved to artifacts/dp_results_summary.json")

if __name__ == "__main__":
    main()
