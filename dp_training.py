#!/usr/bin/env python3
"""
Optimized Differential Privacy Training Module.
Implements DP-SGD with comprehensive error handling and logging.
"""

import os
import time
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from utils import (
    Config, set_seed, get_device, MLP, create_dataloaders, 
    evaluate_model, save_model_outputs, save_json, 
    ExperimentTracker, validate_data_shapes, PrivacyEngine,
    logger
)

class DPTrainer:
    """Differential Privacy trainer with comprehensive error handling."""
    
    def __init__(self, noise_multiplier: float, max_grad_norm: float = Config.MAX_GRAD_NORM):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.device = get_device()
        self.privacy_engine = None
        self.tracker = ExperimentTracker(f"dp_sigma_{noise_multiplier}")
        
        # Try to import Opacus
        self.opacus_available = self._check_opacus()
        
        logger.info(f"Initialized DP trainer: σ={noise_multiplier}, Opacus={self.opacus_available}")
    
    def _check_opacus(self) -> bool:
        """Check if Opacus is available and compatible."""
        try:
            from opacus import PrivacyEngine as OpacusPrivacyEngine
            from opacus.validators import ModuleValidator
            self.OpacusPrivacyEngine = OpacusPrivacyEngine
            self.ModuleValidator = ModuleValidator
            return True
        except Exception as e:
            logger.warning(f"Opacus not available: {e}")
            return False
    
    def _create_model(self, input_dim: int, num_classes: int) -> nn.Module:
        """Create and validate model."""
        model = MLP(input_dim, Config.HIDDEN_DIMS, num_classes).to(self.device)
        
        if self.opacus_available:
            try:
                errors = self.ModuleValidator.validate(model, strict=False)
                if errors:
                    logger.info("Fixing model compatibility issues...")
                    model = self.ModuleValidator.fix(model)
            except Exception as e:
                logger.warning(f"Model validation failed: {e}")
        
        return model
    
    def _setup_privacy_engine(self, model: nn.Module, optimizer: optim.Optimizer, 
                            train_loader: DataLoader) -> bool:
        """Setup privacy engine (Opacus or manual)."""
        if self.opacus_available:
            try:
                self.privacy_engine = self.OpacusPrivacyEngine()
                model, optimizer, train_loader = self.privacy_engine.make_private(
                    module=model,
                    optimizer=optimizer,
                    data_loader=train_loader,
                    noise_multiplier=self.noise_multiplier,
                    max_grad_norm=self.max_grad_norm,
                )
                logger.info("Opacus privacy engine attached successfully")
                return True
            except Exception as e:
                logger.warning(f"Opacus setup failed: {e}, falling back to manual DP")
        
        # Fallback to manual DP
        self.privacy_engine = PrivacyEngine(self.noise_multiplier, self.max_grad_norm)
        self.privacy_engine.attach(model, optimizer, train_loader)
        logger.info("Manual privacy engine attached")
        return False
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_test: np.ndarray, 
        y_test: np.ndarray,
        epochs: int = Config.EPOCHS
    ) -> Dict[str, any]:
        """
        Train DP model with comprehensive error handling.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            epochs: Number of training epochs
            
        Returns:
            Dictionary containing training results and metadata
        """
        start_time = time.time()
        
        try:
            # Validate inputs
            validate_data_shapes(X_train, y_train, Config.INPUT_DIM)
            validate_data_shapes(X_test, y_test, Config.INPUT_DIM)
            
            # Create model and dataloaders
            model = self._create_model(X_train.shape[1], len(np.unique(y_train)))
            train_loader, test_loader = create_dataloaders(X_train, y_train, X_test, y_test)
            
            # Setup optimizer and loss
            optimizer = optim.SGD(model.parameters(), lr=Config.LR, momentum=Config.MOMENTUM)
            criterion = nn.CrossEntropyLoss()
            
            # Setup privacy engine
            using_opacus = self._setup_privacy_engine(model, optimizer, train_loader)
            
            # Training loop
            train_accs, test_accs, losses = [], [], []
            
            for epoch in range(1, epochs + 1):
                epoch_start = time.time()
                
                # Training phase
                model.train()
                running_loss = 0.0
                
                for batch_idx, (xb, yb) in enumerate(train_loader):
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    
                    optimizer.zero_grad()
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    
                    # Add noise if using manual DP
                    if not using_opacus and self.privacy_engine:
                        self.privacy_engine.add_noise_to_gradients(model)
                    
                    optimizer.step()
                    running_loss += loss.item() * xb.size(0)
                
                # Evaluation
                train_acc = evaluate_model(model, train_loader, self.device)
                test_acc = evaluate_model(model, test_loader, self.device)
                avg_loss = running_loss / len(train_loader.dataset)
                
                train_accs.append(train_acc)
                test_accs.append(test_acc)
                losses.append(avg_loss)
                
                # Privacy accounting
                if using_opacus and self.privacy_engine:
                    try:
                        epsilon = self.privacy_engine.get_epsilon(delta=Config.DELTA)
                        epsilon_str = f"{epsilon:.2f}"
                    except Exception as e:
                        epsilon_str = "Error"
                elif self.privacy_engine:
                    self.privacy_engine.step()
                    epsilon = self.privacy_engine.get_epsilon()
                    epsilon_str = f"{epsilon:.2f}"
                else:
                    epsilon_str = "Unknown"
                
                epoch_time = time.time() - epoch_start
                logger.info(
                    f"Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                    f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | "
                    f"ε: {epsilon_str} | Time: {epoch_time:.1f}s"
                )
            
            # Final evaluation
            final_epsilon = None
            if using_opacus and self.privacy_engine:
                try:
                    final_epsilon = self.privacy_engine.get_epsilon(delta=Config.DELTA)
                except Exception as e:
                    logger.warning(f"Could not compute final epsilon: {e}")
            elif self.privacy_engine:
                final_epsilon = self.privacy_engine.get_epsilon()
            
            # Save model and outputs
            output_dir = f"{Config.ARTIFACTS_DIR}/dp_sigma_{self.noise_multiplier}"
            os.makedirs(output_dir, exist_ok=True)
            
            torch.save(model.state_dict(), f"{output_dir}/model.pt")
            
            # Save model outputs for attack evaluation
            train_ds = torch.utils.data.TensorDataset(
                torch.from_numpy(X_train).float(), 
                torch.from_numpy(y_train).long()
            )
            test_ds = torch.utils.data.TensorDataset(
                torch.from_numpy(X_test).float(), 
                torch.from_numpy(y_test).long()
            )
            
            save_model_outputs(model, train_ds, f"{output_dir}/train", self.device)
            save_model_outputs(model, test_ds, f"{output_dir}/test", self.device)
            
            # Prepare results
            results = {
                "noise_multiplier": self.noise_multiplier,
                "epsilon": float(final_epsilon) if final_epsilon is not None else None,
                "delta": Config.DELTA,
                "max_grad_norm": self.max_grad_norm,
                "epochs": epochs,
                "batch_size": Config.BATCH_SIZE,
                "learning_rate": Config.LR,
                "momentum": Config.MOMENTUM,
                "final_train_accuracy": float(train_accs[-1]),
                "final_test_accuracy": float(test_accs[-1]),
                "train_accuracies": train_accs,
                "test_accuracies": test_accs,
                "losses": losses,
                "using_opacus": using_opacus,
                "training_time": time.time() - start_time
            }
            
            # Save results
            save_json(results, f"{output_dir}/training_summary.json")
            
            # Update tracker
            self.tracker.add_result("training_summary", results)
            self.tracker.add_metadata("config", {
                "noise_multiplier": self.noise_multiplier,
                "max_grad_norm": self.max_grad_norm,
                "epochs": epochs
            })
            
            logger.info(f"Training completed successfully in {time.time() - start_time:.1f}s")
            logger.info(f"Final test accuracy: {test_accs[-1]:.4f}")
            if final_epsilon is not None:
                logger.info(f"Final privacy budget: ε = {final_epsilon:.3f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

def train_all_dp_models(
    X_train: np.ndarray, 
    y_train: np.ndarray,
    X_test: np.ndarray, 
    y_test: np.ndarray
) -> List[Dict[str, any]]:
    """
    Train DP models with all configured noise multipliers.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        List of training results for each noise multiplier
    """
    logger.info(f"Starting DP training with noise multipliers: {Config.NOISE_MULTIPLIERS}")
    
    results = []
    overall_tracker = ExperimentTracker("dp_training_all")
    
    for noise_mult in Config.NOISE_MULTIPLIERS:
        try:
            logger.info(f"{'='*60}")
            logger.info(f"Training DP model with σ = {noise_mult}")
            logger.info(f"{'='*60}")
            
            trainer = DPTrainer(noise_mult)
            result = trainer.train(X_train, y_train, X_test, y_test)
            results.append(result)
            
            # Log summary
            eps_str = f"{result['epsilon']:.3f}" if result['epsilon'] else "Unknown"
            logger.info(f"σ={noise_mult:3.1f} → ε={eps_str:>8} → Test Acc: {result['final_test_accuracy']:.4f}")
            
        except Exception as e:
            logger.error(f"Failed to train model with σ={noise_mult}: {e}")
            continue
    
    # Save overall results
    overall_summary = {
        "experiment": "DP-SGD Training",
        "results": results,
        "config": {
            "noise_multipliers": Config.NOISE_MULTIPLIERS,
            "max_grad_norm": Config.MAX_GRAD_NORM,
            "delta": Config.DELTA,
            "epochs": Config.EPOCHS,
            "batch_size": Config.BATCH_SIZE,
            "learning_rate": Config.LR,
            "momentum": Config.MOMENTUM
        }
    }
    
    save_json(overall_summary, f"{Config.ARTIFACTS_DIR}/dp_results_summary.json")
    
    logger.info(f"{'='*60}")
    logger.info("DP Training Complete!")
    logger.info(f"{'='*60}")
    for result in results:
        eps_str = f"{result['epsilon']:.3f}" if result['epsilon'] else "Unknown"
        logger.info(f"σ={result['noise_multiplier']:3.1f} → ε={eps_str:>8} → Test Acc: {result['final_test_accuracy']:.4f}")
    
    return results

def main():
    """Main function for standalone execution."""
    from utils import check_dependencies
    
    if not check_dependencies():
        logger.error("Missing dependencies. Please install required packages.")
        return
    
    # Load data
    try:
        X_train = np.load(f"{Config.DATA_DIR}/X_train.npy")
        y_train = np.load(f"{Config.DATA_DIR}/y_train.npy")
        X_test = np.load(f"{Config.DATA_DIR}/X_test.npy")
        y_test = np.load(f"{Config.DATA_DIR}/y_test.npy")
        
        logger.info(f"Loaded data: train={X_train.shape}, test={X_test.shape}")
        
    except FileNotFoundError as e:
        logger.error(f"Data files not found: {e}")
        logger.error("Please run data preparation first.")
        return
    
    # Train all models
    results = train_all_dp_models(X_train, y_train, X_test, y_test)
    
    if results:
        logger.info(f"Successfully trained {len(results)} DP models")
    else:
        logger.error("No models were trained successfully")

if __name__ == "__main__":
    main()
