#!/usr/bin/env python3
"""
Optimized Differential Privacy Implementation using Multiple Libraries.
Provides robust DP training with fallback to multiple established libraries.
"""

import os
import time
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from utils import (
    Config, set_seed, get_device, MLP, create_dataloaders, 
    evaluate_model, save_model_outputs, save_json, 
    ExperimentTracker, validate_data_shapes, logger
)

class DPLibraryManager:
    """Manages multiple DP libraries for robust implementation."""
    
    def __init__(self):
        self.available_libraries = self._check_available_libraries()
        self.tracker = ExperimentTracker("dp_library_optimization")
        
        logger.info(f"Available DP libraries: {list(self.available_libraries.keys())}")
    
    def _check_available_libraries(self) -> Dict[str, bool]:
        """Check which DP libraries are available."""
        libraries = {}
        
        # Check Opacus
        try:
            from opacus import PrivacyEngine as OpacusPrivacyEngine
            from opacus.validators import ModuleValidator
            from opacus.utils.batch_memory_manager import BatchMemoryManager
            self.OpacusPrivacyEngine = OpacusPrivacyEngine
            self.ModuleValidator = ModuleValidator
            self.BatchMemoryManager = BatchMemoryManager
            libraries['opacus'] = True
            logger.info("✅ Opacus available")
        except Exception as e:
            libraries['opacus'] = False
            logger.warning(f"❌ Opacus not available: {e}")
        
        # Check Diffprivlib
        try:
            import diffprivlib
            libraries['diffprivlib'] = True
            logger.info("✅ Diffprivlib available")
        except ImportError:
            libraries['diffprivlib'] = False
            logger.info("ℹ️ Diffprivlib not available (optional)")
        
        # Check TensorFlow Privacy
        try:
            import tensorflow_privacy
            libraries['tensorflow_privacy'] = True
            logger.info("✅ TensorFlow Privacy available")
        except Exception as e:
            libraries['tensorflow_privacy'] = False
            logger.warning(f"ℹ️ TensorFlow Privacy not available (optional): {e}")
        
        return libraries
    
    def get_best_dp_engine(self, model: nn.Module, optimizer: optim.Optimizer, 
                          train_loader: DataLoader, noise_multiplier: float, 
                          max_grad_norm: float) -> Tuple[Any, str, nn.Module, optim.Optimizer, DataLoader]:
        """
        Get the best available DP engine.
        """
        # Priority order: Opacus > Manual fallback
        if self.available_libraries.get('opacus', False):
            try:
                # Validate model
                errors = self.ModuleValidator.validate(model, strict=False)
                if errors:
                    logger.info("Fixing model compatibility issues...")
                    model = self.ModuleValidator.fix(model)
                
                # Create Opacus engine
                privacy_engine = self.OpacusPrivacyEngine()
                model, optimizer, train_loader = privacy_engine.make_private(
                    module=model,
                    optimizer=optimizer,
                    data_loader=train_loader,
                    noise_multiplier=noise_multiplier,
                    max_grad_norm=max_grad_norm,
                )
                
                logger.info("✅ Using Opacus DP engine")
                return privacy_engine, 'opacus', model, optimizer, train_loader
                
            except Exception as e:
                logger.warning(f"Opacus setup failed: {e}, trying fallback")
        
        # Fallback to manual DP
        from utils import PrivacyEngine
        privacy_engine = PrivacyEngine(noise_multiplier, max_grad_norm)
        privacy_engine.attach(model, optimizer, train_loader)
        
        logger.info("✅ Using manual DP engine")
        return privacy_engine, 'manual', model, optimizer, train_loader
    
    def train_with_dp(self, model: nn.Module, train_loader: DataLoader, 
                     test_loader: DataLoader, noise_multiplier: float,
                     max_grad_norm: float = Config.MAX_GRAD_NORM,
                     epochs: int = Config.EPOCHS) -> Dict[str, Any]:
        """
        Train model with DP using the best available library.
        """
        device = get_device()
        model = model.to(device)
        
        # Setup optimizer
        optimizer = optim.SGD(model.parameters(), lr=Config.LR, momentum=Config.MOMENTUM)
        criterion = nn.CrossEntropyLoss()
        
        # Get DP engine and potentially wrapped objects
        dp_engine, library_name, model, optimizer, train_loader = self.get_best_dp_engine(
            model, optimizer, train_loader, noise_multiplier, max_grad_norm
        )
        
        # Training loop
        train_accs, test_accs, losses = [], [], []
        
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            
            if library_name == 'opacus':
                with self.BatchMemoryManager(
                    data_loader=train_loader,
                    max_physical_batch_size=Config.BATCH_SIZE,
                    optimizer=optimizer
                ) as memory_safe_loader:
                    for batch_idx, (xb, yb) in enumerate(memory_safe_loader):
                        xb, yb = xb.to(device), yb.to(device)
                        
                        optimizer.zero_grad()
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        loss.backward()
                        optimizer.step()
                        running_loss += loss.item() * xb.size(0)
            else: # Manual mode
                for batch_idx, (xb, yb) in enumerate(train_loader):
                    xb, yb = xb.to(device), yb.to(device)
                    
                    optimizer.zero_grad()
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    
                    dp_engine.add_noise_to_gradients(model)
                    
                    optimizer.step()
                    running_loss += loss.item() * xb.size(0)
            
            # Evaluation
            train_acc = evaluate_model(model, train_loader, device)
            test_acc = evaluate_model(model, test_loader, device)
            avg_loss = running_loss / len(train_loader.dataset)
            
            train_accs.append(train_acc)
            test_accs.append(test_acc)
            losses.append(avg_loss)
            
            # Privacy accounting
            if hasattr(dp_engine, 'get_epsilon'):
                try:
                    epsilon = dp_engine.get_epsilon(delta=Config.DELTA)
                    epsilon_str = f"{epsilon:.2f}"
                except:
                    epsilon_str = "Error"
            else:
                epsilon_str = "Unknown"
            
            logger.info(
                f"Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | "
                f"ε: {epsilon_str} | Library: {library_name}"
            )
        
        # Final results
        final_epsilon = None
        if hasattr(dp_engine, 'get_epsilon'):
            try:
                final_epsilon = dp_engine.get_epsilon(delta=Config.DELTA)
            except:
                pass
        
        return {
            "noise_multiplier": noise_multiplier,
            "epsilon": float(final_epsilon) if final_epsilon is not None else None,
            "delta": Config.DELTA,
            "max_grad_norm": max_grad_norm,
            "library_used": library_name,
            "final_train_accuracy": float(train_accs[-1]),
            "final_test_accuracy": float(test_accs[-1]),
            "train_accuracies": train_accs,
            "test_accuracies": test_accs,
            "losses": losses
        }

def install_optional_dp_libraries():
    """Install optional DP libraries for enhanced functionality."""
    import subprocess
    import sys
    
    optional_libraries = [
        "diffprivlib",  # IBM's DP library
        "tensorflow-privacy",  # Google's DP library
    ]
    
    for lib in optional_libraries:
        try:
            __import__(lib.replace('-', '_'))
            logger.info(f"✅ {lib} already installed")
        except ImportError:
            logger.info(f"📦 Installing {lib}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", lib])
                logger.info(f"✅ {lib} installed successfully")
            except subprocess.CalledProcessError:
                logger.warning(f"❌ Failed to install {lib}")

def main():
    """Demonstrate optimized DP library usage."""
    logger.info("🚀 DP Library Optimization Demo")
    
    # Install optional libraries
    install_optional_dp_libraries()
    
    # Initialize DP manager
    dp_manager = DPLibraryManager()
    
    # Load sample data
    try:
        X_train = np.load(f"{Config.DATA_DIR}/X_train.npy")
        y_train = np.load(f"{Config.DATA_DIR}/y_train.npy")
        X_test = np.load(f"{Config.DATA_DIR}/X_test.npy")
        y_test = np.load(f"{Config.DATA_DIR}/y_test.npy")
        
        # Create model and dataloaders
        model = MLP(X_train.shape[1], Config.HIDDEN_DIMS, len(np.unique(y_train)))
        train_loader, test_loader = create_dataloaders(X_train, y_train, X_test, y_test)
        
        # Train with DP
        results = dp_manager.train_with_dp(
            model, train_loader, test_loader, 
            noise_multiplier=1.0, epochs=5  # Short demo
        )
        
        logger.info(f"Training completed using {results['library_used']}")
        logger.info(f"Final test accuracy: {results['final_test_accuracy']:.4f}")
        if results['epsilon']:
            logger.info(f"Privacy budget: ε = {results['epsilon']:.3f}")
        
    except FileNotFoundError:
        logger.error("Data files not found. Please run data preparation first.")

if __name__ == "__main__":
    main()

