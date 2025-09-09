#!/usr/bin/env python3
"""
Common utilities for DP-ZKP paper implementation.
Provides shared functionality across all modules.
"""

import os
import json
import hashlib
import secrets
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class Config:
    """Configuration class for all experiments."""
    
    # Data configuration
    DATASET_NAME = "Purchase-100"
    TRAIN_SIZE = 25000
    VAL_SIZE = 0.1
    TEST_SIZE = 0.2
    
    # Model configuration
    HIDDEN_DIMS = [512, 256, 128]
    NUM_CLASSES = 100
    INPUT_DIM = 600
    
    # Training configuration
    EPOCHS = 30
    BATCH_SIZE = 256
    LR = 0.01
    MOMENTUM = 0.9
    
    # DP configuration
    NOISE_MULTIPLIERS = [0.5, 1.0, 2.0]
    MAX_GRAD_NORM = 1.0
    DELTA = 1e-5
    
    # Attack configuration
    NUM_SHADOWS = 4
    SHADOW_EPOCHS = 30
    USE_DERIVED_FEATURES = True
    TOPK = 3
    
    # ZKP configuration
    NOISE_RANGE = 100
    AUDIT_EPSILON = 1.0
    
    # Reproducibility
    RANDOM_STATE = 42
    
    # Paths
    ARTIFACTS_DIR = "artifacts"
    DATA_DIR = "purchase_splits"
    
    @classmethod
    def setup_directories(cls) -> None:
        """Create necessary directories."""
        os.makedirs(cls.ARTIFACTS_DIR, exist_ok=True)
        os.makedirs(cls.DATA_DIR, exist_ok=True)
        for noise_mult in cls.NOISE_MULTIPLIERS:
            os.makedirs(f"{cls.ARTIFACTS_DIR}/dp_sigma_{noise_mult}", exist_ok=True)

def set_seed(seed: int = Config.RANDOM_STATE) -> None:
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")

def get_device() -> torch.device:
    """Get the best available device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    return device

class MLP(nn.Module):
    """Standard MLP architecture for all experiments."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], num_classes: int):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def create_dataloaders(
    X_train: np.ndarray, 
    y_train: np.ndarray,
    X_test: np.ndarray, 
    y_test: np.ndarray,
    batch_size: int = Config.BATCH_SIZE
) -> Tuple[DataLoader, DataLoader]:
    """Create PyTorch dataloaders."""
    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(), 
        torch.from_numpy(y_train).long()
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test).float(), 
        torch.from_numpy(y_test).long()
    )
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    
    return train_loader, test_loader

def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    """Evaluate model accuracy."""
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

def save_model_outputs(
    model: nn.Module, 
    dataset: TensorDataset, 
    path_prefix: str, 
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Save model logits, probabilities, and labels."""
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
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    
    # Save files
    np.save(f"{path_prefix}_logits.npy", logits)
    np.save(f"{path_prefix}_probs.npy", probs)
    np.save(f"{path_prefix}_labels.npy", labels)
    
    logger.info(f"Saved model outputs to {path_prefix}_*.npy")
    return logits, probs, labels

def entropy_from_probs(probs: np.ndarray) -> np.ndarray:
    """Compute entropy from probability distributions."""
    eps = 1e-12
    return -np.sum(probs * np.log(probs + eps), axis=1)

def topk_features(probs: np.ndarray, k: int = Config.TOPK) -> np.ndarray:
    """Extract top-k probability features."""
    topk_vals = np.sort(probs, axis=1)[:, -k:]
    return np.flip(topk_vals, axis=1)

def build_attack_features(probs: np.ndarray, use_derived: bool = Config.USE_DERIVED_FEATURES) -> np.ndarray:
    """Build features for attack model."""
    if use_derived:
        ent = entropy_from_probs(probs).reshape(-1, 1)
        topk_vals = topk_features(probs, k=Config.TOPK)
        top1 = topk_vals[:, :1]
        top2 = topk_vals[:, 1:2] if Config.TOPK >= 2 else np.zeros((probs.shape[0], 1))
        gap = (top1 - top2) if Config.TOPK >= 2 else (top1 - np.mean(probs, axis=1, keepdims=True))
        features = np.hstack([ent, top1, top2, gap])
    else:
        features = probs
    return features

def save_json(data: Dict[str, Any], filepath: str) -> None:
    """Save data as JSON with proper encoding."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    logger.info(f"Saved JSON to {filepath}")

def load_json(filepath: str) -> Dict[str, Any]:
    """Load JSON data with proper encoding."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def create_commitment(seed_bytes: bytes) -> str:
    """Create SHA-256 commitment from seed."""
    return hashlib.sha256(seed_bytes).hexdigest()

def derive_noise(secret_seed: str, beacon_value: str, noise_range: int = Config.NOISE_RANGE) -> int:
    """Derive deterministic noise from secret seed and beacon."""
    combined = secret_seed + beacon_value
    hash_bytes = hashlib.sha256(combined.encode()).digest()
    hash_int = int.from_bytes(hash_bytes, "big")
    noise = (hash_int % (2 * noise_range + 1)) - noise_range
    return noise

def split_256bit_to_32bit(value: int) -> List[int]:
    """Split a 256-bit integer into 8 x 32-bit integers."""
    result = []
    for i in range(8):
        result.append((value >> (i * 32)) & 0xFFFFFFFF)
    return result

def hash_to_256bit(data: bytes) -> int:
    """Hash data and return as 256-bit integer."""
    hash_bytes = hashlib.sha256(data).digest()
    return int.from_bytes(hash_bytes, 'big')

class ExperimentTracker:
    """Track experiment results and metadata."""
    
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.results = {}
        self.metadata = {
            "experiment_name": experiment_name,
            "timestamp": None,
            "config": {}
        }
    
    def add_result(self, key: str, value: Any) -> None:
        """Add a result."""
        self.results[key] = value
    
    def add_metadata(self, key: str, value: Any) -> None:
        """Add metadata."""
        self.metadata[key] = value
    
    def save(self, filepath: str) -> None:
        """Save experiment results."""
        import datetime
        self.metadata["timestamp"] = datetime.datetime.now().isoformat()
        
        data = {
            "metadata": self.metadata,
            "results": self.results
        }
        save_json(data, filepath)

def validate_data_shapes(X: np.ndarray, y: np.ndarray, expected_features: int) -> None:
    """Validate data shapes and types."""
    if X.shape[1] != expected_features:
        raise ValueError(f"Expected {expected_features} features, got {X.shape[1]}")
    
    if len(X) != len(y):
        raise ValueError(f"X and y must have same length: {len(X)} vs {len(y)}")
    
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Labels must be integers")

def create_publication_plot(
    data: Dict[str, Any], 
    title: str, 
    xlabel: str, 
    ylabel: str,
    filepath: str,
    figsize: Tuple[int, int] = (10, 6)
) -> None:
    """Create publication-quality plots."""
    plt.figure(figsize=figsize)
    
    # Customize for publication
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 16
    })
    
    # Plot data (customize based on data structure)
    if 'x' in data and 'y' in data:
        plt.plot(data['x'], data['y'], 'o-', linewidth=2, markersize=6)
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save with high DPI for publication
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {filepath}")

class PrivacyEngine:
    """Simplified privacy engine for manual DP implementation."""
    
    def __init__(self, noise_multiplier: float, max_grad_norm: float):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.steps = 0
        self.sample_rate = 0.0
    
    def attach(self, model: nn.Module, optimizer: torch.optim.Optimizer, 
               train_loader: DataLoader) -> None:
        """Attach privacy engine to model and optimizer."""
        self.sample_rate = train_loader.batch_size / len(train_loader.dataset)
        logger.info(f"Privacy engine attached: σ={self.noise_multiplier}, C={self.max_grad_norm}")
    
    def add_noise_to_gradients(self, model: nn.Module) -> None:
        """Add noise to gradients for DP."""
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    # Clip gradients
                    grad_norm = torch.norm(param.grad)
                    if grad_norm > self.max_grad_norm:
                        param.grad = param.grad * self.max_grad_norm / grad_norm
                    
                    # Add noise
                    noise_scale = self.max_grad_norm * self.noise_multiplier
                    noise = torch.randn_like(param.grad) * noise_scale
                    param.grad += noise
    
    def get_epsilon(self, delta: float = Config.DELTA) -> float:
        """Estimate epsilon for manual DP implementation."""
        # Simplified epsilon estimation
        steps = self.steps
        q = self.sample_rate
        epsilon = np.sqrt(2 * np.log(1.25 / delta)) * self.noise_multiplier * np.sqrt(steps * q)
        return epsilon
    
    def step(self) -> None:
        """Increment step counter."""
        self.steps += 1

def check_dependencies() -> bool:
    """Check if all required dependencies are available."""
    required_packages = [
        'torch', 'numpy', 'pandas', 'sklearn', 
        'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.warning(f"Missing packages: {missing_packages}")
        return False
    
    return True

def setup_logging(level: int = logging.INFO) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('experiment.log')
        ]
    )

# Initialize configuration
Config.setup_directories()
set_seed()
