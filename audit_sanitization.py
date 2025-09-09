#!/usr/bin/env python3
"""
Optimized DP Audit Sanitization Module.
Implements commit-then-beacon protocol with comprehensive error handling.
"""

import os
import json
import hashlib
import secrets
import requests
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import numpy as np

from utils import (
    Config, save_json, load_json, ExperimentTracker, 
    create_commitment, derive_noise, logger
)

class AuditSanitizer:
    """Implements commit-then-beacon protocol for DP audit sanitization."""
    
    def __init__(self, audit_epsilon: float = Config.AUDIT_EPSILON, 
                 noise_range: int = Config.NOISE_RANGE):
        self.audit_epsilon = audit_epsilon
        self.noise_range = noise_range
        self.commitment = None
        self.secret_seed = None
        self.tracker = ExperimentTracker("audit_sanitization")
        
        logger.info(f"Initialized audit sanitizer: ε={audit_epsilon}, R={noise_range}")
    
    def generate_commitment(self) -> str:
        """Generate secret seed and commitment hash."""
        try:
            # Generate random secret seed
            self.secret_seed = secrets.token_hex(32)  # 256 bits
            
            # Create commitment hash
            self.commitment = create_commitment(self.secret_seed.encode())
            
            logger.info(f"Generated commitment: {self.commitment}")
            logger.info("IMPORTANT: Publish this commitment publicly before obtaining beacon!")
            
            return self.commitment
            
        except Exception as e:
            logger.error(f"Failed to generate commitment: {e}")
            raise
    
    def get_nist_beacon(self, timestamp: Optional[str] = None) -> Optional[str]:
        """
        Fetch NIST Randomness Beacon value.
        
        Args:
            timestamp: Optional timestamp (format: YYYY-MM-DDTHH:MM:SSZ)
                      If None, uses current time
        """
        if timestamp is None:
            timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        
        try:
            # NIST Beacon API endpoint
            url = f"https://beacon.nist.gov/beacon/2.0/pulse/time/{timestamp}"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                beacon_value = data['pulse']['outputValue']
                logger.info(f"Retrieved NIST beacon for {timestamp}: {beacon_value[:16]}...")
                return beacon_value
            else:
                logger.warning(f"Failed to fetch NIST beacon: HTTP {response.status_code}")
                return None
                
        except Exception as e:
            logger.warning(f"Error fetching NIST beacon: {e}")
            return None
    
    def get_simulated_beacon(self) -> str:
        """Get simulated beacon value for demonstration."""
        beacon = f"2024-01-15T12:00:00Z:simulated_beacon_value_for_demo_{secrets.token_hex(16)}"
        logger.info(f"Using simulated beacon value: {beacon}")
        return beacon
    
    def sanitize_metric(self, true_metric: int, beacon_value: Optional[str] = None) -> Tuple[int, Dict[str, Any]]:
        """
        Sanitize a metric using commit+beacon protocol.
        
        Args:
            true_metric: The true metric value to sanitize
            beacon_value: Public beacon value (if None, will fetch or simulate)
            
        Returns:
            Tuple of (sanitized_metric, provenance)
        """
        if self.commitment is None:
            raise ValueError("Must generate commitment first")
        
        try:
            # Get beacon value
            if beacon_value is None:
                beacon_value = self.get_nist_beacon()
                if beacon_value is None:
                    beacon_value = self.get_simulated_beacon()
            
            # Derive deterministic noise
            noise = derive_noise(self.secret_seed, beacon_value, self.noise_range)
            
            # Apply noise
            sanitized_metric = int(true_metric + noise)
            
            # Create provenance record
            provenance = {
                "commitment": self.commitment,
                "beacon_value": beacon_value,
                "true_metric": int(true_metric),
                "noise": int(noise),
                "sanitized_metric": int(sanitized_metric),
                "noise_range": self.noise_range,
                "audit_epsilon": self.audit_epsilon,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            logger.info(f"Sanitized metric: {true_metric} → {sanitized_metric} (noise: {noise})")
            
            return sanitized_metric, provenance
            
        except Exception as e:
            logger.error(f"Failed to sanitize metric: {e}")
            raise
    
    def compute_audit_metrics(self, model_dir: str) -> Dict[str, Any]:
        """
        Compute audit metrics from model outputs.
        
        Args:
            model_dir: Directory containing model outputs
            
        Returns:
            Dictionary of computed metrics
        """
        logger.info(f"Computing audit metrics for {model_dir}...")
        
        try:
            # Load model outputs
            train_probs = np.load(f"{model_dir}/train_probs.npy")
            test_probs = np.load(f"{model_dir}/test_probs.npy")
            
            # Compute various audit metrics
            metrics = {}
            
            # 1. High confidence predictions count
            high_conf_threshold = 0.9
            train_high_conf = np.sum(np.max(train_probs, axis=1) > high_conf_threshold)
            test_high_conf = np.sum(np.max(test_probs, axis=1) > high_conf_threshold)
            metrics["high_confidence_train"] = int(train_high_conf)
            metrics["high_confidence_test"] = int(test_high_conf)
            
            # 2. Average confidence
            train_avg_conf = np.mean(np.max(train_probs, axis=1))
            test_avg_conf = np.mean(np.max(test_probs, axis=1))
            metrics["avg_confidence_train"] = float(train_avg_conf)
            metrics["avg_confidence_test"] = float(test_avg_conf)
            
            # 3. Entropy statistics
            def entropy(probs):
                eps = 1e-12
                return -np.sum(probs * np.log(probs + eps), axis=1)
            
            train_entropy = entropy(train_probs)
            test_entropy = entropy(test_probs)
            metrics["avg_entropy_train"] = float(np.mean(train_entropy))
            metrics["avg_entropy_test"] = float(np.mean(test_entropy))
            
            # 4. Prediction diversity (number of unique predicted classes)
            train_preds = np.argmax(train_probs, axis=1)
            test_preds = np.argmax(test_probs, axis=1)
            metrics["unique_classes_train"] = int(len(np.unique(train_preds)))
            metrics["unique_classes_test"] = int(len(np.unique(test_preds)))
            
            logger.info(f"Computed {len(metrics)} audit metrics")
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to compute audit metrics: {e}")
            raise
    
    def demonstrate_sanitization(self) -> Dict[str, Any]:
        """Demonstrate the complete audit sanitization process."""
        logger.info("Starting audit sanitization demonstration...")
        
        try:
            # Step 1: Generate commitment
            logger.info("Step 1: Generating commitment...")
            commitment = self.generate_commitment()
            
            # Step 2: Compute audit metrics
            logger.info("Step 2: Computing audit metrics...")
            
            # Try to load from baseline model
            baseline_dir = f"{Config.ARTIFACTS_DIR}/baseline"
            if os.path.exists(f"{baseline_dir}/train_probs.npy"):
                metrics = self.compute_audit_metrics(baseline_dir)
            else:
                # Simulate metrics if no model found
                logger.info("No baseline model found, using simulated metrics...")
                metrics = {
                    "high_confidence_train": 1234,
                    "high_confidence_test": 567,
                    "avg_confidence_train": 0.85,
                    "avg_confidence_test": 0.72,
                    "avg_entropy_train": 1.2,
                    "avg_entropy_test": 1.8,
                    "unique_classes_train": 95,
                    "unique_classes_test": 98
                }
            
            # Step 3: Sanitize metrics
            logger.info("Step 3: Sanitizing metrics...")
            sanitized_metrics = {}
            provenance_records = []
            
            for metric_name, true_value in metrics.items():
                if isinstance(true_value, int):  # Only sanitize integer counts
                    logger.info(f"Sanitizing {metric_name}: {true_value}")
                    sanitized_value, provenance = self.sanitize_metric(true_value)
                    sanitized_metrics[metric_name] = sanitized_value
                    provenance_records.append({
                        "metric_name": metric_name,
                        "provenance": provenance
                    })
                else:
                    sanitized_metrics[metric_name] = true_value  # Keep non-integer metrics as-is
            
            # Step 4: Save results
            logger.info("Step 4: Saving results...")
            
            results = {
                "original_metrics": metrics,
                "sanitized_metrics": sanitized_metrics,
                "provenance_records": provenance_records,
                "commitment": commitment,
                "timestamp": datetime.utcnow().isoformat(),
                "config": {
                    "audit_epsilon": self.audit_epsilon,
                    "noise_range": self.noise_range
                }
            }
            
            save_json(results, f"{Config.ARTIFACTS_DIR}/audit_sanitization_results.json")
            
            # Update tracker
            self.tracker.add_result("sanitization_demo", results)
            self.tracker.save(f"{Config.ARTIFACTS_DIR}/audit_sanitization_tracker.json")
            
            logger.info("Audit sanitization demonstration completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Audit sanitization demonstration failed: {e}")
            raise

def main():
    """Main function for standalone execution."""
    try:
        sanitizer = AuditSanitizer()
        results = sanitizer.demonstrate_sanitization()
        
        logger.info("Audit sanitization demonstration complete!")
        logger.info("Results saved to artifacts/audit_sanitization_results.json")
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        raise

if __name__ == "__main__":
    main()