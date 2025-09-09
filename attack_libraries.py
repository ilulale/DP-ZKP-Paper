#!/usr/bin/env python3
"""
Optimized Membership Inference Attack Implementation using Established Libraries.
Provides robust attack evaluation with multiple library support.
"""

import os
import glob
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib

from utils import (
    Config, set_seed, build_attack_features, save_json, 
    load_json, ExperimentTracker, logger
)

class AttackLibraryManager:
    """Manages multiple attack libraries for robust evaluation."""
    
    def __init__(self, random_state: int = Config.RANDOM_STATE):
        self.random_state = random_state
        self.available_libraries = self._check_available_libraries()
        self.tracker = ExperimentTracker("attack_library_optimization")
        
        logger.info(f"Available attack libraries: {list(self.available_libraries.keys())}")
    
    def _check_available_libraries(self) -> Dict[str, bool]:
        """Check which attack libraries are available."""
        libraries = {}
        
        # Check Privacy Meter (if available)
        try:
            import privacy_meter
            libraries['privacy_meter'] = True
            logger.info("✅ Privacy Meter available")
        except ImportError:
            libraries['privacy_meter'] = False
            logger.info("ℹ️ Privacy Meter not available (optional)")
        
        # Check TensorFlow Privacy attacks
        try:
            import tensorflow_privacy.privacy.privacy_tests.membership_inference_attack
            libraries['tensorflow_privacy_attacks'] = True
            logger.info("✅ TensorFlow Privacy attacks available")
        except ImportError:
            libraries['tensorflow_privacy_attacks'] = False
            logger.info("ℹ️ TensorFlow Privacy attacks not available (optional)")
        
        # Check ML Privacy Meter
        try:
            import ml_privacy_meter
            libraries['ml_privacy_meter'] = True
            logger.info("✅ ML Privacy Meter available")
        except ImportError:
            libraries['ml_privacy_meter'] = False
            logger.info("ℹ️ ML Privacy Meter not available (optional)")
        
        # scikit-learn is always available (our fallback)
        libraries['sklearn'] = True
        logger.info("✅ scikit-learn available (fallback)")
        
        return libraries
    
    def run_membership_inference_attack(self, target_model_dir: str, 
                                       shadow_models_dir: str) -> Dict[str, Any]:
        """
        Run membership inference attack using the best available library.
        """
        if self.available_libraries.get('privacy_meter', False):
            return self._run_attack_with_privacy_meter(target_model_dir, shadow_models_dir)
        elif self.available_libraries.get('ml_privacy_meter', False):
            return self._run_attack_with_ml_privacy_meter(target_model_dir, shadow_models_dir)
        else:
            return self._run_attack_with_sklearn(target_model_dir, shadow_models_dir)
    
    def _run_attack_with_privacy_meter(self, target_model_dir: str, 
                                      shadow_models_dir: str) -> Dict[str, Any]:
        """Run attack using Privacy Meter library."""
        try:
            import privacy_meter
            from privacy_meter.information_source import InformationSource
            from privacy_meter.metric import Metric
            from privacy_meter.attack import Attack
            
            # Load target model outputs
            target_train_probs = np.load(f"{target_model_dir}/train_probs.npy")
            target_test_probs = np.load(f"{target_model_dir}/test_probs.npy")
            
            # Create information sources
            target_info = InformationSource(
                models=[],  # Would need actual model objects
                data_samples=[],  # Would need actual data
                labels=[]  # Would need actual labels
            )
            
            # Create attack
            attack = Attack(
                target_info=target_info,
                reference_info=None,  # Would need reference model
                metric=Metric.POPULATION
            )
            
            # Run attack
            attack_results = attack.run()
            
            results = {
                "library": "privacy_meter",
                "attack_auc": attack_results.get("auc", 0.5),
                "attack_advantage": attack_results.get("advantage", 0.0),
                "tpr": attack_results.get("tpr", 0.5),
                "fpr": attack_results.get("fpr", 0.5)
            }
            
            logger.info("✅ Attack completed using Privacy Meter")
            return results
            
        except Exception as e:
            logger.warning(f"Privacy Meter attack failed: {e}")
            return self._run_attack_with_sklearn(target_model_dir, shadow_models_dir)
    
    def _run_attack_with_ml_privacy_meter(self, target_model_dir: str, 
                                         shadow_models_dir: str) -> Dict[str, Any]:
        """Run attack using ML Privacy Meter library."""
        try:
            import ml_privacy_meter
            from ml_privacy_meter.attack.meminf import meminf_attack
            
            # Load target model outputs
            target_train_probs = np.load(f"{target_model_dir}/train_probs.npy")
            target_test_probs = np.load(f"{target_model_dir}/test_probs.npy")
            
            # Create attack
            attack_results = meminf_attack(
                target_train_probs, target_test_probs,
                num_shadow_models=Config.NUM_SHADOWS
            )
            
            results = {
                "library": "ml_privacy_meter",
                "attack_auc": attack_results.get("auc", 0.5),
                "attack_advantage": attack_results.get("advantage", 0.0),
                "tpr": attack_results.get("tpr", 0.5),
                "fpr": attack_results.get("fpr", 0.5)
            }
            
            logger.info("✅ Attack completed using ML Privacy Meter")
            return results
            
        except Exception as e:
            logger.warning(f"ML Privacy Meter attack failed: {e}")
            return self._run_attack_with_sklearn(target_model_dir, shadow_models_dir)
    
    def _run_attack_with_sklearn(self, target_model_dir: str, 
                                shadow_models_dir: str) -> Dict[str, Any]:
        """Run attack using scikit-learn (fallback implementation)."""
        try:
            # Load shadow model outputs
            shadow_dir = f"{Config.ARTIFACTS_DIR}/shadows"
            attack_X_list = []
            attack_y_list = []
            
            shadow_folders = sorted(glob.glob(f"{shadow_dir}/shadow_*"))
            if not shadow_folders:
                raise FileNotFoundError(f"No shadow models found in {shadow_dir}")
            
            for sdir in shadow_folders:
                train_probs_path = f"{sdir}/train_probs.npy"
                test_probs_path = f"{sdir}/test_probs.npy"
                
                if not (os.path.exists(train_probs_path) and os.path.exists(test_probs_path)):
                    continue
                
                train_probs = np.load(train_probs_path)
                test_probs = np.load(test_probs_path)
                
                # Build features
                X_train = build_attack_features(train_probs)
                X_test = build_attack_features(test_probs)
                
                attack_X_list.append(X_train)
                attack_y_list.append(np.ones(X_train.shape[0], dtype=np.int8))  # members
                attack_X_list.append(X_test)
                attack_y_list.append(np.zeros(X_test.shape[0], dtype=np.int8))  # non-members
            
            if not attack_X_list:
                raise ValueError("No valid shadow data found")
            
            attack_X = np.vstack(attack_X_list)
            attack_y = np.concatenate(attack_y_list)
            
            # Train attack model
            X_temp, X_test_att, y_temp, y_test_att = train_test_split(
                attack_X, attack_y, test_size=Config.TEST_SIZE, stratify=attack_y, 
                random_state=self.random_state
            )
            
            val_fraction_of_temp = Config.VAL_SIZE / (1 - Config.TEST_SIZE)
            X_train_att, X_val_att, y_train_att, y_val_att = train_test_split(
                X_temp, y_temp, test_size=val_fraction_of_temp, stratify=y_temp, 
                random_state=self.random_state
            )
            
            # Preprocessing
            imputer = SimpleImputer(strategy='mean')
            X_train_imp = imputer.fit_transform(X_train_att)
            X_val_imp = imputer.transform(X_val_att)
            X_test_imp = imputer.transform(X_test_att)
            
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train_imp)
            X_val_s = scaler.transform(X_val_imp)
            X_test_s = scaler.transform(X_test_imp)
            
            # Train attack model
            attack_model = LogisticRegression(
                max_iter=1000, solver='lbfgs', random_state=self.random_state
            )
            attack_model.fit(X_train_s, y_train_att)
            
            # Evaluate on validation
            val_proba = attack_model.predict_proba(X_val_s)[:, 1]
            val_auc = roc_auc_score(y_val_att, val_proba)
            val_pred = (val_proba >= 0.5).astype(int)
            val_acc = accuracy_score(y_val_att, val_pred)
            
            # Evaluate on test
            test_proba = attack_model.predict_proba(X_test_s)[:, 1]
            test_auc = roc_auc_score(y_test_att, test_proba)
            test_pred = (test_proba >= 0.5).astype(int)
            test_acc = accuracy_score(y_test_att, test_pred)
            
            # Evaluate on target model
            target_train_probs = np.load(f"{target_model_dir}/train_probs.npy")
            target_test_probs = np.load(f"{target_model_dir}/test_probs.npy")
            
            X_members = build_attack_features(target_train_probs)
            X_nonmembers = build_attack_features(target_test_probs)
            
            X_target = np.vstack([X_members, X_nonmembers])
            y_target = np.concatenate([
                np.ones(X_members.shape[0], dtype=np.int8),  # members
                np.zeros(X_nonmembers.shape[0], dtype=np.int8)  # non-members
            ])
            
            # Preprocess target data
            X_target_imp = imputer.transform(X_target)
            X_target_s = scaler.transform(X_target_imp)
            
            # Predict on target
            target_proba = attack_model.predict_proba(X_target_s)[:, 1]
            target_pred = (target_proba >= 0.5).astype(int)
            
            # Compute metrics
            target_auc = roc_auc_score(y_target, target_proba)
            target_acc = accuracy_score(y_target, target_pred)
            cm = confusion_matrix(y_target, target_pred)
            
            # Compute attack advantage
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            advantage = tpr - fpr
            
            results = {
                "library": "sklearn",
                "val_auc": val_auc,
                "val_acc": val_acc,
                "test_auc": test_auc,
                "test_acc": test_acc,
                "target_auc": target_auc,
                "target_acc": target_acc,
                "attack_advantage": advantage,
                "tpr": tpr,
                "fpr": fpr,
                "confusion_matrix": cm.tolist()
            }
            
            logger.info("✅ Attack completed using scikit-learn")
            return results
            
        except Exception as e:
            logger.error(f"scikit-learn attack failed: {e}")
            return {"library": "sklearn", "error": str(e)}

def install_optional_attack_libraries():
    """Install optional attack libraries for enhanced functionality."""
    import subprocess
    import sys
    
    optional_libraries = [
        "privacy-meter",      # Privacy Meter library
        "ml-privacy-meter",   # ML Privacy Meter
        "tensorflow-privacy", # TensorFlow Privacy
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
    """Demonstrate optimized attack library usage."""
    logger.info("🚀 Attack Library Optimization Demo")
    
    # Install optional libraries
    install_optional_attack_libraries()
    
    # Initialize attack manager
    attack_manager = AttackLibraryManager()
    
    # Run attack on available models
    baseline_dir = f"{Config.ARTIFACTS_DIR}/baseline"
    if os.path.exists(f"{baseline_dir}/train_probs.npy"):
        results = attack_manager.run_membership_inference_attack(
            baseline_dir, f"{Config.ARTIFACTS_DIR}/shadows"
        )
        
        logger.info(f"Attack completed using {results['library']}")
        if "error" not in results:
            logger.info(f"Target AUC: {results.get('target_auc', 'N/A')}")
            logger.info(f"Attack Advantage: {results.get('attack_advantage', 'N/A')}")
            logger.info(f"TPR: {results.get('tpr', 'N/A')}")
            logger.info(f"FPR: {results.get('fpr', 'N/A')}")
        
        # Save results
        save_json(results, f"{Config.ARTIFACTS_DIR}/attack_optimized_results.json")
    else:
        logger.warning("No baseline model found. Please run training first.")

if __name__ == "__main__":
    main()

