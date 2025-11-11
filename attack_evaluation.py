    #!/usr/bin/env python3
"""
Optimized Membership Inference Attack Evaluation Module.
Implements comprehensive attack evaluation with proper error handling.
"""

import os
import glob
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib

from utils import (
    Config, set_seed, build_attack_features, save_json, 
    load_json, ExperimentTracker, create_publication_plot,
    logger
)

class AttackEvaluator:
    """Comprehensive membership inference attack evaluator."""
    
    def __init__(self, random_state: int = Config.RANDOM_STATE):
        self.random_state = random_state
        self.attack_model = None
        self.scaler = None
        self.imputer = None
        self.tracker = ExperimentTracker("attack_evaluation")
        
        logger.info("Initialized attack evaluator")
    
    def _load_shadow_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and aggregate shadow model outputs."""
        shadow_dir = f"{Config.ARTIFACTS_DIR}/shadows"
        attack_X_list = []
        attack_y_list = []
        
        shadow_folders = sorted(glob.glob(f"{shadow_dir}/shadow_*"))
        if not shadow_folders:
            raise FileNotFoundError(f"No shadow models found in {shadow_dir}")
        
        logger.info(f"Found {len(shadow_folders)} shadow models")
        
        for sdir in shadow_folders:
            train_probs_path = f"{sdir}/train_probs.npy"
            test_probs_path = f"{sdir}/test_probs.npy"
            
            if not (os.path.exists(train_probs_path) and os.path.exists(test_probs_path)):
                logger.warning(f"Skipping {sdir} - missing probability files")
                continue
            
            try:
                train_probs = np.load(train_probs_path)
                test_probs = np.load(test_probs_path)
                
                # Build features
                X_train = build_attack_features(train_probs)
                X_test = build_attack_features(test_probs)
                
                attack_X_list.append(X_train)
                attack_y_list.append(np.ones(X_train.shape[0], dtype=np.int8))  # members
                attack_X_list.append(X_test)
                attack_y_list.append(np.zeros(X_test.shape[0], dtype=np.int8))  # non-members
                
            except Exception as e:
                logger.warning(f"Error loading shadow data from {sdir}: {e}")
                continue
        
        if not attack_X_list:
            raise ValueError("No valid shadow data found")
        
        attack_X = np.vstack(attack_X_list)
        attack_y = np.concatenate(attack_y_list)
        
        logger.info(f"Aggregated attack dataset: {attack_X.shape}")
        return attack_X, attack_y
    
    def _train_attack_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train attack model on shadow data."""
        logger.info("Training attack model on shadow data...")
        
        # Train/val/test split
        X_temp, X_test_att, y_temp, y_test_att = train_test_split(
            X, y, test_size=Config.TEST_SIZE, stratify=y, random_state=self.random_state
        )
        
        val_fraction_of_temp = Config.VAL_SIZE / (1 - Config.TEST_SIZE)
        X_train_att, X_val_att, y_train_att, y_val_att = train_test_split(
            X_temp, y_temp, test_size=val_fraction_of_temp, stratify=y_temp, 
            random_state=self.random_state
        )
        
        logger.info(f"Attack data split: train={X_train_att.shape}, val={X_val_att.shape}, test={X_test_att.shape}")
        
        # Preprocessing
        self.imputer = SimpleImputer(strategy='mean')
        X_train_imp = self.imputer.fit_transform(X_train_att)
        X_val_imp = self.imputer.transform(X_val_att)
        X_test_imp = self.imputer.transform(X_test_att)
        
        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train_imp)
        X_val_s = self.scaler.transform(X_val_imp)
        X_test_s = self.scaler.transform(X_test_imp)
        
        # Train attack model
        self.attack_model = LogisticRegression(
            max_iter=1000, 
            solver='lbfgs', 
            random_state=self.random_state
        )
        self.attack_model.fit(X_train_s, y_train_att)
        
        # Evaluate on validation
        val_proba = self.attack_model.predict_proba(X_val_s)[:, 1]
        val_auc = roc_auc_score(y_val_att, val_proba)
        val_pred = (val_proba >= 0.5).astype(int)
        val_acc = accuracy_score(y_val_att, val_pred)
        
        # Evaluate on test
        test_proba = self.attack_model.predict_proba(X_test_s)[:, 1]
        test_auc = roc_auc_score(y_test_att, test_proba)
        test_pred = (test_proba >= 0.5).astype(int)
        test_acc = accuracy_score(y_test_att, test_pred)
        
        logger.info(f"Attack model performance - Val AUC: {val_auc:.4f}, Test AUC: {test_auc:.4f}")
        
        # Save attack model
        attack_model_dir = f"{Config.ARTIFACTS_DIR}/attack_model"
        os.makedirs(attack_model_dir, exist_ok=True)
        
        joblib.dump(self.attack_model, f"{attack_model_dir}/attack_logreg.joblib")
        joblib.dump(self.scaler, f"{attack_model_dir}/attack_scaler.joblib")
        joblib.dump(self.imputer, f"{attack_model_dir}/attack_imputer.joblib")
        
        return {
            "val_auc": val_auc,
            "val_acc": val_acc,
            "test_auc": test_auc,
            "test_acc": test_acc
        }
    
    def _evaluate_on_target(self, target_dir: str, model_name: str) -> Dict[str, Any]:
        """Evaluate attack model on a target model."""
        logger.info(f"Evaluating attack on {model_name}...")
        
        try:
            # Load target model outputs
            train_probs = np.load(f"{target_dir}/train_probs.npy")
            test_probs = np.load(f"{target_dir}/test_probs.npy")
            
            # Build features
            X_members = build_attack_features(train_probs)
            X_nonmembers = build_attack_features(test_probs)
            
            X_target = np.vstack([X_members, X_nonmembers])
            y_target = np.concatenate([
                np.ones(X_members.shape[0], dtype=np.int8),  # members
                np.zeros(X_nonmembers.shape[0], dtype=np.int8)  # non-members
            ])
            
            # Preprocess
            X_target_imp = self.imputer.transform(X_target)
            X_target_s = self.scaler.transform(X_target_imp)
            
            # Predict
            target_proba = self.attack_model.predict_proba(X_target_s)[:, 1]
            target_pred = (target_proba >= 0.5).astype(int)
            
            # Compute metrics
            auc_score = roc_auc_score(y_target, target_proba)
            acc = accuracy_score(y_target, target_pred)
            cm = confusion_matrix(y_target, target_pred)
            
            # Compute attack advantage (TPR - FPR)
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            advantage = tpr - fpr
            
            logger.info(f"  AUC: {auc_score:.4f}, Advantage: {advantage:.4f}, TPR: {tpr:.4f}, FPR: {fpr:.4f}")
            
            return {
                "model_name": model_name,
                "auc": float(auc_score),
                "accuracy": float(acc),
                "tpr": float(tpr),
                "fpr": float(fpr),
                "advantage": float(advantage),
                "confusion_matrix": cm.tolist(),
                "predictions": target_pred.tolist(),
                "probabilities": target_proba.tolist()
            }
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            return None
    
    def _create_comparison_plots(self, results: List[Dict[str, Any]]) -> None:
        """Create comparison plots for attack results."""
        if len(results) < 2:
            logger.warning("Not enough results for comparison plots")
            return
        
        # Extract data for plotting
        models = [r["model_name"] for r in results]
        aucs = [r["auc"] for r in results]
        advantages = [r["advantage"] for r in results]
        
        # Try to extract epsilon values
        epsilons = []
        for model in models:
            if "sigma_" in model:
                sigma = float(model.split("sigma_")[1])
                eps_est = 10.0 / sigma  # rough approximation
                epsilons.append(eps_est)
            elif "baseline" in model:
                epsilons.append(100.0)  # high epsilon for non-DP
            else:
                epsilons.append(1.0)  # default
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: AUC vs Epsilon
        ax1.plot(epsilons, aucs, 'bo-', linewidth=2, markersize=8, label='Attack AUC')
        ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='Random (AUC=0.5)')
        ax1.set_xlabel('Epsilon (ε)')
        ax1.set_ylabel('Attack AUC')
        ax1.set_title('Attack AUC vs Privacy Budget')
        ax1.set_xscale('log')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Add model labels
        for i, model in enumerate(models):
            ax1.annotate(model.replace('artifacts/', ''), (epsilons[i], aucs[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # Plot 2: Attack Advantage vs Epsilon
        ax2.plot(epsilons, advantages, 'go-', linewidth=2, markersize=8, label='Attack Advantage')
        ax2.axhline(y=0.0, color='r', linestyle='--', alpha=0.7, label='No advantage')
        ax2.set_xlabel('Epsilon (ε)')
        ax2.set_ylabel('Attack Advantage (TPR - FPR)')
        ax2.set_title('Attack Advantage vs Privacy Budget')
        ax2.set_xscale('log')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add model labels
        for i, model in enumerate(models):
            ax2.annotate(model.replace('artifacts/', ''), (epsilons[i], advantages[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{Config.PUBLICATION_DIR}/attack_results_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Saved attack comparison plots")
    
    def evaluate_all_models(self) -> List[Dict[str, Any]]:
        """Evaluate attacks on all available models."""
        logger.info("Starting comprehensive attack evaluation...")
        
        # Train attack model on shadow data
        try:
            X_shadow, y_shadow = self._load_shadow_data()
            shadow_results = self._train_attack_model(X_shadow, y_shadow)
            self.tracker.add_result("shadow_training", shadow_results)
        except Exception as e:
            logger.error(f"Failed to train attack model: {e}")
            return []
        
        # Evaluate on different target models
        results = []
        
        # Baseline model
        baseline_dir = f"{Config.ARTIFACTS_DIR}/baseline"
        if os.path.exists(f"{baseline_dir}/train_probs.npy"):
            result = self._evaluate_on_target(baseline_dir, "baseline")
            if result:
                results.append(result)
        
        # DP models
        dp_dirs = sorted(glob.glob(f"{Config.ARTIFACTS_DIR}/dp_sigma_*"))
        for dp_dir in dp_dirs:
            if os.path.exists(f"{dp_dir}/train_probs.npy"):
                model_name = os.path.basename(dp_dir)
                result = self._evaluate_on_target(dp_dir, model_name)
                if result:
                    results.append(result)
        
        if not results:
            logger.error("No valid target models found for evaluation")
            return []
        
        # Save results
        save_json(results, f"{Config.PUBLICATION_DIR}/attack_evaluation_results.json")
        
        # Create comparison plots
        self._create_comparison_plots(results)
        
        # Log summary
        logger.info(f"{'='*60}")
        logger.info("Attack Evaluation Results")
        logger.info(f"{'='*60}")
        for result in results:
            logger.info(
                f"{result['model_name']:20s} | AUC: {result['auc']:.4f} | "
                f"Advantage: {result['advantage']:.4f} | TPR: {result['tpr']:.4f} | FPR: {result['fpr']:.4f}"
            )
        
        # Update tracker
        self.tracker.add_result("evaluation_results", results)
        self.tracker.save(f"{Config.PUBLICATION_DIR}/attack_evaluation_tracker.json")
        
        return results

def main():
    """Main function for standalone execution."""
    set_seed()
    
    evaluator = AttackEvaluator()
    results = evaluator.evaluate_all_models()
    
    if results:
        logger.info(f"Successfully evaluated attacks on {len(results)} models")
    else:
        logger.error("Attack evaluation failed")

if __name__ == "__main__":
    main()
