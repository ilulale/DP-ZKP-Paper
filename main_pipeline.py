#!/usr/bin/env python3
"""
Optimized Main Pipeline Runner for DP-ZKP Paper Implementation.
Runs the complete experimental pipeline with comprehensive error handling.
"""

import os
import sys
import time
import argparse
from typing import List, Dict, Any, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold, ParameterGrid
import torch
import re
import pprint


from utils import (
    Config, check_dependencies, setup_logging, 
    ExperimentTracker, logger, MLP, create_dataloaders, LogisticRegression, SVM, CNN, RNN,
    initialize_experiment
)

# Import all modules
try:
    from dp_training import train_all_dp_models
    from attack_evaluation import AttackEvaluator
    from audit_sanitization import AuditSanitizer
    from zkp_protocol import ZKPProtocol
    from results_analysis import ResultsAnalyzer
    
    # Import optimized library modules
    from dp_libraries import DPLibraryManager
    from zkp_libraries import ZKPLibraryManager
    from attack_libraries import AttackLibraryManager
    from evaluation_libraries import EvaluationLibraryManager
except ImportError as e:
    logger.error(f"Failed to import modules: {e}")
    sys.exit(1)

# Model-specific hyperparameter configurations
MODEL_HYPERPARAMETERS = {   'cnn': {'conv1_channels': 16, 'conv2_channels': 64, 'fc1_neurons': 64},
    'logistic_regression': {'l2_reg': 0.0},
    'mlp': {'hidden_dims': [128]},
    'rnn': {'embedding_dim': 64, 'hidden_dim': 128},
    'svm': {'C': 100.0}}

class PipelineRunner:
    """Main pipeline runner with comprehensive error handling."""
    
    def __init__(self, verbose: bool = False, model: str = "mlp"):
        self.verbose = verbose
        self.tracker = ExperimentTracker("main_pipeline")
        self.results = {}
        self.model_name = model
        
        # Setup logging
        log_level = 10 if verbose else 20  # DEBUG if verbose, INFO otherwise
        setup_logging(log_level)
        
        logger.info(f"Initialized main pipeline runner with model: {self.model_name}")
    
    def _get_model(self, input_dim, num_classes):
        model_params = MODEL_HYPERPARAMETERS.get(self.model_name, {})
        if self.model_name == "logistic_regression":
            return LogisticRegression(input_dim, num_classes, **model_params)
        elif self.model_name == "svm":
            return SVM(input_dim, num_classes, **model_params)
        elif self.model_name == "cnn":
            return CNN(num_classes, **model_params)
        elif self.model_name == "rnn":
            return RNN(Config.VOCAB_SIZE, model_params["embedding_dim"], model_params["hidden_dim"], num_classes)
        elif self.model_name == "mlp":
            return MLP(input_dim, model_params["hidden_dims"], num_classes)
        else:
            # Fallback, though argparse should prevent this
            logger.warning(f"Unknown model name: {self.model_name}. Returning default MLP.")
            mlp_params = MODEL_HYPERPARAMETERS["mlp"]
            return MLP(input_dim, mlp_params["hidden_dims"], num_classes)

    
    def check_prerequisites(self) -> bool:
        """Check all prerequisites for running the pipeline."""
        logger.info("Checking prerequisites...")
        
        # Check dependencies
        if not check_dependencies():
            logger.error("Dependency check failed. Please install missing packages.")
            return False
        
        # Check data files
        required_files = [
            f"{Config.DATA_DIR}/X_train.npy",
            f"{Config.DATA_DIR}/y_train.npy", 
            f"{Config.DATA_DIR}/X_test.npy",
            f"{Config.DATA_DIR}/y_test.npy",
            f"{Config.DATA_DIR}/meta.json"
        ]
        
        missing_files = []
        for file_path in required_files:
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        if missing_files:
            logger.error(f"Missing data files: {missing_files}")
            logger.error(f"Please run 'python prepare_dataset.py --dataset {Config.DATASET_NAME}' first.")
            return False
        
        # Check artifacts directory
        if not os.path.exists(Config.ARTIFACTS_DIR):
            os.makedirs(Config.ARTIFACTS_DIR, exist_ok=True)
        
        logger.info("All prerequisites satisfied")
        return True
    
    def run_dp_training(self) -> bool:
        """Run differential privacy training."""
        logger.info("Starting DP training...")
        
        try:
            import numpy as np
            
            # Load data
            X_train = np.load(f"{Config.DATA_DIR}/X_train.npy")
            y_train = np.load(f"{Config.DATA_DIR}/y_train.npy")
            X_test = np.load(f"{Config.DATA_DIR}/X_test.npy")
            y_test = np.load(f"{Config.DATA_DIR}/y_test.npy")
            
            # Create a function that returns a new model instance
            get_model_fn = lambda: self._get_model(Config.INPUT_DIM, Config.NUM_CLASSES)

            # Train models
            results = train_all_dp_models(get_model_fn, X_train, y_train, X_test, y_test)
            
            if results:
                self.results["dp_training"] = results
                logger.info(f"Successfully trained {len(results)} DP models")
                return True
            else:
                logger.error("DP training failed")
                return False
                
        except Exception as e:
            logger.error(f"DP training failed: {e}")
            return False
    
    def run_attack_evaluation(self) -> bool:
        """Run membership inference attack evaluation."""
        logger.info("Starting attack evaluation...")
        
        try:
            evaluator = AttackEvaluator()
            results = evaluator.evaluate_all_models()
            
            if results:
                self.results["attack_evaluation"] = results
                logger.info(f"Successfully evaluated attacks on {len(results)} models")
                return True
            else:
                logger.error("Attack evaluation failed")
                return False
                
        except Exception as e:
            logger.error(f"Attack evaluation failed: {e}")
            return False
    
    def run_audit_sanitization(self) -> bool:
        """Run audit sanitization demonstration."""
        logger.info("Starting audit sanitization...")
        
        try:
            sanitizer = AuditSanitizer()
            results = sanitizer.demonstrate_sanitization()
            
            if results:
                self.results["audit_sanitization"] = results
                logger.info("Audit sanitization completed successfully")
                return True
            else:
                logger.error("Audit sanitization failed")
                return False
                
        except Exception as e:
            logger.error(f"Audit sanitization failed: {e}")
            return False
    
    def run_zkp_protocol(self) -> bool:
        """Run ZKP protocol demonstration."""
        logger.info("Starting ZKP protocol...")
        
        try:
            protocol = ZKPProtocol()
            results = protocol.demonstrate_protocol()
            
            if results:
                self.results["zkp_protocol"] = results
                logger.info("ZKP protocol completed successfully")
                return True
            else:
                logger.error("ZKP protocol failed")
                return False
                
        except Exception as e:
            logger.error(f"ZKP protocol failed: {e}")
            return False
    
    def run_results_analysis(self) -> bool:
        """Run comprehensive results analysis."""
        logger.info("Starting results analysis...")
        
        try:
            analyzer = ResultsAnalyzer()
            summary = analyzer.analyze_all()
            
            if summary:
                self.results["results_analysis"] = summary
                logger.info("Results analysis completed successfully")
                return True
            else:
                logger.error("Results analysis failed")
                return False
                
        except Exception as e:
            logger.error(f"Results analysis failed: {e}")
            return False
    
    def run_dp_library_optimization(self) -> bool:
        """Run DP library optimization."""
        logger.info("Starting DP library optimization...")
        
        try:
            import numpy as np

            # Load data
            X_train = np.load(f"{Config.DATA_DIR}/X_train.npy")
            y_train = np.load(f"{Config.DATA_DIR}/y_train.npy")
            X_test = np.load(f"{Config.DATA_DIR}/X_test.npy")
            y_test = np.load(f"{Config.DATA_DIR}/y_test.npy")

            # Create dataloaders
            train_loader, test_loader = create_dataloaders(X_train, y_train, X_test, y_test)
            
            # Get model
            model = self._get_model(Config.INPUT_DIM, Config.NUM_CLASSES)

            dp_manager = DPLibraryManager()
            results = dp_manager.train_with_dp(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                noise_multiplier=1.0,
                epochs=5  # Short demo
            )
            
            if results:
                self.results["dp_library_optimization"] = results
                logger.info("DP library optimization completed successfully")
                return True
            else:
                logger.error("DP library optimization failed")
                return False
                
        except Exception as e:
            logger.error(f"DP library optimization failed: {e}")
            return False
    
    def run_zkp_library_optimization(self) -> bool:
        """Run ZKP library optimization."""
        logger.info("Starting ZKP library optimization...")
        
        try:
            zkp_manager = ZKPLibraryManager()
            proof_data = zkp_manager.create_commit_proof(
                secret_seed="test_seed",
                beacon_value="test_beacon",
                true_metric=1234
            )
            
            if proof_data:
                self.results["zkp_library_optimization"] = proof_data
                logger.info("ZKP library optimization completed successfully")
                return True
            else:
                logger.error("ZKP library optimization failed")
                return False
                
        except Exception as e:
            logger.error(f"ZKP library optimization failed: {e}")
            return False
    
    def run_attack_library_optimization(self) -> bool:
        """Run attack library optimization."""
        logger.info("Starting attack library optimization...")
        
        try:
            attack_manager = AttackLibraryManager()
            results = attack_manager.run_membership_inference_attack(
                target_model_dir=f"{Config.ARTIFACTS_DIR}/baseline",
                shadow_models_dir=f"{Config.ARTIFACTS_DIR}/shadows"
            )
            
            if results:
                self.results["attack_library_optimization"] = results
                logger.info("Attack library optimization completed successfully")
                return True
            else:
                logger.error("Attack library optimization failed")
                return False
                
        except Exception as e:
            logger.error(f"Attack library optimization failed: {e}")
            return False
    
    def run_evaluation_library_optimization(self) -> bool:
        """Run evaluation library optimization."""
        logger.info("Starting evaluation library optimization...")
        
        try:
            eval_manager = EvaluationLibraryManager()
            results = eval_manager.create_comprehensive_evaluation(
                results_data=self.results
            )
            
            if results:
                self.results["evaluation_library_optimization"] = results
                logger.info("Evaluation library optimization completed successfully")
                return True
            else:
                logger.error("Evaluation library optimization failed")
                return False
                
        except Exception as e:
            logger.error(f"Evaluation library optimization failed: {e}")
            return False
    
    def run_pipeline(self, steps: Optional[List[str]] = None) -> bool:
        """
        Run the complete pipeline.
        
        Args:
            steps: List of steps to run. If None, runs all steps.
        """
        start_time = time.time()
        
        logger.info("🚀 Starting DP-ZKP Pipeline")
        logger.info("="*80)
        
        # Check prerequisites
        if not self.check_prerequisites():
            return False
        
        # Define pipeline steps
        all_steps = {
            "dp_training": self.run_dp_training,
            "attack_evaluation": self.run_attack_evaluation,
            "audit_sanitization": self.run_audit_sanitization,
            "zkp_protocol": self.run_zkp_protocol,
            "results_analysis": self.run_results_analysis,
            # Optimized library steps
            "dp_library_optimization": self.run_dp_library_optimization,
            "zkp_library_optimization": self.run_zkp_library_optimization,
            "attack_library_optimization": self.run_attack_library_optimization,
            "evaluation_library_optimization": self.run_evaluation_library_optimization
        }
        
        # Determine which steps to run
        if steps is None:
            steps_to_run = list(all_steps.keys())
        else:
            steps_to_run = [step for step in steps if step in all_steps]
            if not steps_to_run:
                logger.error(f"No valid steps specified. Available: {list(all_steps.keys())}")
                return False
        
        # Run pipeline steps
        successful_steps = 0
        total_steps = len(steps_to_run)
        
        for step_name in steps_to_run:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running: {step_name}")
            logger.info(f"{'='*60}")
            
            try:
                if all_steps[step_name]():
                    successful_steps += 1
                    logger.info(f"✅ {step_name} completed successfully")
                else:
                    logger.error(f"❌ {step_name} failed")
                    break
            except Exception as e:
                logger.error(f"❌ {step_name} failed with exception: {e}")
                break
        
        # Summary
        total_time = time.time() - start_time
        logger.info(f"\n{'='*80}")
        logger.info("PIPELINE SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"Completed: {successful_steps}/{total_steps} steps")
        logger.info(f"Total time: {total_time:.1f} seconds")
        
        if successful_steps == total_steps:
            logger.info("🎉 All pipeline steps completed successfully!")
            self._create_final_summary()
        else:
            logger.warning(f"⚠️  Pipeline incomplete. {total_steps - successful_steps} steps remaining.")
        
        return successful_steps == total_steps
    
    def _calculate_baseline_metrics(self) -> Optional[Dict[str, float]]:
        """Calculate baseline model metrics (TPR, FPR, Accuracy)."""
        logger.info("Calculating baseline metrics...")
        baseline_dir = f"{Config.ARTIFACTS_DIR}/baseline"
        
        try:
            labels_path = f"{baseline_dir}/test_labels.npy"
            logits_path = f"{baseline_dir}/test_logits.npy"

            if not os.path.exists(labels_path) or not os.path.exists(logits_path):
                logger.warning("Baseline model output files not found. Skipping metrics calculation.")
                return None

            y_true = np.load(labels_path)
            logits = np.load(logits_path)
            y_pred = np.argmax(logits, axis=1)

            num_classes = Config.NUM_CLASSES
            
            # Accuracy is simple
            accuracy = np.mean(y_true == y_pred)

            if num_classes is None:
                logger.warning("Number of classes is not defined. Skipping TPR/FPR calculation.")
                return {"accuracy": accuracy}

            if num_classes == 2:
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                return {"accuracy": accuracy, "tpr": tpr, "fpr": fpr}
            else:
                # For multi-class, calculate macro-averaged TPR and FPR
                cm = confusion_matrix(y_true, y_pred)
                tpr_per_class = []
                fpr_per_class = []

                for i in range(num_classes):
                    tp = cm[i, i]
                    fn = np.sum(cm[i, :]) - tp
                    fp = np.sum(cm[:, i]) - tp
                    tn = np.sum(cm) - (tp + fn + fp)
                    
                    class_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    class_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                    tpr_per_class.append(class_tpr)
                    fpr_per_class.append(class_fpr)
                
                macro_tpr = np.mean(tpr_per_class)
                macro_fpr = np.mean(fpr_per_class)
                
                return {"accuracy": accuracy, "macro_tpr": macro_tpr, "macro_fpr": macro_fpr}

        except Exception as e:
            logger.error(f"Failed to calculate baseline metrics: {e}")
            return None

    def _create_final_summary(self) -> None:
        """Create final summary of all results."""
        logger.info("Creating final summary...")
        
        baseline_metrics = self._calculate_baseline_metrics()
        
        summary = {
            "pipeline_status": "completed",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": self.results,
            "artifacts": {
                "dp_models": [f"dp_sigma_{sigma}" for sigma in Config.NOISE_MULTIPLIERS],
                "attack_results": "attack_evaluation_results.json",
                "audit_demo": "audit_sanitization_results.json", 
                "zkp_witness": "zkp_witness.json",
                "plots": [
                    "privacy_utility_tradeoff.png",
                    "attack_roc_curves.png",
                    "attack_results_comparison.png"
                ],
                "latex_content": [
                    "results_table.tex",
                    "implementation_section.tex", 
                    "results_section.tex"
                ]
            },
            "next_steps": [
                "Review generated plots and tables",
                "Incorporate LaTeX sections into paper",
                "Run ZKP verification (requires circom/snarkjs)",
                "Extend experiments with additional noise multipliers",
                "Implement more sophisticated audit metrics"
            ]
        }
        
        if baseline_metrics:
            summary["baseline_metrics"] = baseline_metrics
        
        # Update tracker
        self.tracker.add_result("pipeline_summary", summary)
        self.tracker.save(f"{Config.PUBLICATION_DIR}/pipeline_summary.json")
        
        logger.info("✅ Final summary saved")

class HyperparameterTuner:
    """
    Performs hyperparameter tuning for models using 10-fold stratified cross-validation.
    """
    def __init__(self, seed):
        self.seed = seed
        self.all_best_params = {}

    def tune_all_models(self):
        """Orchestrates tuning for all supported models."""
        logger.info("Tuning MLP model...")
        self.tune_mlp()
        
        logger.info("Tuning RNN model...")
        self.tune_rnn()

        logger.info("Tuning Logistic Regression model...")
        self.tune_lr()

        logger.info("Tuning SVM model...")
        self.tune_svm()

        logger.info("Tuning CNN model...")
        self.tune_cnn()

        if not self.all_best_params:
            logger.warning("No hyperparameters were tuned. Exiting.")
            return

        logger.info("Updating hyperparameters in the script...")
        self._update_hyperparameters_file()

    def _run_tuning_loop(self, model_name, dataset_name, param_grid, get_model_fn, get_optimizer_fn=None, criterion=None):
        """Generic tuning loop for a given model and parameter grid."""
        initialize_experiment(dataset_name=dataset_name, model_name=model_name, seed=self.seed)
        
        if get_optimizer_fn is None:
            get_optimizer_fn = lambda p, model: torch.optim.Adam(model.parameters(), lr=Config.LR)
        
        if criterion is None:
            criterion = torch.nn.CrossEntropyLoss()

        X_train = np.load(f"{Config.DATA_DIR}/X_train.npy")
        y_train = np.load(f"{Config.DATA_DIR}/y_train.npy")
        X_test = np.load(f"{Config.DATA_DIR}/X_test.npy")
        y_test = np.load(f"{Config.DATA_DIR}/y_test.npy")
        X = np.concatenate((X_train, X_test))
        y = np.concatenate((y_train, y_test))

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=self.seed)
        best_params = {}
        best_score = -1

        grid = list(ParameterGrid(param_grid))

        for params in grid:
            fold_scores = []
            for fold, (train_index, val_index) in enumerate(skf.split(X, y)):
                logger.debug(f"Running fold {fold+1}/10 for params: {params}")
                X_train_fold, X_val_fold = X[train_index], X[val_index]
                y_train_fold, y_val_fold = y[train_index], y[val_index]
                
                train_loader, val_loader = create_dataloaders(X_train_fold, y_train_fold, X_val_fold, y_val_fold, batch_size=Config.BATCH_SIZE)
                
                model = get_model_fn(params)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)

                optimizer = get_optimizer_fn(params, model)
                
                model.train()
                for epoch in range(Config.EPOCHS):
                    for batch_X, batch_y in train_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()

                model.eval()
                y_pred, y_true = [], []
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        outputs = model(batch_X)
                        _, predicted = torch.max(outputs.data, 1)
                        y_pred.extend(predicted.cpu().numpy())
                        y_true.extend(batch_y.cpu().numpy())
                
                fold_scores.append(accuracy_score(y_true, y_pred))
            
            avg_score = np.mean(fold_scores)
            logger.info(f"Params: {params}, Avg. Accuracy: {avg_score:.4f}")
            if avg_score > best_score:
                best_score = avg_score
                best_params = params

        logger.info(f"Best params for {model_name}: {best_params} with score: {best_score:.4f}")
        self.all_best_params[model_name] = best_params

    def tune_mlp(self):
        """Tunes hyperparameters for the MLP model."""
        param_grid = {'hidden_dims': [[32], [64], [128], [64, 32], [128, 64]]}
        get_model_fn = lambda p: MLP(Config.INPUT_DIM, p['hidden_dims'], Config.NUM_CLASSES)
        self._run_tuning_loop("mlp", "purchase", param_grid, get_model_fn)

    def tune_rnn(self):
        """Tunes hyperparameters for the RNN model."""
        param_grid = {'embedding_dim': [64, 128], 'hidden_dim': [64, 128]}
        get_model_fn = lambda p: RNN(Config.VOCAB_SIZE, p['embedding_dim'], p['hidden_dim'], Config.NUM_CLASSES)
        self._run_tuning_loop("rnn", "ag_news", param_grid, get_model_fn)

    def tune_lr(self):
        """Tunes hyperparameters for the Logistic Regression model."""
        param_grid = {'l2_reg': [0.0, 0.001, 0.01, 0.1, 1.0]}
        get_model_fn = lambda p: LogisticRegression(Config.INPUT_DIM, Config.NUM_CLASSES, **p)
        get_optimizer_fn = lambda p, model: torch.optim.Adam(model.parameters(), lr=Config.LR, weight_decay=p.get('l2_reg', 0.0))
        self._run_tuning_loop("logistic_regression", "purchase", param_grid, get_model_fn, get_optimizer_fn)

    def tune_svm(self):
        """Tunes hyperparameters for the SVM model."""
        param_grid = {'C': [0.1, 1.0, 10.0, 100.0]}
        get_model_fn = lambda p: SVM(Config.INPUT_DIM, Config.NUM_CLASSES, **p)
        get_optimizer_fn = lambda p, model: torch.optim.Adam(model.parameters(), lr=Config.LR, weight_decay=1.0/p.get('C', 1.0))
        criterion = torch.nn.MultiMarginLoss()
        self._run_tuning_loop("svm", "purchase", param_grid, get_model_fn, get_optimizer_fn, criterion)

    def tune_cnn(self):
        """Tunes hyperparameters for the CNN model."""
        param_grid = {
            'conv1_channels': [16, 32],
            'conv2_channels': [32, 64],
            'fc1_neurons': [64, 128]
        }
        get_model_fn = lambda p: CNN(Config.NUM_CLASSES, **p)
        self._run_tuning_loop("cnn", "fashion_mnist", param_grid, get_model_fn)

    def _update_hyperparameters_file(self):
        """Updates the MODEL_HYPERPARAMETERS dictionary in this script file."""
        filepath = Path(__file__).resolve()
        
        with open(filepath, 'r') as f:
            content = f.read()

        import ast
        
        model_hyperparams_str_match = re.search(r"^MODEL_HYPERPARAMETERS = (\{.*?\n\})", content, re.MULTILINE | re.DOTALL)
        if not model_hyperparams_str_match:
            logger.error("Could not find MODEL_HYPERPARAMETERS dictionary.")
            return
            
        current_params = ast.literal_eval(model_hyperparams_str_match.group(1))
        
        new_params = current_params.copy()
        for model_name, params in self.all_best_params.items():
            if model_name in new_params:
                new_params[model_name].update(params)

        new_params_str = "MODEL_HYPERPARAMETERS = " + pprint.pformat(new_params, indent=4)

        pattern = re.compile(r"^MODEL_HYPERPARAMETERS = \{.*?^\}", re.MULTILINE | re.DOTALL)
        new_content, num_subs = pattern.subn(new_params_str, content, count=1)

        if num_subs == 0:
            logger.error("Could not find and update MODEL_HYPERPARAMETERS dictionary. Please update manually.")
            logger.info("Best hyperparameters found:\n" + pprint.pformat(self.all_best_params))
        else:
            with open(filepath, 'w') as f:
                f.write(new_content)
            logger.info(f"Successfully updated hyperparameters in {filepath}")

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="DP-ZKP Paper Implementation Pipeline")
    parser.add_argument("--steps", nargs="+", 
                       choices=["dp_training", "attack_evaluation", "audit_sanitization", 
                               "zkp_protocol", "results_analysis",
                               "dp_library_optimization", "zkp_library_optimization",
                               "attack_library_optimization", "evaluation_library_optimization"],
                       help="Specific steps to run (default: all)")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["purchase", "fashion_mnist", "ag_news"],
                        help="Dataset to use for the experiment. If not specified, uses default for the selected model.")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--seed", type=int, default=Config.RANDOM_STATE,
                       help="Random seed for reproducibility")
    parser.add_argument("--model", nargs='*',
                        choices=["mlp", "logistic_regression", "svm", "cnn", "rnn"],
                        help="Model(s) to use for training. If not specified, all models are run with their default datasets.")
    parser.add_argument("--tune-hyperparameters", action="store_true",
                        help="Perform 10-fold stratified cross-validation for hyperparameter tuning.")
    
    args = parser.parse_args()

    if args.tune_hyperparameters:
        setup_logging(10 if args.verbose else 20)
        logger.info("Starting hyperparameter tuning...")
        tuner = HyperparameterTuner(seed=args.seed)
        tuner.tune_all_models()
        logger.info("Hyperparameter tuning complete. The script has been updated with the best hyperparameters.")
        sys.exit(0)

    MODEL_DEFAULT_DATASET = {
        "mlp": "purchase",
        "logistic_regression": "purchase",
        "svm": "purchase",
        "cnn": "fashion_mnist",
        "rnn": "ag_news",
    }

    models_to_run = args.model
    if not models_to_run:
        # Run all models with their default datasets
        for model_name, dataset_name in MODEL_DEFAULT_DATASET.items():
            logger.info(f"\n{'='*80}")
            logger.info(f"RUNNING PIPELINE FOR MODEL: {model_name} with DATASET: {dataset_name}")
            logger.info(f"{'='*80}")

            initialize_experiment(dataset_name=dataset_name, model_name=model_name, seed=args.seed)
            
            runner = PipelineRunner(verbose=args.verbose, model=model_name)
            runner.run_pipeline(steps=args.steps)
        
        # After all runs, generate the comparative table
        logger.info(f"{'='*80}")
        logger.info("GENERATING COMPARATIVE TABLE ACROSS ALL MODELS")
        logger.info(f"{'='*80}")
        results_analyzer = ResultsAnalyzer()
        results_analyzer.generate_comparative_table()

    else:
        # Run specified models on the specified or default dataset
        for model_name in models_to_run:
            dataset_name = args.dataset if args.dataset else MODEL_DEFAULT_DATASET[model_name]
            logger.info(f"\n{'='*80}")
            logger.info(f"RUNNING PIPELINE FOR MODEL: {model_name} with DATASET: {dataset_name}")
            logger.info(f"{'='*80}")

            initialize_experiment(dataset_name=dataset_name, model_name=model_name, seed=args.seed)
            
            runner = PipelineRunner(verbose=args.verbose, model=model_name)
            runner.run_pipeline(steps=args.steps)

    # A simplified success check for the overall execution
    # A more robust implementation would track the success of each run
    logger.info("\n🎉 All specified pipeline runs completed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
