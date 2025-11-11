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
        if self.model_name == "logistic_regression":
            return LogisticRegression(input_dim, num_classes)
        elif self.model_name == "svm":
            return SVM(input_dim, num_classes)
        elif self.model_name == "cnn":
            return CNN(num_classes)
        elif self.model_name == "rnn":
            return RNN(Config.VOCAB_SIZE, Config.EMBEDDING_DIM, Config.HIDDEN_DIM, num_classes)
        return MLP(input_dim, Config.HIDDEN_DIMS, num_classes)
    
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
            logger.info(f"{ '='*60}")
            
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
        logger.info(f"{ '='*80}")
        logger.info(f"Completed: {successful_steps}/{total_steps} steps")
        logger.info(f"Total time: {total_time:.1f} seconds")
        
        if successful_steps == total_steps:
            logger.info("🎉 All pipeline steps completed successfully!")
            self._create_final_summary()
        else:
            logger.warning(f"⚠️  Pipeline incomplete. {total_steps - successful_steps} steps remaining.")
        
        return successful_steps == total_steps
    
    def _create_final_summary(self) -> None:
        """Create final summary of all results."""
        logger.info("Creating final summary...")
        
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
        
        # Update tracker
        self.tracker.add_result("pipeline_summary", summary)
        self.tracker.save(f"{Config.PUBLICATION_DIR}/pipeline_summary.json")
        
        logger.info("✅ Final summary saved")

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="DP-ZKP Paper Implementation Pipeline")
    parser.add_argument("--steps", nargs="+", 
                       choices=["dp_training", "attack_evaluation", "audit_sanitization", 
                               "zkp_protocol", "results_analysis",
                               "dp_library_optimization", "zkp_library_optimization",
                               "attack_library_optimization", "evaluation_library_optimization"],
                       help="Specific steps to run (default: all)")
    parser.add_argument("--dataset", type=str, default="purchase",
                        choices=["purchase", "fashion_mnist", "ag_news"],
                        help="Dataset to use for the experiment")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--seed", type=int, default=Config.RANDOM_STATE,
                       help="Random seed for reproducibility")
    parser.add_argument("--model", type=str, default="mlp",
                        choices=["mlp", "logistic_regression", "svm", "cnn", "rnn"],
                        help="Model to use for training")
    
    args = parser.parse_args()
    
    # Initialize experiment (sets up directories and seed)
    initialize_experiment(dataset_name=args.dataset, model_name=args.model, seed=args.seed)
    
    # Create and run pipeline
    runner = PipelineRunner(verbose=args.verbose, model=args.model)
    success = runner.run_pipeline(steps=args.steps)
    
    if success:
        logger.info("\n🎉 Pipeline completed successfully!")
        logger.info("Check the artifacts/ directory for all generated content.")
        sys.exit(0)
    else:
        logger.info("\n⚠️  Pipeline encountered issues.")
        logger.error("Check the output above for details on what went wrong.")
        sys.exit(1)


if __name__ == "__main__":
    main()
