#!/usr/bin/env python3
"""
Comprehensive DP Training Optimization Experiments
Systematic testing of improved DP-SGD implementations
"""

import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd

from utils import Config, set_seed, setup_logging, save_json, load_json
from improved_dp_training import ImprovedDPTrainer

class DPOptimizationExperiments:
    """Comprehensive experiments for DP training optimization."""
    
    def __init__(self):
        self.setup_logging()
        self.results = {}
        self.experiment_configs = self._define_experiment_configs()
        
    def setup_logging(self):
        """Setup logging for experiments."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def _define_experiment_configs(self) -> Dict[str, Dict[str, Any]]:
        """Define comprehensive experiment configurations."""
        
        return {
            # Baseline experiments
            'baseline': {
                'learning_rate': 0.01,
                'batch_size': 64,
                'noise_multiplier': 0.0,  # No DP
                'max_grad_norm': 1.0,
                'weight_decay': 1e-4,
                'use_pca': False,
                'description': 'Baseline non-DP training'
            },
            
            # Learning rate experiments
            'lr_experiments': {
                'learning_rates': [0.001, 0.002, 0.005, 0.01, 0.02],
                'batch_size': 64,
                'noise_multiplier': 0.5,
                'max_grad_norm': 1.0,
                'weight_decay': 1e-4,
                'use_pca': False,
                'description': 'Learning rate optimization'
            },
            
            # Batch size experiments
            'batch_size_experiments': {
                'learning_rate': 0.005,
                'batch_sizes': [16, 32, 64, 128, 256],
                'noise_multiplier': 0.5,
                'max_grad_norm': 1.0,
                'weight_decay': 1e-4,
                'use_pca': False,
                'description': 'Batch size optimization'
            },
            
            # Noise multiplier experiments
            'noise_experiments': {
                'learning_rate': 0.005,
                'batch_size': 64,
                'noise_multipliers': [0.1, 0.2, 0.5, 1.0, 2.0],
                'max_grad_norm': 1.0,
                'weight_decay': 1e-4,
                'use_pca': False,
                'description': 'Noise multiplier optimization'
            },
            
            # Gradient clipping experiments
            'clipping_experiments': {
                'learning_rate': 0.005,
                'batch_size': 64,
                'noise_multiplier': 0.5,
                'max_grad_norms': [0.5, 1.0, 1.5, 2.0, 3.0],
                'weight_decay': 1e-4,
                'use_pca': False,
                'description': 'Gradient clipping optimization'
            },
            
            # PCA experiments
            'pca_experiments': {
                'learning_rate': 0.005,
                'batch_size': 64,
                'noise_multiplier': 0.5,
                'max_grad_norm': 1.0,
                'weight_decay': 1e-4,
                'use_pca': True,
                'pca_components': [50, 100, 200, 300],
                'description': 'PCA dimensionality reduction'
            },
            
            # Combined optimization
            'combined_optimization': {
                'learning_rate': 0.002,
                'batch_size': 32,
                'noise_multiplier': 0.2,
                'max_grad_norm': 1.5,
                'weight_decay': 1e-3,
                'use_pca': True,
                'pca_components': 100,
                'description': 'Combined optimized configuration'
            }
        }
    
    def load_data(self) -> Tuple[np.ndarray, ...]:
        """Load and prepare data for experiments."""
        
        self.logger.info("Loading Purchase-100 dataset...")
        
        data_path = "purchase_splits"
        X_train = np.load(f"{data_path}/X_train.npy")
        X_test = np.load(f"{data_path}/X_test.npy")
        y_train = np.load(f"{data_path}/y_train.npy")
        y_test = np.load(f"{data_path}/y_test.npy")
        
        # Create validation set
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        self.logger.info(f"Data loaded: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def run_single_experiment(self, config: Dict[str, Any], 
                            X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
                            y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray,
                            experiment_name: str) -> Dict[str, Any]:
        """Run a single experiment with given configuration."""
        
        self.logger.info(f"Running experiment: {experiment_name}")
        
        # Create trainer
        trainer = ImprovedDPTrainer(config)
        
        # Train model
        results = trainer.train_single_config(
            X_train, X_test, y_train, y_test,
            config['learning_rate'],
            config['batch_size'],
            config['noise_multiplier'],
            config['max_grad_norm'],
            config['weight_decay'],
            epochs=30
        )
        
        # Evaluate on validation set
        val_accuracy = trainer.evaluate_model(
            trainer.create_optimized_model(X_train.shape[1], len(np.unique(y_train))),
            DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), 
                      batch_size=64, shuffle=False)
        )
        
        experiment_results = {
            'experiment_name': experiment_name,
            'config': config,
            'test_accuracy': results[0],
            'val_accuracy': val_accuracy,
            'epsilon': results[1],
            'description': config.get('description', '')
        }
        
        self.logger.info(f"Experiment {experiment_name} completed: "
                        f"Acc={results[0]:.2f}%, Val={val_accuracy:.2f}%, ε={results[1]:.2f}")
        
        return experiment_results
    
    def run_learning_rate_experiments(self, X_train: np.ndarray, X_val: np.ndarray, 
                                    X_test: np.ndarray, y_train: np.ndarray, 
                                    y_val: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
        """Run learning rate optimization experiments."""
        
        config = self.experiment_configs['lr_experiments']
        results = []
        
        for lr in config['learning_rates']:
            exp_config = config.copy()
            exp_config['learning_rate'] = lr
            exp_config['noise_multiplier'] = 0.5  # Fixed noise for fair comparison
            
            result = self.run_single_experiment(
                exp_config, X_train, X_val, X_test, y_train, y_val, y_test,
                f"lr_{lr}"
            )
            results.append(result)
        
        return results
    
    def run_batch_size_experiments(self, X_train: np.ndarray, X_val: np.ndarray, 
                                 X_test: np.ndarray, y_train: np.ndarray, 
                                 y_val: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
        """Run batch size optimization experiments."""
        
        config = self.experiment_configs['batch_size_experiments']
        results = []
        
        for batch_size in config['batch_sizes']:
            exp_config = config.copy()
            exp_config['batch_size'] = batch_size
            exp_config['noise_multiplier'] = 0.5  # Fixed noise for fair comparison
            
            result = self.run_single_experiment(
                exp_config, X_train, X_val, X_test, y_train, y_val, y_test,
                f"batch_{batch_size}"
            )
            results.append(result)
        
        return results
    
    def run_noise_experiments(self, X_train: np.ndarray, X_val: np.ndarray, 
                            X_test: np.ndarray, y_train: np.ndarray, 
                            y_val: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
        """Run noise multiplier optimization experiments."""
        
        config = self.experiment_configs['noise_experiments']
        results = []
        
        for noise_mult in config['noise_multipliers']:
            exp_config = config.copy()
            exp_config['noise_multiplier'] = noise_mult
            
            result = self.run_single_experiment(
                exp_config, X_train, X_val, X_test, y_train, y_val, y_test,
                f"noise_{noise_mult}"
            )
            results.append(result)
        
        return results
    
    def run_clipping_experiments(self, X_train: np.ndarray, X_val: np.ndarray, 
                               X_test: np.ndarray, y_train: np.ndarray, 
                               y_val: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
        """Run gradient clipping optimization experiments."""
        
        config = self.experiment_configs['clipping_experiments']
        results = []
        
        for max_grad_norm in config['max_grad_norms']:
            exp_config = config.copy()
            exp_config['max_grad_norm'] = max_grad_norm
            
            result = self.run_single_experiment(
                exp_config, X_train, X_val, X_test, y_train, y_val, y_test,
                f"clip_{max_grad_norm}"
            )
            results.append(result)
        
        return results
    
    def run_pca_experiments(self, X_train: np.ndarray, X_val: np.ndarray, 
                          X_test: np.ndarray, y_train: np.ndarray, 
                          y_val: np.ndarray, y_test: np.ndarray) -> List[Dict[str, Any]]:
        """Run PCA dimensionality reduction experiments."""
        
        config = self.experiment_configs['pca_experiments']
        results = []
        
        for pca_components in config['pca_components']:
            exp_config = config.copy()
            exp_config['pca_components'] = pca_components
            
            result = self.run_single_experiment(
                exp_config, X_train, X_val, X_test, y_train, y_val, y_test,
                f"pca_{pca_components}"
            )
            results.append(result)
        
        return results
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """Run all optimization experiments."""
        
        self.logger.info("Starting comprehensive DP optimization experiments...")
        
        # Load data
        X_train, X_val, X_test, y_train, y_val, y_test = self.load_data()
        
        # Run all experiment types
        all_results = {}
        
        # Learning rate experiments
        self.logger.info("Running learning rate experiments...")
        all_results['learning_rate'] = self.run_learning_rate_experiments(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Batch size experiments
        self.logger.info("Running batch size experiments...")
        all_results['batch_size'] = self.run_batch_size_experiments(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Noise multiplier experiments
        self.logger.info("Running noise multiplier experiments...")
        all_results['noise_multiplier'] = self.run_noise_experiments(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Gradient clipping experiments
        self.logger.info("Running gradient clipping experiments...")
        all_results['gradient_clipping'] = self.run_clipping_experiments(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # PCA experiments
        self.logger.info("Running PCA experiments...")
        all_results['pca'] = self.run_pca_experiments(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Combined optimization
        self.logger.info("Running combined optimization...")
        combined_config = self.experiment_configs['combined_optimization']
        all_results['combined'] = [self.run_single_experiment(
            combined_config, X_train, X_val, X_test, y_train, y_val, y_test,
            "combined_optimized"
        )]
        
        # Save results
        self.save_results(all_results)
        
        # Generate analysis
        self.analyze_results(all_results)
        
        return all_results
    
    def save_results(self, results: Dict[str, Any]) -> None:
        """Save experiment results."""
        
        os.makedirs("artifacts/dp_optimization", exist_ok=True)
        
        # Save detailed results
        save_json(results, "artifacts/dp_optimization/experiment_results.json")
        
        # Create summary table
        summary_data = []
        for exp_type, exp_results in results.items():
            for result in exp_results:
                summary_data.append({
                    'Experiment_Type': exp_type,
                    'Experiment_Name': result['experiment_name'],
                    'Test_Accuracy': result['test_accuracy'],
                    'Val_Accuracy': result['val_accuracy'],
                    'Epsilon': result['epsilon'],
                    'Learning_Rate': result['config'].get('learning_rate', 'N/A'),
                    'Batch_Size': result['config'].get('batch_size', 'N/A'),
                    'Noise_Multiplier': result['config'].get('noise_multiplier', 'N/A'),
                    'Max_Grad_Norm': result['config'].get('max_grad_norm', 'N/A'),
                    'PCA_Components': result['config'].get('pca_components', 'N/A')
                })
        
        df = pd.DataFrame(summary_data)
        df.to_csv("artifacts/dp_optimization/experiment_summary.csv", index=False)
        
        self.logger.info("Results saved to artifacts/dp_optimization/")
    
    def analyze_results(self, results: Dict[str, Any]) -> None:
        """Analyze and visualize experiment results."""
        
        self.logger.info("Analyzing experiment results...")
        
        # Create visualizations
        self.plot_learning_rate_results(results['learning_rate'])
        self.plot_batch_size_results(results['batch_size'])
        self.plot_noise_results(results['noise_multiplier'])
        self.plot_clipping_results(results['gradient_clipping'])
        self.plot_pca_results(results['pca'])
        self.plot_privacy_utility_tradeoff(results)
        
        # Find best configurations
        self.find_best_configurations(results)
    
    def plot_learning_rate_results(self, results: List[Dict[str, Any]]) -> None:
        """Plot learning rate optimization results."""
        
        lrs = [r['config']['learning_rate'] for r in results]
        accuracies = [r['test_accuracy'] for r in results]
        epsilons = [r['epsilon'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(lrs, accuracies, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Learning Rate')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Learning Rate vs Test Accuracy')
        ax1.set_xscale('log')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(lrs, epsilons, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Learning Rate')
        ax2.set_ylabel('Epsilon (ε)')
        ax2.set_title('Learning Rate vs Privacy Budget')
        ax2.set_xscale('log')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/learning_rate_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_batch_size_results(self, results: List[Dict[str, Any]]) -> None:
        """Plot batch size optimization results."""
        
        batch_sizes = [r['config']['batch_size'] for r in results]
        accuracies = [r['test_accuracy'] for r in results]
        epsilons = [r['epsilon'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(batch_sizes, accuracies, 'go-', linewidth=2, markersize=8)
        ax1.set_xlabel('Batch Size')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Batch Size vs Test Accuracy')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(batch_sizes, epsilons, 'mo-', linewidth=2, markersize=8)
        ax2.set_xlabel('Batch Size')
        ax2.set_ylabel('Epsilon (ε)')
        ax2.set_title('Batch Size vs Privacy Budget')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/batch_size_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_noise_results(self, results: List[Dict[str, Any]]) -> None:
        """Plot noise multiplier optimization results."""
        
        noise_mults = [r['config']['noise_multiplier'] for r in results]
        accuracies = [r['test_accuracy'] for r in results]
        epsilons = [r['epsilon'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(noise_mults, accuracies, 'co-', linewidth=2, markersize=8)
        ax1.set_xlabel('Noise Multiplier')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Noise Multiplier vs Test Accuracy')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(noise_mults, epsilons, 'yo-', linewidth=2, markersize=8)
        ax2.set_xlabel('Noise Multiplier')
        ax2.set_ylabel('Epsilon (ε)')
        ax2.set_title('Noise Multiplier vs Privacy Budget')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/noise_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_clipping_results(self, results: List[Dict[str, Any]]) -> None:
        """Plot gradient clipping optimization results."""
        
        clip_norms = [r['config']['max_grad_norm'] for r in results]
        accuracies = [r['test_accuracy'] for r in results]
        epsilons = [r['epsilon'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(clip_norms, accuracies, 'ko-', linewidth=2, markersize=8)
        ax1.set_xlabel('Max Gradient Norm')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Gradient Clipping vs Test Accuracy')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(clip_norms, epsilons, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Max Gradient Norm')
        ax2.set_ylabel('Epsilon (ε)')
        ax2.set_title('Gradient Clipping vs Privacy Budget')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/clipping_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_pca_results(self, results: List[Dict[str, Any]]) -> None:
        """Plot PCA optimization results."""
        
        pca_components = [r['config']['pca_components'] for r in results]
        accuracies = [r['test_accuracy'] for r in results]
        epsilons = [r['epsilon'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(pca_components, accuracies, 'mo-', linewidth=2, markersize=8)
        ax1.set_xlabel('PCA Components')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('PCA Components vs Test Accuracy')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(pca_components, epsilons, 'bo-', linewidth=2, markersize=8)
        ax2.set_xlabel('PCA Components')
        ax2.set_ylabel('Epsilon (ε)')
        ax2.set_title('PCA Components vs Privacy Budget')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/pca_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_privacy_utility_tradeoff(self, results: Dict[str, Any]) -> None:
        """Plot comprehensive privacy-utility tradeoff."""
        
        all_accuracies = []
        all_epsilons = []
        all_labels = []
        
        for exp_type, exp_results in results.items():
            for result in exp_results:
                all_accuracies.append(result['test_accuracy'])
                all_epsilons.append(result['epsilon'])
                all_labels.append(f"{exp_type}_{result['experiment_name']}")
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(all_epsilons, all_accuracies, c=range(len(all_accuracies)), 
                            cmap='viridis', s=100, alpha=0.7)
        
        plt.xlabel('Epsilon (ε)')
        plt.ylabel('Test Accuracy (%)')
        plt.title('Privacy-Utility Tradeoff: All Experiments')
        plt.xscale('log')
        plt.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Experiment Index')
        
        plt.tight_layout()
        plt.savefig('artifacts/dp_optimization/privacy_utility_tradeoff.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def find_best_configurations(self, results: Dict[str, Any]) -> None:
        """Find and report best configurations."""
        
        best_configs = {}
        
        for exp_type, exp_results in results.items():
            if not exp_results:
                continue
                
            # Find best accuracy
            best_acc = max(exp_results, key=lambda x: x['test_accuracy'])
            
            # Find best privacy (lowest epsilon with reasonable accuracy)
            reasonable_results = [r for r in exp_results if r['test_accuracy'] > 10]
            if reasonable_results:
                best_privacy = min(reasonable_results, key=lambda x: x['epsilon'])
            else:
                best_privacy = min(exp_results, key=lambda x: x['epsilon'])
            
            best_configs[exp_type] = {
                'best_accuracy': best_acc,
                'best_privacy': best_privacy
            }
        
        # Save best configurations
        save_json(best_configs, "artifacts/dp_optimization/best_configurations.json")
        
        # Print summary
        self.logger.info("\n" + "="*60)
        self.logger.info("BEST CONFIGURATIONS SUMMARY")
        self.logger.info("="*60)
        
        for exp_type, configs in best_configs.items():
            self.logger.info(f"\n{exp_type.upper()}:")
            self.logger.info(f"  Best Accuracy: {configs['best_accuracy']['test_accuracy']:.2f}% "
                           f"(ε={configs['best_accuracy']['epsilon']:.2f})")
            self.logger.info(f"  Best Privacy: {configs['best_privacy']['test_accuracy']:.2f}% "
                           f"(ε={configs['best_privacy']['epsilon']:.2f})")

def main():
    """Main function to run all optimization experiments."""
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Create experiment runner
    experiments = DPOptimizationExperiments()
    
    # Run all experiments
    results = experiments.run_all_experiments()
    
    print("\n" + "="*60)
    print("DP OPTIMIZATION EXPERIMENTS COMPLETED")
    print("="*60)
    print("Results saved to artifacts/dp_optimization/")
    print("Check the following files:")
    print("  - experiment_results.json: Detailed results")
    print("  - experiment_summary.csv: Summary table")
    print("  - best_configurations.json: Best configurations")
    print("  - *.png: Visualization plots")

if __name__ == "__main__":
    main()
