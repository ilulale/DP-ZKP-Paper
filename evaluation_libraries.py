#!/usr/bin/env python3
"""
Optimized Evaluation and Metrics Implementation using Established Libraries.
Provides robust evaluation with multiple library support.
"""

import os
import glob
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, accuracy_score, roc_curve, auc, confusion_matrix,
    precision_score, recall_score, f1_score, classification_report
)

from utils import (
    Config, save_json, load_json, ExperimentTracker, 
    create_publication_plot, logger
)

class EvaluationLibraryManager:
    """Manages multiple evaluation libraries for robust analysis."""
    
    def __init__(self):
        self.available_libraries = self._check_available_libraries()
        self.tracker = ExperimentTracker("evaluation_library_optimization")
        
        logger.info(f"Available evaluation libraries: {list(self.available_libraries.keys())}")
    
    def _check_available_libraries(self) -> Dict[str, bool]:
        """Check which evaluation libraries are available."""
        libraries = {}
        
        # Check scikit-learn (always available)
        libraries['sklearn'] = True
        logger.info("✅ scikit-learn available")
        
        # Check scikit-plot
        try:
            import scikitplot
            libraries['scikit_plot'] = True
            logger.info("✅ scikit-plot available")
        except ImportError:
            libraries['scikit_plot'] = False
            logger.info("ℹ️ scikit-plot not available (optional)")
        
        # Check plotly
        try:
            import plotly
            import plotly.graph_objects as go
            import plotly.express as px
            libraries['plotly'] = True
            logger.info("✅ plotly available")
        except ImportError:
            libraries['plotly'] = False
            logger.info("ℹ️ plotly not available (optional)")
        
        # Check seaborn (already in requirements)
        libraries['seaborn'] = True
        logger.info("✅ seaborn available")
        
        # Check pandas (already in requirements)
        libraries['pandas'] = True
        logger.info("✅ pandas available")
        
        return libraries
    
    def create_comprehensive_evaluation(self, results_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create comprehensive evaluation using the best available libraries.
        """
        evaluation_results = {}
        
        # Basic metrics using scikit-learn
        evaluation_results['basic_metrics'] = self._compute_basic_metrics(results_data)
        
        # Advanced visualizations
        if self.available_libraries.get('scikit_plot', False):
            evaluation_results['advanced_plots'] = self._create_advanced_plots_scikit_plot(results_data)
        elif self.available_libraries.get('plotly', False):
            evaluation_results['interactive_plots'] = self._create_interactive_plots_plotly(results_data)
        else:
            evaluation_results['standard_plots'] = self._create_standard_plots(results_data)
        
        # Statistical analysis
        evaluation_results['statistical_analysis'] = self._perform_statistical_analysis(results_data)
        
        # Publication-ready outputs
        evaluation_results['publication_outputs'] = self._create_publication_outputs(results_data)
        
        return evaluation_results
    
    def _compute_basic_metrics(self, results_data: Dict[str, Any]) -> Dict[str, Any]:
        """Compute basic evaluation metrics using scikit-learn."""
        metrics = {}
        
        # Extract data from results
        models = results_data.get('models', [])
        if not models:
            logger.warning("No model data found for metrics computation")
            return metrics
        
        for model_data in models:
            model_name = model_data.get('model_name', 'unknown')
            
            # Extract predictions and labels if available
            if 'predictions' in model_data and 'labels' in model_data:
                y_true = np.array(model_data['labels'])
                y_pred = np.array(model_data['predictions'])
                y_proba = np.array(model_data.get('probabilities', y_pred))
                
                # Compute metrics
                model_metrics = {
                    'accuracy': accuracy_score(y_true, y_pred),
                    'precision': precision_score(y_true, y_pred, average='weighted'),
                    'recall': recall_score(y_true, y_pred, average='weighted'),
                    'f1_score': f1_score(y_true, y_pred, average='weighted'),
                    'auc': roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) == 2 else None
                }
                
                # Add confusion matrix
                cm = confusion_matrix(y_true, y_pred)
                model_metrics['confusion_matrix'] = cm.tolist()
                
                # Add classification report
                model_metrics['classification_report'] = classification_report(
                    y_true, y_pred, output_dict=True
                )
                
                metrics[model_name] = model_metrics
        
        logger.info("✅ Computed basic metrics using scikit-learn")
        return metrics
    
    def _create_advanced_plots_scikit_plot(self, results_data: Dict[str, Any]) -> Dict[str, str]:
        """Create advanced plots using scikit-plot."""
        try:
            import scikitplot as skplt
            
            plot_files = {}
            
            # Extract data for plotting
            models = results_data.get('models', [])
            for model_data in models:
                model_name = model_data.get('model_name', 'unknown')
                
                if 'predictions' in model_data and 'labels' in model_data:
                    y_true = np.array(model_data['labels'])
                    y_proba = np.array(model_data.get('probabilities', model_data['predictions']))
                    
                    # ROC curve
                    plt.figure(figsize=(8, 6))
                    skplt.metrics.plot_roc(y_true, y_proba.reshape(-1, 1))
                    roc_file = f"{Config.ARTIFACTS_DIR}/roc_curve_{model_name}_advanced.png"
                    plt.savefig(roc_file, dpi=300, bbox_inches='tight')
                    plt.close()
                    plot_files[f'roc_curve_{model_name}'] = roc_file
                    
                    # Precision-Recall curve
                    plt.figure(figsize=(8, 6))
                    skplt.metrics.plot_precision_recall(y_true, y_proba.reshape(-1, 1))
                    pr_file = f"{Config.ARTIFACTS_DIR}/precision_recall_{model_name}_advanced.png"
                    plt.savefig(pr_file, dpi=300, bbox_inches='tight')
                    plt.close()
                    plot_files[f'precision_recall_{model_name}'] = pr_file
            
            logger.info("✅ Created advanced plots using scikit-plot")
            return plot_files
            
        except Exception as e:
            logger.warning(f"scikit-plot plotting failed: {e}")
            return self._create_standard_plots(results_data)
    
    def _create_interactive_plots_plotly(self, results_data: Dict[str, Any]) -> Dict[str, str]:
        """Create interactive plots using plotly."""
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            from plotly.subplots import make_subplots
            
            plot_files = {}
            
            # Create interactive ROC curves
            models = results_data.get('models', [])
            fig = make_subplots(rows=1, cols=1, subplot_titles=['ROC Curves'])
            
            for model_data in models:
                model_name = model_data.get('model_name', 'unknown')
                
                if 'predictions' in model_data and 'labels' in model_data:
                    y_true = np.array(model_data['labels'])
                    y_proba = np.array(model_data.get('probabilities', model_data['predictions']))
                    
                    # Compute ROC curve
                    fpr, tpr, _ = roc_curve(y_true, y_proba)
                    roc_auc = auc(fpr, tpr)
                    
                    # Add ROC curve to plot
                    fig.add_trace(
                        go.Scatter(
                            x=fpr, y=tpr,
                            mode='lines',
                            name=f'{model_name} (AUC = {roc_auc:.3f})',
                            line=dict(width=2)
                        )
                    )
            
            # Add diagonal line
            fig.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Random',
                    line=dict(dash='dash', color='gray')
                )
            )
            
            fig.update_layout(
                title='Interactive ROC Curves',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                width=800, height=600
            )
            
            # Save as HTML
            html_file = f"{Config.ARTIFACTS_DIR}/interactive_roc_curves.html"
            fig.write_html(html_file)
            plot_files['interactive_roc'] = html_file
            
            # Also save as PNG
            png_file = f"{Config.ARTIFACTS_DIR}/interactive_roc_curves.png"
            fig.write_image(png_file, width=800, height=600, scale=2)
            plot_files['interactive_roc_png'] = png_file
            
            logger.info("✅ Created interactive plots using plotly")
            return plot_files
            
        except Exception as e:
            logger.warning(f"plotly plotting failed: {e}")
            return self._create_standard_plots(results_data)
    
    def _create_standard_plots(self, results_data: Dict[str, Any]) -> Dict[str, str]:
        """Create standard plots using matplotlib/seaborn."""
        plot_files = {}
        
        # Create ROC curves
        models = results_data.get('models', [])
        plt.figure(figsize=(10, 8))
        
        for model_data in models:
            model_name = model_data.get('model_name', 'unknown')
            
            if 'predictions' in model_data and 'labels' in model_data:
                y_true = np.array(model_data['labels'])
                y_proba = np.array(model_data.get('probabilities', model_data['predictions']))
                
                # Compute ROC curve
                fpr, tpr, _ = roc_curve(y_true, y_proba)
                roc_auc = auc(fpr, tpr)
                
                # Plot ROC curve
                plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        # Add diagonal line
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Random')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        roc_file = f"{Config.ARTIFACTS_DIR}/roc_curves_standard.png"
        plt.savefig(roc_file, dpi=300, bbox_inches='tight')
        plt.close()
        plot_files['roc_curves'] = roc_file
        
        logger.info("✅ Created standard plots using matplotlib/seaborn")
        return plot_files
    
    def _perform_statistical_analysis(self, results_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform statistical analysis on results."""
        analysis = {}
        
        # Extract metrics for statistical analysis
        models = results_data.get('models', [])
        if len(models) < 2:
            logger.warning("Need at least 2 models for statistical analysis")
            return analysis
        
        # Collect AUC scores
        auc_scores = []
        model_names = []
        
        for model_data in models:
            model_name = model_data.get('model_name', 'unknown')
            if 'predictions' in model_data and 'labels' in model_data:
                y_true = np.array(model_data['labels'])
                y_proba = np.array(model_data.get('probabilities', model_data['predictions']))
                
                if len(np.unique(y_true)) == 2:  # Binary classification
                    auc = roc_auc_score(y_true, y_proba)
                    auc_scores.append(auc)
                    model_names.append(model_name)
        
        if len(auc_scores) >= 2:
            # Statistical tests
            from scipy import stats
            
            # Paired t-test
            if len(auc_scores) == 2:
                t_stat, p_value = stats.ttest_rel([auc_scores[0]], [auc_scores[1]])
                analysis['paired_ttest'] = {
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'significant': p_value < 0.05
                }
            
            # Descriptive statistics
            analysis['descriptive_stats'] = {
                'mean_auc': float(np.mean(auc_scores)),
                'std_auc': float(np.std(auc_scores)),
                'min_auc': float(np.min(auc_scores)),
                'max_auc': float(np.max(auc_scores)),
                'model_names': model_names,
                'auc_scores': auc_scores
            }
        
        logger.info("✅ Performed statistical analysis")
        return analysis
    
    def _create_publication_outputs(self, results_data: Dict[str, Any]) -> Dict[str, str]:
        """Create publication-ready outputs."""
        outputs = {}
        
        # Create results table
        models = results_data.get('models', [])
        if models:
            # Create DataFrame
            df_data = []
            for model_data in models:
                model_name = model_data.get('model_name', 'unknown')
                row = {
                    'Model': model_name,
                    'Type': model_data.get('model_type', 'unknown'),
                    'Test_Accuracy': model_data.get('test_accuracy', 'N/A'),
                    'Attack_AUC': model_data.get('attack_auc', 'N/A'),
                    'Attack_Advantage': model_data.get('attack_advantage', 'N/A'),
                    'Epsilon': model_data.get('epsilon', 'N/A')
                }
                df_data.append(row)
            
            df = pd.DataFrame(df_data)
            
            # Save as CSV
            csv_file = f"{Config.ARTIFACTS_DIR}/results_table_optimized.csv"
            df.to_csv(csv_file, index=False)
            outputs['results_csv'] = csv_file
            
            # Save as LaTeX
            latex_file = f"{Config.ARTIFACTS_DIR}/results_table_optimized.tex"
            with open(latex_file, 'w', encoding='utf-8') as f:
                f.write(df.to_latex(index=False, escape=False))
            outputs['results_latex'] = latex_file
        
        logger.info("✅ Created publication outputs")
        return outputs

def install_optional_evaluation_libraries():
    """Install optional evaluation libraries for enhanced functionality."""
    import subprocess
    import sys
    
    optional_libraries = [
        "scikit-plot",    # Advanced plotting for ML
        "plotly",         # Interactive plots
        "scipy",          # Statistical analysis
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
    """Demonstrate optimized evaluation library usage."""
    logger.info("🚀 Evaluation Library Optimization Demo")
    
    # Install optional libraries
    install_optional_evaluation_libraries()
    
    # Initialize evaluation manager
    eval_manager = EvaluationLibraryManager()
    
    # Create sample results data
    sample_results = {
        'models': [
            {
                'model_name': 'baseline',
                'model_type': 'baseline',
                'test_accuracy': 0.84,
                'attack_auc': 0.58,
                'attack_advantage': 0.16,
                'epsilon': float('inf'),
                'predictions': np.random.randint(0, 2, 100),
                'labels': np.random.randint(0, 2, 100),
                'probabilities': np.random.rand(100)
            },
            {
                'model_name': 'dp_sigma_1.0',
                'model_type': 'dp',
                'test_accuracy': 0.75,
                'attack_auc': 0.52,
                'attack_advantage': 0.04,
                'epsilon': 26.45,
                'predictions': np.random.randint(0, 2, 100),
                'labels': np.random.randint(0, 2, 100),
                'probabilities': np.random.rand(100)
            }
        ]
    }
    
    # Create comprehensive evaluation
    evaluation_results = eval_manager.create_comprehensive_evaluation(sample_results)
    
    logger.info("✅ Comprehensive evaluation completed")
    logger.info(f"Available libraries: {list(eval_manager.available_libraries.keys())}")
    
    # Save results
    save_json(evaluation_results, f"{Config.ARTIFACTS_DIR}/evaluation_optimized_results.json")

if __name__ == "__main__":
    main()

