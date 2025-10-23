#!/usr/bin/env python3
"""
Generate Professional Publication-Quality Diagrams
Improved styling, better colors, cleaner layouts
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
import numpy as np
from matplotlib.patches import ConnectionPatch

# Set professional style
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['grid.alpha'] = 0.3

def diagram1_system_architecture_professional():
    """Professional System Architecture Diagram"""
    fig = plt.figure(figsize=(14, 11))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 11)
    ax.axis('off')
    
    # Enhanced color scheme
    colors = {
        'layer': '#2E86AB',      # Professional blue
        'config': '#A23B72',      # Purple
        'data': '#F18F01',        # Orange
        'model': '#C73E1D',       # Red
        'privacy': '#06A77D',     # Teal
        'zkp': '#8338EC',         # Violet
        'eval': '#FB5607',        # Bright orange
        'text': '#2b2d42'         # Dark gray
    }
    
    def draw_layer_header(x, y, width, text, color):
        """Draw a layer header box"""
        box = FancyBboxPatch((x, y), width, 0.5, 
                            boxstyle="round,pad=0.05",
                            facecolor=color, edgecolor='white', 
                            linewidth=2, alpha=0.9)
        ax.add_patch(box)
        ax.text(x + width/2, y + 0.25, text, 
               ha='center', va='center', fontsize=13, 
               fontweight='bold', color='white')
    
    def draw_component(x, y, width, height, text, color, is_small=False):
        """Draw a component box"""
        box = Rectangle((x, y), width, height,
                       facecolor=color, edgecolor='#2b2d42',
                       linewidth=1.5, alpha=0.7)
        ax.add_patch(box)
        fs = 9 if is_small else 10
        ax.text(x + width/2, y + height/2, text,
               ha='center', va='center', fontsize=fs,
               color='#2b2d42', fontweight='500')
    
    # Title
    ax.text(7, 10.5, 'System Architecture Overview', 
           ha='center', fontsize=16, fontweight='bold', color=colors['text'])
    
    # Layer 1: Configuration (top)
    y_pos = 9.5
    draw_layer_header(1, y_pos, 12, 'CONFIGURATION LAYER', colors['config'])
    draw_component(1.5, y_pos-0.8, 3, 0.6, 'Seed Management\n(seed=42)', '#E8B4F0', is_small=True)
    draw_component(5.5, y_pos-0.8, 3, 0.6, 'Hyperparameters\n(DP, Model)', '#E8B4F0', is_small=True)
    draw_component(9.5, y_pos-0.8, 3, 0.6, 'Path Configuration\n(Data, Artifacts)', '#E8B4F0', is_small=True)
    
    # Layer 2: Data
    y_pos = 7.8
    draw_layer_header(1, y_pos, 12, 'DATA LAYER', colors['data'])
    draw_component(1.5, y_pos-0.8, 3, 0.6, 'Purchase-100\nDataset', '#FFD3A5', is_small=True)
    draw_component(5.5, y_pos-0.8, 3, 0.6, 'Preprocessing\nStandardScaler', '#FFD3A5', is_small=True)
    draw_component(9.5, y_pos-0.8, 3, 0.6, 'DataLoader\n(batch=256)', '#FFD3A5', is_small=True)
    
    # Layer 3: Model
    y_pos = 6.1
    draw_layer_header(1, y_pos, 12, 'MODEL LAYER', colors['model'])
    draw_component(1, y_pos-0.8, 4, 0.6, 'MLP Architecture\n600→512→256→128→100', '#FFB3B3', is_small=True)
    draw_component(5.5, y_pos-0.8, 3.5, 0.6, 'SGD Optimizer\nlr=0.001, mom=0.9', '#FFB3B3', is_small=True)
    draw_component(9.5, y_pos-0.8, 3, 0.6, 'CrossEntropy\nLoss', '#FFB3B3', is_small=True)
    
    # Layer 4: Privacy & ZKP (split)
    y_pos = 4.4
    draw_layer_header(1, y_pos, 5.5, 'PRIVACY LAYER', colors['privacy'])
    draw_layer_header(6.8, y_pos, 6.2, 'ZKP LAYER', colors['zkp'])
    
    # Privacy components
    draw_component(1.2, y_pos-0.8, 1.7, 0.6, 'DP-SGD\nClipping', '#A8E6CF', is_small=True)
    draw_component(3.1, y_pos-0.8, 1.7, 0.6, 'Gaussian\nNoise', '#A8E6CF', is_small=True)
    draw_component(5, y_pos-0.8, 1.4, 0.6, 'RDP\nAccounting', '#A8E6CF', is_small=True)
    
    # ZKP components
    draw_component(7, y_pos-0.8, 1.8, 0.6, 'Circom\nCircuits (4)', '#D4B5F6', is_small=True)
    draw_component(9, y_pos-0.8, 1.9, 0.6, 'Groth16\nProver', '#D4B5F6', is_small=True)
    draw_component(11.1, y_pos-0.8, 1.7, 0.6, 'Verifier\n(12ms)', '#D4B5F6', is_small=True)
    
    # Layer 5: Evaluation
    y_pos = 2.7
    draw_layer_header(1, y_pos, 12, 'EVALUATION LAYER', colors['eval'])
    draw_component(1.5, y_pos-0.8, 3.5, 0.6, 'Shadow Models\n(4 models)', '#FFD6A5', is_small=True)
    draw_component(5.5, y_pos-0.8, 3, 0.6, 'Attack Model\nLogisticReg', '#FFD6A5', is_small=True)
    draw_component(9, y_pos-0.8, 3.5, 0.6, 'Metrics\nAUC, Advantage', '#FFD6A5', is_small=True)
    
    # Layer 6: Analysis
    y_pos = 1
    draw_layer_header(1, y_pos, 12, 'ANALYSIS & VISUALIZATION LAYER', colors['layer'])
    draw_component(3, y_pos-0.8, 8, 0.6, 'Results Analysis & Publication Graphics', '#B8D4E8', is_small=False)
    
    # Add connecting arrows (simplified for clarity)
    arrow_props = dict(arrowstyle='->', lw=2.5, color='#2b2d42', alpha=0.6)
    
    # Config to Data
    ax.annotate('', xy=(7, 7.8), xytext=(7, 8.5), arrowprops=arrow_props)
    # Data to Model  
    ax.annotate('', xy=(7, 6.1), xytext=(7, 6.8), arrowprops=arrow_props)
    # Model to Privacy/ZKP
    ax.annotate('', xy=(3.5, 4.4), xytext=(5, 5.1), arrowprops=arrow_props)
    ax.annotate('', xy=(10, 4.4), xytext=(9, 5.1), arrowprops=arrow_props)
    # Privacy/ZKP to Eval
    ax.annotate('', xy=(7, 2.7), xytext=(3.5, 3.4), arrowprops=arrow_props)
    ax.annotate('', xy=(7, 2.7), xytext=(10, 3.4), arrowprops=arrow_props)
    # Eval to Analysis
    ax.annotate('', xy=(7, 1), xytext=(7, 1.7), arrowprops=arrow_props)
    
    plt.tight_layout()
    plt.savefig('diagram1_system_architecture.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('diagram1_system_architecture.pdf', bbox_inches='tight', facecolor='white')
    print("SUCCESS: Created diagram1_system_architecture (professional version)")
    plt.close()

def diagram2_dpsgd_pipeline_professional():
    """Professional DP-SGD Pipeline"""
    fig = plt.figure(figsize=(10, 14))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15)
    ax.axis('off')
    
    colors = {
        'start': '#E63946',
        'process': '#457B9D',
        'decision': '#2A9D8F',
        'text': '#2b2d42'
    }
    
    def draw_box(x, y, w, h, text, color, shape='rect'):
        """Draw flowchart box"""
        if shape == 'round':
            box = FancyBboxPatch((x-w/2, y-h/2), w, h,
                                boxstyle="round,pad=0.1",
                                facecolor=color, edgecolor='#2b2d42',
                                linewidth=2)
        else:
            box = Rectangle((x-w/2, y-h/2), w, h,
                           facecolor=color, edgecolor='#2b2d42',
                           linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center',
               fontsize=10, color='white', fontweight='600')
    
    # Title
    ax.text(5, 14.5, 'DP-SGD Training Pipeline', 
           ha='center', fontsize=16, fontweight='bold', color=colors['text'])
    
    y = 13.5
    # Start
    draw_box(5, y, 3, 0.6, 'Start Training', colors['start'], 'round')
    
    y -= 1
    ax.plot([5, 5], [y+0.7, y+0.3], 'k-', lw=2)
    draw_box(5, y, 3.5, 0.6, 'Initialize Model\n& Privacy Engine', colors['process'])
    
    y -= 1.2
    ax.plot([5, 5], [y+0.9, y+0.5], 'k-', lw=2)
    
    # Decision diamond
    diamond_y = y
    diamond = mpatches.FancyBboxPatch((4.2, y-0.4), 1.6, 0.8,
                                      boxstyle="round,pad=0.05",
                                      facecolor=colors['decision'],
                                      edgecolor='#2b2d42', linewidth=2)
    ax.add_patch(diamond)
    ax.text(5, y, 'Epoch\n< 50?', ha='center', va='center',
           fontsize=9, color='white', fontweight='600')
    
    # Main processing steps
    steps = [
        'Sample Batch\n(n=256)',
        'Forward Pass\nL = ℒ(θ, x, y)',
        'Backward Pass\nCompute ∇θL',
        'Clip Gradients\ng̃ = g/max(1, ||g||/C)',
        'Add Gaussian Noise\ng̃ ← g̃ + 𝒩(0, σ²C²I)',
        'Update Parameters\nθ ← θ - η g̃',
        'Privacy Accounting\nTrack ε'
    ]
    
    y -= 1
    for step in steps:
        ax.plot([5, 5], [y+0.9, y+0.5], 'k-', lw=2)
        draw_box(5, y, 3.8, 0.7, step, colors['process'])
        y -= 1.1
    
    # Batch done decision
    ax.plot([5, 5], [y+0.95, y+0.5], 'k-', lw=2)
    batch_y = y
    diamond2 = mpatches.FancyBboxPatch((4.2, y-0.4), 1.6, 0.8,
                                       boxstyle="round,pad=0.05",
                                       facecolor=colors['decision'],
                                       edgecolor='#2b2d42', linewidth=2)
    ax.add_patch(diamond2)
    ax.text(5, y, 'Batch\nDone?', ha='center', va='center',
           fontsize=9, color='white', fontweight='600')
    
    # Loop back arrows
    ax.annotate('', xy=(7.5, diamond_y), xytext=(5.8, y),
               arrowprops=dict(arrowstyle='->', lw=2, color='#E76F51',
                             connectionstyle="arc3,rad=.5"))
    ax.text(8, (diamond_y + y)/2, 'No\n(next epoch)', fontsize=8, color='#E76F51', fontweight='600')
    
    # End
    y -= 1.2
    ax.plot([5, 5], [y+0.9, y+0.5], 'k-', lw=2)
    draw_box(5, y, 3, 0.6, 'Return Model & ε', colors['start'], 'round')
    
    # Add Yes labels
    ax.text(3.5, diamond_y, 'Yes', fontsize=9, color=colors['decision'], fontweight='600')
    ax.text(3.5, batch_y-0.6, 'Yes\n(loop)', fontsize=8, color='#2A9D8F', fontweight='600')
    
    plt.tight_layout()
    plt.savefig('diagram2_dpsgd_pipeline.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('diagram2_dpsgd_pipeline.pdf', bbox_inches='tight', facecolor='white')
    print("SUCCESS: Created diagram2_dpsgd_pipeline (professional version)")
    plt.close()

def diagram3_attack_framework_professional():
    """Professional Attack Framework"""
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis('off')
    
    colors = {
        'target': '#FF6B6B',
        'shadow': '#4ECDC4',
        'feature': '#556BFF',
        'attack': '#F77F00',
        'metric': '#06A77D'
    }
    
    def draw_component(x, y, w, h, text, color, subtitle=''):
        """Draw component box"""
        box = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.05",
                            facecolor=color, edgecolor='#2b2d42',
                            linewidth=2, alpha=0.8)
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w/2, y + h*0.6, text, ha='center', va='center',
                   fontsize=10, fontweight='bold', color='white')
            ax.text(x + w/2, y + h*0.3, subtitle, ha='center', va='center',
                   fontsize=8, color='white', style='italic')
        else:
            ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                   fontsize=10, fontweight='600', color='white')
    
    # Title
    ax.text(7, 8.5, 'Attack Evaluation Framework', 
           ha='center', fontsize=16, fontweight='bold', color='#2b2d42')
    
    # Target Models (top)
    ax.text(2.5, 7.8, 'Target Models', fontsize=12, fontweight='bold', color='#2b2d42')
    targets = ['Baseline', 'DP\nσ=0.5', 'DP\nσ=1.0', 'DP\nσ=2.0']
    for i, label in enumerate(targets):
        draw_component(0.5 + i*1.3, 7, 1.1, 0.6, label, colors['target'])
    
    # Shadow Models (middle left)
    ax.text(1.8, 5.5, 'Shadow Models', fontsize=12, fontweight='bold', color='#2b2d42')
    for i in range(4):
        draw_component(0.5 + i*1.3, 4.5, 1.1, 0.6, f'Shadow\n{i+1}', colors['shadow'], '50% IN/OUT')
    
    # Feature Extraction (center)
    draw_component(6, 5.5, 2.5, 1.8, 'Feature Extraction', colors['feature'],
                  'Entropy\nTop-K Confidence\nConfidence Gap\nLoss')
    
    # Attack Model (center right)
    draw_component(9.5, 5.5, 2.5, 1.8, 'Attack Model', colors['attack'],
                  'Logistic Regression\nTrained on\nShadow Features')
    
    # Evaluation box
    draw_component(9.5, 3, 2.5, 0.8, 'Evaluate on\nTarget Models', '#F77F00')
    
    # Metrics (bottom)
    ax.text(7, 2, 'Evaluation Metrics', fontsize=12, fontweight='bold', color='#2b2d42')
    metrics = ['ROC AUC', 'Advantage\n(TPR-FPR)', 'Precision\nRecall']
    for i, label in enumerate(metrics):
        draw_component(4.5 + i*2.5, 0.8, 2, 0.8, label, colors['metric'])
    
    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2, color='#2b2d42', alpha=0.6)
    
    # Targets to Features
    for i in range(4):
        ax.annotate('', xy=(6, 6.5), xytext=(1 + i*1.3, 7),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color=colors['target'], alpha=0.5))
    
    # Shadows to Features
    for i in range(4):
        ax.annotate('', xy=(6, 6), xytext=(1 + i*1.3, 5.1),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color=colors['shadow'], alpha=0.5))
    
    # Features to Attack
    ax.annotate('', xy=(9.5, 6.4), xytext=(8.5, 6.4), arrowprops=arrow_props)
    
    # Attack to Evaluation
    ax.annotate('', xy=(10.75, 3.8), xytext=(10.75, 5.5), arrowprops=arrow_props)
    
    # Evaluation to Metrics
    for i in range(3):
        ax.annotate('', xy=(5.5 + i*2.5, 1.6), xytext=(10.75, 3),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color=colors['metric'], alpha=0.6))
    
    plt.tight_layout()
    plt.savefig('diagram3_attack_framework.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('diagram3_attack_framework.pdf', bbox_inches='tight', facecolor='white')
    print("SUCCESS: Created diagram3_attack_framework (professional version)")
    plt.close()

def diagram4_privacy_budget_professional():
    """Professional Privacy Budget Plot"""
    fig, ax = plt.subplots(figsize=(11, 7))
    
    epochs = np.array([0, 10, 20, 30, 40, 50])
    
    # Data
    sigma_05 = np.array([0.1, 194.47, 388.95, 583.42, 777.90, 972.37])
    sigma_10 = np.array([0.1, 97.24, 194.48, 291.71, 388.95, 486.19])
    sigma_20 = np.array([0.1, 48.62, 97.24, 145.85, 194.47, 243.09])
    sigma_30 = np.array([0.1, 16.21, 32.41, 48.62, 64.82, 81.03])
    
    # Plot with better styling
    ax.plot(epochs, sigma_05, 'o-', linewidth=3, markersize=8, 
           label=r'$\sigma=0.5$', color='#E63946', alpha=0.9)
    ax.plot(epochs, sigma_10, 's-', linewidth=3, markersize=8,
           label=r'$\sigma=1.0$', color='#457B9D', alpha=0.9)
    ax.plot(epochs, sigma_20, '^-', linewidth=3, markersize=8,
           label=r'$\sigma=2.0$', color='#2A9D8F', alpha=0.9)
    ax.plot(epochs, sigma_30, 'd-', linewidth=3, markersize=8,
           label=r'$\sigma=3.0$', color='#F77F00', alpha=0.9)
    
    ax.set_yscale('log')
    ax.set_xlabel('Training Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'Privacy Budget $\epsilon$', fontsize=14, fontweight='bold')
    ax.set_title('Privacy Budget Accumulation Over Training', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Styling
    ax.legend(loc='upper left', fontsize=12, framealpha=0.9, edgecolor='#2b2d42')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    # Annotation box
    textstr = 'Higher noise ($\sigma$)\n↓\nLower $\epsilon$\n↓\nStronger privacy'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='#2b2d42', linewidth=2)
    ax.text(0.72, 0.65, textstr, transform=ax.transAxes, fontsize=11,
           verticalalignment='top', bbox=props, fontweight='600')
    
    plt.tight_layout()
    plt.savefig('diagram4_privacy_budget_accumulation.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('diagram4_privacy_budget_accumulation.pdf', bbox_inches='tight', facecolor='white')
    print("SUCCESS: Created diagram4_privacy_budget_accumulation (professional version)")
    plt.close()

def diagram5_training_loss_professional():
    """Professional Training Loss Plot"""
    fig, ax = plt.subplots(figsize=(11, 7))
    
    epochs = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    
    # Data
    baseline = np.array([2.30, 1.45, 0.85, 0.58, 0.45, 0.35, 0.28, 0.23, 0.19, 0.16, 0.14])
    sigma_05 = np.array([5.30, 5.05, 4.72, 4.50, 4.35, 4.24, 4.15, 4.08, 4.02, 3.98, 3.95])
    sigma_10 = np.array([5.53, 5.32, 5.12, 4.97, 4.85, 4.75, 4.68, 4.62, 4.57, 4.53, 4.50])
    sigma_20 = np.array([5.94, 5.70, 5.48, 5.30, 5.18, 5.08, 4.98, 4.91, 4.85, 4.80, 4.76])
    
    # Plot with professional styling
    ax.plot(epochs, baseline, 'o-', linewidth=3, markersize=8,
           label='Baseline (no DP)', color='#2b2d42', alpha=0.9)
    ax.plot(epochs, sigma_05, 's-', linewidth=3, markersize=8,
           label=r'DP ($\sigma=0.5$)', color='#457B9D', alpha=0.9)
    ax.plot(epochs, sigma_10, '^-', linewidth=3, markersize=8,
           label=r'DP ($\sigma=1.0$)', color='#E63946', alpha=0.9)
    ax.plot(epochs, sigma_20, 'd-', linewidth=3, markersize=8,
           label=r'DP ($\sigma=2.0$)', color='#2A9D8F', alpha=0.9)
    
    ax.set_xlabel('Training Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Training Loss', fontsize=14, fontweight='bold')
    ax.set_title('Training Loss Curves for Different Privacy Levels',
                fontsize=16, fontweight='bold', pad=20)
    
    # Styling
    ax.legend(loc='upper right', fontsize=12, framealpha=0.9, edgecolor='#2b2d42')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.set_ylim([0, 6.5])
    
    # Annotations
    ax.annotate('Baseline converges\nto low loss',
               xy=(10, 0.85), xytext=(20, 1.8),
               arrowprops=dict(arrowstyle='->', lw=2, color='#2b2d42'),
               fontsize=10, fontweight='600',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, edgecolor='#2b2d42', linewidth=1.5))
    
    ax.annotate('DP models plateau\nat higher loss\ndue to noise injection',
               xy=(10, 5), xytext=(20, 5.8),
               arrowprops=dict(arrowstyle='->', lw=2, color='#E63946'),
               fontsize=10, fontweight='600',
               bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8, edgecolor='#2b2d42', linewidth=1.5))
    
    plt.tight_layout()
    plt.savefig('diagram5_training_loss_curves.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('diagram5_training_loss_curves.pdf', bbox_inches='tight', facecolor='white')
    print("SUCCESS: Created diagram5_training_loss_curves (professional version)")
    plt.close()

if __name__ == "__main__":
    print("=" * 70)
    print("Generating PROFESSIONAL Publication-Quality Diagrams")
    print("=" * 70)
    print()
    
    diagram1_system_architecture_professional()
    diagram2_dpsgd_pipeline_professional()
    diagram3_attack_framework_professional()
    diagram4_privacy_budget_professional()
    diagram5_training_loss_professional()
    
    print()
    print("=" * 70)
    print("ALL PROFESSIONAL DIAGRAMS CREATED SUCCESSFULLY!")
    print("=" * 70)
    print()
    print("Generated files:")
    print("  - diagram1_system_architecture.png/pdf (Professional Architecture)")
    print("  - diagram2_dpsgd_pipeline.png/pdf (Professional Pipeline)")
    print("  - diagram3_attack_framework.png/pdf (Professional Attack Framework)")
    print("  - diagram4_privacy_budget_accumulation.png/pdf (Professional Plot)")
    print("  - diagram5_training_loss_curves.png/pdf (Professional Plot)")
    print()
    print("Improvements:")
    print("  ✓ Better color schemes (professional palette)")
    print("  ✓ Cleaner layouts and spacing")
    print("  ✓ Thicker lines and borders")
    print("  ✓ Better fonts and text sizing")
    print("  ✓ Enhanced visual hierarchy")
    print("  ✓ Publication-ready quality")


