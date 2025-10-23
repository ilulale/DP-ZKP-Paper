#!/usr/bin/env python3
"""
Generate all appendix diagrams using matplotlib (no LaTeX required)
Run: python generate_diagrams_python.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-paper')

def diagram4_privacy_budget():
    """Diagram 4: Privacy Budget Accumulation"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = np.array([0, 10, 20, 30, 40, 50])
    
    # Data for different sigma values
    sigma_05 = np.array([0.01, 194.47, 388.95, 583.42, 777.90, 972.37])
    sigma_10 = np.array([0.01, 97.24, 194.48, 291.71, 388.95, 486.19])
    sigma_20 = np.array([0.01, 48.62, 97.24, 145.85, 194.47, 243.09])
    sigma_30 = np.array([0.01, 16.21, 32.41, 48.62, 64.82, 81.03])
    
    ax.plot(epochs, sigma_05, 'o-', linewidth=2, label=r'$\sigma=0.5$', color='blue')
    ax.plot(epochs, sigma_10, 's-', linewidth=2, label=r'$\sigma=1.0$', color='red')
    ax.plot(epochs, sigma_20, '^-', linewidth=2, label=r'$\sigma=2.0$', color='green')
    ax.plot(epochs, sigma_30, 'd-', linewidth=2, label=r'$\sigma=3.0$', color='orange')
    
    ax.set_yscale('log')
    ax.set_xlabel('Training Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'Privacy Budget $\epsilon$', fontsize=12, fontweight='bold')
    ax.set_title('Privacy Budget Accumulation Over Training', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add annotation
    ax.text(25, 600, 'Higher noise ($\\sigma$)\n→ Lower $\\epsilon$\n→ Stronger privacy',
            fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('diagram4_privacy_budget_accumulation.png', dpi=300, bbox_inches='tight')
    plt.savefig('diagram4_privacy_budget_accumulation.pdf', bbox_inches='tight')
    print("SUCCESS: Created diagram4_privacy_budget_accumulation.png/pdf")
    plt.close()

def diagram5_training_loss():
    """Diagram 5: Training Loss Curves"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    
    # Loss data
    baseline = np.array([2.30, 1.45, 0.85, 0.58, 0.45, 0.35, 0.28, 0.23, 0.19, 0.16, 0.14])
    sigma_05 = np.array([5.30, 5.05, 4.72, 4.50, 4.35, 4.24, 4.15, 4.08, 4.02, 3.98, 3.95])
    sigma_10 = np.array([5.53, 5.32, 5.12, 4.97, 4.85, 4.75, 4.68, 4.62, 4.57, 4.53, 4.50])
    sigma_20 = np.array([5.94, 5.70, 5.48, 5.30, 5.18, 5.08, 4.98, 4.91, 4.85, 4.80, 4.76])
    
    ax.plot(epochs, baseline, 'o-', linewidth=2, label='Baseline (no DP)', color='black')
    ax.plot(epochs, sigma_05, 's-', linewidth=2, label=r'$\sigma=0.5$', color='blue')
    ax.plot(epochs, sigma_10, '^-', linewidth=2, label=r'$\sigma=1.0$', color='red')
    ax.plot(epochs, sigma_20, 'd-', linewidth=2, label=r'$\sigma=2.0$', color='green')
    
    ax.set_xlabel('Training Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Training Loss', fontsize=12, fontweight='bold')
    ax.set_title('Training Loss Curves for Different Privacy Levels', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Annotations
    ax.annotate('Baseline converges\nto low loss', xy=(8, 0.5), xytext=(15, 1.5),
                arrowprops=dict(arrowstyle='->', color='black', lw=2),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    ax.annotate('DP models plateau at\nhigher loss due to noise', xy=(8, 4.8), xytext=(15, 5.5),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('diagram5_training_loss_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig('diagram5_training_loss_curves.pdf', bbox_inches='tight')
    print("SUCCESS: Created diagram5_training_loss_curves.png/pdf")
    plt.close()

def diagram1_architecture():
    """Diagram 1: System Architecture (simplified block diagram)"""
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Define colors
    layer_color = '#E3F2FD'
    comp_color = '#C8E6C9'
    
    # Layer boxes
    layers = [
        (5, 11, 'Configuration Layer'),
        (5, 9, 'Data Layer'),
        (5, 7, 'Model Layer'),
        (5, 5, 'Privacy & ZKP Layer'),
        (5, 3, 'Evaluation Layer'),
        (5, 1, 'Analysis Layer')
    ]
    
    for x, y, label in layers:
        box = FancyBboxPatch((x-2, y-0.3), 4, 0.6, 
                             boxstyle="round,pad=0.05", 
                             facecolor=layer_color, edgecolor='blue', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Components
    components = [
        (3, 10.3, 'Seeds'),
        (5, 10.3, 'Hyperparams'),
        (7, 10.3, 'Paths'),
        (3, 8.3, 'Dataset'),
        (5, 8.3, 'Preprocess'),
        (7, 8.3, 'DataLoader'),
        (3, 6.3, 'MLP\n600→512→256\n→128→100'),
        (5, 6.3, 'SGD\nOptimizer'),
        (7, 6.3, 'CrossEntropy\nLoss'),
        (2.5, 4.3, 'DP-SGD'),
        (4, 4.3, 'Noise'),
        (5.5, 4.3, 'RDP\nAccounting'),
        (7, 4.3, 'ZKP\nCircuits'),
        (8.5, 4.3, 'Groth16\nProver'),
        (3, 2.3, 'Shadow\nModels'),
        (5, 2.3, 'Attack\nModel'),
        (7, 2.3, 'Metrics'),
        (5, 0.3, 'Results & Visualization')
    ]
    
    for x, y, label in components:
        box = FancyBboxPatch((x-0.4, y-0.25), 0.8, 0.5,
                             boxstyle="round,pad=0.02",
                             facecolor=comp_color, edgecolor='green', linewidth=1)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=8)
    
    # Title
    ax.text(5, 11.7, 'System Architecture Overview', ha='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('diagram1_system_architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig('diagram1_system_architecture.pdf', bbox_inches='tight')
    print("SUCCESS: Created diagram1_system_architecture.png/pdf")
    plt.close()

def diagram2_pipeline():
    """Diagram 2: DP-SGD Pipeline (flowchart)"""
    fig, ax = plt.subplots(figsize=(8, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # Flowchart steps
    steps = [
        (5, 13, 'Start Training', 'round', '#FFCDD2'),
        (5, 12, 'Initialize Model &\nPrivacy Engine', 'square', '#BBDEFB'),
        (5, 11, 'Epoch < 50?', 'diamond', '#C8E6C9'),
        (5, 10, 'Sample Batch\n(n=256)', 'square', '#BBDEFB'),
        (5, 9, 'Forward Pass:\nL = ℒ(θ, x, y)', 'square', '#BBDEFB'),
        (5, 8, 'Backward:\nCompute ∇θL', 'square', '#BBDEFB'),
        (5, 7, 'Clip Gradients:\ng̃ = g/max(1, ||g||/C)', 'square', '#BBDEFB'),
        (5, 6, 'Add Noise:\ng̃ ← g̃ + 𝒩(0, σ²C²I)', 'square', '#BBDEFB'),
        (5, 5, 'Update:\nθ ← θ - η g̃', 'square', '#BBDEFB'),
        (5, 4, 'Privacy Accounting:\nTrack ε', 'square', '#BBDEFB'),
        (5, 3, 'Batch Done?', 'diamond', '#C8E6C9'),
        (5, 1, 'Return Model & ε', 'round', '#FFCDD2')
    ]
    
    for x, y, label, shape, color in steps:
        if shape == 'square':
            box = FancyBboxPatch((x-1.2, y-0.3), 2.4, 0.6,
                                boxstyle="round,pad=0.05",
                                facecolor=color, edgecolor='black', linewidth=1.5)
        elif shape == 'diamond':
            box = mpatches.FancyBboxPatch((x-0.8, y-0.25), 1.6, 0.5,
                                         boxstyle="round,pad=0.1",
                                         facecolor=color, edgecolor='black', linewidth=1.5)
        else:  # round
            box = FancyBboxPatch((x-1.2, y-0.3), 2.4, 0.6,
                                boxstyle="round,pad=0.1",
                                facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=9)
    
    # Arrows
    arrows = [(5, 12.7, 5, 12.3), (5, 11.7, 5, 11.3), (5, 10.7, 5, 10.3),
              (5, 9.7, 5, 9.3), (5, 8.7, 5, 8.3), (5, 7.7, 5, 7.3),
              (5, 6.7, 5, 6.3), (5, 5.7, 5, 5.3), (5, 4.7, 5, 4.3),
              (5, 3.7, 5, 3.3), (5, 2.7, 5, 2.3)]
    
    for x1, y1, x2, y2 in arrows:
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                               arrowstyle='->', lw=2, color='black')
        ax.add_patch(arrow)
    
    # Loop back arrows (simplified - just add text labels)
    ax.text(6.5, 6.5, 'Loop\nback', fontsize=8, color='blue', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.text(7, 6, 'Continue', fontsize=8, color='red', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    # Title
    ax.text(5, 13.7, 'DP-SGD Training Pipeline', ha='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('diagram2_dpsgd_pipeline.png', dpi=300, bbox_inches='tight')
    plt.savefig('diagram2_dpsgd_pipeline.pdf', bbox_inches='tight')
    print("SUCCESS: Created diagram2_dpsgd_pipeline.png/pdf")
    plt.close()

def diagram3_attack():
    """Diagram 3: Attack Evaluation Framework"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Target models
    ax.text(5, 7.5, 'Target Models', ha='center', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#BBDEFB'))
    
    targets = [(2, 6.5, 'Baseline'), (4, 6.5, 'DP\nσ=0.5'), (6, 6.5, 'DP\nσ=1.0'), (8, 6.5, 'DP\nσ=2.0')]
    for x, y, label in targets:
        box = FancyBboxPatch((x-0.5, y-0.3), 1, 0.6,
                            boxstyle="round,pad=0.05",
                            facecolor='#FFE082', edgecolor='orange', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=9)
    
    # Shadow models
    ax.text(2, 5, 'Shadow Models', ha='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#C8E6C9'))
    
    shadows = [(1, 4, 'S1'), (2, 4, 'S2'), (3, 4, 'S3'), (4, 4, 'S4')]
    for x, y, label in shadows:
        box = FancyBboxPatch((x-0.3, y-0.2), 0.6, 0.4,
                            boxstyle="round,pad=0.02",
                            facecolor='#A5D6A7', edgecolor='green', linewidth=1)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=8)
    
    # Feature extraction
    box = FancyBboxPatch((4.5, 3.5), 2, 1,
                        boxstyle="round,pad=0.1",
                        facecolor='#BBDEFB', edgecolor='blue', linewidth=2)
    ax.add_patch(box)
    ax.text(5.5, 4, 'Feature\nExtraction', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Attack model
    box = FancyBboxPatch((7, 3.5), 2, 1,
                        boxstyle="round,pad=0.1",
                        facecolor='#F8BBD0', edgecolor='red', linewidth=2)
    ax.add_patch(box)
    ax.text(8, 4, 'Attack Model\n(LogReg)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Metrics
    metrics = [(3, 1.5, 'ROC\nAUC'), (5.5, 1.5, 'Advantage\nTPR-FPR'), (8, 1.5, 'Precision\nRecall')]
    for x, y, label in metrics:
        box = FancyBboxPatch((x-0.6, y-0.3), 1.2, 0.6,
                            boxstyle="round,pad=0.05",
                            facecolor='#FFE082', edgecolor='orange', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=9)
    
    # Arrows
    for tx, _, _ in targets:
        arrow = FancyArrowPatch((tx, 6.2), (5.5, 4.5),
                               arrowstyle='->', lw=1.5, color='black', alpha=0.6)
        ax.add_patch(arrow)
    
    for sx, _, _ in shadows:
        arrow = FancyArrowPatch((sx, 3.8), (5, 4),
                               arrowstyle='->', lw=1.5, color='green', alpha=0.6)
        ax.add_patch(arrow)
    
    # Feature to Attack
    arrow = FancyArrowPatch((6.5, 4), (7, 4),
                           arrowstyle='->', lw=2, color='blue')
    ax.add_patch(arrow)
    
    # Attack to Metrics
    for mx, _, _ in metrics:
        arrow = FancyArrowPatch((8, 3.5), (mx, 1.8),
                               arrowstyle='->', lw=1.5, color='red', alpha=0.6)
        ax.add_patch(arrow)
    
    # Title
    ax.text(5, 7.9, 'Attack Evaluation Framework', ha='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('diagram3_attack_framework.png', dpi=300, bbox_inches='tight')
    plt.savefig('diagram3_attack_framework.pdf', bbox_inches='tight')
    print("SUCCESS: Created diagram3_attack_framework.png/pdf")
    plt.close()

if __name__ == "__main__":
    print("Generating Appendix Diagrams using Python/Matplotlib...")
    print("=" * 60)
    
    diagram1_architecture()
    diagram2_pipeline()
    diagram3_attack()
    diagram4_privacy_budget()
    diagram5_training_loss()
    
    print("=" * 60)
    print("ALL DIAGRAMS CREATED SUCCESSFULLY!")
    print("\nGenerated files:")
    print("  - diagram1_system_architecture.png/pdf")
    print("  - diagram2_dpsgd_pipeline.png/pdf")
    print("  - diagram3_attack_framework.png/pdf")
    print("  - diagram4_privacy_budget_accumulation.png/pdf")
    print("  - diagram5_training_loss_curves.png/pdf")
    print("\nYou can now include these in your LaTeX paper using:")
    print("  \\includegraphics[width=0.9\\textwidth]{PAPER_READY_SECTIONS/diagrams/diagramX.png}")

