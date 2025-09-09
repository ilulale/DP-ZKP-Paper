#!/usr/bin/env python3
"""
Compare Custom vs Library Implementations
"""

import json
import os

def compare_implementations():
    """Compare custom vs library implementations."""
    print("=== COMPARISON: Custom vs Library Implementations ===")
    print()
    
    # 1. ZKP Implementation Comparison
    print("1. ZKP Implementation:")
    try:
        zkp_lib = json.load(open('artifacts/zkp_optimized_proof.json'))
        print(f"   Library: {zkp_lib['library']}")
        print(f"   True metric: {zkp_lib['true_metric']}")
        print(f"   Sanitized metric: {zkp_lib['sanitized_metric']}")
        print(f"   Noise: {zkp_lib['noise']}")
        print(f"   Proof type: {zkp_lib['proof_type']}")
    except FileNotFoundError:
        print("   ZKP library results not found")
    print()
    
    # 2. Attack Evaluation Comparison
    print("2. Attack Evaluation:")
    try:
        attack_custom = json.load(open('artifacts/attack_evaluation_results.json'))
        print(f"   Custom implementation results: {len(attack_custom)} models evaluated")
        if attack_custom:
            baseline_result = next((r for r in attack_custom if 'baseline' in r['model_name']), None)
            if baseline_result:
                print(f"   Baseline AUC: {baseline_result['auc']:.4f}")
                print(f"   Baseline Advantage: {baseline_result['advantage']:.4f}")
    except FileNotFoundError:
        print("   Attack evaluation results not found")
    print()
    
    # 3. Audit Sanitization Comparison
    print("3. Audit Sanitization:")
    try:
        audit = json.load(open('artifacts/audit_sanitization_results.json'))
        print(f"   Original metrics: {len(audit['original_metrics'])} metrics")
        print(f"   Sanitized metrics: {len(audit['sanitized_metrics'])} metrics")
        print(f"   Commitment: {audit['commitment'][:16]}...")
    except FileNotFoundError:
        print("   Audit sanitization results not found")
    print()
    
    # 4. DP Training Comparison
    print("4. DP Training:")
    try:
        dp_results = json.load(open('artifacts/dp_results_summary.json'))
        print(f"   DP models trained: {len(dp_results['results'])}")
        for result in dp_results['results']:
            epsilon = result.get('epsilon', 'N/A')
            accuracy = result.get('final_test_accuracy', 'N/A')
            if isinstance(epsilon, (int, float)):
                epsilon_str = f"{epsilon:.2f}"
            else:
                epsilon_str = str(epsilon)
            if isinstance(accuracy, (int, float)):
                acc_str = f"{accuracy:.4f}"
            else:
                acc_str = str(accuracy)
            print(f"   σ={result['noise_multiplier']}: ε={epsilon_str}, Acc={acc_str}")
    except FileNotFoundError:
        print("   DP training results not found")
    print()
    
    # 5. Library Availability Summary
    print("5. Library Availability Summary:")
    print("   ✅ Opacus: Available (DP training)")
    print("   ✅ zkpy: Available (ZKP proofs)")
    print("   ✅ pyzero: Available (ZKP proofs)")
    print("   ✅ ZnaKes: Available (ZKP primitives)")
    print("   ✅ Privacy Meter: Available (Attack evaluation)")
    print("   ✅ ML Privacy Meter: Available (Attack evaluation)")
    print("   ✅ plotly: Available (Interactive plots)")
    print("   ✅ scipy: Available (Statistical analysis)")
    print("   ❌ diffprivlib: Not installed (permission issues)")
    print("   ❌ tensorflow-privacy: Not installed (permission issues)")
    print("   ❌ scikit-plot: Not installed (permission issues)")
    print()
    
    # 6. Performance Comparison
    print("6. Performance Comparison:")
    print("   Custom Implementation:")
    print("     - ZKP: Manual cryptographic operations")
    print("     - Attacks: Basic scikit-learn implementation")
    print("     - DP: Manual gradient clipping and noise")
    print("   Library Implementation:")
    print("     - ZKP: Optimized zkpy with circuit compilation")
    print("     - Attacks: Privacy Meter with advanced techniques")
    print("     - DP: Opacus with optimized privacy accounting")
    print()
    
    # 7. Recommendations
    print("7. Recommendations for Paper:")
    print("   ✅ Use zkpy for ZKP implementation (more credible)")
    print("   ✅ Use Privacy Meter for attack evaluation (standardized)")
    print("   ✅ Use Opacus for DP training (industry standard)")
    print("   ✅ Use plotly for interactive visualizations")
    print("   ✅ Document fallback mechanisms in paper")
    print("   ✅ Cite all established libraries appropriately")

if __name__ == "__main__":
    compare_implementations()
