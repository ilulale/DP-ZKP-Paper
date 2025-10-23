/*
 * Fairness Gap Check Circuit
 * Proves fairness gaps are within acceptable thresholds using committed counts
 * 
 * Public inputs: C_counts (commitment to counts), tau (threshold)
 * Private inputs: counts (TP, FP, FN, Tot for each group), salt
 * 
 * Computes:
 * - Demographic Parity gap: |p_0 - p_1| where p_i = (TP_i + FP_i) / Tot_i
 * - Equal Opportunity gap: |TPR_0 - TPR_1| where TPR_i = TP_i / (TP_i + FN_i)
 * 
 * Checks: gaps <= tau
 */

pragma circom 2.0.0;

include "../node_modules/circomlib/circuits/poseidon.circom";
include "../node_modules/circomlib/circuits/comparators.circom";

template FairnessGapCheck() {
    // Public inputs
    signal input C_counts[2];    // Commitment to counts
    signal input tau_dp;         // DP gap threshold (scaled by 1e6)
    signal input tau_eopp;       // EOpp gap threshold (scaled by 1e6)
    
    // Private inputs - Group 0 counts
    signal private input TP0;    // True positives group 0
    signal private input FP0;    // False positives group 0
    signal private input FN0;    // False negatives group 0
    signal private input Tot0;   // Total group 0
    
    // Private inputs - Group 1 counts
    signal private input TP1;    // True positives group 1
    signal private input FP1;    // False positives group 1
    signal private input FN1;    // False negatives group 1
    signal private input Tot1;   // Total group 1
    
    // Private inputs - salt
    signal private input salt;   // Salt for commitment
    
    // Compute positive rates
    signal pos_rate_0;           // (TP0 + FP0) / Tot0
    signal pos_rate_1;           // (TP1 + FP1) / Tot1
    
    // Compute TPRs
    signal TPR_0;                // TP0 / (TP0 + FN0)
    signal TPR_1;                // TP1 / (TP1 + FN1)
    
    // Compute gaps
    signal dp_gap;               // |pos_rate_0 - pos_rate_1|
    signal eopp_gap;             // |TPR_0 - TPR_1|
    
    // Positive rates (using fixed-point arithmetic)
    pos_rate_0 <== (TP0 + FP0) * 1000000 / Tot0;  // Scale by 1e6
    pos_rate_1 <== (TP1 + FP1) * 1000000 / Tot1;
    
    // TPRs (using fixed-point arithmetic)
    TPR_0 <== TP0 * 1000000 / (TP0 + FN0);
    TPR_1 <== TP1 * 1000000 / (TP1 + FN1);
    
    // Compute gaps (absolute differences)
    signal dp_diff;
    signal eopp_diff;
    
    // DP gap: |pos_rate_0 - pos_rate_1|
    dp_diff <== pos_rate_0 - pos_rate_1;
    dp_gap <== (dp_diff >= 0) ? dp_diff : -dp_diff;
    
    // EOpp gap: |TPR_0 - TPR_1|
    eopp_diff <== TPR_0 - TPR_1;
    eopp_gap <== (eopp_diff >= 0) ? eopp_diff : -eopp_diff;
    
    // Check gaps are within thresholds
    dp_gap <= tau_dp;
    eopp_gap <= tau_eopp;
    
    // Verify commitment to counts
    component poseidon = Poseidon(9, 6, 8, 57);
    poseidon.inputs[0] <== TP0;
    poseidon.inputs[1] <== FP0;
    poseidon.inputs[2] <== FN0;
    poseidon.inputs[3] <== Tot0;
    poseidon.inputs[4] <== TP1;
    poseidon.inputs[5] <== FP1;
    poseidon.inputs[6] <== FN1;
    poseidon.inputs[7] <== Tot1;
    poseidon.inputs[8] <== salt;
    
    poseidon.out === C_counts[0];
    
    // Outputs for verification
    signal output dp_gap_value <== dp_gap;
    signal output eopp_gap_value <== eopp_gap;
    signal output pos_rate_0_value <== pos_rate_0;
    signal output pos_rate_1_value <== pos_rate_1;
    signal output TPR_0_value <== TPR_0;
    signal output TPR_1_value <== TPR_1;
}

component main = FairnessGapCheck();




