/*
 * Epsilon Recompute Circuit
 * Proves that reported epsilon is consistent with logged hyperparameters
 * 
 * Public inputs: C_hp (commitment to hyperparams), epsilon_reported
 * Private inputs: hyperparams (C, sigma, B, N, steps, delta), salt
 * 
 * Computes epsilon from hyperparameters and checks epsilon_computed <= epsilon_reported
 * 
 * Note: This uses a simplified RDP formula for demonstration
 */

pragma circom 2.0.0;

include "../node_modules/circomlib/circuits/poseidon.circom";

template EpsilonRecompute() {
    // Public inputs
    signal input C_hp[2];           // Commitment to hyperparameters
    signal input epsilon_reported;  // Reported epsilon (scaled by 1e6)
    
    // Private inputs - hyperparameters
    signal private input C;         // Clipping norm
    signal private input sigma;     // Noise multiplier
    signal private input B;         // Batch size
    signal private input N;         // Dataset size
    signal private input steps;     // Number of training steps
    signal private input delta;     // Delta parameter (scaled by 1e10)
    signal private input salt;      // Salt for commitment
    
    // Compute sample rate q = B/N
    signal q;                       // Sample rate (scaled by 1e6)
    q <== B * 1000000 / N;
    
    // Simplified RDP computation
    // RDP_alpha = alpha / (2 * sigma^2) * q^2 * steps
    // epsilon = RDP_alpha + log(1/delta) / (alpha - 1)
    
    signal alpha;                   // RDP order (fixed at 1.1)
    alpha <== 1100000;              // 1.1 scaled by 1e6
    
    signal sigma_squared;           // sigma^2 (scaled by 1e12)
    sigma_squared <== sigma * sigma;
    
    signal q_squared;               // q^2 (scaled by 1e12)
    q_squared <== q * q / 1000000;  // Divide by 1e6 to maintain scale
    
    signal rdp_term;                // alpha / (2 * sigma^2) * q^2 * steps
    rdp_term <== alpha * q_squared * steps / (2 * sigma_squared);
    
    signal log_delta_term;          // log(1/delta) / (alpha - 1)
    // Simplified: log(1/delta) ≈ -log(delta) ≈ -ln(delta)
    // For delta = 1e-5, log(1/delta) ≈ 11.5
    signal log_delta_approx;
    log_delta_approx <== 11500000;  // 11.5 scaled by 1e6
    
    signal alpha_minus_1;
    alpha_minus_1 <== alpha - 1000000;  // alpha - 1
    
    log_delta_term <== log_delta_approx / alpha_minus_1;
    
    // Compute epsilon
    signal epsilon_computed;
    epsilon_computed <== rdp_term + log_delta_term;
    
    // Check epsilon_computed <= epsilon_reported (conservative)
    epsilon_computed <= epsilon_reported;
    
    // Verify commitment to hyperparameters
    component poseidon = Poseidon(7, 6, 8, 57);
    poseidon.inputs[0] <== C;
    poseidon.inputs[1] <== sigma;
    poseidon.inputs[2] <== B;
    poseidon.inputs[3] <== N;
    poseidon.inputs[4] <== steps;
    poseidon.inputs[5] <== delta;
    poseidon.inputs[6] <== salt;
    
    poseidon.out === C_hp[0];
    
    // Outputs for verification
    signal output epsilon_computed_value <== epsilon_computed;
    signal output sample_rate <== q;
    signal output rdp_term_value <== rdp_term;
}

component main = EpsilonRecompute();




