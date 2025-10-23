/*
 * Commit Consistency Circuit
 * Proves consistency between true metric, noise, and released metric under commitments
 * 
 * Public inputs: C_m, C_eta, C_m_tilde (commitments)
 * Private inputs: m, eta, r_m, r_eta, r_m_tilde (values and salts)
 * 
 * Checks:
 * 1. Poseidon(m || r_m) == C_m
 * 2. Poseidon(eta || r_eta) == C_eta  
 * 3. Poseidon(m_tilde || r_m_tilde) == C_m_tilde
 * 4. m_tilde == m + eta
 */

pragma circom 2.0.0;

include "../node_modules/circomlib/circuits/poseidon.circom";

template CommitConsistency() {
    // Public inputs (commitments)
    signal input C_m[2];        // Commitment to true metric
    signal input C_eta[2];      // Commitment to noise
    signal input C_m_tilde[2];  // Commitment to released metric
    
    // Private inputs (values and salts)
    signal private input m;           // True metric (scaled by 1e6)
    signal private input eta;         // Noise value (scaled by 1e6)
    signal private input r_m;         // Salt for true metric
    signal private input r_eta;       // Salt for noise
    signal private input r_m_tilde;   // Salt for released metric
    
    // Intermediate signals
    signal m_tilde;                   // Released metric
    
    // Compute released metric: m_tilde = m + eta
    m_tilde <== m + eta;
    
    // Poseidon hash components
    component poseidon_m = Poseidon(2, 6, 8, 57);
    component poseidon_eta = Poseidon(2, 6, 8, 57);
    component poseidon_m_tilde = Poseidon(2, 6, 8, 57);
    
    // Hash true metric with salt
    poseidon_m.inputs[0] <== m;
    poseidon_m.inputs[1] <== r_m;
    
    // Hash noise with salt
    poseidon_eta.inputs[0] <== eta;
    poseidon_eta.inputs[1] <== r_eta;
    
    // Hash released metric with salt
    poseidon_m_tilde.inputs[0] <== m_tilde;
    poseidon_m_tilde.inputs[1] <== r_m_tilde;
    
    // Verify commitments match
    poseidon_m.out === C_m[0];
    poseidon_eta.out === C_eta[0];
    poseidon_m_tilde.out === C_m_tilde[0];
    
    // Output the released metric for external verification
    signal output released_metric <== m_tilde;
}

component main = CommitConsistency();




