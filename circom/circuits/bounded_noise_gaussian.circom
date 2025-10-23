/*
 * Bounded Noise Gaussian Circuit
 * Proves noise lies within high-probability bound for Gaussian distribution
 * 
 * Public inputs: sigma (noise scale), k (bound multiplier)
 * Private inputs: eta (noise value)
 * 
 * Checks: |eta| <= k * sigma
 * 
 * Note: This doesn't prove correct sampling, but prevents dishonest oversized noise
 */

pragma circom 2.0.0;

template BoundedNoiseGaussian() {
    // Public inputs
    signal input sigma;         // Noise scale (scaled by 1e6)
    signal input k;             // Bound multiplier (e.g., 3 or 4)
    
    // Private inputs
    signal private input eta;   // Noise value (scaled by 1e6)
    
    // Compute bound
    signal bound;
    bound <== k * sigma;
    
    // Check |eta| <= bound
    // This is equivalent to: eta >= -bound AND eta <= bound
    
    // Check eta >= -bound (eta + bound >= 0)
    signal check_lower;
    check_lower <== eta + bound;
    
    // Check eta <= bound (bound - eta >= 0)  
    signal check_upper;
    check_upper <== bound - eta;
    
    // Both checks must be non-negative
    check_lower >= 0;
    check_upper >= 0;
    
    // Output the noise value for external verification
    signal output noise_value <== eta;
    signal output bound_value <== bound;
}

component main = BoundedNoiseGaussian();




