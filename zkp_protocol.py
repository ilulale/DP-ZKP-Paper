#!/usr/bin/env python3
"""
Optimized Zero-Knowledge Proof Protocol Module.
Implements ZKP for commit+beacon audit sanitization verification.
"""

import os
import json
import hashlib
import secrets
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from utils import (
    Config, save_json, load_json, ExperimentTracker, 
    create_commitment, derive_noise, split_256bit_to_32bit, 
    hash_to_256bit, logger
)

class ZKPProtocol:
    """Zero-Knowledge Proof protocol for audit sanitization verification."""
    
    def __init__(self, noise_range: int = Config.NOISE_RANGE):
        self.noise_range = noise_range
        self.tracker = ExperimentTracker("zkp_protocol")
        
        logger.info(f"Initialized ZKP protocol with noise range: {noise_range}")

    
    def generate_witness_data(
        self, 
        true_metric: int, 
        beacon_value: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate witness data for the ZKP circuit.
        
        Args:
            true_metric: The true metric value to sanitize
            beacon_value: Public beacon value (if None, generates random)
            
        Returns:
            Dictionary containing all circuit inputs
        """
        try:
            # Generate secret seed
            secret_seed_bytes = secrets.token_bytes(32)  # 256 bits
            secret_seed_int = int.from_bytes(secret_seed_bytes, 'big')
            
            # Create commitment
            commitment_int = hash_to_256bit(secret_seed_bytes)
            
            # Generate or use provided beacon
            if beacon_value is None:
                beacon_bytes = secrets.token_bytes(32)
            else:
                beacon_bytes = beacon_value.encode('utf-8')
                # Pad or truncate to 32 bytes
                if len(beacon_bytes) < 32:
                    beacon_bytes = beacon_bytes.ljust(32, b'\x00')
                elif len(beacon_bytes) > 32:
                    beacon_bytes = beacon_bytes[:32]
            
            beacon_int = int.from_bytes(beacon_bytes, 'big')
            
            # Compute deterministic noise using the same method as derive_noise
            secret_seed_hex = secret_seed_bytes.hex()
            beacon_str = beacon_bytes.decode('latin-1')
            noise = derive_noise(secret_seed_hex, beacon_str, self.noise_range)
            
            # Compute sanitized metric
            sanitized_metric = true_metric + noise
            
            # Split into 32-bit chunks for circuit
            commitment_chunks = split_256bit_to_32bit(commitment_int)
            beacon_chunks = split_256bit_to_32bit(beacon_int)
            secret_seed_chunks = split_256bit_to_32bit(secret_seed_int)
            
            # Create witness data
            witness = {
                # Public inputs
                "commitment": commitment_chunks,
                "beacon": beacon_chunks,
                "tilde_m": sanitized_metric,
                "R": self.noise_range,
                
                # Private inputs (witness)
                "secret_seed": secret_seed_chunks,
                "true_metric": true_metric,
                
                # Additional info for verification
                "commitment_hex": create_commitment(secret_seed_bytes),
                "beacon_hex": hex(beacon_int),
                "noise": noise,
                "sanitized_metric": sanitized_metric,
                "timestamp": None
            }
            
            logger.info(f"Generated witness data: {true_metric} → {sanitized_metric} (noise: {noise})")
            return witness
            
        except Exception as e:
            logger.error(f"Failed to generate witness data: {e}")
            raise
    
    def save_witness_json(self, witness: Dict[str, Any], filename: str = "zkp_witness.json") -> str:
        """Save witness data as JSON for snarkjs."""
        try:
            # Create input format expected by snarkjs
            snarkjs_input = {
                "commitment": witness["commitment"],
                "beacon": witness["beacon"],
                "tilde_m": str(witness["tilde_m"]),
                "R": str(witness["R"]),
                "secret_seed": witness["secret_seed"],
                "true_metric": str(witness["true_metric"])
            }
            
            filepath = f"{Config.ARTIFACTS_DIR}/{filename}"
            save_json(snarkjs_input, filepath)
            
            logger.info(f"Saved witness data to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Failed to save witness JSON: {e}")
            raise
    
    def create_verification_script(self) -> str:
        """Create ZKP verification script."""
        script_content = """#!/bin/bash
# ZKP Verification Script for Audit Circuit

set -e  # Exit on any error

echo "Starting ZKP verification process..."

# Check if circom is installed
if ! command -v circom &> /dev/null; then
    echo "Error: circom is not installed. Please install it first."
    echo "Visit: https://docs.circom.io/getting-started/installation/"
    exit 1
fi

# Check if snarkjs is installed
if ! command -v snarkjs &> /dev/null; then
    echo "Error: snarkjs is not installed. Please install it first."
    echo "Run: npm install -g snarkjs"
    exit 1
fi

echo "Compiling Circom circuit..."
circom audit.circom --r1cs --wasm --sym

echo "Setting up trusted setup..."
snarkjs powersoftau new bn128 12 pot12_0000.ptau -v
snarkjs powersoftau contribute pot12_0000.ptau pot12_0001.ptau --name="First contribution" -v
snarkjs powersoftau prepare phase2 pot12_0001.ptau pot12_final.ptau -v

echo "Generating proving key..."
snarkjs groth16 setup audit.r1cs pot12_final.ptau audit_0000.zkey
snarkjs zkey contribute audit_0000.zkey audit_0001.zkey --name="1st Contributor Name" -v
snarkjs zkey export verificationkey audit_0001.zkey verification_key.json

echo "Generating proof..."
snarkjs groth16 prove audit_0001.zkey audit_js/witness.wtns proof.json public.json

echo "Verifying proof..."
snarkjs groth16 verify verification_key.json public.json proof.json

echo "ZKP verification complete!"
echo "Proof generated: proof.json"
echo "Public inputs: public.json"
echo "Verification key: verification_key.json"
"""
        
        script_path = f"{Config.ARTIFACTS_DIR}/verify_zkp.sh"
        with open(script_path, "w") as f:
            f.write(script_content)
        
        # Make script executable
        os.chmod(script_path, 0o755)
        
        logger.info(f"Created verification script: {script_path}")
        return script_path
    
    def create_package_json(self) -> str:
        """Create package.json for snarkjs dependencies."""
        package_json = {
            "name": "audit-zkp",
            "version": "1.0.0",
            "description": "ZKP proof for audit sanitization",
            "scripts": {
                "compile": "circom audit.circom --r1cs --wasm --sym",
                "setup": "snarkjs powersoftau new bn128 12 pot12_0000.ptau -v",
                "prove": "snarkjs groth16 prove audit_0001.zkey audit_js/witness.wtns proof.json public.json",
                "verify": "snarkjs groth16 verify verification_key.json public.json proof.json"
            },
            "dependencies": {
                "snarkjs": "^0.7.0"
            },
            "devDependencies": {
                "circom": "^2.0.0"
            }
        }
        
        filepath = f"{Config.ARTIFACTS_DIR}/package.json"
        save_json(package_json, filepath)
        
        logger.info(f"Created package.json: {filepath}")
        return filepath
    
    def demonstrate_protocol(self, true_metric: int = 1234) -> Dict[str, Any]:
        """Demonstrate the complete ZKP protocol."""
        logger.info("Starting ZKP protocol demonstration...")
        
        try:
            # Step 1: Generate witness data
            logger.info("Step 1: Generating witness data...")
            witness = self.generate_witness_data(true_metric)
            
            # Step 2: Save witness for circuit
            logger.info("Step 2: Saving witness data...")
            witness_file = self.save_witness_json(witness, "zkp_witness.json")
            
            # Step 3: Create verification script
            logger.info("Step 3: Creating verification script...")
            script_file = self.create_verification_script()
            
            # Step 4: Create package.json
            logger.info("Step 4: Creating package.json...")
            package_file = self.create_package_json()
            
            # Prepare results
            results = {
                "witness_data": witness,
                "files_created": {
                    "witness_json": witness_file,
                    "verification_script": script_file,
                    "package_json": package_file
                },
                "protocol_info": {
                    "true_metric": true_metric,
                    "sanitized_metric": witness["sanitized_metric"],
                    "noise": witness["noise"],
                    "commitment": witness["commitment_hex"],
                    "beacon": witness["beacon_hex"]
                },
                "timestamp": None
            }
            
            # Update tracker
            self.tracker.add_result("protocol_demo", results)
            self.tracker.save(f"{Config.ARTIFACTS_DIR}/zkp_protocol_tracker.json")
            
            logger.info("ZKP protocol demonstration completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"ZKP protocol demonstration failed: {e}")
            raise
    
    def verify_protocol_correctness(self, witness: Dict[str, Any]) -> bool:
        """
        Verify that the ZKP protocol was executed correctly.
        
        Args:
            witness: Witness data from protocol execution
            
        Returns:
            True if protocol was executed correctly
        """
        try:
            # Reconstruct values
            secret_seed_hex = ''.join([f"{x:08x}" for x in witness["secret_seed"]])
            beacon_hex = ''.join([f"{x:08x}" for x in witness["beacon"]])
            
            # Verify commitment
            secret_seed_bytes = bytes.fromhex(secret_seed_hex)
            expected_commitment = create_commitment(secret_seed_bytes)
            actual_commitment = witness["commitment_hex"]
            
            if expected_commitment != actual_commitment:
                logger.error(f"Commitment verification failed: {expected_commitment} != {actual_commitment}")
                return False
            
            # Verify noise derivation
            beacon_bytes = bytes.fromhex(beacon_hex)
            expected_noise = derive_noise(secret_seed_hex, beacon_bytes.decode('latin-1'), witness["R"])
            actual_noise = witness["noise"]
            
            if expected_noise != actual_noise:
                logger.error(f"Noise derivation verification failed: {expected_noise} != {actual_noise}")
                return False
            
            # Verify sanitized metric
            expected_sanitized = witness["true_metric"] + expected_noise
            actual_sanitized = witness["sanitized_metric"]
            
            if expected_sanitized != actual_sanitized:
                logger.error(f"Sanitized metric verification failed: {expected_sanitized} != {actual_sanitized}")
                return False
            
            logger.info("ZKP protocol verification passed")
            return True
            
        except Exception as e:
            logger.error(f"Protocol verification failed: {e}")
            return False

def main():
    """Main function for standalone execution."""
    try:
        protocol = ZKPProtocol()
        results = protocol.demonstrate_protocol()
        
        # Verify protocol correctness
        if protocol.verify_protocol_correctness(results["witness_data"]):
            logger.info("ZKP protocol demonstration completed successfully!")
            logger.info("All files created and protocol verified.")
        else:
            logger.error("Protocol verification failed!")
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        raise

if __name__ == "__main__":
    main()
