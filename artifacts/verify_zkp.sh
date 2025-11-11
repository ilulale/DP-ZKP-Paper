#!/bin/bash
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
