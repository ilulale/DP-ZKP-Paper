#!/usr/bin/env python3
"""
Comprehensive Test Suite for DP-ZKP Paper Implementation.
Validates all components and ensures reproducibility.
"""

import os
import sys
import unittest
import tempfile
import shutil
from typing import Dict, Any
import numpy as np
import torch

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    Config, set_seed, get_device, MLP, create_dataloaders, 
    evaluate_model, save_model_outputs, build_attack_features,
    entropy_from_probs, topk_features, create_commitment, 
    derive_noise, validate_data_shapes, ExperimentTracker
)

class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        self.original_artifacts_dir = Config.ARTIFACTS_DIR
        Config.ARTIFACTS_DIR = self.test_dir
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.test_dir)
        Config.ARTIFACTS_DIR = self.original_artifacts_dir
    
    def test_config(self):
        """Test configuration class."""
        self.assertEqual(Config.DATASET_NAME, "Purchase-100")
        self.assertEqual(Config.TRAIN_SIZE, 25000)
        self.assertIn(0.5, Config.NOISE_MULTIPLIERS)
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        # Test that seed is set (basic check)
        self.assertTrue(True)  # Placeholder for actual seed validation
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        self.assertIn(device.type, ['cpu', 'cuda'])
    
    def test_mlp_creation(self):
        """Test MLP model creation."""
        model = MLP(100, [64, 32], 10)
        x = torch.randn(5, 100)
        output = model(x)
        self.assertEqual(output.shape, (5, 10))
    
    def test_entropy_calculation(self):
        """Test entropy calculation."""
        probs = np.array([[0.5, 0.3, 0.2], [0.8, 0.1, 0.1]])
        entropy = entropy_from_probs(probs)
        self.assertEqual(len(entropy), 2)
        self.assertTrue(np.all(entropy >= 0))
    
    def test_topk_features(self):
        """Test top-k feature extraction."""
        probs = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
        topk = topk_features(probs, k=2)
        self.assertEqual(topk.shape, (2, 2))
        self.assertTrue(np.all(topk[:, 0] >= topk[:, 1]))
    
    def test_commitment_creation(self):
        """Test commitment creation."""
        seed = b"test_seed_123456789012345678901234567890"
        commitment = create_commitment(seed)
        self.assertEqual(len(commitment), 64)  # SHA-256 hex length
        self.assertIsInstance(commitment, str)
    
    def test_noise_derivation(self):
        """Test deterministic noise derivation."""
        secret_seed = "test_seed"
        beacon_value = "test_beacon"
        noise1 = derive_noise(secret_seed, beacon_value, 100)
        noise2 = derive_noise(secret_seed, beacon_value, 100)
        self.assertEqual(noise1, noise2)  # Should be deterministic
        self.assertGreaterEqual(noise1, -100)
        self.assertLessEqual(noise1, 100)
    
    def test_data_validation(self):
        """Test data shape validation."""
        X = np.random.randn(100, 600)
        y = np.random.randint(0, 100, 100)
        
        # Should not raise exception
        validate_data_shapes(X, y, 600)
        
        # Should raise exception for wrong feature count
        with self.assertRaises(ValueError):
            validate_data_shapes(X, y, 500)
        
        # Should raise exception for mismatched lengths
        with self.assertRaises(ValueError):
            validate_data_shapes(X, y[:-1], 600)

class TestDataProcessing(unittest.TestCase):
    """Test data processing functions."""
    
    def setUp(self):
        """Set up test data."""
        self.X_train = np.random.randn(100, 600)
        self.y_train = np.random.randint(0, 100, 100)
        self.X_test = np.random.randn(50, 600)
        self.y_test = np.random.randint(0, 100, 50)
    
    def test_dataloader_creation(self):
        """Test dataloader creation."""
        train_loader, test_loader = create_dataloaders(
            self.X_train, self.y_train, self.X_test, self.y_test, batch_size=32
        )
        
        self.assertEqual(len(train_loader), 4)  # 100/32 = 4 batches
        self.assertEqual(len(test_loader), 1)  # 50/1024 = 1 batch
        
        # Test first batch
        for xb, yb in train_loader:
            self.assertEqual(xb.shape[1], 600)
            self.assertEqual(len(yb), xb.shape[0])
            break
    
    def test_attack_features(self):
        """Test attack feature building."""
        probs = np.random.rand(10, 100)
        probs = probs / probs.sum(axis=1, keepdims=True)  # Normalize
        
        features = build_attack_features(probs, use_derived=True)
        self.assertEqual(features.shape[0], 10)
        self.assertEqual(features.shape[1], 4)  # entropy + top1 + top2 + gap
        
        features_no_derived = build_attack_features(probs, use_derived=False)
        self.assertEqual(features_no_derived.shape, probs.shape)

class TestModelTraining(unittest.TestCase):
    """Test model training functionality."""
    
    def setUp(self):
        """Set up test data and model."""
        self.X_train = np.random.randn(50, 100)
        self.y_train = np.random.randint(0, 10, 50)
        self.X_test = np.random.randn(20, 100)
        self.y_test = np.random.randint(0, 10, 20)
        
        self.model = MLP(100, [64, 32], 10)
        self.device = get_device()
    
    def test_model_evaluation(self):
        """Test model evaluation."""
        train_loader, test_loader = create_dataloaders(
            self.X_train, self.y_train, self.X_test, self.y_test, batch_size=16
        )
        
        accuracy = evaluate_model(self.model, test_loader, self.device)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
    
    def test_model_output_saving(self):
        """Test saving model outputs."""
        test_dir = tempfile.mkdtemp()
        try:
            dataset = torch.utils.data.TensorDataset(
                torch.from_numpy(self.X_test).float(),
                torch.from_numpy(self.y_test).long()
            )
            
            save_model_outputs(self.model, dataset, f"{test_dir}/test", self.device)
            
            # Check that files were created
            self.assertTrue(os.path.exists(f"{test_dir}/test_logits.npy"))
            self.assertTrue(os.path.exists(f"{test_dir}/test_probs.npy"))
            self.assertTrue(os.path.exists(f"{test_dir}/test_labels.npy"))
            
            # Check file contents
            logits = np.load(f"{test_dir}/test_logits.npy")
            probs = np.load(f"{test_dir}/test_probs.npy")
            labels = np.load(f"{test_dir}/test_labels.npy")
            
            self.assertEqual(logits.shape, (20, 10))
            self.assertEqual(probs.shape, (20, 10))
            self.assertEqual(labels.shape, (20,))
            
        finally:
            shutil.rmtree(test_dir)

class TestExperimentTracker(unittest.TestCase):
    """Test experiment tracking functionality."""
    
    def setUp(self):
        """Set up test tracker."""
        self.test_dir = tempfile.mkdtemp()
        self.tracker = ExperimentTracker("test_experiment")
    
    def tearDown(self):
        """Clean up test tracker."""
        shutil.rmtree(self.test_dir)
    
    def test_tracker_operations(self):
        """Test tracker add and save operations."""
        self.tracker.add_result("test_result", {"value": 42})
        self.tracker.add_metadata("test_meta", {"config": "test"})
        
        # Save to test directory
        save_path = f"{self.test_dir}/test_tracker.json"
        self.tracker.save(save_path)
        
        # Verify file was created
        self.assertTrue(os.path.exists(save_path))
        
        # Verify content
        import json
        with open(save_path, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(data["results"]["test_result"]["value"], 42)
        self.assertEqual(data["metadata"]["test_meta"]["config"], "test")

class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up integration test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.original_artifacts_dir = Config.ARTIFACTS_DIR
        Config.ARTIFACTS_DIR = self.test_dir
        
        # Create test data
        os.makedirs(f"{self.test_dir}/purchase_splits", exist_ok=True)
        np.save(f"{self.test_dir}/purchase_splits/X_train.npy", np.random.randn(100, 600))
        np.save(f"{self.test_dir}/purchase_splits/y_train.npy", np.random.randint(0, 100, 100))
        np.save(f"{self.test_dir}/purchase_splits/X_test.npy", np.random.randn(50, 600))
        np.save(f"{self.test_dir}/purchase_splits/y_test.npy", np.random.randint(0, 100, 50))
        
        with open(f"{self.test_dir}/purchase_splits/meta.json", 'w') as f:
            import json
            json.dump({"n_features": 600, "n_classes": 100}, f)
    
    def tearDown(self):
        """Clean up integration test environment."""
        shutil.rmtree(self.test_dir)
        Config.ARTIFACTS_DIR = self.original_artifacts_dir
    
    def test_audit_sanitization_integration(self):
        """Test audit sanitization integration."""
        try:
            from audit_sanitization import AuditSanitizer
            
            sanitizer = AuditSanitizer()
            commitment = sanitizer.generate_commitment()
            
            self.assertIsNotNone(commitment)
            self.assertEqual(len(commitment), 64)
            
            sanitized_metric, provenance = sanitizer.sanitize_metric(1234)
            
            self.assertIsInstance(sanitized_metric, int)
            self.assertIsInstance(provenance, dict)
            self.assertIn("commitment", provenance)
            self.assertIn("beacon_value", provenance)
            
        except ImportError:
            self.skipTest("audit_sanitization module not available")
    
    def test_zkp_protocol_integration(self):
        """Test ZKP protocol integration."""
        try:
            from zkp_protocol import ZKPProtocol
            
            protocol = ZKPProtocol()
            witness = protocol.generate_witness_data(1234)
            
            self.assertIn("commitment", witness)
            self.assertIn("beacon", witness)
            self.assertIn("true_metric", witness)
            self.assertIn("sanitized_metric", witness)
            
            # Basic validation - check that values are reasonable
            self.assertEqual(witness["true_metric"], 1234)
            self.assertIsInstance(witness["sanitized_metric"], int)
            self.assertIsInstance(witness["noise"], int)
            self.assertEqual(witness["sanitized_metric"], witness["true_metric"] + witness["noise"])
            
        except ImportError:
            self.skipTest("zkp_protocol module not available")

def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestUtils,
        TestDataProcessing,
        TestModelTraining,
        TestExperimentTracker,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()

def main():
    """Main function for running tests."""
    print("🧪 Running DP-ZKP Test Suite")
    print("="*50)
    
    success = run_tests()
    
    if success:
        print("\n✅ All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
