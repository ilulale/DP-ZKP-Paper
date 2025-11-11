#!/usr/bin/env python3
"""
Dataset Preparation Script.
Downloads and preprocesses datasets into a format usable by the main pipeline.
"""

import os
import json
import argparse
import numpy as np
import torch
from torchvision import datasets as torchvision_datasets, transforms
from torchtext import datasets as torchtext_datasets
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from tqdm import tqdm

def prepare_fashion_mnist(base_dir: str = "fashion_mnist_splits"):
    """
    Downloads, preprocesses, and saves the Fashion-MNIST dataset.
    """
    print("Preparing Fashion-MNIST dataset...")
    
    # Create directory
    os.makedirs(base_dir, exist_ok=True)
    
    # --- Process Training Data ---
    train_dataset = torchvision_datasets.FashionMNIST(root='./data', train=True, download=True)
    X_train = train_dataset.data.view(train_dataset.data.size(0), -1).numpy().astype(np.float32)
    y_train = train_dataset.targets.numpy()
    
    # Normalize the training data
    X_train = (X_train / 255.0 - 0.2860) / 0.3530
    
    # --- Process Test Data ---
    test_dataset = torchvision_datasets.FashionMNIST(root='./data', train=False, download=True)
    X_test = test_dataset.data.view(test_dataset.data.size(0), -1).numpy().astype(np.float32)
    y_test = test_dataset.targets.numpy()
    
    # Normalize the test data
    X_test = (X_test / 255.0 - 0.2860) / 0.3530

    print(f"Fashion-MNIST loaded: Train shape={X_train.shape}, Test shape={X_test.shape}")

    # Save numpy arrays
    np.save(os.path.join(base_dir, "X_train.npy"), X_train)
    np.save(os.path.join(base_dir, "y_train.npy"), y_train)
    np.save(os.path.join(base_dir, "X_test.npy"), X_test)
    np.save(os.path.join(base_dir, "y_test.npy"), y_test)
    
    print(f"Saved data arrays to '{base_dir}/'")
    
    # Save metadata
    metadata = {
        "name": "Fashion-MNIST",
        "input_dim": 784,  # 28x28
        "num_classes": 10,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
    
    with open(os.path.join(base_dir, "meta.json"), "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Saved metadata to '{base_dir}/meta.json'")
    print("Fashion-MNIST preparation complete.")

def prepare_ag_news(base_dir: str = "ag_news_splits", max_len=100, vocab_size=10000):
    """
    Downloads, preprocesses, and saves the AG News dataset.
    """
    print("Preparing AG News dataset...")
    os.makedirs(base_dir, exist_ok=True)

    # 1. Load data and create tokenizer
    train_iter, test_iter = torchtext_datasets.AG_NEWS(root='./data', split=('train', 'test'))
    tokenizer = get_tokenizer('basic_english')

    # 2. Build vocabulary
    def yield_tokens(data_iter):
        for _, text in data_iter:
            yield tokenizer(text)

    print("Building vocabulary...")
    vocab = build_vocab_from_iterator(yield_tokens(train_iter), specials=["<unk>"], max_tokens=vocab_size)
    vocab.set_default_index(vocab["<unk>"])
    torch.save(vocab, os.path.join(base_dir, "vocab.pt"))
    print(f"Vocabulary size: {len(vocab)}")

    # 3. Processing pipeline
    text_pipeline = lambda x: vocab(tokenizer(x))
    
    def process_dataset(data_iter):
        processed_data = []
        processed_labels = []
        for label, text in tqdm(data_iter, desc="Processing dataset"):
            # Numericalize
            numerics = text_pipeline(text)
            # Pad/truncate
            if len(numerics) < max_len:
                numerics.extend([0] * (max_len - len(numerics))) # Pad with 0
            else:
                numerics = numerics[:max_len]
            
            processed_data.append(numerics)
            processed_labels.append(label - 1) # Labels are 1-4, convert to 0-3
        return np.array(processed_data, dtype=np.int64), np.array(processed_labels, dtype=np.int64)

    # 4. Process and save train/test sets
    print("Processing training data...")
    X_train, y_train = process_dataset(train_iter)
    np.save(os.path.join(base_dir, "X_train.npy"), X_train)
    np.save(os.path.join(base_dir, "y_train.npy"), y_train)
    print(f"Saved training data with shape: {X_train.shape}")

    print("Processing test data...")
    X_test, y_test = process_dataset(test_iter)
    np.save(os.path.join(base_dir, "X_test.npy"), X_test)
    np.save(os.path.join(base_dir, "y_test.npy"), y_test)
    print(f"Saved test data with shape: {X_test.shape}")

    # 5. Save metadata
    metadata = {
        "name": "AG_NEWS",
        "input_dim": max_len,
        "num_classes": 4,
        "vocab_size": len(vocab),
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
    with open(os.path.join(base_dir, "meta.json"), "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to '{base_dir}/meta.json'")
    print("AG News preparation complete.")


def main():
    parser = argparse.ArgumentParser(description="Dataset Preparation Tool")
    parser.add_argument(
        "--dataset", 
        type=str, 
        required=True, 
        choices=["fashion_mnist", "ag_news"],
        help="Name of the dataset to prepare."
    )
    
    args = parser.parse_args()
    
    if args.dataset == "fashion_mnist":
        prepare_fashion_mnist()
    elif args.dataset == "ag_news":
        prepare_ag_news()
    else:
        print(f"Dataset '{args.dataset}' is not supported.")

if __name__ == "__main__":
    main()
