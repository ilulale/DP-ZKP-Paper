# DP-ZKP Paper Implementation Setup Guide

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline
```bash
python main_pipeline.py
```

### 3. View Results
Check the `artifacts/` directory for all generated content:
- Results tables (CSV and LaTeX)
- Privacy-utility tradeoff plots
- ROC curve comparisons
- ZKP witness data
- Paper-ready LaTeX sections

## 📋 Detailed Setup

### Prerequisites
- Python 3.8+
- 8GB+ RAM recommended
- GPU optional (will use CPU if not available)

### Installation Steps

1. **Clone/Download the repository**
   ```bash
   git clone <repository-url>
   cd dp-zkp-paper
   ```

2. **Create virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "from utils import check_dependencies; print('Dependencies OK:', check_dependencies())"
   ```

### Data Preparation

The pipeline expects the Purchase-100 dataset in the following structure:
```
purchase_splits/
├── X_train.npy      # Training features (25000, 600)
├── y_train.npy      # Training labels (25000,)
├── X_test.npy       # Test features (remaining, 600)
├── y_test.npy       # Test labels (remaining,)
└── meta.json        # Dataset metadata
```

If you don't have the data prepared, the pipeline will provide helpful error messages.

## 🎯 Usage Options

### Run Complete Pipeline
```bash
python main_pipeline.py
```

### Run Specific Steps
```bash
# Only DP training
python main_pipeline.py --steps dp_training

# Only attack evaluation
python main_pipeline.py --steps attack_evaluation

# Multiple steps
python main_pipeline.py --steps dp_training attack_evaluation results_analysis
```

### Run Individual Modules
```bash
# DP training
python dp_training.py

# Attack evaluation
python attack_evaluation.py

# Audit sanitization
python audit_sanitization.py

# ZKP protocol
python zkp_protocol.py

# Results analysis
python results_analysis.py
```

### Run Tests
```bash
python test_suite.py
```

## 📊 Expected Outputs

### Generated Artifacts
- `artifacts/results_table.csv` - Comprehensive results table
- `artifacts/results_table.tex` - LaTeX table for paper
- `artifacts/privacy_utility_tradeoff.png` - Privacy-utility plots
- `artifacts/attack_roc_curves.png` - ROC curve comparison
- `artifacts/attack_results_comparison.png` - Attack effectiveness plots
- `artifacts/implementation_section.tex` - LaTeX implementation section
- `artifacts/results_section.tex` - LaTeX results section
- `artifacts/zkp_witness.json` - ZKP witness data
- `artifacts/audit_sanitization_results.json` - Audit demo results

### Expected Results
- **Baseline Model**: ~84% test accuracy, ~0.58 attack AUC
- **DP Models**: Lower accuracy but attack AUC ≈ 0.5 (random performance)
- **Privacy Budget**: ε ∈ [13, 53] for σ ∈ [0.5, 2.0]

## 🔧 Configuration

### Key Parameters (in `utils.py`)
```python
class Config:
    # Data
    TRAIN_SIZE = 25000
    NUM_CLASSES = 100
    INPUT_DIM = 600
    
    # Training
    EPOCHS = 30
    BATCH_SIZE = 256
    LR = 0.01
    
    # DP
    NOISE_MULTIPLIERS = [0.5, 1.0, 2.0]
    MAX_GRAD_NORM = 1.0
    DELTA = 1e-5
    
    # Attacks
    NUM_SHADOWS = 4
    TOPK = 3
```

### Customization
- Modify `Config` class in `utils.py` for different parameters
- Adjust noise multipliers for different privacy budgets
- Change model architecture in `MLP` class
- Modify attack features in `build_attack_features`

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Install missing packages
   pip install torch numpy pandas scikit-learn matplotlib seaborn
   ```

2. **Data Not Found**
   ```
   # Ensure data files exist in purchase_splits/
   ls purchase_splits/
   ```

3. **Memory Issues**
   ```python
   # Reduce batch size in Config
   Config.BATCH_SIZE = 128
   ```

4. **Opacus Compatibility**
   ```
   # The pipeline automatically falls back to manual DP if Opacus fails
   # Check logs for "Opacus not available" warnings
   ```

### Performance Tips
- Use GPU if available (automatically detected)
- Reduce `NUM_SHADOWS` for faster attack training
- Use smaller `EPOCHS` for quick testing
- Enable verbose logging: `python main_pipeline.py --verbose`

## 📚 Paper Integration

### LaTeX Sections
The pipeline generates ready-to-use LaTeX content:
- `implementation_section.tex` - Complete implementation section
- `results_section.tex` - Results and analysis section
- `results_table.tex` - Formatted results table

### Figures
All plots are generated with publication quality:
- 300 DPI resolution
- Professional styling
- Proper legends and labels
- LaTeX-compatible fonts

### Reproducibility
- Fixed random seeds for reproducibility
- Complete configuration tracking
- Detailed logging of all parameters
- Artifact preservation for verification

## 🔬 Advanced Usage

### Custom Experiments
```python
from dp_training import DPTrainer
from utils import Config

# Custom noise multiplier
trainer = DPTrainer(noise_multiplier=1.5)
results = trainer.train(X_train, y_train, X_test, y_test)
```

### ZKP Verification
```bash
# Install circom and snarkjs
npm install -g circom snarkjs

# Run ZKP verification
bash artifacts/verify_zkp.sh
```

### Extending the Pipeline
1. Add new modules following the existing pattern
2. Update `main_pipeline.py` to include new steps
3. Add tests to `test_suite.py`
4. Update documentation

## 📞 Support

For issues or questions:
1. Check the logs for detailed error messages
2. Run the test suite to verify installation
3. Ensure all dependencies are installed
4. Check that data files are in the correct format

## 🎉 Success Indicators

You'll know everything is working when you see:
- ✅ All pipeline steps complete successfully
- 📊 Results table shows expected privacy-utility tradeoff
- 🎯 Attack AUC approaches 0.5 for DP models
- 📁 All artifacts generated in `artifacts/` directory
- 📝 LaTeX sections ready for paper integration
