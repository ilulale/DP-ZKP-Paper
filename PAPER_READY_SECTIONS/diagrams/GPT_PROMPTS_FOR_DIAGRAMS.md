# GPT Prompts for Generating Appendix Diagrams

Use these prompts with ChatGPT, DALL-E, or other AI image generation tools to create the diagrams.

---

## 📊 **DIAGRAM 1: System Architecture**

### **Prompt:**

```
Create a professional system architecture diagram for a machine learning paper showing a layered architecture with 6 main layers arranged vertically from top to bottom. Use a clean, technical style with boxes and connecting arrows.

LAYERS (from top to bottom):

1. CONFIGURATION LAYER (top, light blue background)
   - Contains 3 boxes: "Seed Management", "Hyperparameters", "Path Config"

2. DATA LAYER (light blue background)
   - Contains 3 boxes: "Purchase-100 Dataset", "Preprocessing (StandardScaler)", "DataLoader (batch=256)"

3. MODEL LAYER (light blue background)
   - Contains 3 boxes: "MLP Architecture (600→512→256→128→100)", "SGD Optimizer (lr=0.001, mom=0.9)", "CrossEntropy Loss"

4. PRIVACY & ZKP LAYER (split into two sections)
   - LEFT side (light green): "DP-SGD", "Gaussian Noise (σ ∈ [0.5, 3.0])", "RDP Accounting"
   - RIGHT side (light purple): "Circom Circuits (4 circuits)", "Groth16 Prover (SnarkJS)", "Verifier (12ms)"

5. EVALUATION LAYER (light orange background)
   - Contains 3 boxes: "Shadow Models (4 models)", "Attack Model (LogisticReg)", "Metrics (AUC, Advantage)"

6. ANALYSIS LAYER (bottom, light yellow background)
   - Contains: "Results & Visualization"

ARROWS:
- Configuration Layer → Data Layer
- Data Layer → Model Layer
- Model Layer → splits to both Privacy Layer (left) and ZKP Layer (right)
- Both Privacy and ZKP → Evaluation Layer
- Evaluation Layer → Analysis Layer

Style: Clean, professional, academic paper quality, boxes with rounded corners, clear labels, pastel colors
```

**Alternative Simplified Prompt:**
```
Create a flowchart showing 6 layers of a machine learning system: Configuration → Data → Model → Privacy/ZKP (parallel) → Evaluation → Analysis. Use boxes with labels and arrows showing data flow. Professional academic style.
```

---

## 📊 **DIAGRAM 2: DP-SGD Training Pipeline**

### **Prompt:**

```
Create a vertical flowchart showing the DP-SGD (Differentially Private Stochastic Gradient Descent) training pipeline. Use standard flowchart symbols: rectangles for processes, diamonds for decisions, rounded rectangles for start/end.

FLOWCHART (top to bottom):

1. START (rounded, red): "Start Training"

2. PROCESS (blue): "Initialize Model & Privacy Engine"

3. DECISION (green diamond): "Epoch < 50?"
   - If YES → continue down
   - If NO → jump to END

4. PROCESS (blue): "Sample Batch (n=256)"

5. PROCESS (blue): "Forward Pass: L = ℒ(θ, x, y)"

6. PROCESS (blue): "Backward: Compute ∇θL"

7. PROCESS (blue): "Clip Gradients: g̃ = g/max(1, ||g||/C)"

8. PROCESS (blue): "Add Noise: g̃ ← g̃ + 𝒩(0, σ²C²I)"

9. PROCESS (blue): "Update Parameters: θ ← θ - η g̃"

10. PROCESS (blue): "Privacy Accounting: Track ε"

11. DECISION (green diamond): "Batch Done?"
    - If YES → loop back to "Sample Batch"
    - If NO → loop back to "Epoch < 50?"

12. END (rounded, red): "Return Model & ε"

ARROWS:
- Solid black arrows connecting all steps
- Blue arrow looping from "Batch Done" back to "Sample Batch"
- Red arrow from "Epoch < 50?" (NO) to END

Style: Professional flowchart, clear arrows, academic paper quality
```

**Alternative Simplified Prompt:**
```
Create a flowchart for DP-SGD training: Start → Initialize → Loop (Epoch check → Batch → Forward → Backward → Clip Gradients → Add Noise → Update → Account Privacy → Check batch done → loop or continue) → End. Use standard flowchart symbols with blue rectangles and green diamonds.
```

---

## 📊 **DIAGRAM 3: Attack Evaluation Framework**

### **Prompt:**

```
Create a block diagram showing the membership inference attack evaluation framework with data flow from left to right.

COMPONENTS (left to right):

1. TARGET MODELS (top left, orange boxes):
   - 4 boxes in a row: "Baseline", "DP σ=0.5", "DP σ=1.0", "DP σ=2.0"
   - Label above: "Target Models"

2. SHADOW MODELS (middle left, green boxes):
   - 4 small boxes: "Shadow 1", "Shadow 2", "Shadow 3", "Shadow 4"
   - Subtitle: "(50% IN/OUT each)"
   - Label above: "Shadow Models"

3. FEATURE EXTRACTION (center, large blue box):
   - Text: "Feature Extraction"
   - Subtitle: "Entropy, Top-K Confidence, Confidence Gap, Loss"

4. ATTACK MODEL (center right, red/pink box):
   - Text: "Attack Model"
   - Subtitle: "Logistic Regression"
   - Text: "Train on Shadows"

5. EVALUATION (right, smaller red box):
   - Text: "Evaluate on Target Models"

6. METRICS (bottom right, 3 orange boxes):
   - "ROC AUC"
   - "Advantage (TPR-FPR)"
   - "Precision Recall"

ARROWS:
- From all 4 Target Models → Feature Extraction
- From all 4 Shadow Models → Feature Extraction
- Feature Extraction → Attack Model
- Attack Model → Evaluation
- Evaluation → all 3 Metrics boxes

Style: Clean block diagram, clear data flow, professional colors, academic quality
```

**Alternative Simplified Prompt:**
```
Create a data flow diagram: Target models (4 boxes) + Shadow models (4 boxes) → Feature Extraction → Attack Model Training → Evaluation → Metrics (3 boxes: ROC AUC, Advantage, Precision-Recall). Show arrows for data flow. Professional style.
```

---

## 📊 **DIAGRAM 4: Privacy Budget Accumulation**

### **Prompt:**

```
Create a line plot showing privacy budget (epsilon) accumulation over training epochs.

PLOT SPECIFICATIONS:

X-AXIS: 
- Label: "Training Epoch"
- Range: 0 to 50
- Grid lines

Y-AXIS:
- Label: "Privacy Budget ε"
- Scale: Logarithmic (1 to 2000)
- Grid lines

DATA LINES (4 curves):

1. BLUE line (σ=0.5):
   - Points: (0,1), (10,194.47), (20,388.95), (30,583.42), (40,777.90), (50,972.37)
   - Label: "σ=0.5"

2. RED line (σ=1.0):
   - Points: (0,1), (10,97.24), (20,194.48), (30,291.71), (40,388.95), (50,486.19)
   - Label: "σ=1.0"

3. GREEN line (σ=2.0):
   - Points: (0,1), (10,48.62), (20,97.24), (30,145.85), (40,194.47), (50,243.09)
   - Label: "σ=2.0"

4. ORANGE line (σ=3.0):
   - Points: (0,1), (10,16.21), (20,32.41), (30,48.62), (40,64.82), (50,81.03)
   - Label: "σ=3.0"

LEGEND:
- Top left corner
- Show all 4 curves with their σ values

ANNOTATION:
- Text box around (25,600): "Higher noise (σ) → Lower ε → Stronger privacy"

TITLE: "Privacy Budget Accumulation Over Training"

Style: Professional scientific plot, clean grid, clear legend, publication quality
```

**Alternative Simplified Prompt:**
```
Create a line graph with log-scale Y-axis showing 4 curves of privacy budget (epsilon) from 0 to 50 epochs. Blue curve reaches 972, red reaches 486, green reaches 243, orange reaches 81. Label: "Higher noise = lower epsilon = stronger privacy". Professional scientific style.
```

---

## 📊 **DIAGRAM 5: Training Loss Curves**

### **Prompt:**

```
Create a line plot showing training loss curves over epochs for different privacy levels.

PLOT SPECIFICATIONS:

X-AXIS:
- Label: "Training Epoch"
- Range: 0 to 50
- Grid lines

Y-AXIS:
- Label: "Training Loss"
- Range: 0 to 6
- Grid lines

DATA LINES (4 curves):

1. BLACK line (Baseline - no DP):
   - Points: (0,2.30), (5,1.45), (10,0.85), (15,0.58), (20,0.45), (25,0.35), (30,0.28), (35,0.23), (40,0.19), (45,0.16), (50,0.14)
   - Label: "Baseline (no DP)"
   - Converges to LOW loss

2. BLUE line (σ=0.5):
   - Points: (0,5.30), (10,4.72), (20,4.35), (30,4.15), (40,4.02), (50,3.95)
   - Label: "σ=0.5"
   - Plateaus at ~4

3. RED line (σ=1.0):
   - Points: (0,5.53), (10,5.12), (20,4.85), (30,4.68), (40,4.57), (50,4.50)
   - Label: "σ=1.0"
   - Plateaus at ~4.5

4. GREEN line (σ=2.0):
   - Points: (0,5.94), (10,5.48), (20,5.18), (30,4.98), (40,4.85), (50,4.76)
   - Label: "σ=2.0"
   - Plateaus at ~4.8

LEGEND:
- Top right corner
- Show all 4 curves

ANNOTATIONS:
- Arrow pointing to baseline curve around epoch 10: "Baseline converges to low loss"
- Arrow pointing to DP curves around epoch 10: "DP models plateau at higher loss due to noise injection"

TITLE: "Training Loss Curves for Different Privacy Levels"

Style: Professional scientific plot, clean grid, clear legend, publication quality
```

**Alternative Simplified Prompt:**
```
Create a line graph showing 4 training loss curves from 0-50 epochs. Black curve (baseline) drops from 2.3 to 0.14. Three DP curves (blue, red, green) start at ~5.5 and plateau at 4-4.8. Annotate: "DP noise prevents convergence". Professional style.
```

---

## 🎨 **GENERAL STYLE GUIDELINES FOR ALL DIAGRAMS:**

When generating with AI, add these style instructions:

```
Style requirements for all diagrams:
- Professional academic paper quality
- Clean, minimalist design
- High contrast colors suitable for black & white printing
- Clear, readable labels (12-14pt font)
- Sans-serif font (Arial, Helvetica, or similar)
- White or light gray background
- Crisp lines and borders
- No shadows or 3D effects
- Vector-style graphics preferred
- Suitable for publication in IEEE/ACM/Springer journals
```

---

## 💡 **TIPS FOR BEST RESULTS:**

### **For ChatGPT with Code Interpreter:**
1. Use the detailed prompts above
2. Ask ChatGPT to generate Python matplotlib code
3. Request PDF and PNG outputs
4. Specify dimensions: 10-12 inches wide, 6-8 inches tall

### **For DALL-E or Image Generators:**
1. Use the simplified prompts
2. Add: "technical diagram style, infographic, clean professional design"
3. Request high resolution (1024x1024 or larger)
4. May need to refine text placement manually

### **For Manual Creation (PowerPoint/Figma):**
1. Use the component descriptions
2. Follow the specified colors and layout
3. Export as high-resolution PNG (300 DPI) or PDF

---

## 📋 **QUICK COPY-PASTE PROMPTS:**

### **All-in-One Prompt (if you want GPT to generate all 5):**

```
I need 5 professional academic diagrams for a machine learning research paper:

1. SYSTEM ARCHITECTURE: Vertical flowchart with 6 layers (Configuration → Data → Model → Privacy/ZKP → Evaluation → Analysis). Use boxes and arrows.

2. DP-SGD PIPELINE: Flowchart showing training loop (Initialize → Epoch loop → Batch → Forward → Backward → Clip → Add Noise → Update → Account privacy → repeat).

3. ATTACK FRAMEWORK: Block diagram showing Target Models (4) + Shadow Models (4) → Feature Extraction → Attack Model → Evaluation → Metrics (ROC AUC, Advantage, Precision-Recall).

4. PRIVACY BUDGET PLOT: Line graph with 4 curves showing epsilon accumulation (0-50 epochs, log scale). σ=0.5 reaches 972, σ=1.0 reaches 486, σ=2.0 reaches 243, σ=3.0 reaches 81.

5. TRAINING LOSS CURVES: Line graph with 4 curves (0-50 epochs). Baseline drops from 2.3 to 0.14. DP curves (σ=0.5, 1.0, 2.0) plateau at 4-5.

Style: Clean, professional, academic quality, suitable for IEEE/ACM publication. Generate using matplotlib or similar. Provide as high-resolution PNG or PDF.
```

---

## ✅ **WHAT TO ASK GPT:**

**Recommended prompt format:**

```
Please create [DIAGRAM NAME] using the following specifications:

[PASTE DETAILED PROMPT FROM ABOVE]

Output requirements:
- High resolution (300 DPI minimum)
- Save as both PNG and PDF
- Dimensions: 10 inches wide × 6-8 inches tall
- Professional academic style
- Include all labels and legends
```

---

## 📁 **FILE NAMING:**

When GPT generates the images, save them as:
- `diagram1_system_architecture.pdf` / `.png`
- `diagram2_dpsgd_pipeline.pdf` / `.png`
- `diagram3_attack_framework.pdf` / `.png`
- `diagram4_privacy_budget_accumulation.pdf` / `.png`
- `diagram5_training_loss_curves.pdf` / `.png`

Then place them in: `PAPER_READY_SECTIONS/diagrams/`

---

## 🚀 **READY TO USE!**

Copy the prompts above and paste them into:
- ChatGPT (for code generation)
- DALL-E (for direct image generation)
- Claude (for code generation)
- Or any other AI assistant

The detailed prompts will give you publication-ready diagrams! 🎨




