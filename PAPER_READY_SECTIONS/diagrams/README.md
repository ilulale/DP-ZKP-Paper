# Appendix Diagrams

This folder contains standalone TikZ diagrams for the appendix.

## Files

### Diagram Source Files (LaTeX/TikZ)

1. **`diagram1_system_architecture.tex`** - Detailed System Architecture
   - Shows 6 layers: Configuration, Data, Model, Privacy, ZKP, Evaluation
   - 25+ interconnected components
   - Data flow arrows

2. **`diagram2_dpsgd_pipeline.tex`** - DP-SGD Training Pipeline
   - Flowchart from initialization to completion
   - Shows gradient clipping and noise addition
   - Decision diamonds for epoch/batch loops

3. **`diagram3_attack_framework.tex`** - Attack Evaluation Framework
   - Target models (baseline + 3 DP models)
   - 4 shadow models for training
   - Feature extraction and attack evaluation flow

4. **`diagram4_privacy_budget_accumulation.tex`** - Privacy Budget Growth
   - Line plot: Epsilon vs Epochs
   - 4 curves for different noise multipliers (σ = 0.5, 1.0, 2.0, 3.0)
   - Logarithmic y-axis

5. **`diagram5_training_loss_curves.tex`** - Training Dynamics
   - Loss curves over 50 epochs
   - Baseline vs 3 DP configurations
   - Shows convergence patterns

### Compilation Scripts

- **`COMPILE_DIAGRAMS.bat`** - Windows batch script
- **`compile_diagrams.sh`** - Linux/Mac shell script

## How to Compile

### Option 1: Use Compilation Script (Recommended)

**Windows:**
```bash
cd PAPER_READY_SECTIONS/diagrams
COMPILE_DIAGRAMS.bat
```

**Linux/Mac:**
```bash
cd PAPER_READY_SECTIONS/diagrams
chmod +x compile_diagrams.sh
./compile_diagrams.sh
```

### Option 2: Manual Compilation

Compile each diagram individually:

```bash
pdflatex diagram1_system_architecture.tex
pdflatex diagram2_dpsgd_pipeline.tex
pdflatex diagram3_attack_framework.tex
pdflatex diagram4_privacy_budget_accumulation.tex
pdflatex diagram5_training_loss_curves.tex
```

### Option 3: Online LaTeX Compiler

1. Go to [Overleaf](https://www.overleaf.com) or similar
2. Upload a diagram .tex file
3. Compile and download the PDF

## Requirements

To compile these diagrams, you need:

- **LaTeX distribution**: TeX Live, MiKTeX, or similar
- **Packages**: tikz, pgfplots (usually included in full LaTeX distributions)

If using MiKTeX, packages will auto-install on first compilation.

## Output

After compilation, you'll have:

```
diagram1_system_architecture.pdf
diagram2_dpsgd_pipeline.pdf
diagram3_attack_framework.pdf
diagram4_privacy_budget_accumulation.pdf
diagram5_training_loss_curves.pdf
```

## Including in Your Paper

### In Template-Compatible Appendix

Replace the text descriptions with figure references:

```latex
% In Appendix_Template_Compatible.tex

% For Section E.1 (System Architecture)
\begin{figure}[H]
\centering
\includegraphics[width=0.95\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram1_system_architecture.pdf}
\caption{Detailed System Architecture showing all 6 layers and component interactions}
\label{fig:system_architecture}
\end{figure}

% For Section E.2 (DP-SGD Pipeline)
\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram2_dpsgd_pipeline.pdf}
\caption{DP-SGD Training Pipeline from initialization to completion}
\label{fig:dpsgd_pipeline}
\end{figure}

% For Section E.3 (Attack Framework)
\begin{figure}[H]
\centering
\includegraphics[width=0.95\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram3_attack_framework.pdf}
\caption{Complete Attack Evaluation Framework}
\label{fig:attack_framework}
\end{figure}

% For Section C.2 (Privacy Budget)
\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram4_privacy_budget_accumulation.pdf}
\caption{Privacy Budget Accumulation over 50 Training Epochs}
\label{fig:epsilon_accumulation}
\end{figure}

% For Section D.4 (Training Loss)
\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram5_training_loss_curves.pdf}
\caption{Training Loss Curves for Different Privacy Levels}
\label{fig:training_loss}
\end{figure}
```

### Two-Column Mode

If your appendix is in two-column mode, use `figure*` for full-width:

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=0.7\textwidth]{PAPER_READY_SECTIONS/diagrams/diagram1_system_architecture.pdf}
\caption{...}
\label{fig:...}
\end{figure*}
```

## Customization

To modify diagrams:

1. Edit the corresponding .tex file
2. Adjust colors, sizes, labels as needed
3. Recompile: `pdflatex diagramX.tex`

### Common Modifications

**Change colors:**
```latex
% In diagram source
fill=blue!10  →  fill=red!10  % Different color
```

**Change font size:**
```latex
font=\small  →  font=\footnotesize  % Smaller text
```

**Adjust spacing:**
```latex
node distance=1.2cm  →  node distance=1.5cm  % More space
```

**Change plot dimensions:**
```latex
width=12cm  →  width=10cm  % Narrower plot
```

## Troubleshooting

### "Package tikz not found"

**Solution:** Install full LaTeX distribution (TeX Live or MiKTeX)

### "Package pgfplots not found"

**Solution:** 
```bash
# MiKTeX
mpm --install=pgfplots

# TeX Live
tlmgr install pgfplots
```

### Compilation errors

1. Check LaTeX distribution is installed
2. Ensure all required packages are available
3. Try compiling on Overleaf as alternative

### PDFs not appearing in paper

1. Check file paths are correct
2. Ensure PDFs are in the right directory
3. Verify `\usepackage{graphicx}` is in your main document

## File Size

Compiled PDFs are typically:
- Architecture diagram: ~15-20 KB
- Pipeline flowchart: ~10-15 KB
- Attack framework: ~12-18 KB
- Budget plot: ~8-12 KB
- Loss curves: ~8-12 KB

Total: ~60 KB for all 5 diagrams

## Quality

All diagrams are vector graphics (PDF) and will:
- Scale perfectly to any size
- Print at high resolution
- Look professional in publications

## Alternative Formats

To convert to PNG (if needed):

```bash
# Using ImageMagick
convert -density 300 diagram1.pdf diagram1.png

# Or using pdftoppm
pdftoppm -png -r 300 diagram1.pdf diagram1
```

## Summary

1. ✅ 5 standalone TikZ diagrams created
2. ✅ Compilation scripts provided (Windows + Linux/Mac)
3. ✅ Ready to include in your paper
4. ✅ Professional vector graphics
5. ✅ Fully customizable

Just compile and include in your appendix!




