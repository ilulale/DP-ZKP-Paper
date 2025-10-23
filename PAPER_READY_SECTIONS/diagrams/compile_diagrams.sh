#!/bin/bash
# Shell script to compile all diagrams to PDF
# Run this in the diagrams folder
# Usage: chmod +x compile_diagrams.sh && ./compile_diagrams.sh

echo "Compiling Diagram 1: System Architecture..."
pdflatex -interaction=nonstopmode diagram1_system_architecture.tex
if [ $? -eq 0 ]; then
    echo "✓ SUCCESS: diagram1_system_architecture.pdf created"
else
    echo "✗ ERROR: Failed to compile diagram1_system_architecture.tex"
fi

echo ""
echo "Compiling Diagram 2: DP-SGD Pipeline..."
pdflatex -interaction=nonstopmode diagram2_dpsgd_pipeline.tex
if [ $? -eq 0 ]; then
    echo "✓ SUCCESS: diagram2_dpsgd_pipeline.pdf created"
else
    echo "✗ ERROR: Failed to compile diagram2_dpsgd_pipeline.tex"
fi

echo ""
echo "Compiling Diagram 3: Attack Framework..."
pdflatex -interaction=nonstopmode diagram3_attack_framework.tex
if [ $? -eq 0 ]; then
    echo "✓ SUCCESS: diagram3_attack_framework.pdf created"
else
    echo "✗ ERROR: Failed to compile diagram3_attack_framework.tex"
fi

echo ""
echo "Compiling Diagram 4: Privacy Budget Accumulation..."
pdflatex -interaction=nonstopmode diagram4_privacy_budget_accumulation.tex
if [ $? -eq 0 ]; then
    echo "✓ SUCCESS: diagram4_privacy_budget_accumulation.pdf created"
else
    echo "✗ ERROR: Failed to compile diagram4_privacy_budget_accumulation.tex"
fi

echo ""
echo "Compiling Diagram 5: Training Loss Curves..."
pdflatex -interaction=nonstopmode diagram5_training_loss_curves.tex
if [ $? -eq 0 ]; then
    echo "✓ SUCCESS: diagram5_training_loss_curves.pdf created"
else
    echo "✗ ERROR: Failed to compile diagram5_training_loss_curves.tex"
fi

echo ""
echo "Cleaning up auxiliary files..."
rm -f *.aux *.log

echo ""
echo "========================================"
echo "COMPILATION COMPLETE"
echo "========================================"
echo ""
echo "PDF files created:"
ls -1 *.pdf
echo ""
echo "You can now include these PDFs in your paper using:"
echo '\includegraphics[width=0.9\textwidth]{PAPER_READY_SECTIONS/diagrams/diagramX.pdf}'
echo ""




