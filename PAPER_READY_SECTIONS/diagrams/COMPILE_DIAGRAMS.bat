@echo off
REM Batch file to compile all diagrams to PDF
REM Run this in the diagrams folder

echo Compiling Diagram 1: System Architecture...
pdflatex -interaction=nonstopmode diagram1_system_architecture.tex
if errorlevel 1 (
    echo ERROR: Failed to compile diagram1_system_architecture.tex
) else (
    echo SUCCESS: diagram1_system_architecture.pdf created
)

echo.
echo Compiling Diagram 2: DP-SGD Pipeline...
pdflatex -interaction=nonstopmode diagram2_dpsgd_pipeline.tex
if errorlevel 1 (
    echo ERROR: Failed to compile diagram2_dpsgd_pipeline.tex
) else (
    echo SUCCESS: diagram2_dpsgd_pipeline.pdf created
)

echo.
echo Compiling Diagram 3: Attack Framework...
pdflatex -interaction=nonstopmode diagram3_attack_framework.tex
if errorlevel 1 (
    echo ERROR: Failed to compile diagram3_attack_framework.tex
) else (
    echo SUCCESS: diagram3_attack_framework.pdf created
)

echo.
echo Compiling Diagram 4: Privacy Budget Accumulation...
pdflatex -interaction=nonstopmode diagram4_privacy_budget_accumulation.tex
if errorlevel 1 (
    echo ERROR: Failed to compile diagram4_privacy_budget_accumulation.tex
) else (
    echo SUCCESS: diagram4_privacy_budget_accumulation.pdf created
)

echo.
echo Compiling Diagram 5: Training Loss Curves...
pdflatex -interaction=nonstopmode diagram5_training_loss_curves.tex
if errorlevel 1 (
    echo ERROR: Failed to compile diagram5_training_loss_curves.tex
) else (
    echo SUCCESS: diagram5_training_loss_curves.pdf created
)

echo.
echo Cleaning up auxiliary files...
del *.aux *.log 2>nul

echo.
echo ========================================
echo COMPILATION COMPLETE
echo ========================================
echo.
echo PDF files created:
dir /b *.pdf
echo.
echo You can now include these PDFs in your paper using:
echo \includegraphics[width=0.9\textwidth]{PAPER_READY_SECTIONS/diagrams/diagramX.pdf}
echo.
pause




