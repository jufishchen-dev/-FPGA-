@echo off
setlocal

echo [1/2] Installing PyInstaller if needed...
pip install pyinstaller

echo [2/2] Building FormulaOCR desktop executable...
pyinstaller --noconfirm --windowed --name FormulaOCR app_desktop.py

echo.
echo Build done. Output:
echo   dist\FormulaOCR\FormulaOCR.exe
echo.
echo Remember to copy runtime assets:
echo   hasyv2_cnn_model_strong.pth
echo   data\hasyv2\
endlocal
