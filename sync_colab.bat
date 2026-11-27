@echo off
echo =========================================================
echo   Syncing Retrained Model from Google Colab (T4 GPU)
echo =========================================================

.venv\Scripts\python.exe scripts\sync_from_colab.py

echo.
pause
