@echo off
echo Running MLOps Drift Simulation...
echo This will run inference, detect drift, and retrain the model.
echo It will take about 3-5 minutes. Please do not close this window until it finishes!
echo ---------------------------------------------------------
.venv\Scripts\python.exe scripts\simulate_drift.py
echo ---------------------------------------------------------
echo Finished! You can now check the Model Registry in your Streamlit dashboard.
pause
