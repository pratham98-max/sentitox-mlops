@echo off
echo Starting MLflow API and Dashboard...

set API_URL=http://127.0.0.1:8080
start "MLflow API" cmd /k ".venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8080"
ping 127.0.0.1 -n 4 >nul
start "Streamlit Dashboard" cmd /k ".venv\Scripts\python.exe -m streamlit run dashboard/app.py"

echo Services started!
echo API is running on port 8080
echo Dashboard is running on port 8501
