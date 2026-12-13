@echo off
setlocal
cd /d "%~dp0"

if not exist "dashboard\.venv\Scripts\python.exe" (
    echo [ERROR] Isolated virtual environment not found at dashboard\.venv
    echo Create it with:
    echo   python -m venv dashboard\.venv
    echo   dashboard\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
    exit /b 1
)

echo Starting Performance-Aware GPU Workload Scheduling Dashboard...
echo Local URL: http://localhost:8501
"dashboard\.venv\Scripts\streamlit.exe" run "dashboard\app.py" --server.port 8501 --server.address localhost
