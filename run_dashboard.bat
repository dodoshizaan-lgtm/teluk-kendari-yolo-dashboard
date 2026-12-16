@echo off
cd /d "%~dp0"
if exist "C:\Program Files\Python314\python.exe" (
    "C:\Program Files\Python314\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
