@echo off
REM Run iran_mci3 dashboard (Windows)
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
pip install -r requirements.txt
python -m streamlit run app.py
