#!/bin/bash
# اجرای داشبورد iran_mci3 (مک/لینوکس)
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
