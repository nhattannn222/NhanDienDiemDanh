@echo off
cd /d "%~dp0"
echo Starting Simple Face App...
python -m streamlit run app.py
pause
