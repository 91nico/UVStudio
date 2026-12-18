@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Erstelle virtuelle Umgebung ...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)
start "" .venv\Scripts\pythonw.exe main.py %*
