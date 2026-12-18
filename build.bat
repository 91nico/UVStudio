@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt pyinstaller
set ICON=
if exist uvstudio\resources\icon.ico set ICON=--icon uvstudio\resources\icon.ico
.venv\Scripts\pyinstaller --noconfirm --clean --windowed --onedir --name UVStudio %ICON% ^
  --add-data "uvstudio\blender_scripts;uvstudio\blender_scripts" ^
  --add-data "uvstudio\resources;uvstudio\resources" ^
  --collect-all xatlas --collect-all ufbx --collect-all onnxruntime --collect-all tokenizers ^
  --hidden-import OpenGL.platform.win32 --hidden-import scipy.sparse.csgraph ^
  main.py
if errorlevel 1 ( echo Build fehlgeschlagen. & pause & exit /b 1 )
echo.
echo Fertig: dist\UVStudio\UVStudio.exe
pause
