@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PYTHON=python"
if exist ".venv312\Scripts\python.exe" set "PYTHON=%CD%\.venv312\Scripts\python.exe"
"%PYTHON%" -B -X utf8 -m scripts.secours_smartit verifier %*
if errorlevel 1 (
    echo Echec du controle. Consultez LIRE_EN_PREMIER.txt ou docs\DEMONSTRATION_SOUTENANCE.md.
    if not defined SMARTIT_SANS_PAUSE pause
    exit /b 1
)
if not defined SMARTIT_SANS_PAUSE pause
exit /b 0
