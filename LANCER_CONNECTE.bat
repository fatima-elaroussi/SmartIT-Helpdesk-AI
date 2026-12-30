@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=.venv312\Scripts\python.exe"
"%PYTHON%" -B -X utf8 -c "from dotenv import load_dotenv; load_dotenv('.env', override=True); import os; os.environ['SMARTIT_V2_DB_PATH']='tickets_demo.db'; from scripts.secours_smartit import initialiser_base; initialiser_base(); from streamlit.web.cli import main; raise SystemExit(main())" run app_v2.py --server.address 127.0.0.1 --server.port 8502 --browser.gatherUsageStats false --theme.base light --theme.primaryColor "#205EBE"
if errorlevel 1 pause
