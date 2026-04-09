@echo off
setlocal
cd /d %~dp0
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

REM Auto-send a blank line to skip the first-run email prompt and run headless
cmd /c echo. | "%CD%\.venv\Scripts\python.exe" -m streamlit run "%CD%\main.py" --server.port=8501 --server.headless=true

endlocal
