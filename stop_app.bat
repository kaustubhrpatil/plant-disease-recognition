@echo off
setlocal enabledelayedexpansion

for %%P in (8501 8502) do (
  for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%%P" ^| findstr LISTENING') do (
    echo Stopping process on port %%P with PID %%a
    taskkill /F /PID %%a >nul 2>&1
  )
)

echo Done.
endlocal
