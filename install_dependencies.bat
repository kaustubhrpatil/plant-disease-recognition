@echo off
echo 🚀 Installing Enhanced UI Dependencies
echo =====================================

REM Change to project directory
cd /d "%~dp0"

REM Check if virtual environment exists
if exist ".venv\" (
    echo ✅ Virtual environment found
    echo 📦 Installing dependencies in virtual environment...
    
    REM Try different activation methods
    if exist ".venv\Scripts\activate.bat" (
        call .venv\Scripts\activate.bat
    ) else if exist ".venv\Scripts\Activate.ps1" (
        powershell -ExecutionPolicy Bypass -File .venv\Scripts\Activate.ps1
    )
    
    REM Install packages
    python -m pip install --upgrade pip
    python -m pip install plotly>=5.15.0
    python -m pip install pandas>=1.5.0
    python -m pip install Pillow>=8.3.0
    python -m pip install python-dateutil>=2.8.0
    
    echo ✅ Dependencies installed in virtual environment
) else (
    echo ⚠️ No virtual environment found. Installing globally...
    python -m pip install plotly pandas Pillow python-dateutil --user
    echo ✅ Dependencies installed globally
)

echo.
echo 🎉 Installation complete!
echo 🚀 You can now run: streamlit run main.py
echo.
pause