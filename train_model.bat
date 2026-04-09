@echo off
REM Plant Disease Recognition Model Training Script
REM =============================================

echo.
echo 🌱 Plant Disease Recognition - Model Training
echo ==============================================
echo.

REM Change to the project directory
cd /d "%~dp0"

REM Check if Python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python is not installed or not in PATH!
    echo Please install Python and try again.
    pause
    exit /b 1
)

REM Check if virtual environment exists
if exist ".venv\" (
    echo ✅ Activating virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo ⚠️ No virtual environment found. Using system Python.
)

REM Check if dataset exists
if not exist "Plant_Disease_Dataset\" (
    echo ❌ Dataset not found!
    echo Please ensure 'Plant_Disease_Dataset' folder exists in this directory.
    pause
    exit /b 1
)

echo.
echo 📋 Training Options:
echo    1. Quick Training (25 epochs, custom model)
echo    2. Transfer Learning (VGG16, 30 epochs)
echo    3. Advanced Training (ResNet50, 50 epochs)
echo    4. Custom Training (specify parameters)
echo    5. Exit
echo.

set /p choice="Enter your choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo 🚀 Starting Quick Training...
    python quick_train.py --epochs 25
) else if "%choice%"=="2" (
    echo.
    echo 🚀 Starting Transfer Learning with VGG16...
    python quick_train.py --architecture vgg16 --pretrained --epochs 30
) else if "%choice%"=="3" (
    echo.
    echo 🚀 Starting Advanced Training with ResNet50...
    python quick_train.py --architecture resnet50 --pretrained --epochs 50
) else if "%choice%"=="4" (
    echo.
    echo 🛠️ Custom Training Options:
    set /p epochs="Number of epochs (default 25): "
    set /p arch="Architecture (custom/vgg16/resnet50/mobilenetv2/efficientnet): "
    set /p pretrained="Use pretrained weights? (y/n): "
    
    if "%epochs%"=="" set epochs=25
    if "%arch%"=="" set arch=custom
    
    if /i "%pretrained%"=="y" (
        python quick_train.py --epochs %epochs% --architecture %arch% --pretrained
    ) else (
        python quick_train.py --epochs %epochs% --architecture %arch%
    )
) else if "%choice%"=="5" (
    echo Exiting...
    exit /b 0
) else (
    echo ❌ Invalid choice!
    pause
    exit /b 1
)

echo.
if %errorlevel% equ 0 (
    echo ✅ Training completed successfully!
    echo 🎉 Your model is ready to use in the Streamlit app!
) else (
    echo ❌ Training failed!
    echo Please check the error messages above.
)

echo.
pause