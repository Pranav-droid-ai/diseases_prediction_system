@echo off
echo =======================================================
echo Disease Prediction System Launcher
echo =======================================================
echo.

REM Check if the project directory exists
if not exist "%~dp0Final-Year-Disease-Prediction-Project-main" (
    echo ERROR: Project directory not found!
    echo Expected location: %~dp0Final-Year-Disease-Prediction-Project-main
    echo.
    echo Please ensure the project directory exists in the correct location.
    echo.
    pause
    exit /b 1
)

echo Changing to project directory...
cd /d "%~dp0Final-Year-Disease-Prediction-Project-main"
echo Current directory: %CD%
echo.

echo Checking Python...
python --version 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python and try again.
    echo.
    pause
    exit /b 1
)

echo.
echo Checking required Python modules...
python -c "import sys; print(f'Python version: {sys.version}')"

echo Checking required files...
if not exist "app.py" (
    echo ERROR: app.py not found!
    echo Please make sure all project files are present.
    echo.
    pause
    exit /b 1
)

echo.
echo =======================================================
echo Starting Disease Prediction Application...
echo =======================================================
echo.
echo *****************************************************************
echo * Access the application in your browser at:                    *
echo * http://localhost:5000                                         *
echo * or                                                           *
echo * http://127.0.0.1:5000                                         *
echo *****************************************************************
echo.
echo Running application... (Press Ctrl+C to stop)
echo.
python app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ERROR: Application exited with error code %ERRORLEVEL%
    echo Please check the error messages above.
    echo.
    pause
) 