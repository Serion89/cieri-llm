@echo off
title Cieri - First Time Setup
echo =========================================================
echo          CIERI SOVEREIGN AI - RUNTIME SETUP
echo =========================================================
echo.
echo Checking Python installation...
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [Notice] Python 3 was not detected in your PATH.
    echo Opening Python installation page...
    start https://www.python.org/downloads/
    echo Please install Python 3.10, 3.11, or 3.12 (check "Add Python to PATH").
    pause
    exit /b 1
)

python --version
echo.
echo Installing lightweight neural engine runtime (llama-cpp-python)...
python -m pip install --upgrade pip
python -m pip install llama-cpp-python jinja2 requests

echo.
echo =========================================================
echo  Setup Complete! Cieri is ready to run offline.
echo =========================================================
echo Launching Cieri...
start "" "%~dp0..\cieri.exe"
