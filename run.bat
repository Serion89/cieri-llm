@echo off
title Cieri-1.5B Pure Salivo Full-Stack Application
cd /d "%~dp0"

echo =========================================================
echo       CIERI-1.5B PURE SALIVO FULL-STACK LAUNCHER        
echo =========================================================
echo Architecture: 100%% Pure Salivo [Zero Python / Zero External Languages]
echo Frontend: frontend\client.sal [WebAssembly]
echo Backend:  backend\server.sal [Native HTTP + Reasoning Engine]
echo Theme:    Modern Dark Monochrome [Black and White / No Emoji]
echo =========================================================
echo.

:: 1. Compile Salivo WebAssembly Frontend
echo [1/2] Building Salivo WebAssembly Frontend...
sf build frontend\client.sal --target wasm32

if errorlevel 1 (
    echo [ERROR] Failed to compile frontend\client.sal to wasm32.
    exit /b 1
)

:: 2. Compile Pure Salivo Native Backend Server
echo [2/2] Compiling Pure Salivo Native Backend Server...
sf build backend\server.sal

if errorlevel 1 (
    echo [ERROR] Failed to compile backend\server.sal.
    exit /b 1
)

echo.
echo [Ready] Launching Cieri Neural Engine and Web Server on http://127.0.0.1:8080...
echo [Notice] GPU Neural Engine on port 4242, Native Salivo Web Server on port 8080.
echo.

start /b python cieri\engine_server.py
build\server.exe
