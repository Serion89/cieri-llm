@echo off
title Cieri Native Salivo Web Retrieval Engine
cd /d "%~dp0"

echo =========================================================
echo       Cieri Native Salivo Live Web Retrieval Engine      
echo =========================================================
echo.

powershell -NoProfile -Command ^
    "if (-not (Get-NetTCPConnection -LocalPort 4242 -ErrorAction SilentlyContinue)) { " ^
    "    Write-Host '[Info] Starting network dispatcher engine on port 4242...'; " ^
    "    Start-Process python -ArgumentList 'cieri\engine_server.py' -WorkingDirectory '%~dp0' -WindowStyle Minimized; " ^
    "    $timeout = 0; " ^
    "    while (-not (Get-NetTCPConnection -LocalPort 4242 -ErrorAction SilentlyContinue) -and ($timeout -lt 25)) { " ^
    "        Start-Sleep -Milliseconds 500; " ^
    "        $timeout++; " ^
    "    }; " ^
    "}"

if not exist "build\cieri_net.exe" (
    echo [Compiling] cieri_net.sal...
    sf build salivo_runner\cieri_net.sal
)

build\cieri_net.exe

echo.
pause
