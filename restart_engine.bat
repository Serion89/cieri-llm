@echo off
title Restart Cieri-1.5B Neural Engine
cd /d "%~dp0"

echo =========================================================
echo       Restarting Cieri-1.5B Neural GPU Engine            
echo =========================================================
echo.

powershell -NoProfile -Command "$conn = Get-NetTCPConnection -LocalPort 4242 -ErrorAction SilentlyContinue; if ($conn) { $pidToKill = $conn.OwningProcess | Select-Object -Unique; Write-Host \"[Stopping] Terminating existing engine process (PID: $pidToKill)...\"; Stop-Process -Id $pidToKill -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 1; }"

echo [Starting] Launching fresh Cieri-1.5B GPU engine...
start "Cieri-1.5B Engine (Port 4242)" cmd /k "cd /d ""%~dp0"" && python cieri\engine_server.py"

echo [Success] Cieri engine launched in separate console window.
echo.
pause
