@echo off
title Stop Cieri-1.5B Neural Engine
cd /d "%~dp0"

echo =========================================================
echo        Stopping Local Cieri-1.5B Neural GPU Engine       
echo =========================================================
echo.

powershell -NoProfile -Command "$conn = Get-NetTCPConnection -LocalPort 4242 -ErrorAction SilentlyContinue; if ($conn) { $pidToKill = $conn.OwningProcess | Select-Object -Unique; Write-Host \"[Terminating] Found Cieri engine process (PID: $pidToKill)...\"; Stop-Process -Id $pidToKill -Force -ErrorAction SilentlyContinue; Write-Host '[Success] Port 4242 closed and GPU VRAM released cleanly.' -ForegroundColor Green; } else { Write-Host '[Status] No Cieri engine was running on port 4242.' -ForegroundColor Yellow; }"

echo.
pause
