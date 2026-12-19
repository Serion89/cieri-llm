@echo off
title Build All Native Salivo Binaries
cd /d "%~dp0"

echo =========================================================
echo       Compiling All Native Salivo Binaries (sf build)    
echo =========================================================
echo.

if not exist "build" mkdir "build"

echo [1/4] Building cieri_chat.sal...
sf build salivo_runner\cieri_chat.sal

echo [2/4] Building cieri_llm.sal...
sf build salivo_runner\cieri_llm.sal

echo [3/4] Building cieri_net.sal...
sf build salivo_runner\cieri_net.sal

echo [4/4] Building cieri_1b_engine.sal...
sf build salivo_runner\cieri_1b_engine.sal

echo.
echo All native binaries compiled successfully into build\ folder:
dir /b build\*.exe
echo =========================================================
pause
