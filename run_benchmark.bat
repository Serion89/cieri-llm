@echo off
title Cieri-1.5B Native Hardware Benchmark
cd /d "%~dp0"

echo =========================================================
echo       Cieri-1.5B Native Salivo Hardware Benchmark        
echo =========================================================
echo Architecture: 1.21 Billion Parameters (Native Machine Code)
echo Memory: Q4_0 Block Quantized (606 MB RAM)
echo.

if not exist "build\cieri_llm.exe" (
    echo [Compiling] cieri_llm.sal...
    sf build salivo_runner\cieri_llm.sal
)

build\cieri_llm.exe

echo.
pause
