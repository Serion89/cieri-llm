@echo off
title Cieri 7B Neural GPU Engine (RTX 4060)
cd /d "%~dp0"

echo =========================================================
echo       CIERI 7B: Local Neural GPU Engine (Kiln Harness)
echo =========================================================
echo Default: Cieri 7B IQ4_XS + Salivo LoRA (auto-fallback 1.5B)
echo Runtime: llama.cpp, FlashAttention, q8_0 KV cache
echo Harness: Kiln Sandbox ^| Stdlib RAG ^| Deep Debate ^| Media Tools
echo Port:    127.0.0.1:4242
echo =========================================================
echo.

python cieri\engine_server.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Engine exited with error code %ERRORLEVEL%.
    pause
)
