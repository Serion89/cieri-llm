# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['C:\\Cieri-llm-main\\cieri\\engine_server.py'],
    pathex=[],
    binaries=[('C:\\Users\\sahil\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\torch\\lib\\cublas64_12.dll', '.'), ('C:\\Users\\sahil\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\torch\\lib\\cublasLt64_12.dll', '.'), ('C:\\Users\\sahil\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\torch\\lib\\cudart64_12.dll', '.')],
    datas=[('C:\\Users\\sahil\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\llama_cpp\\lib', 'llama_cpp/lib'), ('C:\\Cieri-llm-main\\scripts\\export_gguf.py', '.')],
    hiddenimports=['jinja2', 'llama_cpp', 'ctypes'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='cieri_engine',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='cieri_engine',
)
