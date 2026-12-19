"""Build standalone cieri_engine executable using PyInstaller.
Bundles Python, llama_cpp, and CUDA DLLs into build/engine/.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CIERI_DIR = ROOT_DIR / "cieri"
BUILD_DIR = ROOT_DIR / "build"
ENGINE_DIR = BUILD_DIR / "engine"

def build_engine():
    print("[1/3] Preparing PyInstaller build for cieri_engine...")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Collect llama_cpp lib folder
    import importlib.util
    llama_spec = importlib.util.find_spec("llama_cpp")
    llama_lib = os.path.join(llama_spec.submodule_search_locations[0], "lib")
    
    # Collect torch CUDA DLLs
    torch_spec = importlib.util.find_spec("torch")
    torch_lib = os.path.join(torch_spec.submodule_search_locations[0], "lib")
    cuda_dlls = ["cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"]
    
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--name", "cieri_engine",
        f"--distpath={BUILD_DIR / 'dist'}",
        f"--workpath={BUILD_DIR / 'build_pyi'}",
        "--hidden-import=jinja2",
        "--hidden-import=llama_cpp",
        "--hidden-import=ctypes",
        f"--add-data={llama_lib};llama_cpp/lib",
        f"--add-data={ROOT_DIR / 'scripts' / 'export_gguf.py'};.",
        str(CIERI_DIR / "engine_server.py")
    ]
    
    # Add CUDA DLLs
    for dll in cuda_dlls:
        dll_path = os.path.join(torch_lib, dll)
        if os.path.exists(dll_path):
            cmd.append(f"--add-binary={dll_path};.")
            
    print("[2/3] Running PyInstaller command...")
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)
    
    # Move to build/engine
    dist_engine = BUILD_DIR / "dist" / "cieri_engine"
    if ENGINE_DIR.exists():
        shutil.rmtree(ENGINE_DIR)
    shutil.move(dist_engine, ENGINE_DIR)
    
    # Cleanup work dirs
    shutil.rmtree(BUILD_DIR / "dist", ignore_errors=True)
    shutil.rmtree(BUILD_DIR / "build_pyi", ignore_errors=True)
    
    spec_file = ROOT_DIR / "cieri_engine.spec"
    if spec_file.exists():
        spec_file.unlink()
        
    print(f"[3/3] Successfully built standalone engine at: {ENGINE_DIR / 'cieri_engine.exe'}")

if __name__ == "__main__":
    build_engine()
