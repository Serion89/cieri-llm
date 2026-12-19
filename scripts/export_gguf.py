"""Export cieri_salivo_model/ to a quantized GGUF for the llama.cpp engine.

Q6_K keeps answers matching the fp16 weights while running ~3x faster in ~40% less VRAM.
The engine runs this automatically when the GGUF is missing or older than the weights,
so a retrain (continuous_trainer.py / finetune_salivo.py) is picked up on the next start.

    python scripts/export_gguf.py [--quant q6_k|q8_0|q4_k_m|q4_k_s|iq4_xs|q3_k_m|q3_k_s|q2_k]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "cieri_salivo_model"
CACHE_DIR = BASE_DIR / ".cache"
LLAMA_CPP_DIR = CACHE_DIR / "llama.cpp"
LLAMA_CPP_COMMIT = "bed0a856606ee4a24a164066f73d2379447033f5"  # converter version verified with llama-cpp-python 0.3.36


def gguf_path(quant: str = "q6_k") -> Path:
    return MODEL_DIR / f"cieri-{quant}.gguf"


def add_cuda_dlls():
    """llama-cpp-python's CUDA build needs cudart/cublas; reuse the copies shipped with torch (no torch import)."""
    import importlib.util

    dirs = [os.path.join(importlib.util.find_spec("llama_cpp").submodule_search_locations[0], "lib")]
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec:
        dirs.insert(0, os.path.join(torch_spec.submodule_search_locations[0], "lib"))
    os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])


def ensure_converter():
    if (LLAMA_CPP_DIR / "convert_hf_to_gguf.py").exists():
        return
    CACHE_DIR.mkdir(exist_ok=True)
    run = lambda *a: subprocess.run(["git", *a], cwd=CACHE_DIR if a[0] == "clone" else LLAMA_CPP_DIR, check=True)
    run("clone", "--filter=blob:none", "--no-checkout", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_CPP_DIR))
    run("sparse-checkout", "set", "gguf-py", "conversion")
    run("checkout", LLAMA_CPP_COMMIT)


def export(quant: str = "q6_k", model_dir: Path | None = None) -> Path:
    ensure_converter()
    src_dir = Path(model_dir) if model_dir else MODEL_DIR
    out = src_dir / f"cieri-{quant}.gguf"
    work = CACHE_DIR / "hf-export"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # Hard links avoid copying 3 GB; config gets the standard Qwen2 architecture name the converter knows
    for f in src_dir.iterdir():
        if f.is_file() and f.suffix != ".gguf" and f.name != "config.json":
            os.link(f, work / f.name)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["architectures"] = ["Qwen2ForCausalLM"]
    (work / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    f16 = CACHE_DIR / "cieri-f16.gguf"
    env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP_DIR / "gguf-py"))
    print(f"[export] Converting weights to GGUF (f16)...")
    subprocess.run([sys.executable, str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"), str(work),
                    "--outtype", "f16", "--outfile", str(f16)], env=env, check=True)

    add_cuda_dlls()
    import llama_cpp

    ftype_map = {
        "q8_0": "LLAMA_FTYPE_MOSTLY_Q8_0",
        "q6_k": "LLAMA_FTYPE_MOSTLY_Q6_K",
        "q4_k_m": "LLAMA_FTYPE_MOSTLY_Q4_K_M",
        "q4_k_s": "LLAMA_FTYPE_MOSTLY_Q4_K_S",
        "iq4_xs": "LLAMA_FTYPE_MOSTLY_IQ4_XS",
        "q3_k_m": "LLAMA_FTYPE_MOSTLY_Q3_K_M",
        "q3_k_s": "LLAMA_FTYPE_MOSTLY_Q3_K_S",
        "q2_k": "LLAMA_FTYPE_MOSTLY_Q2_K",
    }
    attr = ftype_map.get(quant)
    if not attr or not hasattr(llama_cpp, attr):
        raise ValueError(f"Unsupported quant '{quant}' in this llama-cpp-python build.")
    ftype = getattr(llama_cpp, attr)
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = ftype
    params.nthread = os.cpu_count() or 4
    print(f"[export] Quantizing to {quant.upper()}...")
    tmp = out.with_suffix(".tmp")
    if llama_cpp.llama_model_quantize(str(f16).encode(), str(tmp).encode(), params) != 0:
        raise RuntimeError("llama.cpp quantization failed")
    os.replace(tmp, out)
    f16.unlink()
    shutil.rmtree(work, ignore_errors=True)
    print(f"[export] Wrote {out} ({out.stat().st_size // 2**20} MB)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--quant",
        default="q6_k",
        choices=["q6_k", "q8_0", "q4_k_m", "q4_k_s", "iq4_xs", "q3_k_m", "q3_k_s", "q2_k"],
    )
    export(ap.parse_args().quant)
