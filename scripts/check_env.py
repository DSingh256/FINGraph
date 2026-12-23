"""Phase 0 environment check.

Usage:
    py -3.12 scripts/check_env.py
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def section(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def main() -> int:
    section("Python")
    print("executable :", sys.executable)
    print("version    :", sys.version.replace("\n", " "))
    print("platform   :", platform.platform())

    section("Packages")
    ok = True
    try:
        import torch
        print("torch            :", torch.__version__)
        print("torch.version.cuda:", torch.version.cuda)
        print("cuda available   :", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("device           :", torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            print("VRAM total GB    :", round(props.total_memory / 1e9, 2))
            x = torch.randn(256, 256, device="cuda")
            _ = x @ x
            print("GPU matmul       : OK")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print("torch error      :", exc)

    for mod in ("numpy", "pandas", "sklearn", "xgboost", "networkx", "matplotlib", "scipy"):
        try:
            m = __import__(mod)
            print(f"{mod:<16} :", getattr(m, "__version__", "installed"))
        except Exception:  # noqa: BLE001
            print(f"{mod:<16} : MISSING")

    try:
        import torch_geometric
        print("torch_geometric  :", torch_geometric.__version__)
    except Exception:  # noqa: BLE001
        ok = False
        print("torch_geometric  : MISSING")

    section("NVIDIA driver (nvidia-smi)")
    if shutil.which("nvidia-smi"):
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
             "--format=csv"],
            check=False,
        )
    else:
        print("nvidia-smi not found on PATH")

    section("CUDA toolkit")
    nvcc = shutil.which("nvcc")
    print("nvcc:", nvcc or "not found")
    if nvcc:
        subprocess.run([nvcc, "--version"], check=False)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
