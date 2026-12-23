"""Phase 0 basic checks: config, seed, folder structure."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from utils.config import Config, Paths, resolve_device
from utils.seed import set_seed


def test_project_folders_exist() -> None:
    for rel in [
        "data/raw", "data/processed", "notebooks",
        "src/data", "src/features", "src/baselines", "src/models",
        "src/evaluation", "src/utils",
        "experiments/configs", "experiments/results", "experiments/models",
        "reports/figures", "tests",
    ]:
        assert (ROOT / rel).is_dir(), f"missing folder: {rel}"


def test_seed_is_reproducible() -> None:
    set_seed(123)
    a_torch = torch.randn(5)
    a_np = np.random.rand(5)
    set_seed(123)
    b_torch = torch.randn(5)
    b_np = np.random.rand(5)
    assert torch.equal(a_torch, b_torch)
    assert np.allclose(a_np, b_np)


def test_device_fallback() -> None:
    assert resolve_device("cpu").type == "cpu"
    dev = resolve_device("auto")
    assert dev.type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        assert resolve_device("cuda").type == "cpu"


def test_config_save_load(tmp_path: Path) -> None:
    cfg = Config()
    cfg.hardware.seed = 7
    cfg.model.hidden_dim = 32
    out = tmp_path / "cfg.json"
    cfg.save(out)
    loaded = Config.load(out)
    assert loaded.hardware.seed == 7
    assert loaded.model.hidden_dim == 32
    assert loaded.hardware.gpu_memory_budget_gb <= 6.0
    assert loaded.hardware.ram_budget_gb <= 16.0


def test_paths_inside_project() -> None:
    p = Paths()
    assert p.data_raw.is_relative_to(ROOT)
    assert p.models.is_relative_to(ROOT)
