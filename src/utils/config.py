"""Project paths and hardware-aware configuration.

Defaults target the development laptop:
  - NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM
  - 16-24 GB system RAM
Everything falls back to CPU when CUDA is not available.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    notebooks: Path = PROJECT_ROOT / "notebooks"
    experiments: Path = PROJECT_ROOT / "experiments"
    configs: Path = PROJECT_ROOT / "experiments" / "configs"
    results: Path = PROJECT_ROOT / "experiments" / "results"
    models: Path = PROJECT_ROOT / "experiments" / "models"
    reports: Path = PROJECT_ROOT / "reports"
    figures: Path = PROJECT_ROOT / "reports" / "figures"
    tests: Path = PROJECT_ROOT / "tests"


@dataclass
class HardwareConfig:
    """Limits that keep the project inside 6 GB VRAM and 16 GB RAM."""
    device: str = "auto"            # "auto" | "cuda" | "cpu"
    gpu_memory_budget_gb: float = 4.5   # leave headroom on a 6 GB card
    ram_budget_gb: float = 12.0          # leave headroom on 16 GB
    num_workers: int = 0                 # Windows: 0 is the safe default
    pin_memory: bool = False
    seed: int = 42


@dataclass
class ModelSizeConfig:
    """Small, configurable model sizes. Scale up only with evidence."""
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.3
    batch_size: int = 1024               # sampled nodes/edges per step


@dataclass
class Config:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    model: ModelSizeConfig = field(default_factory=ModelSizeConfig)
    paths: Paths = field(default_factory=Paths)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls()
        for key in ("hardware", "model"):
            if key in raw:
                setattr(cfg, key, type(getattr(cfg, key))(**raw[key]))
        return cfg


def resolve_device(preference: str = "auto") -> torch.device:
    """Return the torch device. Falls back to CPU when CUDA is unavailable."""
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        print("[warn] CUDA requested but not available; using CPU.")
    return torch.device("cpu")


def ensure_dirs(paths: Paths | None = None) -> None:
    """Create the directory tree if a folder is missing."""
    p = paths or Paths()
    for value in asdict(p).values():
        Path(value).mkdir(parents=True, exist_ok=True)
