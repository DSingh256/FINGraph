# FinGraph — Temporal Graph Intelligence for Financial Fraud Detection

FinGraph detects suspicious transactions and coordinated fraud networks with graph
neural networks, and explains why each alert was raised.

> Status: **Phase 1 — Elliptic dataset engineering complete**. No models trained yet.

## Development machine

- Windows 11, Intel i7-13650HX (20 threads), 24 GB RAM (target budget: 16 GB)
- NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM (driver 617.71)
- Python 3.12.10 (use `py -3.12`; the default `python` is 3.14 and has no packages)
- pytest 7.4.3

### Current package status

| Package | State |
| --- | --- |
| torch | 2.13.0+cu130 (CUDA 13.0 build) — `torch.cuda.is_available()` is True |
| torch-geometric | 2.8.1 — GCNConv layer tested on the GPU |
| numpy, pandas, scipy, scikit-learn, xgboost, networkx, matplotlib | installed (system Python 3.12) |
| CUDA toolkit | 13.3 (`nvcc`) — separate from the driver CUDA version (13.4) |

GPU check: `py -3.12 scripts/check_env.py` sees the RTX 4050 (6.14 GB VRAM) and passes a
CUDA matrix multiply. A `GCNConv` forward pass on `cuda:0` also works.

## Setup

```powershell
py -3.12 -m pip install -r requirements.txt
```

To get GPU support, install torch from the CUDA wheel index:

```powershell
py -3.12 -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
```

`requirements-lock.txt` pins the verified versions (torch CUDA build included).
Reinstall exactly with:

```powershell
py -3.12 -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

## Phase 0 checks

```bash
py -3.12 scripts/check_env.py
py -3.12 -m pytest tests -q
```

## Phase 1 — Elliptic dataset

Raw files live in `data/raw/elliptic/` (ignored by Git). Rebuild the processed
dataset and the profile numbers with:

```bash
py -3.12 scripts/build_elliptic_dataset.py
py -3.12 -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_dataset_exploration.ipynb
py -3.12 -m pytest tests -q
```

Outputs:

- `data/processed/elliptic/` — arrays, masks, `node_mapping.csv`, feature
  columns, label mapping, preprocessing config and statistics (ignored by Git).
- `reports/dataset_profile.md` — full dataset profile with verified numbers.
- `reports/raw_integrity_report.json` — machine-readable integrity report.
- `reports/figures/fig0*.png` — 8 exploration plots.
- `notebooks/01_dataset_exploration.ipynb` — executed exploration notebook.

Key facts: 203,769 transactions, 165 numeric features (93 local + 72 aggregated,
already standardised) plus time step, 234,355 directed edges within time steps,
labels 4,545 illicit / 42,019 licit / 157,205 unknown, 49 weak components (one
per time step). Node order follows the raw feature table; original `txId`
values are kept for explanations.

## Project layout

```
data/raw/          raw datasets (gitignored)
data/processed/    processed datasets (gitignored)
notebooks/         exploration notebooks (01_dataset_exploration.ipynb)
scripts/           environment check and dataset build scripts
src/
  data/            load_data.py, preprocess.py (Elliptic loader, validation, graph)
  features/        feature engineering
  baselines/       logistic regression, tree models
  models/          GNN models
  evaluation/      metrics and evaluation
  utils/           config.py, seed.py
experiments/
  configs/         experiment configuration files
  results/         metrics and predictions (gitignored)
  models/          checkpoints (gitignored)
reports/figures/   report figures
tests/             basic project tests
```

## Hardware limits (defaults in `src/utils/config.py`)

- GPU memory budget: 4.5 GB of the 6 GB card (headroom for the display).
- RAM budget: 12 GB of the 16 GB target.
- Small model defaults (hidden dim 64, 2 layers, batch size 1024), easy to change.
- `resolve_device("auto")` uses CUDA when available and falls back to CPU.

## Notes from earlier work (kept, not deleted)

These files existed before Phase 0 and are not part of the Phase 0 structure:

- `src/fingraph/` — earlier Elliptic loader draft (`load_elliptic.py`, `download_elliptic.py`); superseded by `src/data/load_data.py` and `src/data/preprocess.py`
- `scripts/explore_elliptic.py` — earlier dataset check script; superseded by `notebooks/01_dataset_exploration.ipynb`
- `.venv/` — empty virtual environment (pip only); not used

The old incomplete features ZIP was removed with approval, and the three raw
Elliptic files were downloaded from the PyG mirror into `data/raw/elliptic/`
(CSV + ZIP, ignored by Git). Decide later if the remaining legacy items should
be removed.
