"""Preprocess the raw Elliptic tables into aligned arrays and a PyG graph.

Decisions (all deterministic and saved with the processed dataset):
  * Node order is the row order of ``elliptic_txs_features.csv`` (0..N-1).
    Transaction IDs are kept in ``tx_ids`` and in ``node_mapping.csv``.
  * Labels: 1 = illicit, 0 = licit, -1 = unknown. Unknown labels stay as -1;
    they are never dropped and never treated as negatives.
  * Missing / infinite features: strict policy by default (raise). The option
    ``on_nonfinite_features="zero"`` replaces them with 0.0 and records the
    count. The real Elliptic files contain 0 missing / 0 infinite values.
  * Edges: default policy ``edge_direction="directed"`` keeps the raw flow
    txId1 -> txId2. ``"bidirectional"`` adds the reverse direction within the
    same time step. Self-loops and duplicates are not stored; by default they
    raise, and options ``"drop"`` / ``"deduplicate"`` remove them explicitly.
    No silent dropping happens: every change is counted in ``stats``.
  * Time: edges must connect transactions in the same time step (checked and
    enforced). Chronological masks follow the Elliptic paper convention:
    train = steps 1..34, val = steps 35..42, test = steps 43..49.
  * No feature uses labels. Aggregated features come from the dataset itself
    (one-hop within the same time step), so they do not cross time boundaries.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from data.load_data import (
    AGGREGATED_FEATURE_COLUMNS,
    CLASS_ILLICIT_RAW,
    CLASS_LICIT_RAW,
    CLASS_UNKNOWN_RAW,
    FEATURE_COLUMNS,
    LOCAL_FEATURE_COLUMNS,
    N_AGGREGATED_FEATURES,
    N_FEATURE_COLUMNS,
    N_LOCAL_FEATURES,
    PROJECT_ROOT,
    EllipticRaw,
    load_raw_dataset,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "elliptic"

LABEL_ILLICIT = 1
LABEL_LICIT = 0
LABEL_UNKNOWN = -1
RAW_TO_LABEL = {
    CLASS_ILLICIT_RAW: LABEL_ILLICIT,
    CLASS_LICIT_RAW: LABEL_LICIT,
    CLASS_UNKNOWN_RAW: LABEL_UNKNOWN,
}
LABEL_NAMES = {
    LABEL_ILLICIT: "illicit",
    LABEL_LICIT: "licit",
    LABEL_UNKNOWN: "unknown",
}

TRAIN_END_STEP = 34
VAL_END_STEP = 42

VALID_DIRECTIONS = {"directed", "bidirectional"}
VALID_DUPLICATE_POLICIES = {"raise", "deduplicate"}
VALID_SELF_LOOP_POLICIES = {"raise", "drop"}
VALID_NONFINITE_POLICIES = {"raise", "zero"}


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for deterministic preprocessing."""

    train_end_step: int = TRAIN_END_STEP
    val_end_step: int = VAL_END_STEP
    on_nonfinite_features: str = "raise"   # "raise" | "zero"
    on_self_loops: str = "raise"           # "raise" | "drop"
    on_duplicate_edges: str = "raise"      # "raise" | "deduplicate"
    edge_direction: str = "directed"       # "directed" | "bidirectional"

    def validate(self) -> None:
        if not 1 <= self.train_end_step < self.val_end_step < 49:
            raise ValueError(
                "Expected 1 <= train_end_step < val_end_step < 49 "
                f"(got {self.train_end_step}, {self.val_end_step})."
            )
        if self.on_nonfinite_features not in VALID_NONFINITE_POLICIES:
            raise ValueError(f"Unknown on_nonfinite_features policy: {self.on_nonfinite_features}")
        if self.on_self_loops not in VALID_SELF_LOOP_POLICIES:
            raise ValueError(f"Unknown on_self_loops policy: {self.on_self_loops}")
        if self.on_duplicate_edges not in VALID_DUPLICATE_POLICIES:
            raise ValueError(f"Unknown on_duplicate_edges policy: {self.on_duplicate_edges}")
        if self.edge_direction not in VALID_DIRECTIONS:
            raise ValueError(f"Unknown edge_direction policy: {self.edge_direction}")


@dataclass
class ProcessedElliptic:
    """Aligned arrays for the Elliptic graph. Node i corresponds to tx_ids[i]."""

    tx_ids: np.ndarray            # (N,) int64
    time_step: np.ndarray         # (N,) int64
    x: np.ndarray                 # (N, 165) float32
    y: np.ndarray                 # (N,) int64: 1 illicit, 0 licit, -1 unknown
    edge_index: np.ndarray        # (2, E) int64, row 0 = source, row 1 = target
    train_mask: np.ndarray        # (N,) bool
    val_mask: np.ndarray          # (N,) bool
    test_mask: np.ndarray         # (N,) bool
    feature_columns: list[str]
    config: PreprocessConfig
    stats: dict[str, Any]

    @property
    def n_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to_pyg_data(self) -> Data:
        """Return a PyG ``Data`` object (arrays are shared, not copied)."""
        data = Data(
            x=torch.from_numpy(np.ascontiguousarray(self.x)),
            edge_index=torch.from_numpy(np.ascontiguousarray(self.edge_index)),
            y=torch.from_numpy(self.y),
            time_step=torch.from_numpy(self.time_step),
            tx_ids=torch.from_numpy(self.tx_ids),
            train_mask=torch.from_numpy(self.train_mask),
            val_mask=torch.from_numpy(self.val_mask),
            test_mask=torch.from_numpy(self.test_mask),
        )
        validate_graph(data)
        return data


def validate_graph(data: Data) -> None:
    """Check tensor dimensions, index ranges and mask alignment of a graph."""
    if data.x.ndim != 2 or data.x.shape[1] != N_FEATURE_COLUMNS:
        raise ValueError(f"x must have shape (N, {N_FEATURE_COLUMNS}), got {tuple(data.x.shape)}")
    n = int(data.x.shape[0])
    if data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape (2, E), got {tuple(data.edge_index.shape)}")
    if data.edge_index.shape[1] > 0:
        if int(data.edge_index.min()) < 0 or int(data.edge_index.max()) >= n:
            raise ValueError("edge_index contains node indices outside [0, N).")
        if torch.any(data.edge_index[0] == data.edge_index[1]):
            raise ValueError("edge_index contains self-loops, which the graph policy forbids.")
    for name in ("y", "time_step", "tx_ids"):
        if getattr(data, name).shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), got {tuple(getattr(data, name).shape)}")
    for name in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, name)
        if mask.shape != (n,) or mask.dtype != torch.bool:
            raise ValueError(f"{name} must be a bool tensor of shape ({n},)")
    if int(data.num_nodes or n) != n:
        raise ValueError("num_nodes does not match x.shape[0].")
    overlap = (
        (data.train_mask & data.val_mask)
        | (data.train_mask & data.test_mask)
        | (data.val_mask & data.test_mask)
    )
    if bool(overlap.any()):
        raise ValueError("train/val/test masks overlap.")
    if data.edge_index.shape[1] > 0:
        src_step = data.time_step[data.edge_index[0]]
        dst_step = data.time_step[data.edge_index[1]]
        if not torch.equal(src_step, dst_step):
            raise ValueError("edge_index contains edges across different time steps.")


def _align_labels(raw: EllipticRaw, tx_to_node: pd.Series) -> np.ndarray:
    """Map raw class strings to -1/0/1 aligned to feature rows. Strict checks."""
    features_ids = set(raw.features["txId"].tolist())
    class_ids = set(raw.classes["txId"].tolist())
    missing_rows = len(features_ids - class_ids)
    extra_rows = len(class_ids - features_ids)
    if missing_rows or extra_rows:
        raise ValueError(
            "Transaction IDs in features and classes do not match: "
            f"{missing_rows} feature rows have no class row, "
            f"{extra_rows} class rows have no feature row."
        )
    unknown_values = sorted(set(raw.classes["class"]) - set(RAW_TO_LABEL))
    if unknown_values:
        raise ValueError(f"Unexpected raw class values: {unknown_values}")

    node_index = raw.classes["txId"].map(tx_to_node)
    y = np.full(len(raw.features), LABEL_UNKNOWN, dtype=np.int64)
    y[node_index.to_numpy(dtype=np.int64)] = (
        raw.classes["class"].map(RAW_TO_LABEL).to_numpy(dtype=np.int64)
    )
    return y


def preprocess(raw: EllipticRaw, config: PreprocessConfig | None = None) -> ProcessedElliptic:
    """Validate raw tables and build aligned feature, label and edge arrays."""
    cfg = config or PreprocessConfig()
    cfg.validate()

    features = raw.features
    if features.columns.tolist() != ["txId", "time_step"] + FEATURE_COLUMNS:
        raise ValueError(
            "Feature table columns do not match the expected layout "
            "(txId, time_step, 93 local, 72 aggregated features)."
        )
    if len(LOCAL_FEATURE_COLUMNS) != N_LOCAL_FEATURES or len(AGGREGATED_FEATURE_COLUMNS) != N_AGGREGATED_FEATURES:
        raise AssertionError("feature column definition mismatch")

    tx_ids = features["txId"].to_numpy(dtype=np.int64, copy=True)
    if pd.Series(tx_ids).duplicated().any() or len(np.unique(tx_ids)) != len(tx_ids):
        raise ValueError("Duplicate transaction IDs in the feature table.")
    time_step = features["time_step"].to_numpy(dtype=np.int64, copy=True)
    if time_step.min() < 1 or time_step.max() > 49:
        raise ValueError("time_step values outside [1, 49].")

    n_nodes = len(tx_ids)
    # Node index = row position in the feature table.
    tx_to_node = pd.Series(np.arange(n_nodes, dtype=np.int64), index=tx_ids)

    # Labels: validate and map, aligned to node order. Unknown stays -1.
    y = _align_labels(raw, tx_to_node)

    # Features: float32 matrix, explicit non-finite policy.
    x = features[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    if x.shape != (n_nodes, N_FEATURE_COLUMNS):
        raise ValueError(f"Unexpected feature matrix shape: {x.shape}")
    nonfinite_mask = ~np.isfinite(x)
    nonfinite_total = int(nonfinite_mask.sum())
    nan_count = int(np.isnan(x).sum())
    inf_count = int(np.isinf(x).sum())
    nonfinite_replaced = 0
    if nonfinite_total:
        if cfg.on_nonfinite_features == "raise":
            raise ValueError(
                f"Feature matrix has {nan_count} missing and {inf_count} infinite values. "
                "Fix the raw data or set on_nonfinite_features='zero' explicitly."
            )
        x[nonfinite_mask] = 0.0
        nonfinite_replaced = nonfinite_total

    # Edges: validate references, duplicates, self-loops, temporal consistency.
    edges = raw.edges
    src_node = edges["txId1"].map(tx_to_node)
    dst_node = edges["txId2"].map(tx_to_node)
    invalid = src_node.isna() | dst_node.isna()
    if invalid.any():
        sample = edges.loc[invalid, ["txId1", "txId2"]].head(5).to_dict("records")
        raise ValueError(
            f"{int(invalid.sum())} edge(s) reference transaction IDs absent from the "
            f"feature table (examples: {sample})."
        )
    src = src_node.to_numpy(dtype=np.int64)
    dst = dst_node.to_numpy(dtype=np.int64)

    self_loop_mask = src == dst
    removed_self_loops = 0
    if self_loop_mask.any():
        if cfg.on_self_loops == "raise":
            raise ValueError(
                f"Edge table has {int(self_loop_mask.sum())} self-loop(s); "
                "set on_self_loops='drop' to remove them explicitly."
            )
        src, dst = src[~self_loop_mask], dst[~self_loop_mask]
        removed_self_loops = int(self_loop_mask.sum())

    src_step, dst_step = time_step[src], time_step[dst]
    cross_time = src_step != dst_step
    if cross_time.any():
        raise ValueError(
            f"{int(cross_time.sum())} edge(s) connect different time steps. "
            "Elliptic edges must stay inside one time step to avoid future leakage."
        )

    both = np.stack([src, dst], axis=1)
    duplicate_mask = pd.DataFrame(both, columns=["src", "dst"]).duplicated()
    duplicate_count = int(duplicate_mask.sum())
    removed_duplicates = 0
    if duplicate_count:
        if cfg.on_duplicate_edges == "raise":
            raise ValueError(
                f"Edge table has {duplicate_count} duplicate directed edge(s); "
                "set on_duplicate_edges='deduplicate' to remove them explicitly."
            )
        both = both[~duplicate_mask]
        removed_duplicates = duplicate_count

    if cfg.edge_direction == "bidirectional":
        reverse = both[:, ::-1]
        combined = np.concatenate([both, reverse], axis=0)
        # Deduplicate exact directed pairs (only needed if both directions existed).
        combined = np.unique(combined, axis=0)
        both = combined
    edge_index = np.ascontiguousarray(both.T.astype(np.int64))

    if edge_index.shape[1] and (
        edge_index.min() < 0 or edge_index.max() >= n_nodes
    ):
        raise ValueError("Edge index out of range after mapping.")

    train_mask = time_step <= cfg.train_end_step
    val_mask = (time_step > cfg.train_end_step) & (time_step <= cfg.val_end_step)
    test_mask = time_step > cfg.val_end_step
    if not np.array_equal(train_mask | val_mask | test_mask, np.ones(n_nodes, dtype=bool)):
        raise ValueError("Chronological split masks do not cover all nodes.")

    labeled_mask = y != LABEL_UNKNOWN
    steps = time_step
    stats: dict[str, Any] = {
        "n_nodes": int(n_nodes),
        "n_edges": int(edge_index.shape[1]),
        "n_features": int(N_FEATURE_COLUMNS),
        "n_local_features": int(N_LOCAL_FEATURES),
        "n_aggregated_features": int(N_AGGREGATED_FEATURES),
        "edge_direction": cfg.edge_direction,
        "self_loops_stored": False,
        "self_loops_removed_from_raw": removed_self_loops,
        "duplicate_edges_removed_from_raw": removed_duplicates,
        "nonfinite_values_in_features": nonfinite_total,
        "nonfinite_values_replaced": nonfinite_replaced,
        "missing_values_remaining": 0,
        "time_steps": {
            "min": int(steps.min()),
            "max": int(steps.max()),
            "n_distinct": int(len(np.unique(steps))),
        },
        "labels": {
            "illicit": int((y == LABEL_ILLICIT).sum()),
            "licit": int((y == LABEL_LICIT).sum()),
            "unknown": int((y == LABEL_UNKNOWN).sum()),
            "labeled_total": int(labeled_mask.sum()),
            "missing_labels": 0,
        },
        "splits": {
            "train": {
                "time_steps": [1, int(cfg.train_end_step)],
                "nodes": int(train_mask.sum()),
                "labeled": int((train_mask & labeled_mask).sum()),
                "illicit": int((train_mask & (y == LABEL_ILLICIT)).sum()),
                "licit": int((train_mask & (y == LABEL_LICIT)).sum()),
            },
            "val": {
                "time_steps": [int(cfg.train_end_step) + 1, int(cfg.val_end_step)],
                "nodes": int(val_mask.sum()),
                "labeled": int((val_mask & labeled_mask).sum()),
                "illicit": int((val_mask & (y == LABEL_ILLICIT)).sum()),
                "licit": int((val_mask & (y == LABEL_LICIT)).sum()),
            },
            "test": {
                "time_steps": [int(cfg.val_end_step) + 1, int(steps.max())],
                "nodes": int(test_mask.sum()),
                "labeled": int((test_mask & labeled_mask).sum()),
                "illicit": int((test_mask & (y == LABEL_ILLICIT)).sum()),
                "licit": int((test_mask & (y == LABEL_LICIT)).sum()),
            },
        },
    }

    return ProcessedElliptic(
        tx_ids=tx_ids,
        time_step=time_step,
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        feature_columns=list(FEATURE_COLUMNS),
        config=cfg,
        stats=stats,
    )


def build_graph(raw: EllipticRaw, config: PreprocessConfig | None = None) -> Data:
    """Preprocess raw tables and return a validated PyTorch Geometric ``Data``."""
    return preprocess(raw, config).to_pyg_data()


def save_processed(processed: ProcessedElliptic, out_dir: Path | str | None = None) -> Path:
    """Save arrays, ID mapping, column definitions, config and statistics."""
    out = Path(out_dir) if out_dir is not None else PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "x.npy", processed.x)
    np.save(out / "time_step.npy", processed.time_step)
    np.save(out / "labels.npy", processed.y)
    np.save(out / "tx_ids.npy", processed.tx_ids)
    np.save(out / "edge_index.npy", processed.edge_index)
    np.savez_compressed(
        out / "masks.npz",
        train=processed.train_mask,
        val=processed.val_mask,
        test=processed.test_mask,
    )

    # Transaction ID mapping, aligned to node index. Kept for later explanations.
    split = np.where(processed.train_mask, "train",
                     np.where(processed.val_mask, "val", "test"))
    mapping = pd.DataFrame({
        "node_idx": np.arange(processed.n_nodes, dtype=np.int64),
        "txId": processed.tx_ids,
        "time_step": processed.time_step,
        "label": processed.y,
        "label_name": [LABEL_NAMES[int(v)] for v in processed.y],
        "split": split,
    })
    mapping.to_csv(out / "node_mapping.csv", index=False)

    feature_defs = {
        "n_features": N_FEATURE_COLUMNS,
        "n_local_features": N_LOCAL_FEATURES,
        "n_aggregated_features": N_AGGREGATED_FEATURES,
        "time_step_column": "time_step",
        "tx_id_column": "txId",
        "local_features": LOCAL_FEATURE_COLUMNS,
        "aggregated_features": AGGREGATED_FEATURE_COLUMNS,
        "all_features": list(FEATURE_COLUMNS),
    }
    (out / "feature_columns.json").write_text(
        json.dumps(feature_defs, indent=2), encoding="utf-8"
    )
    label_defs = {
        "raw_to_encoded": RAW_TO_LABEL,
        "encoded_to_name": {str(k): v for k, v in LABEL_NAMES.items()},
        "illicit": LABEL_ILLICIT,
        "licit": LABEL_LICIT,
        "unknown": LABEL_UNKNOWN,
    }
    (out / "label_mapping.json").write_text(json.dumps(label_defs, indent=2), encoding="utf-8")
    (out / "preprocessing_config.json").write_text(
        json.dumps(asdict(processed.config), indent=2), encoding="utf-8"
    )
    (out / "dataset_stats.json").write_text(
        json.dumps(processed.stats, indent=2), encoding="utf-8"
    )
    return out


def load_processed(out_dir: Path | str | None = None) -> ProcessedElliptic:
    """Load a processed Elliptic dataset saved by ``save_processed``."""
    out = Path(out_dir) if out_dir is not None else PROCESSED_DIR
    required = [
        "x.npy", "time_step.npy", "labels.npy", "tx_ids.npy", "edge_index.npy",
        "masks.npz", "feature_columns.json", "preprocessing_config.json",
    ]
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Processed dataset in {out} is missing: {missing}")

    cfg_raw = json.loads((out / "preprocessing_config.json").read_text(encoding="utf-8"))
    config = PreprocessConfig(**cfg_raw)
    masks = np.load(out / "masks.npz")
    stats_path = out / "dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    feature_defs = json.loads((out / "feature_columns.json").read_text(encoding="utf-8"))

    processed = ProcessedElliptic(
        tx_ids=np.load(out / "tx_ids.npy"),
        time_step=np.load(out / "time_step.npy"),
        x=np.load(out / "x.npy"),
        y=np.load(out / "labels.npy"),
        edge_index=np.load(out / "edge_index.npy"),
        train_mask=masks["train"],
        val_mask=masks["val"],
        test_mask=masks["test"],
        feature_columns=list(feature_defs["all_features"]),
        config=config,
        stats=stats,
    )
    validate_graph(processed.to_pyg_data())
    return processed


def _load_default_raw() -> EllipticRaw:
    return load_raw_dataset()
