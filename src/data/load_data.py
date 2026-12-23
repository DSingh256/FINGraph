"""Load and inspect the raw Elliptic Bitcoin dataset CSV files.

Raw files (in ``data/raw/elliptic/``):
  - ``elliptic_txs_features.csv``: no header; 167 columns:
      col 0 = txId, col 1 = time_step, cols 2..94 = 93 local features,
      cols 95..166 = 72 aggregated features (Weber et al., 2019).
  - ``elliptic_txs_classes.csv``: header ``txId,class`` with values
      ``1`` (illicit), ``2`` (licit), ``unknown``.
  - ``elliptic_txs_edgelist.csv``: header ``txId1,txId2``; directed payment
      flow (txId1 -> txId2) within one time step.

No record is dropped or filled here. Structural errors raise ``DataLoadError``
with a clear message. Missing / infinite feature values are counted and kept
as they are; ``src.data.preprocess`` applies the documented policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "elliptic"

FEATURES_FILE = "elliptic_txs_features.csv"
CLASSES_FILE = "elliptic_txs_classes.csv"
EDGES_FILE = "elliptic_txs_edgelist.csv"

# The 166 dataset features are: 1 time step + 93 local + 72 aggregated.
N_LOCAL_FEATURES = 93
N_AGGREGATED_FEATURES = 72
N_FEATURE_COLUMNS = N_LOCAL_FEATURES + N_AGGREGATED_FEATURES  # 165
FEATURES_RAW_COLUMNS = ["txId", "time_step"]
FEATURES_RAW_N_COLS = 2 + N_FEATURE_COLUMNS  # 167

LOCAL_FEATURE_COLUMNS = [f"local_f{i:02d}" for i in range(1, N_LOCAL_FEATURES + 1)]
AGGREGATED_FEATURE_COLUMNS = [f"agg_f{i:02d}" for i in range(1, N_AGGREGATED_FEATURES + 1)]
FEATURE_COLUMNS = LOCAL_FEATURE_COLUMNS + AGGREGATED_FEATURE_COLUMNS

MIN_TIME_STEP = 1
MAX_TIME_STEP = 49

CLASS_ILLICIT_RAW = "1"
CLASS_LICIT_RAW = "2"
CLASS_UNKNOWN_RAW = "unknown"
EXPECTED_CLASS_VALUES = {CLASS_ILLICIT_RAW, CLASS_LICIT_RAW, CLASS_UNKNOWN_RAW}


class DataLoadError(ValueError):
    """Raised when a raw Elliptic file is missing, malformed or inconsistent."""


@dataclass
class EllipticRaw:
    """Raw tables, exactly as read from disk (no rows dropped or merged)."""

    features: pd.DataFrame  # txId, time_step, local_f01..local_f93, agg_f01..agg_f72
    classes: pd.DataFrame   # txId, class (raw strings: "1", "2", "unknown")
    edges: pd.DataFrame     # txId1, txId2 (directed)

    @property
    def n_nodes(self) -> int:
        return len(self.features)

    @property
    def n_edges(self) -> int:
        return len(self.edges)


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise DataLoadError(
            f"Missing required raw dataset file: {path}. "
            f"Download the Elliptic dataset into {RAW_DIR}."
        )
    if path.stat().st_size == 0:
        raise DataLoadError(f"Raw dataset file is empty: {path}")


def _parse_int_column(series: pd.Series, column: str, path: Path) -> np.ndarray:
    """Parse an identifier column to int64. Reject blanks, NaN and fractions."""
    text = series.astype(str).str.strip()
    numeric = pd.to_numeric(text, errors="coerce")
    bad = numeric.isna() | ~np.isfinite(numeric) | (numeric % 1 != 0)
    if bad.any():
        sample_rows = [int(i) for i in np.flatnonzero(bad.to_numpy())[:5]]
        raise DataLoadError(
            f"{path.name}: {int(bad.sum())} invalid non-integer value(s) in "
            f"column '{column}' (first data rows: {sample_rows})."
        )
    return numeric.to_numpy(dtype=np.int64)


def load_raw_features(path: Path | str | None = None) -> pd.DataFrame:
    """Read ``elliptic_txs_features.csv`` (no header) and validate its structure."""
    path = Path(path) if path is not None else RAW_DIR / FEATURES_FILE
    _require_file(path)

    try:
        head = pd.read_csv(path, header=None, nrows=1)
    except (pd.errors.ParserError, ValueError) as exc:
        raise DataLoadError(f"{path.name}: cannot read the first row: {exc}") from exc
    first_row = head.iloc[0]
    # A header row would put text in txId / time_step. Feature cells may hold
    # numeric tokens such as "nan" or "inf"; those are checked later.
    lead = pd.to_numeric(first_row.iloc[:2], errors="coerce")
    if lead.isna().any():
        sample = [str(v) for v in first_row.iloc[:2][lead.isna()]]
        raise DataLoadError(
            f"{path.name}: the first row of txId/time_step is not numeric {sample}. "
            f"The file must have no header row: {FEATURES_RAW_N_COLS} columns "
            f"(txId, time_step, {N_FEATURE_COLUMNS} features)."
        )
    if len(first_row) != FEATURES_RAW_N_COLS:
        raise DataLoadError(
            f"{path.name}: expected {FEATURES_RAW_N_COLS} columns "
            f"(txId, time_step, {N_FEATURE_COLUMNS} features), found {len(first_row)}."
        )

    try:
        # on_bad_lines="error" (default) makes malformed records raise, not pass.
        frame = pd.read_csv(path, header=None, on_bad_lines="error")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataLoadError(f"{path.name}: malformed CSV record: {exc}") from exc

    if frame.shape[1] != FEATURES_RAW_N_COLS:
        raise DataLoadError(
            f"{path.name}: expected {FEATURES_RAW_N_COLS} columns on every row, "
            f"found {frame.shape[1]}."
        )
    if frame.shape[0] == 0:
        raise DataLoadError(f"{path.name}: contains no data rows.")

    # Transaction IDs and time step must be integers.
    tx_ids = _parse_int_column(frame.iloc[:, 0], "txId", path)
    time_step = _parse_int_column(frame.iloc[:, 1], "time_step", path)

    # Feature columns must be numeric. pandas turns a column into object dtype
    # when a non-numeric token is present; report those records explicitly.
    feature_part = frame.iloc[:, 2:].copy()
    for col in feature_part.columns:
        if not pd.api.types.is_numeric_dtype(feature_part[col]):
            original = feature_part[col]
            converted = pd.to_numeric(original, errors="coerce")
            bad = converted.isna() & original.notna()
            if bad.any():
                rows = [int(i) for i in np.flatnonzero(bad.to_numpy())[:5]]
                raise DataLoadError(
                    f"{path.name}: {int(bad.sum())} malformed non-numeric value(s) "
                    f"in feature column {col} (first data rows: {rows})."
                )
            feature_part[col] = converted

    if tx_ids.min() < 0:
        raise DataLoadError(f"{path.name}: negative transaction IDs are not valid.")
    if time_step.min() < MIN_TIME_STEP or time_step.max() > MAX_TIME_STEP:
        raise DataLoadError(
            f"{path.name}: time_step values must be in "
            f"[{MIN_TIME_STEP}, {MAX_TIME_STEP}], found "
            f"[{int(time_step.min())}, {int(time_step.max())}]."
        )
    duplicated = pd.Series(tx_ids).duplicated()
    if duplicated.any():
        first_dup = int(tx_ids[np.flatnonzero(duplicated.to_numpy())[0]])
        raise DataLoadError(
            f"{path.name}: {int(duplicated.sum())} duplicate transaction ID(s); "
            f"first duplicate: {first_dup}."
        )

    frame.columns = FEATURES_RAW_COLUMNS + FEATURE_COLUMNS
    frame["txId"] = tx_ids
    frame["time_step"] = time_step
    return frame


def load_raw_classes(path: Path | str | None = None) -> pd.DataFrame:
    """Read ``elliptic_txs_classes.csv``; keep raw class strings unchanged."""
    path = Path(path) if path is not None else RAW_DIR / CLASSES_FILE
    _require_file(path)

    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataLoadError(f"{path.name}: malformed CSV: {exc}") from exc

    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.tolist() != ["txId", "class"]:
        raise DataLoadError(
            f"{path.name}: expected header columns ['txId', 'class'], "
            f"found {frame.columns.tolist()}."
        )
    if frame.shape[0] == 0:
        raise DataLoadError(f"{path.name}: contains no data rows.")

    tx_ids = _parse_int_column(frame["txId"], "txId", path)
    classes = frame["class"].astype(str).str.strip()
    if (classes == "").any():
        raise DataLoadError(
            f"{path.name}: {int((classes == '').sum())} empty class value(s)."
        )
    unexpected = sorted(set(classes.unique()) - EXPECTED_CLASS_VALUES)
    if unexpected:
        counts = classes.value_counts()
        detail = {v: int(counts[v]) for v in unexpected}
        raise DataLoadError(
            f"{path.name}: unexpected class value(s) {detail}; "
            f"allowed values are {sorted(EXPECTED_CLASS_VALUES)}."
        )
    duplicated = pd.Series(tx_ids).duplicated()
    if duplicated.any():
        first_dup = int(tx_ids[np.flatnonzero(duplicated.to_numpy())[0]])
        raise DataLoadError(
            f"{path.name}: {int(duplicated.sum())} duplicate transaction ID(s); "
            f"first duplicate: {first_dup}."
        )

    return pd.DataFrame({"txId": tx_ids, "class": classes.to_numpy()})


def load_raw_edges(path: Path | str | None = None) -> pd.DataFrame:
    """Read ``elliptic_txs_edgelist.csv``. Edges are kept as read, in order."""
    path = Path(path) if path is not None else RAW_DIR / EDGES_FILE
    _require_file(path)

    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataLoadError(f"{path.name}: malformed CSV: {exc}") from exc

    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.tolist() != ["txId1", "txId2"]:
        raise DataLoadError(
            f"{path.name}: expected header columns ['txId1', 'txId2'], "
            f"found {frame.columns.tolist()}."
        )
    if frame.shape[0] == 0:
        raise DataLoadError(f"{path.name}: contains no data rows.")

    src = _parse_int_column(frame["txId1"], "txId1", path)
    dst = _parse_int_column(frame["txId2"], "txId2", path)
    return pd.DataFrame({"txId1": src, "txId2": dst})


def load_raw_dataset(raw_dir: Path | str | None = None) -> EllipticRaw:
    """Load all three raw Elliptic files from ``raw_dir``."""
    base = Path(raw_dir) if raw_dir is not None else RAW_DIR
    return EllipticRaw(
        features=load_raw_features(base / FEATURES_FILE),
        classes=load_raw_classes(base / CLASSES_FILE),
        edges=load_raw_edges(base / EDGES_FILE),
    )


def inspect_dataset(raw: EllipticRaw) -> dict:
    """Build an integrity report for the raw tables (JSON-serialisable).

    Checks: feature shape and types, missing / infinite values, duplicate IDs,
    label values and counts, class distribution by time step, ID consistency
    between files, invalid edge references, duplicate edges, self-loops and
    temporal consistency of edges.
    """
    features, classes, edges = raw.features, raw.classes, raw.edges

    feature_matrix = features[FEATURE_COLUMNS].to_numpy(copy=False)
    nan_per_col = np.isnan(feature_matrix).sum(axis=0)
    inf_per_col = np.isinf(feature_matrix).sum(axis=0)
    missing_by_column = {
        FEATURE_COLUMNS[i]: int(nan_per_col[i])
        for i in np.flatnonzero(nan_per_col)
    }
    infinite_by_column = {
        FEATURE_COLUMNS[i]: int(inf_per_col[i])
        for i in np.flatnonzero(inf_per_col)
    }
    finite = np.isfinite(feature_matrix)

    feature_tx = set(features["txId"].tolist())
    class_tx = set(classes["txId"].tolist())

    classes_unique = classes["class"].value_counts()
    class_values = {str(k): int(v) for k, v in classes_unique.items()}
    mapped_counts = {
        "illicit": int((classes["class"] == CLASS_ILLICIT_RAW).sum()),
        "licit": int((classes["class"] == CLASS_LICIT_RAW).sum()),
        "unknown": int((classes["class"] == CLASS_UNKNOWN_RAW).sum()),
    }

    # Class distribution by time step (inner join; unmatched IDs are reported).
    merged = features[["txId", "time_step"]].merge(
        classes, on="txId", how="left", validate="one_to_one"
    )
    by_step: dict[str, dict[str, int]] = {}
    for step, group in merged.groupby("time_step", sort=True):
        counts = group["class"].value_counts()
        unknown_count = int(counts.get(CLASS_UNKNOWN_RAW, 0))
        missing_class = int(group["class"].isna().sum())
        by_step[str(int(step))] = {
            "illicit": int(counts.get(CLASS_ILLICIT_RAW, 0)),
            "licit": int(counts.get(CLASS_LICIT_RAW, 0)),
            "unknown": unknown_count + missing_class,
            "total": int(len(group)),
        }

    # Edge consistency.
    src = edges["txId1"]
    dst = edges["txId2"]
    invalid_src = int((~src.isin(feature_tx)).sum())
    invalid_dst = int((~dst.isin(feature_tx)).sum())
    duplicate_edges = int(edges.duplicated(subset=["txId1", "txId2"]).sum())
    self_loops = int((src == dst).sum())

    step_of = features.set_index("txId")["time_step"]
    src_step = src.map(step_of)
    dst_step = dst.map(step_of)
    both_valid = src_step.notna() & dst_step.notna()
    diff = (dst_step - src_step)[both_valid]
    same_step = int((diff == 0).sum())
    backwards = int((diff < 0).sum())
    forwards = int((diff > 0).sum())

    # Reciprocal edges: both (a -> b) and (b -> a) exist.
    forward_set = set(zip(src.tolist(), dst.tolist()))
    reciprocal_directed = sum(1 for a, b in forward_set if (b, a) in forward_set)
    reciprocal_pairs = reciprocal_directed // 2

    checks_failed: list[str] = []
    if features.shape[0] != classes.shape[0] or feature_tx != class_tx:
        checks_failed.append("transaction ID sets differ between features and classes")
    if invalid_src or invalid_dst:
        checks_failed.append("edges reference transaction IDs not in features")
    if self_loops:
        checks_failed.append("self-loop edges exist")
    if duplicate_edges:
        checks_failed.append("duplicate edges exist")
    if backwards:
        checks_failed.append("edges point to an earlier time step")
    nan_total = int(nan_per_col.sum())
    inf_total = int(inf_per_col.sum())
    if nan_total:
        checks_failed.append("missing feature values exist")
    if inf_total:
        checks_failed.append("infinite feature values exist")

    return {
        "features": {
            "rows": int(features.shape[0]),
            "columns": int(features.shape[1]),
            "header_present_in_file": False,
            "numeric_feature_count": N_FEATURE_COLUMNS,
            "local_features": N_LOCAL_FEATURES,
            "aggregated_features": N_AGGREGATED_FEATURES,
            "feature_columns": FEATURE_COLUMNS,
            "dtypes": {
                "txId": str(features["txId"].dtype),
                "time_step": str(features["time_step"].dtype),
                "numeric_features": str(feature_matrix.dtype),
            },
            "tx_id": {
                "min": int(features["txId"].min()),
                "max": int(features["txId"].max()),
                "unique": int(features["txId"].nunique()),
                "duplicates": int(features["txId"].duplicated().sum()),
                "is_integer": bool(np.issubdtype(features["txId"].dtype, np.integer)),
            },
            "time_step": {
                "min": int(features["time_step"].min()),
                "max": int(features["time_step"].max()),
                "n_distinct": int(features["time_step"].nunique()),
                "missing_steps": sorted(
                    set(range(MIN_TIME_STEP, MAX_TIME_STEP + 1))
                    - set(features["time_step"].unique().tolist())
                ),
            },
            "missing_values": {
                "total": nan_total,
                "by_column": missing_by_column,
            },
            "infinite_values": {
                "total": inf_total,
                "by_column": infinite_by_column,
            },
            "feature_value_range": {
                "min": float(feature_matrix[finite].min()) if finite.any() else None,
                "max": float(feature_matrix[finite].max()) if finite.any() else None,
            },
        },
        "classes": {
            "rows": int(classes.shape[0]),
            "raw_values": class_values,
            "mapped_counts": mapped_counts,
            "mapped_share_of_all_nodes": {
                k: float(v / len(features)) for k, v in mapped_counts.items()
            },
            "labeled_total": mapped_counts["illicit"] + mapped_counts["licit"],
            "illicit_share_of_labeled": float(
                mapped_counts["illicit"]
                / max(mapped_counts["illicit"] + mapped_counts["licit"], 1)
            ),
            "duplicate_tx_ids": int(classes["txId"].duplicated().sum()),
            "class_ids_not_in_features": int(len(class_tx - feature_tx)),
            "features_without_class_row": int(len(feature_tx - class_tx)),
            "by_time_step": by_step,
        },
        "edges": {
            "rows": int(edges.shape[0]),
            "columns": ["txId1", "txId2"],
            "missing_values": int(edges.isna().sum().sum()),
            "duplicate_edges": duplicate_edges,
            "self_loops": self_loops,
            "invalid_source_ids": invalid_src,
            "invalid_target_ids": invalid_dst,
            "direction_interpretation": (
                "directed edge txId1 -> txId2 (payment flow within one time step)"
            ),
            "reciprocal_edge_pairs": int(reciprocal_pairs),
            "temporal": {
                "edges_with_both_ids_valid": int(both_valid.sum()),
                "same_time_step": same_step,
                "source_before_target": forwards,
                "source_after_target": backwards,
                "edges_across_time_steps": int(forwards + backwards),
            },
        },
        "checks": {
            "passed": not checks_failed,
            "failed": checks_failed,
        },
    }
