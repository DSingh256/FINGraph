"""Phase 1 tests for the Elliptic data pipeline.

Synthetic fixtures test each rule in isolation. Real-dataset tests run when the
raw Elliptic CSV files exist in data/raw/elliptic/ and are skipped otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import pytest
import torch

from data.load_data import (
    DataLoadError,
    EllipticRaw,
    FEATURE_COLUMNS,
    FEATURES_RAW_N_COLS,
    N_FEATURE_COLUMNS,
    RAW_DIR,
    inspect_dataset,
    load_raw_classes,
    load_raw_dataset,
    load_raw_edges,
    load_raw_features,
)
from data.preprocess import (
    LABEL_ILLICIT,
    LABEL_LICIT,
    LABEL_UNKNOWN,
    PreprocessConfig,
    build_graph,
    load_processed,
    preprocess,
    save_processed,
    validate_graph,
)


# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------

def _write_fixture(
    base: Path,
    *,
    tx_ids=(101, 102, 103, 104, 105, 106),
    time_steps=(1, 1, 2, 2, 2, 2),
    classes=("1", "2", "unknown", "1", "2", "unknown"),
    edges=((101, 102), (103, 104), (104, 105), (103, 105)),
    feature_values=None,
) -> Path:
    """Write three small Elliptic-shaped CSV files into ``base``."""
    base.mkdir(parents=True, exist_ok=True)
    n = len(tx_ids)
    if feature_values is None:
        rng = np.random.default_rng(0)
        feature_values = rng.normal(size=(n, N_FEATURE_COLUMNS))
    feature_values = np.asarray(feature_values, dtype=float)
    assert feature_values.shape == (n, N_FEATURE_COLUMNS)

    # Features: no header, 167 columns (txId, time_step, 165 features).
    rows = np.column_stack([
        np.asarray(tx_ids), np.asarray(time_steps), feature_values
    ])
    np.savetxt(base / "elliptic_txs_features.csv", rows, delimiter=",", fmt="%.10g")
    pd.DataFrame({"txId": tx_ids, "class": classes}).to_csv(
        base / "elliptic_txs_classes.csv", index=False
    )
    pd.DataFrame({"txId1": [e[0] for e in edges], "txId2": [e[1] for e in edges]}).to_csv(
        base / "elliptic_txs_edgelist.csv", index=False
    )
    return base


@pytest.fixture()
def synthetic_dir(tmp_path: Path) -> Path:
    return _write_fixture(tmp_path / "raw")


@pytest.fixture()
def synthetic_raw(synthetic_dir: Path) -> EllipticRaw:
    return load_raw_dataset(synthetic_dir)


# ---------------------------------------------------------------------------
# 1. CSV loading and malformed input
# ---------------------------------------------------------------------------

def test_load_synthetic_shapes_and_columns(synthetic_raw: EllipticRaw) -> None:
    f, c, e = synthetic_raw.features, synthetic_raw.classes, synthetic_raw.edges
    assert f.shape == (6, FEATURES_RAW_N_COLS)
    assert f.columns.tolist() == ["txId", "time_step"] + FEATURE_COLUMNS
    assert f["txId"].dtype == np.int64
    assert f["time_step"].dtype == np.int64
    assert f["txId"].tolist() == [101, 102, 103, 104, 105, 106]
    assert c.columns.tolist() == ["txId", "class"]
    assert c["class"].tolist() == ["1", "2", "unknown", "1", "2", "unknown"]
    assert e.columns.tolist() == ["txId1", "txId2"]
    assert e.shape == (4, 2)


def test_features_reject_header_row(tmp_path: Path) -> None:
    path = tmp_path / "elliptic_txs_features.csv"
    header = ["txId", "time_step"] + [f"f{i}" for i in range(N_FEATURE_COLUMNS)]
    row = [101, 1] + [0.0] * N_FEATURE_COLUMNS
    pd.DataFrame([header, row]).to_csv(path, index=False, header=False)
    with pytest.raises(DataLoadError, match="no header row"):
        load_raw_features(path)


def test_features_reject_wrong_column_count(tmp_path: Path) -> None:
    path = tmp_path / "elliptic_txs_features.csv"
    pd.DataFrame([[101, 1] + [0.0] * 10]).to_csv(path, index=False, header=False)
    with pytest.raises(DataLoadError, match="expected 167 columns"):
        load_raw_features(path)


def test_features_reject_non_numeric_feature_value(tmp_path: Path) -> None:
    path = tmp_path / "elliptic_txs_features.csv"
    row = [101, 1] + [0.0] * N_FEATURE_COLUMNS
    row[5] = "bad"
    pd.DataFrame([row]).to_csv(path, index=False, header=False)
    with pytest.raises(DataLoadError, match="malformed non-numeric"):
        load_raw_features(path)


def test_features_reject_duplicate_tx_ids(tmp_path: Path) -> None:
    path = tmp_path / "elliptic_txs_features.csv"
    pd.DataFrame([[101, 1] + [0.0] * N_FEATURE_COLUMNS,
                  [101, 2] + [1.0] * N_FEATURE_COLUMNS]).to_csv(
        path, index=False, header=False
    )
    with pytest.raises(DataLoadError, match="duplicate transaction ID"):
        load_raw_features(path)


def test_features_reject_bad_time_step(tmp_path: Path) -> None:
    path = tmp_path / "elliptic_txs_features.csv"
    pd.DataFrame([[101, 50] + [0.0] * N_FEATURE_COLUMNS]).to_csv(
        path, index=False, header=False
    )
    with pytest.raises(DataLoadError, match=r"time_step values must be in \[1, 49\]"):
        load_raw_features(path)


def test_classes_reject_unknown_value_and_bad_header(tmp_path: Path) -> None:
    bad_value = tmp_path / "bad_value.csv"
    pd.DataFrame({"txId": [101], "class": ["illicit"]}).to_csv(bad_value, index=False)
    with pytest.raises(DataLoadError, match="unexpected class value"):
        load_raw_classes(bad_value)

    bad_header = tmp_path / "bad_header.csv"
    pd.DataFrame({"id": [101], "label": ["1"]}).to_csv(bad_header, index=False)
    with pytest.raises(DataLoadError, match="expected header columns"):
        load_raw_classes(bad_header)


def test_edges_reject_bad_header(tmp_path: Path) -> None:
    path = tmp_path / "edges.csv"
    pd.DataFrame({"src": [1], "dst": [2]}).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="expected header columns"):
        load_raw_edges(path)


def test_missing_file_error(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError, match="Missing required raw dataset file"):
        load_raw_features(tmp_path / "nope.csv")


# ---------------------------------------------------------------------------
# 2. Integrity report
# ---------------------------------------------------------------------------

def test_inspect_dataset_on_synthetic(synthetic_raw: EllipticRaw) -> None:
    report = inspect_dataset(synthetic_raw)
    assert report["checks"]["passed"] is True
    assert report["checks"]["failed"] == []
    assert report["features"]["rows"] == 6
    assert report["features"]["columns"] == 167
    assert report["features"]["local_features"] == 93
    assert report["features"]["aggregated_features"] == 72
    assert report["features"]["missing_values"]["total"] == 0
    assert report["classes"]["mapped_counts"] == {"illicit": 2, "licit": 2, "unknown": 2}
    assert report["edges"]["rows"] == 4
    assert report["edges"]["self_loops"] == 0
    assert report["edges"]["duplicate_edges"] == 0
    assert report["edges"]["invalid_source_ids"] == 0
    assert report["edges"]["invalid_target_ids"] == 0
    assert report["edges"]["temporal"]["edges_across_time_steps"] == 0
    # JSON serialisable (as saved to disk).
    import json
    json.dumps(report)
    assert len(report["classes"]["by_time_step"]) == 2


def test_inspect_flags_real_problems(tmp_path: Path) -> None:
    base = _write_fixture(
        tmp_path / "raw",
        edges=((101, 101), (101, 102), (101, 102), (101, 103)),
    )
    raw = load_raw_dataset(base)
    report = inspect_dataset(raw)
    assert report["checks"]["passed"] is False
    assert report["edges"]["self_loops"] == 1
    assert report["edges"]["duplicate_edges"] == 1
    assert report["edges"]["temporal"]["edges_across_time_steps"] == 1


# ---------------------------------------------------------------------------
# 3. Preprocessing: labels, features, IDs, edges, splits
# ---------------------------------------------------------------------------

def test_label_mapping_and_unknown_preserved(synthetic_raw: EllipticRaw) -> None:
    p = preprocess(synthetic_raw)
    # Order follows the feature table rows.
    assert p.y.tolist() == [LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN,
                            LABEL_ILLICIT, LABEL_LICIT, LABEL_UNKNOWN]
    assert (p.y == -1).sum() == 2
    assert p.stats["labels"] == {
        "illicit": 2, "licit": 2, "unknown": 2, "labeled_total": 4, "missing_labels": 0,
    }


def test_feature_alignment_and_node_indexing(synthetic_dir: Path) -> None:
    features = np.arange(6 * N_FEATURE_COLUMNS, dtype=np.float32).reshape(6, N_FEATURE_COLUMNS)
    base = _write_fixture(synthetic_dir, feature_values=features)
    p = preprocess(load_raw_dataset(base))
    # Node i is the i-th feature row, and x rows keep that order and values.
    assert p.tx_ids.tolist() == [101, 102, 103, 104, 105, 106]
    assert np.array_equal(p.x, features)
    assert p.x.dtype == np.float32
    assert p.x.shape == (6, N_FEATURE_COLUMNS)
    assert p.feature_columns == FEATURE_COLUMNS


def test_feature_alignment_independent_of_class_row_order(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw")
    # Shuffle the class file rows; labels must still follow feature row order.
    classes = pd.read_csv(base / "elliptic_txs_classes.csv")
    classes.iloc[::-1].to_csv(base / "elliptic_txs_classes.csv", index=False)
    p = preprocess(load_raw_dataset(base))
    assert p.y.tolist() == [1, 0, -1, 1, 0, -1]
    assert p.tx_ids.tolist() == [101, 102, 103, 104, 105, 106]


def test_strict_feature_dimension_check(synthetic_raw: EllipticRaw) -> None:
    bad = synthetic_raw.features.drop(columns=["agg_f72"])
    raw = EllipticRaw(features=bad, classes=synthetic_raw.classes, edges=synthetic_raw.edges)
    with pytest.raises(ValueError, match="columns do not match"):
        preprocess(raw)


def test_edge_mapping_and_graph_dimensions(synthetic_raw: EllipticRaw) -> None:
    p = preprocess(synthetic_raw)
    # Edges: 101->102 = 0->1, 103->104 = 2->3, 104->105 = 3->4, 103->105 = 2->4
    assert p.edge_index.tolist() == [[0, 2, 3, 2], [1, 3, 4, 4]]
    assert p.edge_index.dtype == np.int64
    assert p.edge_index.shape == (2, 4)
    assert p.n_nodes == 6 and p.n_edges == 4
    data = p.to_pyg_data()
    assert data.x.shape == (6, 165)
    assert data.x.dtype == torch.float32
    assert data.edge_index.shape == (2, 4)
    assert data.edge_index.dtype == torch.int64
    assert data.y.shape == (6,)
    assert data.time_step.shape == (6,)
    assert data.tx_ids.tolist() == [101, 102, 103, 104, 105, 106]
    assert data.num_nodes == 6
    validate_graph(data)


def test_edge_invalid_reference_raises(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw", edges=((101, 102), (101, 999)))
    with pytest.raises(ValueError, match="absent from the feature table"):
        preprocess(load_raw_dataset(base))


def test_self_loop_policy(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw", edges=((101, 102), (103, 103)))
    with pytest.raises(ValueError, match="self-loop"):
        preprocess(load_raw_dataset(base))
    p = preprocess(load_raw_dataset(base), PreprocessConfig(on_self_loops="drop"))
    assert p.n_edges == 1
    assert p.stats["self_loops_removed_from_raw"] == 1
    assert p.stats["self_loops_stored"] is False


def test_duplicate_edge_policy(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw", edges=((101, 102), (101, 102)))
    with pytest.raises(ValueError, match="duplicate directed edge"):
        preprocess(load_raw_dataset(base))
    p = preprocess(load_raw_dataset(base), PreprocessConfig(on_duplicate_edges="deduplicate"))
    assert p.n_edges == 1
    assert p.stats["duplicate_edges_removed_from_raw"] == 1


def test_cross_timestep_edge_rejected(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw", edges=((101, 102), (102, 103)))
    with pytest.raises(ValueError, match="different time steps"):
        preprocess(load_raw_dataset(base))


def test_directed_and_bidirectional_policies(synthetic_raw: EllipticRaw) -> None:
    directed = preprocess(synthetic_raw, PreprocessConfig(edge_direction="directed"))
    bidir = preprocess(synthetic_raw, PreprocessConfig(edge_direction="bidirectional"))
    assert directed.n_edges == 4
    assert bidir.n_edges == 8
    forward = set(map(tuple, directed.edge_index.T.tolist()))
    reverse = set(map(tuple, bidir.edge_index.T.tolist()))
    assert forward <= reverse
    assert all((b, a) in reverse for a, b in forward)
    assert bidir.stats["edge_direction"] == "bidirectional"
    validate_graph(bidir.to_pyg_data())


def test_nonfinite_feature_policy(synthetic_dir: Path) -> None:
    features = np.zeros((6, N_FEATURE_COLUMNS))
    features[0, 0] = np.nan
    features[1, 1] = np.inf
    base = _write_fixture(synthetic_dir, feature_values=features)
    raw = load_raw_dataset(base)
    # Raw load keeps the values; inspection reports them.
    assert np.isnan(raw.features.loc[0, "local_f01"])
    assert inspect_dataset(raw)["features"]["missing_values"]["total"] == 1
    assert inspect_dataset(raw)["features"]["infinite_values"]["total"] == 1
    with pytest.raises(ValueError, match="1 missing and 1 infinite"):
        preprocess(raw)
    p = preprocess(raw, PreprocessConfig(on_nonfinite_features="zero"))
    assert p.stats["nonfinite_values_in_features"] == 2
    assert p.stats["nonfinite_values_replaced"] == 2
    assert np.isfinite(p.x).all()
    assert p.x[0, 0] == 0.0 and p.x[1, 1] == 0.0


def test_transaction_id_mismatch_between_files_raises(tmp_path: Path) -> None:
    base = _write_fixture(tmp_path / "raw")
    classes = pd.read_csv(base / "elliptic_txs_classes.csv")
    classes.iloc[:-1].to_csv(base / "elliptic_txs_classes.csv", index=False)
    with pytest.raises(ValueError, match="do not match"):
        preprocess(load_raw_dataset(base))


def test_temporal_split_masks(synthetic_raw: EllipticRaw) -> None:
    p = preprocess(synthetic_raw)
    # Fixture steps: 1,1,2,2,2,2; default split train<=34, val 35..42, test>42.
    assert p.train_mask.tolist() == [True] * 6
    assert p.val_mask.sum() == 0 and p.test_mask.sum() == 0
    # Custom split to exercise all three masks: train=1, val=1 is invalid
    # (train_end < val_end required), so use train_end=1, val_end=2.
    cfg = PreprocessConfig(train_end_step=1, val_end_step=2)
    q = preprocess(synthetic_raw, cfg)
    assert q.train_mask.tolist() == [True, True, False, False, False, False]
    assert q.val_mask.tolist() == [False, False, True, True, True, True]
    assert q.test_mask.sum() == 0
    assert q.stats["splits"]["train"]["nodes"] == 2
    assert q.stats["splits"]["val"]["nodes"] == 4
    data = q.to_pyg_data()
    assert torch.equal(data.train_mask, torch.from_numpy(q.train_mask))


def test_invalid_split_config_rejected(synthetic_raw: EllipticRaw) -> None:
    for cfg in (
        PreprocessConfig(train_end_step=42, val_end_step=34),
        PreprocessConfig(train_end_step=34, val_end_step=34),
        PreprocessConfig(train_end_step=0, val_end_step=42),
    ):
        with pytest.raises(ValueError):
            preprocess(synthetic_raw, cfg)


def test_validate_graph_catches_bad_tensors(synthetic_raw: EllipticRaw) -> None:
    data = preprocess(synthetic_raw).to_pyg_data()
    bad = data.clone()
    bad.edge_index = torch.tensor([[0, 99], [1, 2]])
    with pytest.raises(ValueError, match="outside"):
        validate_graph(bad)
    bad = data.clone()
    bad.edge_index = torch.tensor([[0], [0]])
    with pytest.raises(ValueError, match="self-loops"):
        validate_graph(bad)


# ---------------------------------------------------------------------------
# 4. Artifacts: save / load round trip
# ---------------------------------------------------------------------------

def test_save_and_load_processed_roundtrip(synthetic_raw: EllipticRaw, tmp_path: Path) -> None:
    p = preprocess(synthetic_raw)
    out = save_processed(p, tmp_path / "processed")
    for name in [
        "x.npy", "time_step.npy", "labels.npy", "tx_ids.npy", "edge_index.npy",
        "masks.npz", "node_mapping.csv", "feature_columns.json", "label_mapping.json",
        "preprocessing_config.json", "dataset_stats.json",
    ]:
        assert (out / name).is_file(), f"missing artifact: {name}"

    q = load_processed(out)
    assert np.array_equal(p.x, q.x)
    assert np.array_equal(p.y, q.y)
    assert np.array_equal(p.tx_ids, q.tx_ids)
    assert np.array_equal(p.edge_index, q.edge_index)
    assert np.array_equal(p.time_step, q.time_step)
    assert np.array_equal(p.train_mask, q.train_mask)
    assert np.array_equal(p.val_mask, q.val_mask)
    assert np.array_equal(p.test_mask, q.test_mask)
    assert q.feature_columns == p.feature_columns
    assert q.config == p.config
    assert q.stats["n_edges"] == p.stats["n_edges"]

    mapping = pd.read_csv(out / "node_mapping.csv")
    assert mapping.columns.tolist() == [
        "node_idx", "txId", "time_step", "label", "label_name", "split"
    ]
    assert mapping["txId"].tolist() == [101, 102, 103, 104, 105, 106]
    assert mapping["node_idx"].tolist() == [0, 1, 2, 3, 4, 5]
    assert mapping["label_name"].tolist() == [
        "illicit", "licit", "unknown", "illicit", "licit", "unknown"
    ]
    assert set(mapping["split"]) == {"train"}


def test_save_processed_is_deterministic(synthetic_raw: EllipticRaw, tmp_path: Path) -> None:
    p1 = preprocess(synthetic_raw)
    p2 = preprocess(synthetic_raw)
    assert np.array_equal(p1.x, p2.x)
    assert np.array_equal(p1.edge_index, p2.edge_index)
    assert p1.stats == p2.stats


# ---------------------------------------------------------------------------
# 5. Real Elliptic dataset (skipped when the raw files are absent)
# ---------------------------------------------------------------------------

RAW_AVAILABLE = all(
    (RAW_DIR / name).is_file()
    for name in (
        "elliptic_txs_features.csv",
        "elliptic_txs_classes.csv",
        "elliptic_txs_edgelist.csv",
    )
)


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw Elliptic CSV files are not present")
def test_real_elliptic_pipeline() -> None:
    raw = load_raw_dataset()
    report = inspect_dataset(raw)
    assert report["checks"]["passed"] is True, report["checks"]["failed"]
    assert report["features"]["rows"] == 203_769
    assert report["features"]["columns"] == 167
    assert report["features"]["numeric_feature_count"] == 165
    assert report["features"]["local_features"] == 93
    assert report["features"]["aggregated_features"] == 72
    assert report["features"]["tx_id"]["duplicates"] == 0
    assert report["features"]["missing_values"]["total"] == 0
    assert report["features"]["infinite_values"]["total"] == 0
    assert report["features"]["time_step"] == {
        "min": 1, "max": 49, "n_distinct": 49, "missing_steps": []
    }
    assert report["classes"]["mapped_counts"] == {
        "illicit": 4545, "licit": 42019, "unknown": 157205
    }
    assert report["classes"]["class_ids_not_in_features"] == 0
    assert report["classes"]["features_without_class_row"] == 0
    assert report["edges"]["rows"] == 234_355
    assert report["edges"]["invalid_source_ids"] == 0
    assert report["edges"]["invalid_target_ids"] == 0
    assert report["edges"]["duplicate_edges"] == 0
    assert report["edges"]["self_loops"] == 0
    assert report["edges"]["temporal"]["edges_across_time_steps"] == 0
    assert report["edges"]["temporal"]["same_time_step"] == 234_355

    p = preprocess(raw)
    data = build_graph(raw)
    assert p.x.shape == (203_769, 165)
    assert p.x.dtype == np.float32
    assert np.isfinite(p.x).all()
    assert p.edge_index.shape == (2, 234_355)
    assert int(p.edge_index.min()) == 0
    assert int(p.edge_index.max()) == 203_768
    assert p.tx_ids.shape == (203_769,) and len(np.unique(p.tx_ids)) == 203_769
    assert (p.y == 1).sum() == 4545
    assert (p.y == 0).sum() == 42_019
    assert (p.y == -1).sum() == 157_205
    assert p.train_mask.sum() + p.val_mask.sum() + p.test_mask.sum() == 203_769
    assert p.train_mask.sum() > 0 and p.val_mask.sum() > 0 and p.test_mask.sum() > 0
    assert data.num_nodes == 203_769
    assert data.edge_index.shape == (2, 234_355)
    assert data.x.shape == (203_769, 165)
    # Labels stay attached to the same transactions as in the raw files.
    raw_labels = raw.classes.set_index("txId")["class"]
    sample = p.tx_ids[::10_000]
    for node_idx in np.flatnonzero(np.isin(p.tx_ids, sample)):
        expected = {"1": 1, "2": 0, "unknown": -1}[raw_labels.loc[int(p.tx_ids[node_idx])]]
        assert int(p.y[node_idx]) == expected


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw Elliptic CSV files are not present")
def test_real_elliptic_saved_artifacts(tmp_path: Path) -> None:
    from data.preprocess import PROCESSED_DIR

    if not (PROCESSED_DIR / "x.npy").is_file():
        pytest.skip("processed artifacts not built yet; run scripts/build_elliptic_dataset.py")
    saved = load_processed(PROCESSED_DIR)
    assert saved.n_nodes == 203_769
    assert saved.n_edges == 234_355
    assert saved.tx_ids.dtype == np.int64
    assert np.isfinite(saved.x).all()
    validate_graph(saved.to_pyg_data())
