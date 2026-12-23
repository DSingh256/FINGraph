# FinGraph — Elliptic Dataset Profile (Phase 1)

All numbers below come from the raw CSV files and the processed arrays built by
`scripts/build_elliptic_dataset.py`. Full machine-readable statistics are in
`reports/raw_integrity_report.json`.

## 1. Data provenance

Source: Elliptic Bitcoin Transaction Dataset (Weber et al., 2019,
<https://arxiv.org/abs/1908.02591>), downloaded from the PyTorch Geometric mirror
`https://data.pyg.org/datasets/elliptic/`.

| File (in `data/raw/elliptic/`) | Size (CSV) | SHA-256 of ZIP archive |
| --- | ---: | --- |
| `elliptic_txs_features.csv` | 689,683,771 bytes | `d33d62159e64b5e889f1a7ea880227c612775b58d409598855e0c4400fa52b3e` |
| `elliptic_txs_classes.csv` | 3,305,144 bytes | `4ca957f0ceffd5dd164e255c7d5ad9ee69a6fa64ae1dd94d6f113e5ebf3b07ba` |
| `elliptic_txs_edgelist.csv` | 4,470,584 bytes | `a2f9f6b67a39da2d8cf87fe77b9db89571ba6d880e5dd5b5991dc45c80fa34ec` |

SHA-256 of the extracted CSV files:

- `elliptic_txs_features.csv`: `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0`
- `elliptic_txs_classes.csv`: `93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493`
- `elliptic_txs_edgelist.csv`: `a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e`

Raw files, ZIP archives and processed artifacts are ignored by Git.

## 2. Structure verified from the actual files

- `elliptic_txs_features.csv`: **no header row**, 203,769 data rows, 167 columns:
  column 0 = `txId`, column 1 = `time_step`, columns 2–94 = 93 local features
  (`local_f01..local_f93`), columns 95–166 = 72 aggregated features
  (`agg_f01..agg_f72`). The paper counts the time step inside the 166 features,
  so there are 165 numeric input features plus the time step.
- `elliptic_txs_classes.csv`: header `txId,class`; 203,769 rows; values
  `1`, `2`, `unknown`.
- `elliptic_txs_edgelist.csv`: header `txId1,txId2`; 234,355 rows; directed
  payment flow `txId1 -> txId2`.

## 3. Integrity results

All automated checks passed (`checks.passed = true`, no failed checks).

### Features

| Check | Result |
| --- | --- |
| Rows × columns | 203,769 × 167 |
| Header | none (verified: first cells of txId/time_step are numeric) |
| Numeric features | 165 (93 local + 72 aggregated) |
| `txId` type / range | int64, 1,076 to 403,244,581, all integer |
| Duplicate `txId` | 0 (203,769 unique) |
| `time_step` | int64, 1 to 49, 49 distinct, no missing step |
| Raw feature dtype | float64 |
| Missing values (NaN) | 0 |
| Infinite values | 0 |
| Raw feature range | -13.0934 to 289.2044 |
| Feature centring | columns are already standardised: per-feature mean in [-3.7e-8, 4.0e-8], std in [0.9999999, 1.0] |
| Heavy tails | 107,426 values (0.32 %) have absolute value > 5 |

### Classes

| Raw value | Meaning | Encoded | Count | Share of all nodes | Share of labeled |
| --- | --- | ---: | ---: | ---: | ---: |
| `1` | illicit | 1 | 4,545 | 2.23 % | 9.76 % |
| `2` | licit | 0 | 42,019 | 20.62 % | 90.24 % |
| `unknown` | unknown | -1 | 157,205 | 77.14 % | — |

- Labeled total: 46,564 nodes (22.85 %).
- Duplicate class `txId`: 0.
- Class IDs missing from features: 0. Feature IDs without a class row: 0.
- Every time step has labeled nodes: 0 time steps with zero labeled nodes.
- Labeled nodes per time step: 206 to 2,154. Illicit nodes per time step: 2 to 342.
- Mean unknown share per time step: 77.6 %.

### Edges

| Check | Result |
| --- | --- |
| Rows | 234,355 |
| Missing values | 0 |
| Invalid source / target IDs | 0 / 0 |
| Duplicate directed edges | 0 |
| Self-loops | 0 |
| Reciprocal pairs (A→B and B→A) | 0 |
| Edges inside one time step | 234,355 (100 %) |
| Edges across time steps | 0 |

Direction: edges are directed `txId1 -> txId2`. `txId1` is the earlier
transaction in the payment flow and `txId2` the later one. Edges never go back
in time and never cross a time-step boundary, so the graph is a set of 49
independent directed acyclic graphs, one per time step.

## 4. Time-step and split distribution

Chronological split (paper convention):

| Split | Time steps | Nodes | Labeled | Illicit | Licit |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 1–34 | 136,265 | 29,894 | 3,462 | 26,432 |
| Validation | 35–42 | 37,820 | 9,983 | 914 | 9,069 |
| Test | 43–49 | 29,684 | 6,687 | 169 | 6,518 |

The test period has a much lower illicit rate (169 of 6,687 labeled = 2.5 %)
than the train period (3,462 of 29,894 = 11.6 %). This is real temporal drift
in the dataset and will matter for model evaluation in Phase 2.

## 5. Graph structure

| Property | Value |
| --- | --- |
| Nodes | 203,769 |
| Directed edges | 234,355 |
| Nodes per time step | 1,089 to 7,880 |
| Edges per time step | 1,168 to 9,164 |
| Global directed density | 5.644e-6 |
| Density per time step | 1.476e-4 to 9.858e-4 |
| Weak components (whole graph) | 49 (exactly one per time step) |
| Components spanning several time steps | 0 |
| Largest weak component | 7,880 nodes (time step 1) |
| Strong components (directed) | 203,769 (one per node; every time-step graph is a DAG) |
| Mean in-degree / out-degree | 1.15 / 1.15 |
| Median in-degree / out-degree | 1 / 1 |
| Max in-degree / out-degree | 284 / 472 |
| Nodes with in-degree 0 | 55,322 |
| Nodes with out-degree 0 | 37,424 |
| Isolated nodes (in + out degree 0) | 0 |

## 6. Figures

Saved in `reports/figures/` by `notebooks/01_dataset_exploration.ipynb`:

- `fig01_class_distribution.png` — class counts and labeled-only shares.
- `fig02_time_step_distribution.png` — nodes per time step, split and class.
- `fig03_class_composition_by_time_step.png` — illicit rate over time and
  100 % class composition per time step.
- `fig04_feature_distributions.png` — feature histograms, per-feature ranges
  and the overall standardised distribution.
- `fig05_degree_distribution.png` — in-degree, out-degree and total degree
  (log–log).
- `fig06_connected_components.png` — weak components per time step and sizes.
- `fig07_graph_density.png` — edges and directed density per time step.
- `fig08_unknown_label_distribution.png` — unknown share over time.

## 7. Preprocessing decisions

Implemented in `src/data/load_data.py` and `src/data/preprocess.py`; the exact
configuration is saved in `data/processed/elliptic/preprocessing_config.json`.

1. **Node order**: node index `i` is row `i` of the feature table. The mapping
   `node_idx -> txId` is saved to `node_mapping.csv` and kept in the graph as
   `tx_ids`. No sorting or re-indexing is done.
2. **Label mapping**: `1` (illicit) → `1`, `2` (licit) → `0`,
   `unknown` → `-1`. Unknown labels are kept in the graph and never treated as
   negatives or dropped. Labels are never used as features.
3. **Malformed input**: structural errors raise `DataLoadError` or
   `ValueError` with counts and examples. No row is silently dropped: duplicate
   IDs, bad class values, wrong column counts, non-numeric cells and ID
   mismatches all stop the pipeline.
4. **Missing / infinite features**: default policy is strict (`raise`). The
   actual data has 0, so nothing is replaced. The option
   `on_nonfinite_features="zero"` fills them with 0.0 and records the count.
5. **Features**: 165 columns converted from float64 to float32. They are
   already standardised in the source file, so no extra scaling is applied in
   Phase 1.
6. **Edges**: default `edge_direction="directed"` keeps `txId1 -> txId2` as in
   the raw file. `"bidirectional"` would add reverse edges (2 × 234,355 edges)
   within the same time step and is available for a later ablation. Default is
   directed because that is what the data records.
7. **Self-loops**: none exist in the raw data. They are not stored in
   `edge_index`; a self-loop in new data raises by default. GNN layers such as
   `GCNConv` add self-loops internally during message passing, which is a layer
   choice, not part of the stored graph.
8. **Duplicate edges**: none exist in the raw data. Default is `raise`;
   `on_duplicate_edges="deduplicate"` removes them explicitly and records the
   count.
9. **Temporal consistency**: every edge must connect nodes in the same time
   step; a cross-step edge raises an error. The chronological masks are
   `train_mask` (steps 1–34), `val_mask` (35–42), `test_mask` (43–49).
10. **Leakage control**: chronological masks prevent training on future time
    steps. Because no edge crosses a time step, message passing cannot move
    information between time periods. The dataset's aggregated features are
    one-hop aggregates computed by the dataset authors inside each time step,
    not from labels.

### Why the directed policy matters

Keeping edges directed means a GNN layer passes messages along the payment flow
(from an input transaction to the transaction that spends it). This matches the
money-flow meaning of the data and keeps the graph exactly as recorded. If
edges were made undirected or bidirectional, each node would also receive
messages from transactions that spent its outputs. That gives a wider view and
often helps accuracy, but it adds edges that the raw data does not contain and
changes the meaning of "neighbour". If Phase 2 compares the two, it should be an
explicit experiment, not a silent default. All of this happens inside one time
step, so neither choice leaks future information.

## 8. Artifacts and reproducibility

`scripts/build_elliptic_dataset.py` is deterministic and rebuilds everything:

```bash
py -3.12 scripts/build_elliptic_dataset.py
py -3.12 -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_dataset_exploration.ipynb
```

Processed artifacts in `data/processed/elliptic/` (ignored by Git):

| File | Content |
| --- | --- |
| `x.npy` | float32 node features, (203,769, 165), 134 MB |
| `labels.npy` | int64 encoded labels, (203,769,), 1 illicit / 0 licit / -1 unknown |
| `time_step.npy` | int64 time step, (203,769,) |
| `tx_ids.npy` | int64 original transaction IDs, (203,769,) |
| `edge_index.npy` | int64 directed edges, (2, 234,355), row 0 = source |
| `masks.npz` | boolean `train`, `val`, `test` masks |
| `node_mapping.csv` | node index ↔ txId ↔ time step ↔ label ↔ split |
| `feature_columns.json` | local / aggregated column definitions |
| `label_mapping.json` | raw class → encoded label mapping |
| `preprocessing_config.json` | preprocessing options and split bounds |
| `dataset_stats.json` | processed dataset counts and split statistics |

SHA-256 of `x.npy`: `4cdc3189cae4924aa70ae65a829273a7bd4e2c21282432a410780d7fa7ee3652`.

Other reports: `reports/raw_integrity_report.json` (raw integrity, processed
statistics and graph statistics).

## 9. Tests

`py -3.12 -m pytest tests -q` → **35 passed** (2 torch.jit deprecation
warnings). Coverage in `tests/test_data_pipeline.py`:

- synthetic fixtures written to a temp folder (no real data needed);
- CSV loading, header / column-count / non-numeric checks;
- duplicate transaction IDs, bad class values, bad headers, missing files;
- label mapping and preservation of unknown labels;
- feature alignment with shuffled class rows and feature dimension checks;
- edge mapping, invalid references, self-loop and duplicate-edge policies,
  cross-time-step rejection, directed vs bidirectional policies;
- missing / infinite value policy (`raise` and `zero`);
- chronological split masks and invalid split configs;
- PyG tensor dimensions, index ranges and mask overlap validation;
- save / load round trip and determinism;
- real-dataset tests (skipped automatically when the raw files are absent):
  shapes, class counts, integrity, label alignment, saved artifacts.

## 10. Remaining issues

- Git still has no commit. Phase 0.5 proposed an initial commit; Phase 1 adds
  `src/data/load_data.py`, `src/data/preprocess.py`,
  `scripts/build_elliptic_dataset.py`, `notebooks/01_dataset_exploration.ipynb`,
  `tests/test_data_pipeline.py`, `reports/dataset_profile.md`,
  `reports/raw_integrity_report.json` and the figures.
- Legacy items (`src/fingraph/`, `scripts/explore_elliptic.py`, `.venv/`) are
  still in place. They overlap with the new `src/data/` modules and can be
  removed after approval.
- The test period has only 169 illicit transactions. PR-AUC and Recall@K will
  be noisy; report per-split and per-time-step results in Phase 2.
- Features are pre-standardised with heavy tails (0.32 % of values beyond
  |z| = 5). No clipping or scaling was added in Phase 1; decide in Phase 2 if
  it is needed.
- The PyG mirror does not publish official checksums; the SHA-256 values above
  were computed from the downloaded files.
- Raw ZIP archives (152 MB) stay in `data/raw/elliptic/` next to the CSVs for
  reproducibility. They are ignored by Git.
