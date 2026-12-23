"""Phase 1: inspect the raw Elliptic dataset, preprocess it and save artifacts.

Usage:
    py -3.12 scripts/build_elliptic_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from data.load_data import inspect_dataset, load_raw_dataset  # noqa: E402
from data.preprocess import PROCESSED_DIR, preprocess, save_processed  # noqa: E402

REPORTS_DIR = ROOT / "reports"
STATS_PATH = REPORTS_DIR / "raw_integrity_report.json"


def _graph_stats(processed) -> dict:
    """Weak components, degree and density statistics (numpy/scipy only)."""
    n = processed.n_nodes
    src, dst = processed.edge_index
    step = processed.time_step

    out_deg = np.bincount(src, minlength=n)
    in_deg = np.bincount(dst, minlength=n)

    # Weakly connected components (edges treated as undirected) via scipy.
    adjacency = coo_matrix(
        (np.ones(processed.n_edges, dtype=np.int8), (src, dst)), shape=(n, n)
    ).tocsr()
    n_components, labels = connected_components(adjacency, directed=False, connection="weak")
    sizes = np.bincount(labels)
    component_steps = pd.DataFrame({"label": labels, "time_step": step}).groupby("label")["time_step"]
    mixed_step_components = int((component_steps.nunique() > 1).sum())

    per_step = {}
    for t in sorted(np.unique(step).tolist()):
        node_mask = step == t
        edge_mask = step[src] == t
        n_t = int(node_mask.sum())
        e_t = int(edge_mask.sum())
        adj_t = coo_matrix(
            (np.ones(e_t, dtype=np.int8), (src[edge_mask], dst[edge_mask])),
            shape=(n, n),
        )
        _, lab_t = connected_components(adj_t, directed=False, connection="weak")
        present, counts = np.unique(lab_t[node_mask], return_counts=True)
        per_step[str(int(t))] = {
            "nodes": n_t,
            "edges": e_t,
            "weak_components": int(len(present)),
            "largest_component": int(counts.max()) if counts.size else 0,
            "density": float(e_t / (n_t * (n_t - 1))) if n_t > 1 else 0.0,
        }

    return {
        "weak_components_total": int(n_components),
        "largest_component_size": int(sizes.max()) if sizes.size else 0,
        "components_spanning_multiple_time_steps": mixed_step_components,
        "component_size_histogram": {
            str(int(k)): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))
        },
        "degree": {
            "out_degree": {
                "mean": float(out_deg.mean()),
                "median": float(np.median(out_deg)),
                "max": int(out_deg.max()),
                "zero_degree_nodes": int((out_deg == 0).sum()),
            },
            "in_degree": {
                "mean": float(in_deg.mean()),
                "median": float(np.median(in_deg)),
                "max": int(in_deg.max()),
                "zero_degree_nodes": int((in_deg == 0).sum()),
            },
        },
        "global_density_directed": float(
            processed.n_edges / (n * (n - 1))
        ),
        "per_time_step": per_step,
    }


def main() -> int:
    print("Loading raw Elliptic files ...")
    raw = load_raw_dataset()
    print("Inspecting raw tables ...")
    integrity = inspect_dataset(raw)
    print("Preprocessing ...")
    processed = preprocess(raw)
    del raw

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = save_processed(processed, PROCESSED_DIR)
    print(f"Saved processed dataset to {out_dir}")

    print("Computing graph statistics ...")
    graph_stats = _graph_stats(processed)
    combined = {
        "integrity": integrity,
        "processed": processed.stats,
        "graph": graph_stats,
    }
    STATS_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved combined statistics to {STATS_PATH}")

    print()
    print("=" * 64)
    print("ELLIPTIC PHASE 1 SUMMARY")
    print("=" * 64)
    print(f"Raw features     : {integrity['features']['rows']:,} rows x "
          f"{integrity['features']['columns']} columns "
          f"({integrity['features']['numeric_feature_count']} features)")
    print(f"Raw classes      : {integrity['classes']['rows']:,} rows")
    print(f"Raw edges        : {integrity['edges']['rows']:,} rows")
    print(f"Integrity checks : {'PASS' if integrity['checks']['passed'] else 'FAIL'}")
    for item in integrity["checks"]["failed"]:
        print(f"  - {item}")
    print(f"Missing values   : {integrity['features']['missing_values']['total']} "
          f"(infinite: {integrity['features']['infinite_values']['total']})")
    print(f"Class counts     : illicit={processed.stats['labels']['illicit']:,} "
          f"licit={processed.stats['labels']['licit']:,} "
          f"unknown={processed.stats['labels']['unknown']:,}")
    for name, part in processed.stats["splits"].items():
        print(f"Split {name:<5}      : steps {part['time_steps'][0]}..{part['time_steps'][1]}, "
              f"nodes={part['nodes']:,}, labeled={part['labeled']:,}, "
              f"illicit={part['illicit']:,}, licit={part['licit']:,}")
    print(f"Graph            : {processed.stats['n_nodes']:,} nodes, "
          f"{processed.stats['n_edges']:,} edges, "
          f"direction={processed.stats['edge_direction']}")
    print(f"Weak components  : {graph_stats['weak_components_total']:,} "
          f"(largest {graph_stats['largest_component_size']:,})")
    print(f"Global density   : {graph_stats['global_density_directed']:.6e}")
    print(f"Mean in/out deg  : {graph_stats['degree']['in_degree']['mean']:.2f} / "
          f"{graph_stats['degree']['out_degree']['mean']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
