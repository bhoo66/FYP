"""Verify the pinned study inputs, quarter manifests and two hand calculations."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def quarter_audit(manifest):
    """Check the source lists themselves, independently of the sample counts."""
    periods = [
        f"{year}Q{quarter}"
        for year in range(2014, 2025)
        for quarter in range(1, 5)
        if "2014Q3" <= f"{year}Q{quarter}" <= "2024Q3"
    ]
    paths = manifest["quarterly_files"]
    expected = {f"{q}_{label}.csv" for q in periods for label in ("pos", "neg")}
    if len(paths) != len(expected) or {Path(p).name for p in paths} != expected:
        raise ValueError("The v1 quarterly inventory does not cover the expected 41 pairs.")
    result = {}
    for model, entry in manifest["quarter_splits"].items():
        split = entry["quarters"]
        groups = [split[key] for key in ("train", "validation", "test")]
        sizes = [len(group) for group in groups]
        if sizes != [29, 6, 6] or set().union(*groups) != set(periods):
            raise ValueError(f"Inconsistent quarter partition for {model}.")
        result[model] = sizes
    return result


def worked_example():
    """Arithmetic illustration only. Each row is a node, each column a hyperedge."""
    incidence = np.array([[1, 0], [1, 1], [1, 1], [0, 1]], dtype=float)
    node_values = np.array([1, 2, 6, 4], dtype=float)
    edge_mean = (incidence.T @ node_values) / incidence.sum(axis=0)
    node_update = (incidence @ edge_mean) / incidence.sum(axis=1)

    # Scores for two heads on members A, B, C of the first edge.
    # Subtracting the maximum stabilizes softmax without changing the weights.
    scores = np.log([[1, 2, 1], [2, 1, 1]])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    head_values = weights @ node_values[:3]

    # Independently worked values make transcription and axis errors visible.
    np.testing.assert_allclose(edge_mean, [3, 4])
    np.testing.assert_allclose(node_update, [3, 3.5, 3.5, 4])
    np.testing.assert_allclose(head_values, [2.75, 2.5])
    return {
        "edge_means": edge_mean.tolist(),
        "updated_nodes": node_update.tolist(),
        "attention_weights": weights.tolist(),
        "first_edge_head_outputs": head_values.tolist(),
    }


def audit(paper, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with paper.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["paper_sha256"]:
        raise ValueError("PDF differs from the reviewed attachment. Check the path and arXiv version.")
    return {
        "paper_sha256": digest,
        "repository_commit": manifest["commit"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "quarter_files_listed": len(manifest["quarterly_files"]),
        "merged_and_dictionary_bytes_listed": sum(f["bytes"] for f in manifest["inputs"]),
        "quarter_counts": quarter_audit(manifest),
        "arithmetic": worked_example(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=Path.home() / "Downloads" / "2502.06274v1.pdf")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "v1_sources.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase1.json")
    args = parser.parse_args()
    try:
        result = audit(args.paper, args.manifest)
        encoded = json.dumps(result, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.exit(1, f"Phase 1 check failed. {exc}\n")
    print(encoded)
    print(f"Phase 1 checks passed. Report saved to {args.output}")


if __name__ == "__main__":
    main()
