"""Compare retained BERTopic fits on exactly the same labeled texts."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import yaml
from sklearn.metrics import adjusted_rand_score


def assignment_summary(rows: Sequence[dict[str, Any]], topics: Sequence[int]) -> dict[str, Any]:
    """Report agreement with reference groups and native outliers separately."""
    if not rows or len(rows) != len(topics):
        raise ValueError("expected one topic assignment per source document")
    labels = [row["expected_theme"] for row in rows]
    if any(not label for label in labels):
        raise ValueError("each source document needs a reference group")
    # Distinct IDs keep unrelated outliers from counting as a single cluster.
    singleton_outliers = [
        f"outlier-{i}" if topic == -1 else f"topic-{topic}"
        for i, topic in enumerate(topics)
    ]
    groups = {}
    for topic, label in zip(topics, labels):
        groups.setdefault(str(topic), Counter())[label] += 1
    return {
        "adjusted_rand_against_reference_groups": adjusted_rand_score(
            labels, singleton_outliers
        ),
        "outliers": topics.count(-1),
        "non_outlier_clusters": len(set(topics) - {-1}),
        "reference_group_counts_by_topic": groups,
    }


def compare_runs(baseline_dir: Path, pooled_dir: Path) -> dict[str, Any]:
    """Verify identical source rows before comparing the two embedding paths."""
    baseline = json.loads((baseline_dir / "native_output.json").read_text(encoding="utf-8"))
    pooled = json.loads((pooled_dir / "native_output.json").read_text(encoding="utf-8"))
    baseline_docs = json.loads((baseline_dir / "documents.json").read_text(encoding="utf-8"))
    pooled_docs = json.loads((pooled_dir / "documents.json").read_text(encoding="utf-8"))
    fields = ("id", "text", "expected_theme")
    if [[row[field] for field in fields] for row in baseline_docs] != [
        [row[field] for field in fields] for row in pooled_docs
    ]:
        raise ValueError("runs must use the same texts, IDs, reference groups, and row order")
    if baseline["probe"] != "topics" or pooled["probe"] != "pooled-topics":
        raise ValueError("expected a native topics run followed by a pooled-topics run")
    baseline_manifest, pooled_manifest = (
        yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
        for directory in (baseline_dir, pooled_dir)
    )
    shared_settings = (
        "fixture_id", "model_id", "model_revision", "model_max_seq_length",
        "native_version", "resolved_dependencies", "effective_device",
    )
    native_parameters = baseline_manifest["effective_parameters"]
    if any(baseline_manifest[key] != pooled_manifest[key] for key in shared_settings) or any(
        value != pooled_manifest["effective_parameters"].get(key)
        for key, value in native_parameters.items()
    ):
        raise ValueError("runs must share the same model, dependencies, and BERTopic settings")
    ids = [row["id"] for row in baseline_docs]
    for run in (baseline, pooled):
        if [row["id"] for row in run["document_assignments"]] != ids:
            raise ValueError("assignment rows do not match the retained source IDs")
    baseline_topics = baseline["fit_transform"]["topics"]
    pooled_topics = pooled["fit_transform"]["topics"]
    tokens = [row["token_measurement"] for row in baseline["document_assignments"]]
    chunks = [row["pooled_embedding_diagnostics"] for row in pooled["document_assignments"]]
    source_lengths = [row["raw_tokens_including_special_tokens"] for row in tokens]
    chunk_lengths = [
        length for row in chunks for length in row["chunk_retained_tokens_including_special_tokens"]
    ]
    truncated_chunks = sum(
        sum(raw != retained for raw, retained in zip(
            row["chunk_token_counts_including_special_tokens"],
            row["chunk_retained_tokens_including_special_tokens"],
            strict=True,
        ))
        for row in chunks
    )
    return {
        "fixture_id": baseline["fixture_id"],
        "umap_seed": native_parameters["umap_random_state"],
        "adjusted_rand_semantics": "Agreement with reference groups, with each outlier treated as a singleton",
        "documents": len(ids),
        "native_truncated_documents": sum(row["embedding_input_was_truncated"] for row in tokens),
        "source_token_range": [min(source_lengths), max(source_lengths)],
        "pooled_chunk_counts_by_document": dict(Counter(row["chunk_count"] for row in chunks)),
        "pooled_chunk_token_range": [min(chunk_lengths), max(chunk_lengths)],
        "pooled_truncated_chunks": truncated_chunks,
        "native": {**assignment_summary(baseline_docs, baseline_topics), "topic_terms": baseline["topics"]},
        "pooled": {**assignment_summary(pooled_docs, pooled_topics), "topic_terms": pooled["topics"]},
    }


def main() -> None:
    """Print reviewable comparison JSON for a pair of retained probe directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run", type=Path)
    parser.add_argument("pooled_run", type=Path)
    parser.add_argument("--output", type=Path, help="write JSON to a new file")
    args = parser.parse_args()
    output = json.dumps(compare_runs(args.baseline_run, args.pooled_run), indent=2)
    if args.output is None:
        print(output)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")


if __name__ == "__main__":
    main()
