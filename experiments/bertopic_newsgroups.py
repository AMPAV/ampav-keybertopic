"""Prepare paired natural-text fixtures for the BERTopic pooling experiment."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PurePosixPath
import random
import re
import tarfile

from bertopic_topics import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    SENTENCE_BOUNDARY,
    _raw_token_ids,
    _sha256,
    _write_json,
)


GROUPS = ("rec.autos", "rec.motorcycles", "rec.sport.baseball")
POSTS_PER_GROUP = 10
SAMPLE_SEED = 42
ARCHIVE_SHA256 = "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610"
CONTACT = re.compile(r"\S+@\S+|https?://\S+", re.IGNORECASE)


def bounded_excerpt(
    text: str, count_tokens: Callable[[str], int]
) -> tuple[str, int] | None:
    """Return the longest 200–256-token sentence-prefix available, or None."""
    prefix = []
    token_count = 0
    for sentence in SENTENCE_BOUNDARY.split(text):
        candidate = " ".join([*prefix, sentence])
        size = count_tokens(candidate)
        if size > 256:
            break
        prefix.append(sentence)
        token_count = size
    if token_count >= 200:
        return " ".join(prefix), token_count
    return None


def select_posts(
    archive_path: Path, count_tokens: Callable[[str], int]
) -> list[tuple[str, str, str, int, str, int]]:
    """Sample cleaned whole posts and paired excerpts before any model fitting."""
    from sklearn.datasets._twenty_newsgroups import (
        strip_newsgroup_footer,
        strip_newsgroup_header,
        strip_newsgroup_quoting,
    )

    rng = random.Random(SAMPLE_SEED)
    selected = []
    full_texts = set()
    excerpts = set()
    posts = {group: [] for group in GROUPS}
    # Stream the gzip archive once. Random seeks would repeatedly decompress it.
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            parent = PurePosixPath(member.name).parts[:-1]
            if member.isfile() and len(parent) == 2 and parent[0] == "20news-bydate-train":
                group = parent[1]
                if group in posts:
                    with archive.extractfile(member) as source:
                        posts[group].append((member.name, source.read().decode("latin1")))
    for group, candidates in posts.items():
        candidates.sort()
        rng.shuffle(candidates)
        count = 0
        for source, raw in candidates:
            body = strip_newsgroup_header(raw)
            body = strip_newsgroup_footer(body)
            text = " ".join(strip_newsgroup_quoting(body).split())
            if text in full_texts or CONTACT.search(text):
                continue
            tokens = count_tokens(text)
            if not 280 <= tokens <= 340:
                continue
            excerpt = bounded_excerpt(text, count_tokens)
            if excerpt is None or excerpt[0] in excerpts:
                continue
            full_texts.add(text)
            excerpts.add(excerpt[0])
            selected.append((source, group, text, tokens, *excerpt))
            count += 1
            if count == POSTS_PER_GROUP:
                break
        if count < POSTS_PER_GROUP:
            raise ValueError(f"{group} has only {count} eligible posts")
    rng.shuffle(selected)
    return selected


def main() -> None:
    """Write full posts, paired bounded excerpts, and their source metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path, help="new directory for fixtures")
    args = parser.parse_args()
    digest = _sha256(args.archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError("archive does not match the 20 Newsgroups by-date checksum")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_MODEL_ID, revision=DEFAULT_MODEL_REVISION, local_files_only=True
    )
    selected = select_posts(args.archive, lambda text: len(_raw_token_ids(tokenizer, text)))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    long_docs, bounded_docs, source_rows = [], [], []
    for index, (source, group, text, size, excerpt, excerpt_size) in enumerate(selected, 1):
        row = {"id": f"post-{index:02}", "expected_theme": group}
        long_docs.append({**row, "text": text})
        bounded_docs.append({**row, "text": excerpt})
        source_rows.append({**row, "source": source, "full_tokens": size, "bounded_tokens": excerpt_size})
    _write_json(args.output_dir / "full.json", long_docs)
    _write_json(args.output_dir / "bounded.json", bounded_docs)
    _write_json(args.output_dir / "provenance.json", {
        "source_url": "https://ndownloader.figshare.com/files/5975967",
        "archive_sha256": digest,
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_REVISION,
        "sample_seed": SAMPLE_SEED,
        "group_counts": dict(Counter(row["expected_theme"] for row in source_rows)),
        "token_counts_include_special_tokens": True,
        "preprocessing": (
            "Strip headers, signatures, and quoted replies with scikit-learn heuristics, "
            "normalize whitespace, skip contact patterns and exact duplicates. Sample "
            "280–340-token posts with an eligible 200–256-token leading sentence excerpt."
        ),
        "documents": source_rows,
    })


if __name__ == "__main__":
    main()
