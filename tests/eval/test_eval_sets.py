"""Static checks on the v2 eval sets — no LLM, no DB, no network."""

import json
import re
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"


@cache
def _load(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in path.read_text().splitlines() if line.strip())


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_]+", text.lower()))


def _expected(row: dict) -> list[list[str]]:
    return row.get("expected", row.get("expected_any"))


V2 = ("questions_v2.jsonl", "agentic_v2.jsonl")


@pytest.mark.parametrize(
    ("name", "field", "counts"),
    [
        ("questions_v2.jsonl", "type", {"api": 50, "guide": 30, "code": 20}),
        ("agentic_v2.jsonl", "kind", {"catalog": 25, "compare": 20, "recipe": 20, "internals": 10}),
    ],
)
def test_counts_and_unique_ids(name, field, counts):
    rows = _load(EVAL / name)
    assert Counter(r[field] for r in rows) == counts
    assert len({r["id"] for r in rows}) == len(rows)


def test_ids_distinct_from_v1():
    for new, old in (("questions_v2", "questions_v1"), ("agentic_v2", "agentic_v1")):
        new_ids = {r["id"] for r in _load(EVAL / f"{new}.jsonl")}
        assert not new_ids & {r["id"] for r in _load(EVAL / f"{old}.jsonl")}


@pytest.mark.parametrize("name", V2)
def test_every_expected_pattern_names_an_indexed_page(name):
    urls = [m["url"].lower() for m in _load(EVAL / "index_manifest.jsonl")]
    for row in _load(EVAL / name):
        assert _expected(row), row["id"]
        for group in _expected(row):
            assert group, row["id"]
            for pattern in group:
                # "/file.html" pins a whole file name, so "relu" cannot match "prelu"
                assert pattern.startswith("/") and pattern.endswith(".html"), pattern
                hits = [u for u in urls if pattern.lower() in u]
                assert 1 <= len(hits) <= 2, (row["id"], pattern, hits)


def test_agentic_questions_have_two_to_four_groups():
    for row in _load(EVAL / "agentic_v2.jsonl"):
        assert 2 <= len(row["expected_any"]) <= 4, row["id"]


def test_no_question_repeats_across_sets():
    names = (
        "questions_v0.jsonl",
        "questions_v1.jsonl",
        "questions_v2.jsonl",
        "agentic_v1.jsonl",
        "agentic_v2.jsonl",
    )
    old = {_normalise(r["question"]) for n in names if n not in V2 for r in _load(EVAL / n)}
    new = [_normalise(r["question"]) for n in V2 for r in _load(EVAL / n)]
    assert len(new) == len(set(new))
    assert not set(new) & old


def test_no_v2_question_is_in_the_index_text():
    path = ROOT / "index" / "questions.jsonl"
    if not path.exists():
        pytest.skip("index/questions.jsonl not present")
    indexed = _normalise(path.read_text().replace("\\n", " "))
    haystack = f" {indexed} "
    for name in V2:
        for row in _load(EVAL / name):
            assert f" {_normalise(row['question'])} " not in haystack, row["id"]
