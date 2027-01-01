"""Search experiment: does the search bring the page that holds the answer?

No agent, so a miss here is the search's own failure. Every variant runs on the
same questions; better/worse/p compare it with the first variant.

    python -m lab.search base dedup or_kw --set v1
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from eval.run_retrieval import question_metrics
from lab.stats import sign_test
from lab.variants import SEARCH

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="+")
    p.add_argument("--set", default="v1")
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    questions = load(a.set)
    base = None
    print(f"\nset {a.set}, {len(questions)} questions, k={a.k}")
    print(f"{'variant':<20}{'recall':<8}{'MRR':<8}{'better':<8}{'worse':<8}"
          f"{'p':<7}{'sec':<7}by type")
    for name in a.variants:
        def one(q, search=SEARCH[name]):
            t = time.perf_counter()
            return search(q["question"], a.k), time.perf_counter() - t

        try:
            one(questions[0])  # load models outside the timing
            with ThreadPoolExecutor(8 if name.startswith(("llm", "win")) else 2) as ex:
                found = list(ex.map(one, questions))
        except Exception as exc:  # noqa: BLE001 - one broken variant must not stop the others
            print(f"{name:<20}failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        rows = [{"id": q["id"], "type": q.get("type", ""), "question": q["question"],
                 **question_metrics(q["expected"], ps),
                 "pages": [x["url"].rsplit("/", 1)[-1] + "#" + x.get("anchor", "") for x in ps]}
                for q, (ps, _) in zip(questions, found, strict=True)]
        base = base or rows
        pairs = [(r["recall"], b["recall"]) for r, b in zip(rows, base, strict=True)]
        up, down = sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)
        split = "  ".join(f"{t}={_mean(rows, 'recall', t):.2f}"
                          for t in sorted({r["type"] for r in rows}))
        print(f"{name:<20}{_mean(rows, 'recall'):<8.3f}{_mean(rows, 'mrr'):<8.3f}{up:<8}{down:<8}"
              f"{sign_test(up, down):<7.3f}{median(s for _, s in found):<7.2f}{split}", flush=True)
        (OUT / f"search_{a.set}_{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))


def load(name: str) -> list[dict]:
    """v1, or a development set of lab/sets: gap (wording differs from the docs) or
    steps (the answer is spread over pages; each part counts as one expected group)."""
    path = Path(__file__).parent / f"sets/{name}_dev.jsonl"
    if not path.exists():
        path = ROOT / f"eval/{name}.jsonl"  # e.g. agentic_v2
    if not path.exists():
        path = ROOT / f"eval/questions_{name}.jsonl"
    rows = [json.loads(x) for x in path.open()]
    if name == "v0":  # the 13 questions the per-kind pools were built for (July)
        wanted = {r["id"]: r["expected"] for r in
                  map(json.loads, (ROOT / "eval/retrieval_v0.jsonl").open())}
        rows = [{**r, "expected": wanted.get(r["id"])} for r in rows]
    for r in rows:
        if "expected_any" in r:
            r["expected"], r["type"] = r["expected_any"], r["kind"]
        if "parts" in r:
            r["expected"], r["type"] = [p["pages"] for p in r["parts"]], r["kind"]
    return [r for r in rows if r.get("expected")]


def _mean(rows, key, kind=None):
    vals = [r[key] for r in rows if kind is None or r["type"] == kind]
    return sum(vals) / len(vals)


if __name__ == "__main__":
    main()
