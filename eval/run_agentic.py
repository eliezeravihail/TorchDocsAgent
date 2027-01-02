"""Agentic benchmark: does the AGENT LOOP assemble complete answers?

Usage:  python -m eval.run_agentic      (needs NEON_URL + an LLM key)
        TORCHDOCS_AGENTIC_SET=v1 python -m eval.run_agentic   (the old 20-q set)

Catalog / compare / recipe / internals questions (eval/agentic_<set>.jsonl,
default v2, 75 questions) can't be scored
by single-shot retrieval — their answer is spread across several pages, which
is exactly what the agent loop (search → plan → search again → answer) is for.
So we score the FINISHED answer's CITATIONS against expected_any: each group
is a source a complete answer must ground on; coverage = matched groups /
groups.

Three paths answer every question: "routed" is what the app runs (one search,
more only if the model reports something missing), "single_shot" is one search
only, "agentic" is the full loop every time. Routed should come close to the
loop on these, and on eval/simple_v1.jsonl it should rarely search on.

No LLM judge: coverage is an objective URL/substring match. Means are printed
per kind and overall. Results → eval/results/agentic_<set>.jsonl.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, median

from dotenv import load_dotenv

EVAL = Path(__file__).parent
EVAL_SET = os.environ.get("TORCHDOCS_AGENTIC_SET", "v2")
QUESTIONS = EVAL / f"agentic_{EVAL_SET}.jsonl"
SIMPLE = EVAL / "simple_v1.jsonl"

# The full loop runs many LLM calls per question (plan → search → search →
# answer) for BOTH the agentic and single-shot paths; on free-tier models the
# full set blows past a CI timeout on rate-limit backoff alone. LIMIT
# runs the first N questions so the loop-vs-single-shot delta is measurable in a
# bounded run — raise it (or set 0 for all) once a faster provider is wired.
LIMIT = int(os.environ.get("TORCHDOCS_AGENTIC_LIMIT", "0"))
# a partial run must not overwrite (masquerade as) the full-set results file
RESULTS = EVAL / "results" / f"agentic_{EVAL_SET}{f'_first{LIMIT}' if LIMIT else ''}.jsonl"


def citation_haystacks(answer) -> list[str]:
    """One lowercased url+anchor+title string per citation the answer grounded on."""
    return [
        f"{c.url} {c.anchor} {c.title}".lower() for c in getattr(answer, "citations", [])
    ]


def answer_coverage(expected_any: list[list[str]], answer) -> float:
    """Share of expected source-groups that appear in the answer's citations."""
    if not expected_any:
        return 0.0
    hay = citation_haystacks(answer)
    matched = 0
    for group in expected_any:
        if any(sub.lower() in h for sub in group for h in hay):
            matched += 1
    return matched / len(expected_any)


PATHS = ("routed", "single_shot", "agentic")


def kind_means(records: list[dict]) -> dict[str, dict]:
    """{kind: {"n", "continued", <path>: mean coverage}}; failures are left out."""
    by_kind: dict[str, list[dict]] = {}
    for r in records:
        if "error" not in r:
            by_kind.setdefault(r["kind"], []).append(r)
            by_kind.setdefault("ALL", []).append(r)
    return {
        kind: {
            "n": len(rs),
            "continued": mean(r["continued"] for r in rs),
            **{path: mean(r[f"{path}_coverage"] for r in rs) for path in PATHS},
        }
        for kind, rs in by_kind.items()
    }


def timed(fn, question: str, **kwargs):
    started = time.perf_counter()
    return fn(question, **kwargs), round(time.perf_counter() - started, 2)


def run_routed(question: str):
    """What the app runs: (answer, seconds, did it continue past one search?)."""
    from agent.route import answer_routed

    trace: list[str] = []
    answer, seconds = timed(answer_routed, question, progress=trace.append)
    return answer, seconds, any(line.startswith("↻") for line in trace)


def run_simple() -> None:
    """Questions one search should settle: how often does the app search on anyway?"""
    rows = []
    for line in SIMPLE.open():
        q = json.loads(line)
        try:
            answer, seconds, continued = run_routed(q["question"])
        except Exception as exc:  # noqa: BLE001 — record and continue
            print(f"{q['id']:<6}failed: {type(exc).__name__}: {exc}")
            continue
        rows.append({**q, "continued": continued, "seconds": seconds,
                     "citations": [c.url for c in answer.citations]})
    (EVAL / "results" / "simple_v1.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    if rows:
        seconds = [r["seconds"] for r in rows]
        print(f"\nsimple questions n={len(rows)}: "
              f"searched on={mean(r['continued'] for r in rows):.2f}"
              f"  uncited={mean(not r['citations'] for r in rows):.2f}"
              f"  median {median(seconds):.1f}s  max {max(seconds):.1f}s")


def main() -> int:
    load_dotenv()
    from agent.grounded import answer_grounded
    from agent.loop import answer_agentic

    questions = [json.loads(line) for line in QUESTIONS.open()]
    if LIMIT:
        questions = questions[:LIMIT]
        print(f"(limited to first {LIMIT} of the agentic questions)")
    RESULTS.parent.mkdir(exist_ok=True)
    records = []

    print(f"eval set: {EVAL_SET}  ({len(questions)} questions)")
    print(f"{'id':<6}{'kind':<11}{'routed':<8}{'1-shot':<8}{'loop':<8}searched on")
    for q in questions:
        exp = q["expected_any"]
        try:
            routed, routed_s, continued = run_routed(q["question"])
            single, single_s = timed(answer_grounded, q["question"])
            loop, loop_s = timed(answer_agentic, q["question"])
        except Exception as exc:  # noqa: BLE001 — record and continue, never lose the run
            print(f"{q['id']:<6}{q['kind']:<11}failed: {type(exc).__name__}: {exc}")
            records.append({"id": q["id"], "error": str(exc)})
            continue
        r = {
            "id": q["id"], "kind": q["kind"], "continued": continued,
            "routed_coverage": answer_coverage(exp, routed),
            "single_shot_coverage": answer_coverage(exp, single),
            "agentic_coverage": answer_coverage(exp, loop),
            "routed_s": routed_s, "single_shot_s": single_s, "agentic_s": loop_s,
            "citations": [c.url for c in routed.citations],
        }
        records.append(r)
        print(f"{r['id']:<6}{r['kind']:<11}{r['routed_coverage']:<8.2f}"
              f"{r['single_shot_coverage']:<8.2f}{r['agentic_coverage']:<8.2f}"
              f"{'yes' if continued else ''}")

    with RESULTS.open("w") as out:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\nmean coverage (routed = what the app runs):")
    for kind, m in kind_means(records).items():
        print(f"{kind:<11}n={m['n']:<4}routed={m['routed']:.3f}  "
              f"single-shot={m['single_shot']:.3f}  loop={m['agentic']:.3f}  "
              f"searched on={m['continued']:.2f}")
    ok = [r for r in records if "error" not in r]
    if ok:
        print("median seconds: " + "  ".join(
            f"{path}={median(r[f'{path}_s'] for r in ok):.1f}" for path in PATHS))
    if not LIMIT:
        run_simple()
    print(f"results → {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
