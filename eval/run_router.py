"""Router benchmark: does needs_loop() send each question down the right path?

Usage:  python -m eval.run_router        (no network, no LLM)

eval/router_v1.jsonl holds hand-labelled questions (loop = needs multi-source
assembly). Patterns are tuned on the "dev" split only; "test" is held out.
Precision and recall are for the loop class.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.route import needs_loop

QUESTIONS = Path(__file__).parent / "router_v1.jsonl"


def load_questions() -> list[dict]:
    with QUESTIONS.open() as lines:
        return [json.loads(line) for line in lines]


def router_metrics(rows: list[dict]) -> dict:
    """accuracy, loop-class precision and recall, and the misrouted rows."""
    predicted = [needs_loop(r["question"]) for r in rows]
    pairs = list(zip(rows, predicted, strict=True))
    errors = [r for r, p in pairs if p != r["loop"]]
    true_pos = sum(p and r["loop"] for r, p in pairs)
    positives = sum(r["loop"] for r in rows)
    return {
        "n": len(rows),
        "accuracy": 1 - len(errors) / len(rows),
        "precision": true_pos / sum(predicted) if sum(predicted) else 0.0,
        "recall": true_pos / positives if positives else 0.0,
        "errors": errors,
    }


def main() -> int:
    questions = load_questions()
    for split in ("dev", "test"):
        m = router_metrics([q for q in questions if q["split"] == split])
        print(f"{split} (n={m['n']}): accuracy={m['accuracy']:.3f}  "
              f"precision={m['precision']:.3f}  recall={m['recall']:.3f}")
        for r in m["errors"]:
            expected = "loop" if r["loop"] else "single"
            print(f"  {r['id']} {r['kind']:<12}expected {expected:<7}{r['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
