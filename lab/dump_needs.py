"""For every needed fact, the passages of its pages most likely to state it.

A reader marks which passages really do (lab/sets/gold_*.jsonl). From then on a design's
context can be scored without any LLM: does it contain a passage that states the fact?
"""

import json
from pathlib import Path

from lab.search import load
from lab.variants import POINTER_COLUMNS, _rows, _vec

OUT = Path(__file__).parent / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in ("steps", "gap"):
        rows = []
        for q in load(name):
            parts = q.get("parts") or [{"need": q["why"], "pages": q["expected"][0]}]
            for i, part in enumerate(parts):
                text = f"{q['question']} {part['need']}"
                found = _rows(
                    f"select {POINTER_COLUMNS}, embedding <=> %(v)s::vector as d from chunks "
                    "where url ilike any(%(p)s) order by d limit %(n)s",
                    {"v": _vec(text), "p": [f"%{p}%" for p in part["pages"]], "n": 10})
                rows.append({"id": q["id"], "part": i, "question": q["question"],
                             "need": part["need"], "passages": [
                    {"key": p["chunk_key"][:12], "where": f"{p['url']} | {p['heading_path']}",
                     "text": p["content"][:1100]} for p in found]})
        (OUT / f"needs_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, len(rows), "needs")


if __name__ == "__main__":
    main()
