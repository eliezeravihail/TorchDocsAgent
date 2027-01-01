"""What part of the found pages should the model read? Scored without any LLM call.

Replays the saved picks of the winning search (lab/sets/picked.jsonl) and builds the
context in different ways. stated = share of needed facts for which the context holds a
passage that states them (lab/sets/gold.jsonl, marked by a reader).
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from index.retrieve import retrieve
from lab.variants import POINTER_COLUMNS, _rows, _vec, clean, low

SETS = Path(__file__).parent / "sets"


def pages_of(q: dict) -> tuple[list[str], dict[str, list[dict]], list[str]]:
    """(urls in picked order, chunks per page with their distance, picked chunk keys)."""
    urls = list(dict.fromkeys(x.split("#")[0] for x in q["picked"]))
    near: dict[str, dict] = {}
    for text in (q["question"], *q["concepts"]):
        for r in _rows(f"select {POINTER_COLUMNS}, embedding <=> %(v)s::vector as d from chunks "
                       "where url = any(%(u)s)", {"v": _vec(text), "u": urls}):
            old = near.get(r["chunk_key"])
            near[r["chunk_key"]] = r if old is None or r["score"] < old["score"] else old
    chunks = {u: sorted((r for r in near.values() if r["url"] == u), key=lambda r: r["score"])
              for u in urls}
    picked = []
    for x in q["picked"]:
        url, _, anchor = x.partition("#")
        hit = next((r for r in chunks[url] if r["anchor"] == anchor
                    and r["chunk_key"] not in picked), None)
        if hit:
            picked.append(hit["chunk_key"])
    return urls, chunks, picked


def _same(r: dict) -> str:
    """Alias pages repeat each other word for word; the links and version differ."""
    return "".join(clean(r["content"]).split())[:400]


def fill(rows, limit: int, seen: set[str], tidy: bool):
    """Take chunks in order while they fit; tidy: no links, no repeated passages."""
    size, out = 0, []
    for r in rows:
        n = len(clean(r["content"]) if tidy else r["content"])
        if (tidy and _same(r) in seen) or (out and size + n > limit):
            continue
        seen.add(_same(r))
        size += n
        out.append(r)
    return out


def per_page(q, pages: int, limit: int, tidy: bool = False):
    """Every page gets the same room: its picked chunk, then its closest ones."""
    urls, chunks, picked = pages_of(q)
    out, seen, used = [], set(), 0
    for u in urls:
        rows = sorted(chunks[u], key=lambda r: (r["chunk_key"] not in picked, r["score"]))
        got = fill(rows, limit, seen, tidy)
        used += bool(got)
        out += got
        if used == pages:
            break
    return out


def shared(q, budget: int, tidy: bool = False):
    """The picked chunks, then the closest chunks of all picked pages, one common budget."""
    urls, chunks, picked = pages_of(q)
    pool = [r for u in urls for r in chunks[u]]
    pool.sort(key=lambda r: (r["chunk_key"] not in picked, r["score"]))
    return fill(pool, budget, set(), tidy)


def picked_only(q):
    _, chunks, picked = pages_of(q)
    return [r for rows in chunks.values() for r in rows if r["chunk_key"] in picked]


WAYS = {
    "today top 8": lambda q: retrieve(q["question"], k=8),
    "one ranking top 8": lambda q: low(q["question"])[:8],
    "picked chunks": picked_only,
    **{f"page {n}x{c}{' tidy' * t}": (lambda q, n=n, c=c, t=t: per_page(q, n, c, t))
       for t in (False, True)
       for n, c in ((6, 3000), (6, 4500), (6, 7000), (10, 3000), (4, 7000), (10, 4500))},
    **{f"shared {b}{' tidy' * t}": (lambda q, b=b, t=t: shared(q, b, t))
       for t in (False, True) for b in (12000, 18000, 24000, 32000)},
}


def main() -> None:
    questions = [json.loads(x) for x in (SETS / "picked.jsonl").open()]
    gold: dict[str, list[set[str]]] = {}
    for g in map(json.loads, (SETS / "gold.jsonl").open()):
        if g["gold"]:  # a fact no passage states cannot be found: left out
            gold.setdefault(g["id"], []).append(set(g["gold"]))
    print(f"\n{'context':<20}{'steps':<8}{'gap':<8}{'chars':<8}chunks")
    for name, way in WAYS.items():
        score, size, count = {"steps": [], "gap": []}, [], []
        for q in questions:
            if q["id"] not in gold:
                continue
            context = way(q)
            keys = {r["chunk_key"][:12] for r in context}
            score[q["set"]].append(mean(bool(keys & g) for g in gold[q["id"]]))
            tidy = name.endswith("tidy")
            size.append(sum(len(clean(r["content"]) if tidy else r["content"])
                            for r in context))
            count.append(len(context))
        print(f"{name:<20}{mean(score['steps']):<8.3f}{mean(score['gap']):<8.3f}"
              f"{mean(size):<8.0f}{mean(count):.1f}", flush=True)


if __name__ == "__main__":
    main()
