"""The search variants under test. Each is a function (question, k) -> pointers.

All of them read the same index. They differ in how candidates are found
(channels), ordered (fusion, reranking) and picked for the k places (selection).
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, lru_cache

from index.retrieve import (
    HNSW_EF_SEARCH,
    KINDS,
    POINTER_COLUMNS,
    extract_symbol,
    is_exact_api,
    retrieve,
)

KEYS = [c.strip() for c in POINTER_COLUMNS.split(",")]


@lru_cache(4096)
def _vec(text: str) -> str:
    from index.embed import embed_query

    return str(embed_query(text))


def _rows(sql: str, params: dict) -> list[dict]:
    from index.db import get_pool

    with get_pool().connection() as conn:
        conn.execute(f"set hnsw.ef_search = {HNSW_EF_SEARCH}")
        return [dict(zip([*KEYS, "score"], r, strict=True))
                for r in conn.execute(sql, params).fetchall()]


def dense(query: str, n: int, kind: str | None = None) -> list[dict]:
    where = "where kind = %(kind)s" if kind else ""
    return _rows(f"select {POINTER_COLUMNS}, embedding <=> %(v)s::vector as d from chunks {where} "
                 "order by d limit %(n)s", {"v": _vec(query), "n": n, "kind": kind})


def keyword(query: str, n: int, kind: str | None = None, any_word: bool = True) -> list[dict]:
    """Full-text search. any_word: rank by the words that match, not require all."""
    where = "and kind = %(kind)s" if kind else ""
    ts = "plainto_tsquery('english', %(q)s)"
    if any_word:
        ts = f"to_tsquery('simple', replace({ts}::text, '&', '|'))"
    return _rows(f"select {POINTER_COLUMNS}, ts_rank_cd(tsv, t, 1) as s from chunks, {ts} t "
                 f"where tsv @@ t {where} order by s desc limit %(n)s",
                 {"q": query, "n": n, "kind": kind})


@cache
def _bm25():
    """BM25 over the index's own tsvectors (word rarity counts, unlike ts_rank)."""
    import math
    from collections import defaultdict

    from index.db import get_pool

    with get_pool().connection() as conn:
        rows = conn.execute("select chunk_key, tsv::text from chunks").fetchall()
    postings, length = defaultdict(list), {}
    for key, tsv in rows:
        total = 0
        for word, places in re.findall(r"'((?:[^']|'')*)':([\dA-D,]+)", tsv):
            tf = places.count(",") + 1
            total += tf
            postings[word].append((key, tf))
        length[key] = total
    avg = sum(length.values()) / len(length)
    idf = {w: math.log(1 + (len(length) - len(p) + .5) / (len(p) + .5))
           for w, p in postings.items()}
    return postings, length, avg, idf


def bm25(query: str, n: int, kind: str | None = None) -> list[dict]:
    from collections import defaultdict

    from index.db import get_pool

    postings, length, avg, idf = _bm25()
    with get_pool().connection() as conn:
        words = conn.execute("select tsvector_to_array(to_tsvector('english', %s))",
                             (query,)).fetchone()[0]
    scores = defaultdict(float)
    for w in words:
        for key, tf in postings.get(w, ()):
            scores[key] += idf[w] * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length[key] / avg))
    top = sorted(scores, key=scores.get, reverse=True)[:n * (4 if kind else 1)]
    found = {p["chunk_key"]: p for p in _rows(
        f"select {POINTER_COLUMNS}, 0 from chunks where chunk_key = any(%(k)s)", {"k": top})}
    return [found[k] for k in top if not kind or found[k]["kind"] == kind][:n]


_LINK = re.compile(r"\[((?:[^\[\]\\]|\\.)*)\]\((?:[^()\n]|\([^()\n]*\))*\)")


@lru_cache(20000)
def clean(text: str) -> str:
    """The text without link targets: a signature in the reference is mostly
    "(https://docs.python.org/3/...)", which costs room and says nothing."""
    parts = re.split(r"(```.*?```)", text, flags=re.S)  # leave code alone
    for i in range(0, len(parts), 2):
        for _ in range(3):  # nested: [[int](url)](url)
            parts[i] = _LINK.sub(r"\1", parts[i])
        parts[i] = re.sub(r"\[source\]|\[#\]|(?<=\w)#(?=\s|$)", "", parts[i])
    return "".join(parts)


def fuse(lists: list[list[dict]], weights: list[float] | None = None, c: int = 60) -> list[dict]:
    """Weighted reciprocal rank fusion."""
    score, item = {}, {}
    for ranking, w in zip(lists, weights or [1.0] * len(lists), strict=True):
        for rank, p in enumerate(ranking, 1):
            key = p["chunk_key"]
            item[key] = p
            score[key] = score.get(key, 0) + w / (c + rank)
    return [item[key] for key in sorted(score, key=score.get, reverse=True)]


def dedup(ranked: list[dict], per_page: int = 1) -> list[dict]:
    """At most per_page chunks of a page; the rest go to the end of the list."""
    count, keep, rest = {}, [], []
    for p in ranked:
        count[p["url"]] = count.get(p["url"], 0) + 1
        (keep if count[p["url"]] <= per_page else rest).append(p)
    return keep + rest


def pin_symbol(question: str, ranked: list[dict]) -> list[dict]:
    """An exact symbol in the question puts its reference page first (as today)."""
    if not (symbol := extract_symbol(question)):
        return ranked
    found = [p for p in retrieve(question, k=20) if is_exact_api(p, symbol)][:1]
    keys = {p["chunk_key"] for p in found}
    return found + [p for p in ranked if p["chunk_key"] not in keys]


def interleave(pools: list[list[dict]]) -> list[dict]:
    out, seen = [], set()
    for i in range(max(map(len, pools), default=0)):
        for pool in pools:
            if i < len(pool) and pool[i]["chunk_key"] not in seen:
                seen.add(pool[i]["chunk_key"])
                out.append(pool[i])
    return out


def by_kind(question: str, words, n: int = 20, per_page: int = 1) -> list[dict]:
    """Today's design (a pool per kind, in turns) with another keyword channel."""
    pools = []
    for kind in KINDS:
        d = dense(question, n, kind)
        pools.append((d[0]["score"] if d else 9, dedup(fuse([d, words(question, n, kind)]),
                                                       per_page)))
    return interleave([p for _, p in sorted(pools, key=lambda x: x[0])])


def one_pool(question: str, words, n: int = 50, w: float = 1.0) -> list[dict]:
    """All kinds compete in one ranking."""
    return dedup(fuse([dense(question, n), words(question, n)], [1.0, w]))


# --- reranking: a small model reads question and text together ---------------


@cache
def _cross(model: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model, device="cpu", max_length=512)


def rerank(question: str, cands: list[dict], model: str, prior: float = 0.0) -> list[dict]:
    texts = [f"{p['page_title']} | {p['heading_path']}\n{p['content'][:1500]}" for p in cands]
    scores = _cross(model).predict([(question, t) for t in texts], show_progress_bar=False)
    order = sorted(range(len(cands)), key=lambda i: -float(scores[i]))
    ranked = [cands[i] for i in order]
    # prior > 0 mixes in the order before reranking, so one bad score can't sink a page
    return fuse([ranked, cands], [1.0, prior]) if prior else ranked


def candidates(question: str, n: int = 30) -> list[dict]:
    """The best search so far, as a longer list: one chunk per page."""
    return low(question)[:n]


def low(question: str) -> list[dict]:
    """Winner of 01-search-channels: one ranking, keywords at half weight."""
    return one_pool(question, bm25, w=0.5)


# --- a cheap LLM -------------------------------------------------------------


THINK: ContextVar[bool] = ContextVar("think", default=True)


@cache
def _allow_no_thinking() -> None:
    """Small helper calls can switch the model's hidden reasoning off: much faster."""
    import agent.llm as llm

    plain = llm._price_cap

    def with_reasoning(client):
        # a ceiling on the reply: without it the host reserves credit for the longest
        # possible answer of every running call, and parallel runs hit "402"
        extra = {**plain(client), "max_tokens": 6000 if THINK.get() else 2000}
        if THINK.get():
            return extra
        return {"extra_body": {**extra.get("extra_body", {}), "reasoning": {"enabled": False}},
                "max_tokens": extra["max_tokens"]}

    llm._price_cap = with_reasoning


@contextmanager
def thinking(on: bool):
    _allow_no_thinking()
    token = THINK.set(on)
    try:
        yield
    finally:
        THINK.reset(token)


def _llm_json(prompt: str, system: str, think: bool = True):
    from agent.llm import _raw_completion

    try:
        with thinking(think):
            raw = _raw_completion(prompt, system=system)
    except Exception:  # noqa: BLE001 - some models refuse to run without reasoning
        if think:
            raise
        raw = _raw_completion(prompt, system=system)
    found = re.search(r"[\[{].*[\]}]", raw, re.S)
    try:
        return json.loads(found.group(0)) if found else None
    except json.JSONDecodeError:
        return None


# The model must not use what it already knows about PyTorch: a real deployment has
# documentation the model never saw. So it only sees the question and what the
# first search returned, and may name only things that appear there.
REWRITE = (
    "You improve a documentation search. You get a question and the headings the first "
    "search returned. Treat the product as unknown to you: do not name an API, class or "
    "function unless it appears in the question or the headings. Reply with ONLY a json "
    "list of 3 short English search queries: the question's core need in a few plain "
    "words, the same need in other words (synonyms), and one that uses the vocabulary of "
    "the most relevant headings."
)


@lru_cache(4096)
def _queries(question: str, headings: str) -> tuple[str, ...]:
    got = _llm_json(f"Question: {question}\n\nHeadings:\n{headings}", REWRITE)
    return tuple(str(q) for q in got[:3]) if isinstance(got, list) else ()


CONCEPT = (
    "You help search the documentation of a machine-learning library you have never seen. "
    "The user describes a symptom, a goal or a situation in their own words; the "
    "documentation describes the underlying concept in technical terms. Work out what they "
    "are really asking about. You may use general machine-learning and programming "
    "vocabulary, but do not write names of classes, functions or arguments. Reply with "
    "ONLY a json list of 3 short English search queries: the underlying concept in the usual "
    "technical terms, the solution or behaviour the documentation would describe, and one "
    "sentence as the documentation itself might put it."
)


@lru_cache(4096)
def _concepts(question: str, think: bool = True) -> tuple[str, ...]:
    got = _llm_json(question, CONCEPT, think)
    texts = [x.get("query") if isinstance(x, dict) else x for x in got or []
             ] if isinstance(got, list) else []
    return tuple(str(x) for x in texts[:3] if x)


def concept_query(question: str, base, n: int = 20, think: bool = True) -> list[dict]:
    """Search for the concept behind the question, next to its own words."""
    lists = [base(q)[:n] for q in (question, *_concepts(question, think))]
    return dedup(fuse(lists))


def multi_query(question: str, base, n: int = 20) -> list[dict]:
    first = base(question)[:n]
    headings = "\n".join(p["heading_path"] or p["page_title"] for p in first[:12])
    lists = [first] + [base(q)[:n] for q in _queries(question, headings)]
    return dedup(fuse(lists, [1.5] + [1.0] * (len(lists) - 1)))


PICK = (
    "You choose documentation pages by what their text says, not by what you know. Given "
    "a question and numbered pages, reply with ONLY "
    "a json list of the numbers of the pages that help answer it, the most useful first, "
    "at most 8."
)


def llm_pick(question: str, cands: list[dict], think: bool = True,
             size: int = 300) -> list[dict]:
    menu = "\n".join(f"{i}. {p['page_title']} | {p['heading_path']} | "
                     f"{' '.join(p['content'][:size].split())}" for i, p in enumerate(cands))
    got = _llm_json(f"Question: {question}\n\nPages:\n{menu}", PICK, think) or []
    first = [cands[i] for i in dict.fromkeys(got) if isinstance(i, int) and 0 <= i < len(cands)]
    keys = {p["chunk_key"] for p in first}
    return first + [p for p in cands if p["chunk_key"] not in keys]


def winner(question: str, base, n: int = 30, ded: bool = True, own: bool = True) -> list[dict]:
    queries = (([question] if own else []) + list(_concepts(question, False))) or [question]
    ranked = fuse([base(q)[:20] for q in queries])
    return llm_pick(question, (dedup(ranked) if ded else ranked)[:n], think=False, size=600)


def _and(q, n, kind=None):
    return keyword(q, n, kind, any_word=False)


MINILM = "cross-encoder/ms-marco-MiniLM-L6-v2"
ETTIN17 = "cross-encoder/ettin-reranker-17m-v1"
ETTIN32 = "cross-encoder/ettin-reranker-32m-v1"


def _v(ranker):
    return lambda q, k: pin_symbol(q, ranker(q))[:k]


SEARCH = {
    "base": lambda q, k: retrieve(q, k=k),
    "base_k12": lambda q, k: retrieve(q, k=12),
    # ceilings: is the page anywhere in a long list? (a miss = the search never saw it)
    "base_top50": lambda q, k: retrieve(q, k=50, pool=50),
    "bm25_top50": lambda q, k: by_kind(q, bm25, n=50)[:50],
    # one change at a time on today's design
    "dedup": _v(lambda q: by_kind(q, _and)),
    "dedup2": _v(lambda q: by_kind(q, _and, per_page=2)),
    "dense_only": _v(lambda q: dedup(dense(q, 50))),
    "anyword": _v(lambda q: by_kind(q, keyword)),
    "bm25": _v(lambda q: by_kind(q, bm25)),
    "onepool_bm25": _v(lambda q: one_pool(q, bm25)),
    "onepool_bm25_low": _v(lambda q: one_pool(q, bm25, w=0.5)),
    "low_w25": _v(lambda q: one_pool(q, bm25, w=0.25)),
    "low_w75": _v(lambda q: one_pool(q, bm25, w=0.75)),
    # reranking
    "minilm": _v(lambda q: rerank(q, candidates(q), MINILM)),
    "minilm_mix": _v(lambda q: rerank(q, candidates(q), MINILM, prior=1.0)),
    "ettin17": _v(lambda q: rerank(q, candidates(q), ETTIN17)),
    "ettin17_mix": _v(lambda q: rerank(q, candidates(q), ETTIN17, prior=1.0)),
    "ettin32": _v(lambda q: rerank(q, candidates(q), ETTIN32)),
    "ettin32_mix": _v(lambda q: rerank(q, candidates(q), ETTIN32, prior=1.0)),
    # a cheap LLM call before or after the search
    "llm_multi": _v(lambda q: multi_query(q, low)),
    "llm_concept": _v(lambda q: concept_query(q, low)),
    "llm_concept_dense": _v(lambda q: concept_query(q, lambda x: dedup(dense(x, 50)))),
    "llm_concept_pick": _v(lambda q: llm_pick(q, concept_query(q, low)[:30])),
    "llm_concept_pick50": _v(lambda q: llm_pick(q, concept_query(q, low, n=30)[:50])),
    "llm_fast": _v(lambda q: concept_query(q, low, think=False)),
    "llm_fast_pick": _v(lambda q: llm_pick(q, concept_query(q, low, think=False)[:30],
                                           think=False)),
    "llm_slow_fastpick": _v(lambda q: llm_pick(q, concept_query(q, low)[:30], think=False)),
    "llm_fast_pick600": _v(lambda q: llm_pick(q, concept_query(q, low, think=False)[:30],
                                              think=False, size=600)),
    # the same on today's per-kind search, to see if its guarantee still matters
    "llm_fast_perkind": _v(lambda q: concept_query(q, lambda x: by_kind(x, bm25), think=False)),
    # which parts of the winner are needed? (the same calls, one thing removed at a time)
    "win": _v(lambda q: winner(q, low)),
    "win_again": _v(lambda q: winner(q, low)),  # the noise of the model itself
    "win_dense": _v(lambda q: winner(q, lambda x: dedup(dense(x, 50)))),
    "win_sql": _v(lambda q: winner(q, lambda x: one_pool(x, keyword, w=0.5))),
    "win_sql_and": _v(lambda q: winner(q, lambda x: one_pool(x, _and, w=0.5))),
    "win_perkind": _v(lambda q: winner(q, lambda x: retrieve(x, k=20))),
    "win_nodedup": _v(lambda q: winner(q, lambda x: fuse([dense(x, 50), bm25(x, 50)],
                                                         [1, .5]), ded=False)),
    "win_noquestion": _v(lambda q: winner(q, low, own=False)),
    "win_50": _v(lambda q: winner(q, low, n=50)),
    "win_20": _v(lambda q: winner(q, low, n=20)),
    "low_top50": lambda q, k: low(q)[:50],
    "concept_top50": lambda q, k: concept_query(q, low, n=50)[:50],
    "llm_pick": _v(lambda q: llm_pick(q, candidates(q))),
    "llm_multi_pick": _v(
        lambda q: llm_pick(q, multi_query(q, low)[:30])),
}
