"""Find and read the documentation pages that answer a question.

People describe a symptom or a goal in their own words; the documentation names
a concept. One search with the question's words finds the right page for only a
third of such questions. So:

  name   a short LLM call says which concept the question is about, as search queries
  search the question and those queries, each through the usual hybrid search
  pick   a short LLM call chooses the pages that help, from their text
  read   the passages of those pages that are closest to the question

Both calls work without hidden reasoning and take under a second each. They
must not replace the documentation: the first may use general vocabulary but no
API names, the second sees only the text that was found. Every step degrades to
the one before it: no queries means the question alone, no picks means the
order of the search.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

CONCEPT_SYSTEM = (
    "You help search the documentation of a machine-learning library you have never seen. "
    "The user describes a symptom, a goal or a situation in their own words; the "
    "documentation describes the underlying concept in technical terms. Work out what they "
    "are really asking about. You may use general machine-learning and programming "
    "vocabulary, but do not write names of classes, functions or arguments. Reply with "
    "ONLY a json list of 3 short English search queries: the underlying concept in the usual "
    "technical terms, the solution or behaviour the documentation would describe, and one "
    "sentence as the documentation itself might put it."
)
PICK_SYSTEM = (
    "You choose documentation pages by what their text says, not by what you know. Given "
    "a question and numbered pages, reply with ONLY a json list of the numbers of the pages "
    "that help answer it, the most useful first, at most 10."
)
CANDIDATES = 30  # pages shown to the picking call
PICKED = 10
PREVIEW_CHARS = 600  # of each candidate


def _json_list(prompt: str, system: str, provider, client) -> list:
    from agent.llm import GenerationError, _raw_completion

    try:
        raw = _raw_completion(prompt, system=system, provider=provider, client=client, quick=True)
        found = re.search(r"\[.*\]", raw, re.S)
        value = json.loads(found.group(0)) if found else []
    except (GenerationError, json.JSONDecodeError) as exc:
        print(f"[gather] helper call failed ({type(exc).__name__}), skipped", flush=True)
        return []
    return value if isinstance(value, list) else []


def name_concept(question: str, provider=None, client=None) -> list[str]:
    """Up to 3 search queries for the concept behind the question."""
    got = _json_list(question, CONCEPT_SYSTEM, provider, client)
    texts = [x.get("query") if isinstance(x, dict) else x for x in got]
    return [x.strip() for x in texts if isinstance(x, str) and x.strip()][:3]


def search_all(queries: list[str], retrieve_fn=None) -> list[dict]:
    """The best chunk of each page, over all queries (reciprocal rank fusion)."""
    from index.retrieve import rrf_merge

    if retrieve_fn is None:
        from index.retrieve import retrieve as retrieve_fn
    with ThreadPoolExecutor(len(queries)) as pool:
        rankings = list(pool.map(lambda q: retrieve_fn(q, k=20), queries))
    chunks = {p["chunk_key"]: p for ranking in rankings for p in ranking}
    scores = rrf_merge([[p["chunk_key"] for p in ranking] for ranking in rankings])
    pages: dict[str, dict] = {}
    for key in sorted(scores, key=scores.get, reverse=True):
        pages.setdefault(chunks[key]["url"], chunks[key])
    return list(pages.values())


def pick_pages(question: str, pages: list[dict], provider=None, client=None) -> list[dict]:
    """The pages that help, most useful first; the search order if the call fails."""
    from index.retrieve import plain_text

    pages = pages[:CANDIDATES]
    menu = "\n".join(
        f"{i}. {p['page_title']} | {p['heading_path']} | "
        f"{' '.join(plain_text(p['content'])[:PREVIEW_CHARS].split())}"
        for i, p in enumerate(pages)
    )
    got = _json_list(f"Question: {question}\n\nPages:\n{menu}", PICK_SYSTEM, provider, client)
    chosen = [i for i in dict.fromkeys(got) if isinstance(i, int) and 0 <= i < len(pages)]
    return [pages[i] for i in chosen[:PICKED]] or pages[:PICKED]


def gather(
    question: str, provider=None, client=None, retrieve_fn=None, read_fn=None, progress=None,
    budget: int = 24_000,
) -> list[dict]:
    """The sections to answer the question from, `budget` characters in all."""
    from index.retrieve import extract_symbol, is_exact_api

    if read_fn is None:
        from index.retrieve import read_pages as read_fn

    def say(line: str) -> None:
        if progress:
            progress(line)

    say("🔍 searching the documentation")
    queries = [question, *name_concept(question, provider, client)]
    if len(queries) > 1:
        say(f"💡 looking for: {queries[1]}")
    pages = search_all(queries, retrieve_fn)
    if not pages:
        return []
    picked = pick_pages(question, pages, provider, client)
    # a symbol the user typed leads to its reference page, whatever was picked
    if symbol := extract_symbol(question):
        exact = [p for p in pages if is_exact_api(p, symbol)][:1]
        picked = exact + [p for p in picked if p not in exact]
    titles = [p["heading_path"].split(" > ")[-1] or p["page_title"] for p in picked[:4]]
    say(f"📄 reading: {' · '.join(t for t in titles if t)}")
    return read_fn(picked, queries, budget)
