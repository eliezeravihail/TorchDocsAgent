"""The agent designs under test: name -> (search function or None, question -> Answer)."""

from __future__ import annotations

from lab.agents import pmap
from lab.variants import _llm_json, low


def best(query: str, k: int) -> list[dict]:
    return low(query)[:k]


# --- designs that exist in the app ------------------------------------------


def today(q):
    from lab.old_route import answer_routed

    return answer_routed(q)


def single(q, k=8):
    from agent.grounded import answer_grounded

    return answer_grounded(q, k=k)


def selfcheck(q):
    from agent.route import answer_routed

    return answer_routed(q)


def loop(q):
    from agent.loop import answer_agentic

    return answer_agentic(q)


# --- a complete answer ------------------------------------------------------

WRITE = (
    "You help people find their way in the documentation of a library. Treat the library as "
    "unknown to you: every statement must come from the numbered context sections. Answer "
    "exactly what was asked, and all of it. The question is often worded differently from "
    "the documentation: connect the two, and say which documented concept applies and why. "
    "When the answer is spread over several sections, combine them: for a how-to, give the "
    "steps in order; for a comparison, the difference that matters; for 'which are there', "
    "name every one the sections show. Keep each point short, with at most one small code "
    "snippet that uses only what the sections show. If the sections do not answer the "
    "question, or only part of it, say plainly what the documentation does not cover and "
    "do not fill the gap yourself. If the user names an option or API that the sections do "
    "not show, say you did not find it. Fill `citations` with the url/anchor/title of every "
    "section you used, copied EXACTLY as given. List the symbols you mention in "
    "symbols_used. Always leave `missing` empty."
)


def write(q: str, sections: list[dict]):
    """Like answer_from_sections, with the instructions above."""
    import agent.grounded as g
    from lab.agents import METER

    if not sections:
        return g.answer_from_sections(q, sections)
    if (m := METER.get()) is not None:
        m["sections"] = list(sections)
    answer = g.answer_question(f"{g.build_context(sections)}\n\n---\n\nQuestion: {q}", system=WRITE)
    return g.validate_citations(answer, sections)


def single_write(q, k=8):
    return write(q, best(q, k))


# --- plan, search, check ----------------------------------------------------

PLAN = (
    "You plan a search in the documentation of a machine-learning library you have never "
    "seen. Break the user's question into the separate things one must know to answer it "
    "fully: 1 for a simple question, up to 5 for a complex one. The user's words may differ "
    "from the documentation's: work out the underlying concept. General machine-learning and "
    "programming vocabulary is fine; do not write names of classes, functions or arguments "
    "the user did not mention. Reply with ONLY a json list of objects: "
    '{"need": "<what must be known, one short sentence>", "queries": ["<2 short English '
    'search queries: the usual technical term, and the behaviour the docs would describe>"]}'
)
REVIEW = (
    "You check what a documentation search found. You get a question, the things needed to "
    "answer it, and numbered sections. Judge only by the text shown, not by what you know. "
    "Reply with ONLY a json object: "
    '{"sections": [<numbers of the sections that help answer, most useful first, at most '
    '12>], "missing": [{"need": "<needed thing no section covers, including one you only now '
    'see is needed>", "queries": ["<2 short new English queries; use names and terms that '
    'appear in the sections>"]}]}. '
    "For a question about which options exist, prefer sections that list many of them, and "
    "ask for the ones named but not described. Leave `missing` empty when everything needed "
    "is there."
)


def _snippets(sections: list[dict], size: int) -> str:
    return "\n\n".join(f"[{i}] {s['page_title']} | {s['heading_path']}\n"
                       f"{' '.join(s['content'][:size].split())}" for i, s in enumerate(sections))


def _queries(items) -> list[str]:
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            out += [str(x) for x in (it.get("queries") or [])[:2]]
    return out


def gather(queries: list[str], per: int = 12) -> list[list[dict]]:
    return pmap(lambda x: low(x)[:per], queries)


def take_turns(lists: list[list[dict]], n: int) -> list[dict]:
    """Best of every query first, so no part of the question is crowded out."""
    out, seen = [], set()
    for i in range(max(map(len, lists), default=0)):
        for ranking in lists:
            if i < len(ranking) and ranking[i]["chunk_key"] not in seen:
                seen.add(ranking[i]["chunk_key"])
                out.append(ranking[i])
    return out[:n]


def plan(q: str) -> list[dict]:
    got = _llm_json(q, PLAN)
    return [x for x in got if isinstance(x, dict)][:5] if isinstance(got, list) else []


def plan_once(q):
    """Plan, search everything in parallel, answer. Two LLM calls."""
    lists = gather([q, *_queries(plan(q))])
    return write(q, take_turns(lists, 14))


def rounds(q, max_rounds: int = 3, show: int = 40, size: int = 450, keep: int = 12,
           wide: bool = False):
    """Plan -> search in parallel -> review (pick what helps, name what is missing) ->
    search only for the missing -> ... -> answer from what was picked."""
    needs = plan(q)
    kept: list[dict] = []
    queries, tried = [q, *_queries(needs)], set()
    for _ in range(max_rounds):
        queries = [x for x in dict.fromkeys(queries) if x not in tried]
        if not queries:
            break
        tried.update(queries)
        pool = list({p["chunk_key"]: p for p in
                     kept + take_turns(gather(queries), show)}.values())
        wanted = "\n".join(f"- {n.get('need', '')}" for n in needs) or f"- {q}"
        got = _llm_json(f"Question: {q}\n\nNeeded:\n{wanted}\n\nSections:\n"
                        f"{_snippets(pool, size)}", REVIEW)
        if not isinstance(got, dict):
            kept = kept or pool[:keep]
            break
        picks = [i for i in got.get("sections") or [] if isinstance(i, int) and 0 <= i < len(pool)]
        kept = [pool[i] for i in dict.fromkeys(picks)][:keep] or kept or pool[:8]
        missing = [m for m in got.get("missing") or [] if isinstance(m, dict)]
        needs += missing
        queries = _queries(missing)
    return write(q, widen(kept) if wide else kept)


def widen(sections: list[dict], top: int = 6, limit: int = 5000) -> list[dict]:
    from lab.variants import POINTER_COLUMNS, _rows

    out = []
    for i, s in enumerate(sections):
        if i < top:
            rows = _rows(f"select {POINTER_COLUMNS}, id from chunks where url = %(u)s "
                         "order by id", {"u": s["url"]})
            at = next((j for j, r in enumerate(rows) if r["chunk_key"] == s["chunk_key"]), 0)
            lo = hi = at
            size = len(rows[at]["content"]) if rows else 0
            while rows and (lo > 0 or hi < len(rows) - 1):
                nxt = hi + 1 if hi < len(rows) - 1 else lo - 1
                size += len(rows[nxt]["content"])
                if size > limit:
                    break
                lo, hi = min(lo, nxt), max(hi, nxt)
            if rows:
                text = "\n\n".join(r["content"] for r in rows[lo:hi + 1])
                s = {**s, "content": text, "full_page": True}
        out.append(s)
    return out


DESIGNS = {
    "today": (None, today),
    "single_old": (None, single),
    "single": (best, single),
    "selfcheck": (best, selfcheck),
    "loop": (best, loop),
    "write8": (best, single_write),
    "write14": (best, lambda q: single_write(q, k=14)),
    "plan_once": (best, plan_once),
    "rounds1": (best, lambda q: rounds(q, max_rounds=1)),
    "rounds2": (best, lambda q: rounds(q, max_rounds=2)),
    "rounds3": (best, rounds),
    "rounds2_wide": (best, lambda q: rounds(q, max_rounds=2, wide=True)),
}
