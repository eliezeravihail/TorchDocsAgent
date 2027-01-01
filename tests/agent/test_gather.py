"""Name the concept, search, pick, read - and every step works without the one before."""

import json

from agent import gather as g
from agent.llm import GenerationError


def page(name, key=None, kind="guide"):
    url = f"https://docs.pytorch.org/docs/stable/{name}.html"
    return {"chunk_key": key or name, "url": url, "anchor": "", "page_title": name,
            "heading_path": name, "kind": kind, "content": f"about {name}"}


def script(monkeypatch, concept, pick):
    """Replies of the two helper calls; an exception instance is raised."""
    prompts = {}

    def fake(prompt, system, quick=False, **kw):
        assert quick  # helper calls never pay for hidden reasoning
        name, reply = ("concept", concept) if system is g.CONCEPT_SYSTEM else ("pick", pick)
        prompts[name] = prompt
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr("agent.llm._raw_completion", fake)
    return prompts


def run(pages_by_query, question="my loss becomes nan in half precision"):
    asked, read = [], []

    def retrieve(query, k):
        asked.append(query)
        return pages_by_query.get(query, [])

    def read_fn(picked, queries, budget):
        read.extend(p["page_title"] for p in picked)
        return [{"url": p["url"], "content": p["content"]} for p in picked]

    sections = g.gather(question, retrieve_fn=retrieve, read_fn=read_fn)
    return sections, asked, read


Q = "my loss becomes nan in half precision"


def test_the_concept_is_searched_next_to_the_question(monkeypatch):
    prompts = script(monkeypatch, ["gradient underflow", "loss scaling"], [1, 0])
    _, asked, read = run({Q: [page("nan")], "loss scaling": [page("amp")]})
    assert sorted(asked) == sorted([Q, "gradient underflow", "loss scaling"])
    assert read == ["amp", "nan"] or read == ["nan", "amp"]
    assert "about amp" in prompts["pick"]  # picked by the text of the page


def test_only_the_picked_pages_are_read_in_the_picked_order(monkeypatch):
    script(monkeypatch, [], "Here: [2, 0, 2, 99]")
    _, _, read = run({Q: [page("a"), page("b"), page("c")]})
    assert read == ["c", "a"]


def test_helper_calls_may_fail(monkeypatch):
    script(monkeypatch, GenerationError("down"), GenerationError("down"))
    _, asked, read = run({Q: [page("a"), page("b")]})
    assert asked == [Q] and read == ["a", "b"]


def test_replies_as_objects_or_nonsense(monkeypatch):
    script(monkeypatch, [{"query": "x"}, {"q": 1}, 7, " y "], "no list at all")
    _, asked, read = run({Q: [page("a")]})
    assert sorted(asked) == sorted([Q, "x", "y"]) and read == ["a"]


def test_a_page_counts_once_however_many_chunks_match(monkeypatch):
    script(monkeypatch, [], [])
    _, _, read = run({Q: [page("a", "a1"), page("a", "a2"), page("b")]})
    assert read == ["a", "b"]


def test_a_symbol_the_user_typed_is_always_read(monkeypatch):
    script(monkeypatch, [], [0])
    q = "What does torch.nn.Linear do?"
    exact = page("generated/torch.nn.Linear", kind="api")
    _, _, read = run({q: [page("tutorial"), exact]}, q)
    assert read == ["generated/torch.nn.Linear", "tutorial"]


def test_nothing_found(monkeypatch):
    script(monkeypatch, [], [])
    assert run({})[0] == []
