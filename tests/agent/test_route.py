"""One search first; the agent loop only when the model says something is missing."""

import pytest

from agent.route import answer_routed
from agent.schemas import Answer, Citation

SECTION = {"url": "https://docs.pytorch.org/x", "anchor": "", "heading_path": "X", "content": "c"}
CITED = [Citation(url=SECTION["url"])]


@pytest.fixture
def run(monkeypatch):
    """Route one question with a scripted first answer; returns (answer, loop kwargs)."""

    def _run(first: Answer, sections=(SECTION,)):
        loop_calls = []
        monkeypatch.setattr(
            "agent.grounded.gather_sections", lambda q, progress=None: list(sections)
        )
        monkeypatch.setattr("agent.grounded.answer_from_sections", lambda *a, **kw: first)
        monkeypatch.setattr(
            "agent.loop.answer_agentic",
            lambda q, **kw: loop_calls.append(kw) or Answer(answer_md="loop"),
        )
        return answer_routed("How do I use SGD with momentum?"), loop_calls

    return _run


def test_a_covered_question_costs_one_answer(run):
    out, loop_calls = run(Answer(answer_md="first", citations=CITED))
    assert out.answer_md == "first" and loop_calls == []


def test_missing_parts_continue_in_the_loop_with_what_was_found(run):
    out, loop_calls = run(Answer(answer_md="", missing=["adamw weight decay"]))
    assert out.answer_md == "loop"
    assert loop_calls[0]["sections"] == [SECTION]
    assert loop_calls[0]["missing"] == ["adamw weight decay"]


def test_an_uncited_answer_does_not_ship(run):
    out, _ = run(Answer(answer_md="trust me"))
    assert out.answer_md == "loop"


def test_an_empty_search_goes_straight_to_the_loop(run):
    out, loop_calls = run(Answer(answer_md="unused"), sections=())
    assert out.answer_md == "loop" and len(loop_calls) == 1


def test_the_first_answer_may_report_missing_but_the_last_may_not(monkeypatch):
    from agent import grounded

    seen = []

    def fake(user, system, provider=None, client=None):
        seen.append(system)
        return Answer(answer_md="a", missing=["more"], citations=CITED)

    monkeypatch.setattr(grounded, "answer_question", fake)
    assert grounded.answer_from_sections("q", [SECTION], check_coverage=True).missing == ["more"]
    assert grounded.answer_from_sections("q", [SECTION]).missing == []
    assert grounded.COVERAGE_SYSTEM in seen[0] and grounded.COVERAGE_SYSTEM not in seen[1]


def test_the_loop_searches_the_missing_parts_before_planning(monkeypatch):
    from agent import loop

    queries = []

    def fake_search(q, library=None, kind=None, k=8):
        queries.append(q)
        found = {"url": f"https://d/{q}", "anchor": "", "heading_path": q}
        return {"query": q, "sections": [found], "titles": [q]}

    monkeypatch.setattr("agent.tools.search_docs", fake_search)
    monkeypatch.setattr(loop, "_plan", lambda *a: {"action": "answer"})
    got = {}
    monkeypatch.setattr(
        "agent.grounded.answer_from_sections",
        lambda q, s, **kw: got.update(sections=s) or Answer(answer_md="ok"),
    )
    loop.answer_agentic("q", sections=[SECTION], missing=["a", "b", "c", "d"])
    assert queries == ["a", "b", "c"]  # not the raw question again, and capped
    assert got["sections"][0] == SECTION and len(got["sections"]) == 4
