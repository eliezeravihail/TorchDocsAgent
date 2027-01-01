"""Gather and answer; look again only for what the model says is missing."""

import pytest

from agent.route import answer_routed
from agent.schemas import Answer, Citation

SECTION = {"url": "https://docs.pytorch.org/x", "anchor": "", "heading_path": "X", "content": "c"}
CITED = [Citation(url=SECTION["url"])]


@pytest.fixture
def run(monkeypatch):
    """Route one question with scripted answers; returns (answer, gathered, answered from)."""

    def _run(*answers, sections=(SECTION,)):
        gathered, used, replies = [], [], list(answers)

        def gather(question, budget=None, **kw):
            gathered.append(question)
            extra = {**SECTION, "url": f"https://d/{len(gathered)}", "content": question}
            return list(sections) if len(gathered) == 1 else [SECTION, extra]

        def answer(question, secs, check_coverage=False, **kw):
            used.append((secs, check_coverage))
            return replies.pop(0)

        monkeypatch.setattr("agent.gather.gather", gather)
        monkeypatch.setattr("agent.grounded.answer_from_sections", answer)
        return answer_routed("How do I use SGD with momentum?"), gathered, used

    return _run


def test_a_covered_question_is_answered_once(run):
    out, gathered, used = run(Answer(answer_md="first", citations=CITED))
    assert out.answer_md == "first"
    assert len(gathered) == 1 and used == [([SECTION], True)]


def test_each_missing_part_is_looked_up_with_the_question_as_context(run):
    out, gathered, used = run(
        Answer(answer_md="", missing=["weight decay", "b", "c", "d"]),
        Answer(answer_md="full", citations=CITED),
    )
    assert out.answer_md == "full" and len(gathered) == 4  # the first round and 3 parts
    assert any("weight decay" in g and "SGD with momentum" in g for g in gathered[1:])
    sections, check = used[1]
    assert sections[0] == SECTION and sections.count(SECTION) == 1 and not check


def test_an_uncited_answer_gets_a_second_look(run):
    out, gathered, _ = run(Answer(answer_md="trust me"), Answer(answer_md="ok", citations=CITED))
    assert out.answer_md == "ok" and len(gathered) == 2


def test_still_nothing_points_to_the_source_code(run):
    out, _, _ = run(Answer(answer_md="?"), Answer(answer_md="not in the docs"))
    assert any("github.com" in r.url for r in out.referrals)


def test_an_empty_search_goes_to_the_second_look(run):
    out, gathered, used = run(Answer(answer_md="ok", citations=CITED), sections=())
    assert out.answer_md == "ok" and len(gathered) == 2 and len(used) == 1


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
