"""The agentic benchmark's coverage scoring — pure, no LLM, no DB."""

from types import SimpleNamespace

from eval.run_agentic import answer_coverage, kind_means


def _answer(*urls):
    cites = [SimpleNamespace(url=u, anchor="", title="") for u in urls]
    return SimpleNamespace(citations=cites)


def test_full_coverage_when_every_group_is_cited():
    ans = _answer(
        "https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html",
        "https://docs.pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html",
    )
    assert answer_coverage([["crossentropyloss"], ["nllloss"]], ans) == 1.0


def test_partial_coverage_when_one_group_missing():
    ans = _answer("https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html")
    # only 1 of the 2 catalog items was cited → the loop gathered half
    assert answer_coverage([["crossentropyloss"], ["nllloss"]], ans) == 0.5


def test_zero_coverage_when_nothing_matches():
    ans = _answer("https://docs.pytorch.org/tutorials/beginner/basics/intro.html")
    assert answer_coverage([["crossentropyloss"], ["nllloss"]], ans) == 0.0


def test_alternatives_within_a_group_count():
    ans = _answer("https://docs.pytorch.org/docs/stable/amp.html")
    # either "gradscaler" or "amp" satisfies the group; amp.html matches "amp"
    assert answer_coverage([["gradscaler", "amp"]], ans) == 1.0


def test_no_citations_is_zero_not_crash():
    assert answer_coverage([["crossentropyloss"]], _answer()) == 0.0


def test_kind_means_groups_by_kind_and_skips_failures():
    def rec(kind, routed, single, loop, continued):
        return {"kind": kind, "routed_coverage": routed, "single_shot_coverage": single,
                "agentic_coverage": loop, "continued": continued}

    means = kind_means([
        rec("catalog", 1.0, 0.5, 1.0, True),
        rec("catalog", 0.5, 0.5, 0.0, False),
        rec("recipe", 0.0, 1.0, 1.0, False),
        {"id": "n01", "error": "boom"},
    ])
    assert means["catalog"] == {
        "n": 2, "continued": 0.5, "routed": 0.75, "single_shot": 0.5, "agentic": 0.5
    }
    assert means["ALL"]["n"] == 3
