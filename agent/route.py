"""Answer a question: find and read the right pages, look again only for what is missing.

  gather  name the concept, search, pick pages, read them (agent/gather.py)
  answer  the model answers from that, or lists what is not there (`missing`,
          see COVERAGE_SYSTEM in agent/grounded.py) - one call for both
  again   the same gathering for each missing part, then the final answer

So the work follows from what was found, not from how the question is worded, and
a question that is covered costs three LLM calls, two of them short. An answer
without any citation also gets the second look instead of shipping unsourced.

`progress` (optional) is a sink for short human-readable trace lines
("🔍 searched …", "✍️ writing the answer"); the web UI streams them in grey
while the answer is being assembled. It defaults to None (no-op) so scripts
and tests are unaffected.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from agent.schemas import Answer

MAX_MISSING = 3  # parts looked up in the second round


def look_again(question: str, missing: list[str], provider=None, client=None) -> list[dict]:
    """Gather for each missing part, in parallel. The question gives the context:
    a missing part is a fragment ("learning rate as a tensor")."""
    from agent.gather import gather

    parts = [f"{m} ({question})" for m in missing[:MAX_MISSING]] or [question]
    with ThreadPoolExecutor(len(parts)) as pool:
        found = pool.map(lambda p: gather(p, provider=provider, client=client, budget=9000), parts)
        return [section for sections in found for section in sections]


def merge(first: list[dict], more: list[dict]) -> list[dict]:
    """First round, then what the second adds; a page may appear in both with other passages."""
    texts = {s["content"] for s in first}
    new = {s["content"]: s for s in more if s["content"] not in texts}
    return first + list(new.values())


def answer_routed(
    question: str,
    provider: str | None = None,
    client=None,
    progress: Callable[[str], None] | None = None,
) -> Answer:
    """Answer from the documentation, with a second look if the first was not enough.

    The guard (app.main / scripts.ask) has already bounced non-English input, so
    the question is English here — no translation step.
    """
    from agent.gather import gather
    from agent.grounded import answer_from_sections
    from agent.tools import ask_source

    def say(line: str) -> None:
        if progress:
            progress(line)

    sections = gather(question, provider=provider, client=client, progress=progress)
    missing: list[str] = []
    if sections:
        say("✍️ writing the answer")
        answer = answer_from_sections(
            question, sections, provider=provider, client=client, check_coverage=True
        )
        if answer.citations and not answer.missing:
            return answer
        missing = answer.missing

    print(f"[route] looking again, missing: {missing or 'sources'}", flush=True)
    say("↻ not everything was covered — looking for the rest")
    sections = merge(sections, look_again(question, missing, provider, client))
    say("✍️ writing the answer")
    answer = answer_from_sections(question, sections, provider=provider, client=client)
    if not answer.citations:  # not in the docs: point to where it may be
        answer = answer.model_copy(
            update={"referrals": answer.referrals + ask_source(question)["referrals"]}
        )
    return answer
