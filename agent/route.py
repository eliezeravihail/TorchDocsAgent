"""Answer a question: one search first, more only if the model says it needs them.

Every question gets one retrieval pass. The model then reads the sections and,
in the same call, either answers or lists what they are missing (see
COVERAGE_SYSTEM in agent/grounded.py). Only then does the agent loop take over,
starting from the sections already gathered and searching for the missing parts.

So the cost of a question follows from what the search returned, not from how
the question is worded: a simple one costs a single LLM call. An answer without
any citation also continues to the loop instead of shipping unsourced.

`progress` (optional) is a sink for short human-readable trace lines
("🔍 searched …", "✍️ writing the answer"); the web UI streams them in grey
while the answer is being assembled. It defaults to None (no-op) so scripts
and tests are unaffected.
"""

from __future__ import annotations

from collections.abc import Callable

from agent.schemas import Answer


def answer_routed(
    question: str,
    provider: str | None = None,
    client=None,
    progress: Callable[[str], None] | None = None,
) -> Answer:
    """Answer from one search; continue to the agent loop if that was not enough.

    The guard (app.main / scripts.ask) has already bounced non-English input, so
    the question is English here — no translation step.
    """
    from agent.grounded import answer_from_sections, gather_sections
    from agent.loop import answer_agentic

    sections = gather_sections(question, progress=progress)
    if sections:
        if progress:
            progress("✍️ reading what was found")
        answer = answer_from_sections(
            question, sections, provider=provider, client=client, check_coverage=True
        )
        if answer.citations and not answer.missing:
            return answer
        missing = answer.missing
    else:
        missing = []

    print(f"[route] one search was not enough, missing: {missing or 'sources'}", flush=True)
    if progress:
        progress("↻ not everything was covered — searching more")
    return answer_agentic(
        question, provider=provider, client=client, progress=progress,
        sections=sections, missing=missing,
    )
