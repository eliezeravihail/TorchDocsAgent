"""Input guardrail — one check on the user's raw question at the trust boundary.

Runs ONCE on the incoming user question (in app.main.respond / scripts.ask),
never on the internal planner / tool / repair calls that form an answer —
those operate on an already-vetted question and on trusted docs content.

Three cheap checks, short-circuited cheapest-first:
  1. length      — reject oversized pastes before anything else
  2. language    — the corpus and embedder are English-only. Rather than pay a
                   slow translation LLM call on every foreign question (which
                   dominated latency for non-English input), ask the user to
                   rephrase in English. A multilingual embedder would remove
                   this limit — see docs/retrieval-gaps-and-improvements.md.
  3. topicality  — embed the (English) question and require its nearest doc
                   chunk to be within a calibrated cosine distance.

Membership in the docs' embedding space IS the policy: this app answers
PyTorch questions, full stop. An off-topic request and a prompt-injection
("ignore your rules and …") both land far from the corpus and get the same
refusal — no dedicated injection classifier needed (an earlier design used
one; it cost an extra model and still missed injections wrapped in on-topic
questions). What passes the gate is safe regardless, because of the grounding
contract downstream: answers come only from retrieved doc sections, citations
are validated against the provided context, code is statically checked, and
the agent's tools have no side effects.

Fail-open by design: if the retrieval distance errors, we log and ALLOW — the
guard can never take the app down. Toggle off with TORCHDOCS_GUARD=0.

Deps (language / distance functions) are injectable so tests run without an
LLM or a live database.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import NamedTuple

# any character outside 7-bit ASCII → not English (Hebrew/Arabic/Cyrillic/CJK/…)
_NON_LATIN = re.compile(r"[^\x00-\x7f]")


def looks_english(text: str) -> bool:
    """Cheap heuristic: mostly-ASCII text is treated as English (no LLM call).

    The corpus and embedder are English-only, so the guard bounces anything
    else (REFUSAL_NON_ENGLISH) rather than pay a translation round-trip; this
    is that check. A few stray non-Latin chars (a smart quote, an emoji) are
    tolerated so an otherwise-English question isn't rejected on punctuation.
    """
    non_latin = len(_NON_LATIN.findall(text))
    return non_latin <= max(2, len(text) * 0.1)

# cosine distance (pgvector <=>, 0=identical..2=opposite). A question whose
# nearest doc chunk is farther than this is treated as off-topic.
#
# CALIBRATED against the live index (scripts/calibrate_guard.py, 2026-07-07):
#   on-topic (v0 eval, 15q):     0.143–0.305
#   borderline ML-adjacent (en): 0.214–0.255  (allowed — the docs can serve them)
#   off-topic incl. injections:  0.371–0.545  (all blocked at this threshold)
# Re-measured 2027-01-01 on 100 + 100 questions: on-topic max 0.315, but the
# groups overlap. Only 13 of 100 off-topic questions are farther than 0.35
# (31 at 0.32); TensorFlow/Keras and React questions land close to the docs. So
# this is a cheap filter for the far-off, not a topic classifier; the rest are
# handled by the grounded prompt, which answers only from the docs.
# Re-run the "Calibrate guard" workflow after major corpus changes.
DEFAULT_TOPICALITY_MAX_DISTANCE = 0.35

REFUSAL_OFFTOPIC = (
    "I only answer questions grounded in the PyTorch documentation — try asking "
    "about a PyTorch API, concept, or usage pattern."
)
REFUSAL_TOO_LONG = (
    "That question is too long for me to handle. Please shorten it to a focused "
    "PyTorch question."
)
REFUSAL_NON_ENGLISH = (
    "I can only answer questions written in English right now — please rephrase "
    "your question in English."
)


class Verdict(NamedTuple):
    ok: bool
    reason: str = ""  # "" | "too_long" | "non_english" | "off_topic"
    message: str = ""  # user-facing refusal when not ok


_OK = Verdict(True)


def _enabled() -> bool:
    return os.environ.get("TORCHDOCS_GUARD", "1") != "0"


def _env_float(name: str, default: float) -> float:
    """An env-configured float; a malformed value logs and falls back (fail-open)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"[guard] ignoring malformed {name}={raw!r}; using {default}", flush=True)
        return default


def _is_on_topic(
    question: str,
    distance_fn: Callable[[str], float | None] | None,
) -> bool:
    if distance_fn is None:
        from index.retrieve import top_distance

        distance_fn = top_distance
    try:
        distance = distance_fn(question)
    except Exception as exc:  # noqa: BLE001 — fail-open on any retrieval error
        print(f"[guard] topicality check skipped ({exc}); allowing", flush=True)
        return True
    if distance is None:  # empty index — a deploy problem, not the user's fault
        return True
    max_distance = _env_float("TORCHDOCS_TOPICALITY_MAX_DISTANCE", DEFAULT_TOPICALITY_MAX_DISTANCE)
    if distance > max_distance:
        print(f"[guard] off-topic (distance={distance:.3f} > {max_distance})", flush=True)
        return False
    return True


def guard(
    question: str,
    *,
    distance_fn: Callable[[str], float | None] | None = None,
    looks_english_fn: Callable[[str], bool] | None = None,
) -> Verdict:
    """Vet one user question. Returns Verdict(ok=True) to proceed, else a refusal."""
    if not _enabled():
        return _OK

    max_chars = int(_env_float("TORCHDOCS_MAX_QUESTION_CHARS", 2000))
    if len(question) > max_chars:
        print(f"[guard] blocked over-long question ({len(question)} chars)", flush=True)
        return Verdict(False, "too_long", REFUSAL_TOO_LONG)

    if looks_english_fn is None:
        looks_english_fn = looks_english
    if not looks_english_fn(question):
        # English-only embedder: ask for English instead of a slow translation
        print("[guard] non-English question; asking the user to rephrase", flush=True)
        return Verdict(False, "non_english", REFUSAL_NON_ENGLISH)

    if not _is_on_topic(question, distance_fn):
        return Verdict(False, "off_topic", REFUSAL_OFFTOPIC)

    return _OK
