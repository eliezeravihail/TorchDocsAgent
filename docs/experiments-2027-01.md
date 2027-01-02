---
title: "Experiments, January 2027 — finding what the question does not name"
kind: analysis
date: 2027-01-01
---

# Finding what the question does not name

The benchmark was nearly saturated for questions that use the documentation's words. The useful questions do not: the user describes a symptom, or needs something assembled from several pages. This is the record of how the answer flow was changed for those, what was measured, and what did not work. Code and raw results: the `lab/01` … `lab/10` branches.

## The sets

| set | n | what it asks |
|---|---|---|
| `eval/gap_dev.jsonl` | 80 | the answer is in the docs, in other words than the question's |
| `eval/steps_dev.jsonl` | 40 | the answer is spread over pages; each question lists its 2–7 needed facts |
| `eval/absent_dev.jsonl` | 25 | near-topic questions the docs do not answer |
| `questions_v0`, `questions_v1` | 13, 100 | regressions: the questions earlier designs were built on |
| `questions_v2`, `agentic_v2` | 100, 75 | held out: run once, on the final design |

The development sets were written by a model from the documentation's sources and read through once; no API names in the `gap` questions. Every experiment ran on a private copy of the same index, which was not changed.

## What was tried

**Finding the page** — share of expected pages in the top 8:

| search | v1 | gap | steps |
|---|---|---|---|
| before (per-kind pools, interleaved) | 0.85 | 0.38 | 0.57 |
| one ranking for all kinds, BM25 at half weight | 0.94 | 0.44 | 0.69 |
| … reordered by a cross-encoder (MiniLM, ettin 17M / 32M) | 0.81–0.92 | – | – |
| … plus queries that name the concept | 0.92 | 0.85 | 0.76 |
| … plus picking from 30 pages | **0.99** | **0.93** | **0.93** |
| concept and picking on the unchanged per-kind search | 0.99 | 0.88 | – |

- Naming the concept is what closes the vocabulary gap. Picking is what orders the result.
- With both in place the search underneath hardly matters: dense only, SQL keywords, BM25, per-kind pools and one ranking are within the run-to-run noise (±0.03). The per-kind search stays, with its history of fixes; the 13 questions it was built for score 1.00.
- Cross-encoders made the order worse, as in the July ablation.
- Both calls are as good without hidden reasoning, and about ten times faster.

**Reading the page.** A reader marked which passages state each needed fact, so contexts could be scored without an LLM — share of needed facts stated in what the model is given:

| context | steps | gap | characters |
|---|---|---|---|
| before | 0.18 | 0.18 | 9,300 |
| one ranking, top 8 | 0.22 | 0.30 | 9,100 |
| the picked chunks | 0.39 | 0.73 | 11,200 |
| same room for each page (6 × 4,500) | 0.58 | 0.84 | 22,800 |
| one budget shared by all picked pages | 0.65 | 0.89 | 23,900 |
| … without link targets and repeats | **0.71** | 0.86 | 23,800 |
| … 60,000 characters | 0.81 | 0.87 | 57,900 |

The page was found but the passage was not in the context: page-level recall had hidden this. (The reader's marks are strict and cover 8 passages per fact, so the numbers compare contexts; they are not absolute.)

**The whole answer** — share of needed facts in the answer, graded by a model of another family:

| flow | answering model | steps | gap | seconds (median) |
|---|---|---|---|---|
| before (regex router) | deepseek-v4.1-flash | 0.46 | 0.42 | 4.2 |
| one search, then the loop if something is missing | deepseek-v4.1-flash | 0.72 | 0.88 | 7.8 |
| planned searches with a review after each, 2 rounds | deepseek-v4.1-flash | 0.88 | 0.92 | 34.9 |
| concept + pick, chunks only | deepseek-v4.1-flash | 0.70 | 0.84 | 4.6 |
| one search, today's context | particle-1, free, no reasoning | 0.39 | – | – |
| concept + pick + read (one round) | particle-1, free, no reasoning | **0.89** | – | – |
| the shipped flow (with the second look) | particle-1, free, no reasoning | – | **0.86** | – |

The paid credit ran out midway, so the last three rows use a free model, the same for all three. Its queueing makes the timing meaningless; the flow's latency with the app's model still has to be measured.

The 25 questions without an answer in the docs: every flow said so for all of them, except the single search, which invented 2 answers in one of its two runs.

## The held-out check

Run once, after the design was final:

| set | n | search alone | the new flow | better / worse |
|---|---|---|---|---|
| `questions_v2` | 100 | 0.79 | **0.97** | 18 / 0 |
| `agentic_v2` (several pages needed) | 75 | 0.59 | **0.85** | 36 / 2 |

Share of the expected pages; both sign tests give p < 0.0001. Search alone returns 8 chunks, the new flow read 4.7 and 6.5 pages on average.

## What is left

- **The second look is unproven.** It ran for few questions, and on the 26 compared there was no difference (4 better, 5 worse). It stays because it is the only way out when the first round finds nothing, and it costs nothing otherwise.
- **Long contexts still help a little** (0.71 → 0.81 of the facts at 60,000 characters) at 2.5 times the input tokens.
- **Answers vary between runs** of the same question, mostly in lists: the fact is in the context and the model leaves it out.
