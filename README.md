---
title: TorchDocs Agent
emoji: 🔥
colorFrom: red
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
short_description: Ask PyTorch anything, grounded in the docs with citations
---

<!--
  The block above is Hugging Face Spaces configuration, not documentation.
  Spaces reads this repo's README.md front-matter to set up the live app
  (sdk: gradio, app_file, title, …), so it must be the very first thing in the
  file — nothing can precede it. GitHub has no idea it's config and just
  renders it as a little table at the top of the page. That's the whole story;
  the actual README starts below.
-->

# TorchDocsAgent

> ℹ️ **The table at the very top is not part of the README** — it's the
> [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-config-reference)
> config block (SDK, entrypoint, title). Spaces requires it as the file's first
> lines, so it can't be moved or removed; GitHub just draws it as a table. The
> real content starts here. (Details: [docs/deploy-hf-spaces.md](docs/deploy-hf-spaces.md).)

AI-powered chat agent for PyTorch — ask questions about the library, get code examples, and explore documentation through natural language. This is a personal project and is not official PyTorch team.

## Use it on Hugging Face Spaces

The agent runs as a live web app on Hugging Face Spaces — nothing to install:

**▶️ https://huggingface.co/spaces/eliezeravihail/torchdocs-agent**

Type a question in English and press **Ask** (or Enter):

- Answers are served instantly from content stored in the index. The cited pages are then **revalidated against the live docs** in the background — the check is silent, so a clean answer just stands. If a page actually changed, the index **self-heals** and the answer is **regenerated in place** from the fresh content (with a brief "updating…" note). The check is best-effort: time-bounded, and at most once an hour per page.
- Every answer lists the **exact documentation pages** it used as clickable citations, plus a link to the source license.
- Questions about implementation internals (source code) are **referred out** to GitHub / DeepWiki rather than guessed.

Try: *"How do I use torch.optim.SGD with momentum?"*, *"What LR schedulers are supported?"*, *"How do I build a CNN to classify images?"*

### Deploying your own Space

The repo **is** the Space: the YAML header above configures it, `app.py` is the entrypoint, and `requirements.txt` lists the dependencies. Every push to `main` auto-syncs to the Space via [`.github/workflows/sync-to-hf.yml`](.github/workflows/sync-to-hf.yml). Set these under the Space's **Settings → Variables and secrets**:

| secret | purpose |
|---|---|
| `NEON_URL` | Postgres connection string (holds vectors, pointers and chunk text) |
| `TORCHDOCS_PROVIDER` | LLM provider, e.g. `openai-compat` (OpenRouter) |
| `OPENAI_COMPAT_BASE_URL` | e.g. `https://openrouter.ai/api/v1` |
| `OPENAI_COMPAT_API_KEY` | your OpenRouter key |
| `TORCHDOCS_OPENAI_COMPAT_MODEL` | comma-separated free model slugs (a fallback chain) |
| `GEMINI` / `GEMINI_API_KEY` | fallback provider key |

If the primary provider is unreachable or a free model is rate-limited, the app **self-heals** to the next model, then to any other provider that has a key — so one broken secret doesn't take the Space down. The deploy workflow's **smoke-test job** ([`.github/workflows/sync-to-hf.yml`](.github/workflows/sync-to-hf.yml)) asks the live Space a question after each deploy and fails if it can't answer. See [docs/deploy-hf-spaces.md](docs/deploy-hf-spaces.md) for the full walkthrough.

## Goals

- Answer natural-language questions about PyTorch APIs, concepts, and usage patterns — from "how do I use SGD?" through "what LR schedulers exist?" to "how do I build a network that detects cats?".
- Ground every answer in the official PyTorch documentation site, with clickable citations to the live pages used.
- Include illustrative code snippets drawn from the docs and tutorials (statically checked, not executed).
- When a question goes beyond the docs, say so honestly and point to where to look (source links, GitHub search) instead of guessing.
- Stay easy to run locally with minimal setup.

See [PLAN.md](PLAN.md) for the current roadmap and TODO list, and
[docs/](docs/README.md) for the design rationale and a per-package reference
(one doc per code package: `agent/`, `index/`, `ingest/`, `eval/`, `app/`,
`scripts/`).

## How it works

Two pipelines — an offline index build and the online answer path.

**Build the index (offline, weekly):** crawl the PyTorch docs → snapshot to
markdown (unchanged pages skipped) → chunk by heading → **enrich** each page (a
one-line synopsis, an LLM-written *gloss*, and a few hypothetical questions it
answers) → embed locally with `bge-small-en-v1.5` on CPU into Neon Postgres
(`pgvector` for dense vectors, `tsvector` for keywords).

**Answer a question (online):**

```
question
  → guard            prompt-injection + off-topic rejection
  → name             which concept is this about? (short LLM call → queries)
  → search           hybrid per-kind (dense + keyword, RRF), for each query
  → pick + read      which pages help (short LLM call), then their passages
  → answer           context-only, exact citations, statically-checked code
                       something missing? → the same again, for that part
  → stream + verify  shown from the index at once, then revalidated live
```

The answer is served from the stored index immediately and streamed as it is
written; afterwards the cited pages are revalidated against the live docs, and
if one changed the index self-heals and the answer updates in place.

## Key engineering decisions

Each choice is a trade-off decided against measurements, not assumed:

- **Hybrid, per-kind retrieval over pure vector search.** Reference, tutorial
  and guide pages are searched as separate pools (dense `pgvector` + keyword
  `tsvector`, fused with RRF, then interleaved), so a how-to still leads with a
  tutorial and a symbol lookup still finds the API page — cosine similarity
  alone buried the terse reference pages.
- **Doc-side enrichment to bridge the vocabulary gap.** Terse API signatures
  embed far from the descriptive questions users actually ask, so each page
  carries a synopsis, an LLM *gloss*, and hypothetical questions it answers
  (Contextual Retrieval / QuOTE-style). Measured on an early index, synopsis
  plus gloss gave a modest gain (recall@8 0.43 → 0.46); the hypothetical
  questions were not measured in isolation.
- **Removing a component that stopped earning its place.** A cross-encoder
  reranker helped a lot on that early index (recall@8 0.46 → 0.84), but once the
  index held the real page content an ablation put it at 0.81 with vs 0.79
  without, with MRR unchanged at 0.62. That didn't justify a ~90 MB model and
  0.3–0.5 s per query, so it was **removed**.
- **Understand the question before searching.** People describe a symptom, the
  documentation names a concept. A short LLM call names it (general vocabulary,
  no API names, so the answer still comes from the documentation), and a second
  one picks the pages that help.
- **Read the page, not the chunk that matched.** The right page was usually
  found while the passage that answers was not in the context. The closest
  passages of the picked pages now go to the model, without link targets and
  without the repeats of alias pages.
- **The agent decides if it found enough.** In the same call the model either
  answers or lists what is missing, and only that is looked up again. This
  replaced a regex router and a planner loop.
- **Stale-while-revalidate self-healing, plus provider/model failover.**
  Answers never block on the network: the index serves instantly and
  revalidates in the background, healing drifted pages in place; if an LLM
  provider or free model fails, the app fails over to the next so one outage
  doesn't take the Space down.
- **Local embeddings, grounded answers, measured results.** Embeddings run on
  CPU with an open model (no per-item quota or key; the same model embeds docs
  and queries), answers are constrained to the retrieved context with exact
  citations, and every figure below comes from the project's own evaluation
  harness with sample sizes and caveats stated.

## Results (measured, not asserted)

All numbers come from the project's own evaluation harness ([`eval/`](docs/eval/README.md)),
reproducible via the `Eval` workflow. Sample sizes are stated so nothing is
oversold — the judge set in particular is still small.

| Metric | Value | How it was measured |
|---|---|---|
| Corpus | **25,501 chunks / 4,713 pages** | Indexed pages across `core` (3,640), `vision` (532), `tutorials` (284), `audio` (257); [`eval/index_manifest.jsonl`](eval/index_manifest.jsonl). |
| Finding the pages, held-out questions | **0.97** of the expected pages (search alone: 0.79) | n=100, never used for tuning; 18 questions better, 0 worse; [`gather_v2.jsonl`](eval/results/gather_v2.jsonl). |
| … when the answer needs several pages | **0.85** (search alone: 0.59) | n=75, held out; 36 better, 2 worse. |
| Complex answers | **0.89** of the needed facts in the answer (one search: 0.39) | n=40 development questions, same answering model for both, graded by another model; [`docs/experiments-2027-01.md`](docs/experiments-2027-01.md). |
| Not in the docs | **25 of 25** said so | Near-topic questions the docs do not answer. |
| Answer quality | **faithfulness 0.99**, relevance 1.00, citation 0.95 (overall 0.98) | LLM-as-judge on **n=30**; answers by DeepSeek V4.1 Flash, graded by gpt-oss-120b. Measured before the January change. A relative gauge, not an absolute grade; [`judge_v1_first30.jsonl`](eval/results/judge_v1_first30.jsonl). |
| Latency | **p50 2.7 s**, p95 8.7 s, max 10 s | Question→answer on the single-shot path before the January change, n=30; the new flow adds two short calls, not timed in the app yet. |

One caveat worth keeping in view: the reranker was **removed** because
an ablation showed it barely moved retrieval (recall@8 0.81 with vs 0.79
without, MRR 0.62 either way — [`retrieval_v1_norerank.jsonl`](eval/results/retrieval_v1_norerank.jsonl)).
The January experiments repeated it on the current index with three small
rerankers: all made the order worse.

## Building the index

One command crawls the docs site and embeds everything into Neon
(embeddings run locally on CPU, so only `NEON_URL` is needed in `.env`; must
run on a machine with open internet access):

```bash
pip install -e .
python scripts/build_index.py
```

Safe to interrupt: crawling skips unchanged pages, embedding skips chunks
already in the DB, and every batch commits — re-running continues where it
stopped. `--skip-crawl` re-embeds the existing snapshot; `--libraries
core,tutorials` limits the run to part of the seed list.
