# 12 Angry Agents

[![CI](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml)

**Live demo: <https://12-angry-agents.vercel.app>** (in French; the English version is linked at the top
of the page). It replays three recorded 12-agent debates round by round, with no API key and no LLM call (see [Replay mode](#replay-mode-static-demo-no-api-key)).

Twelve LLM agents with distinct geopolitical personas debate a question in structured
rounds, vote, react to each other, and optionally ground their arguments in retrieved
notes. The system then measures **how their opinions move**: convergence,
entropy, polarization, who influences whom, and which camps form.

The research question: *does model heterogeneity, and grounding by retrieval (RAG),
change how a group of LLM agents converges or polarizes?* In 120 debates on open-weight
models, neither effect is established (see [Results](#results-so-far)).

> Academic project — M1 BDIA, Université de Bourgogne. Full design and research
> questions: [`Projet1_12_Angry_Agents_Geopolitique.pdf`](Projet1_12_Angry_Agents_Geopolitique.pdf)
> and [`PLAN.md`](PLAN.md). This is the first version of the project; its successor,
> [Hémicycle 12](https://hemicycle-12.vercel.app), simulates a political deliberation.

## Highlights

- **12 agents, 9 model families, 7 API providers** routed through LiteLLM: GPT-5 mini,
  Claude Haiku 4.5, Gemini 2.5 Flash, Mistral (Nemo, Large), DeepSeek, Grok and GLM via
  OpenRouter, Llama 3.x/4 and Qwen3 via Groq. Each agent has a persona (*Le Réaliste
  pro-US*, *Le Non-Aligné*, *Le Stratège nucléaire*…), a fallback model on a free tier,
  retries with exponential backoff, a per-provider concurrency cap and cost accounting.
- **Strict JSON contract** for every turn (position, conviction 1–10, targeted agents,
  arguments, citations, vote), validated with Pydantic, with one correction retry and
  no invented opinion: a reply that never comes is recorded as missing, left out of the
  metrics and reported as a failure rate. Each reply names the model that served it.
- **RAG** (embed → Qdrant vector search) over six frozen synthetic notes, injected into
  prompts for Config C. A Cohere rerank step is optional and was not used in any result
  below.
- **Opinion-dynamics analytics**: convergence index and polarization on signed
  opinions, Shannon entropy, flip rates, citation-based influence graph (PageRank), Louvain
  communities.
- **FastAPI REST + WebSocket** API streaming each round live to a **map dashboard**,
  with PostgreSQL persistence and JSON/CSV export.
- **Experiment runners** for the A/B/C protocol, on hosted APIs or on open-weight models
  served locally, with 95% intervals.

## Architecture

```mermaid
flowchart LR
    CFG["config/<br/>agents · topics"] --> ORCH
    subgraph Core
        ORCH["Orchestrator<br/>rounds · JSON validation · convergence"]
        ROUTER["LiteLLM router<br/>retry · fallback · concurrency cap · cost"]
        RAG["RAG pipeline<br/>(Config C)"]
        AN["Analytics<br/>IC · entropy · polarization<br/>PageRank · Louvain"]
    end
    ORCH -->|"prompt per agent (parallel)"| ROUTER
    ROUTER --> LLM["7 providers<br/>OpenAI · Anthropic · Gemini · Mistral<br/>DeepSeek · Groq · OpenRouter"]
    RAG -->|"citations"| ORCH
    ORCH -->|"DebateState per round"| AN
    ORCH --> API["FastAPI<br/>REST + WebSocket"]
    AN --> API
    API --> DB[("PostgreSQL")]
    API --> UI["Dashboard<br/>frontend/"]
    ORCH --> RUN["scripts/run_experiment.py<br/>A/B/C batches → CSV"]
```

| Subsystem | Package | State |
|---|---|---|
| Schemas (agent response, debate state) | `src/models` | done |
| Multi-LLM router | `src/router` | done |
| Orchestrator | `src/orchestrator` | done |
| Prompt builder (personas, history, sources) | `src/agents` | done |
| RAG pipeline | `src/rag` | done (frozen corpus) |
| Analytics | `src/analytics` | done |
| Persistence | `src/persistence` | done |
| API (REST + WebSocket) | `src/api` | done |
| Dashboard | `frontend/` | done |
| Live scraping engine | `src/scraping` | **not started** |
| Fine-tuned agents (Config D) | — | **not started** |

## RAG pipeline (2 layers + optional rerank)

```mermaid
flowchart LR
    C["data/corpus/<br/>6 synthetic notes<br/>(Markdown + frontmatter)"] --> CH["Chunker<br/>overlapping windows"]
    CH --> E1
    subgraph L1["① Embedding"]
        E1["HashEmbedder<br/>lexical, offline (default)"]
        E2["FastEmbed BGE<br/>ONNX, optional"]
    end
    E1 --> Q
    E2 -.-> Q
    subgraph L2["② Vector search"]
        Q[("Qdrant<br/>cosine · in-memory or container")]
    end
    Q -->|"top-k × 4 candidates"| R
    subgraph L3["③ Reranking (opt-in)"]
        R["Cohere rerank<br/>multilingual-v3.0"]
    end
    Q -.->|"top-k (no reranker)"| OUT
    R -->|"top-k"| OUT["5 citations<br/>source · excerpt"]
    OUT --> P["SOURCES block in every<br/>agent prompt (Config C)"]
    P --> A["Agents cite sources<br/>in rag_citations"]
```

- **Corpus.** Six short French notes (about 700 words in total) **written for this
  project**. They are synthetic: they quote no publication and carry no source, so they
  test the mechanism (does shared text move the group?), not the value of real reporting.
  Until 2026-12-22 they were wrongly attributed to RAND, International Crisis Group,
  SIPRI, Chatham House, Carnegie and Reuters, which never wrote them. The prompt now
  presents them as synthetic notes. The corpus is frozen on purpose: repeated runs are
  only comparable against the same snapshot.
- **Layer ①.** The default `HashEmbedder` (hashed bag-of-words, L2-normalised) needs no
  model download, so the pipeline and its tests run offline. `FastEmbedEmbedder`
  (BGE via ONNX, no torch) is the semantic upgrade (`uv sync --extra rag`).
- **Layer ②.** Qdrant, in-memory for tests or the `docker compose` container.
- **Layer ③.** Optional Cohere reranker: it fetches 4× more candidates, then reorders
  them. Off by default (`RAG_RERANK=false`) so Config C costs nothing extra.
- The citations are retrieved once per debate for the question and shared by all
  agents. Per-agent source lists (`rag_sources` in `config/agents.yaml`) are declared
  but not used for filtering yet.

## Results so far

**No effect of the model mix or of RAG is established.** The comparison below, 120 debates on
open-weight models, is the one to read. The first sweep, kept further down, was too small, and
half of it used a badly worded question.

### Open-weight comparison, December 2026

12 agents, always 3 rounds, 10 debates per cell, 2 topics, 4 models served by Ollama
(Llama 3.1 8B, Qwen2.5 7B, Mistral 7B, Gemma 3 12B), no fallback model:

- **A** is repeated on **each** of the 4 models, to separate the effect of the model from the
  effect of mixing;
- **B** and **C** deal the same models over the 12 seats, shifted at every repetition, so that
  no persona is tied to a model; C adds the retrieved notes and reuses B's seating, which
  allows a paired comparison.

The main outcome, chosen before the run, is the final polarization (0 = a single camp, 1 = two
camps of equal weight). Brackets are 95% intervals:

| Condition | S1: a third world war within 5 years? | S2: will an Iran–Israel conflict spread? |
|---|---|---|
| A, Llama 3.1 8B | 0.66 [0.54, 0.77] | 0.36 [0.31, 0.42] |
| A, Qwen2.5 7B | 0.14 [-0.04, 0.32] | 0.74 [0.54, 0.94] |
| A, Mistral 7B | 0.58 [0.48, 0.69] | 0.72 [0.62, 0.82] |
| A, Gemma 3 12B | 0.81 [0.70, 0.91] | 0.19 [0.13, 0.26] |
| B, mixed models | 0.56 [0.40, 0.72] | 0.60 [0.41, 0.78] |
| C, mixed models + notes | 0.64 [0.42, 0.86] | 0.79 [0.63, 0.95] |
| **B minus the average of A** | +0.01 [-0.15, +0.18] | +0.09 [-0.10, +0.28] |
| **C minus B, paired** | +0.08 [-0.20, +0.35] | +0.20 [+0.01, +0.39] |

- **Mixing models: no effect established.** Both intervals contain 0. They are wide: an effect
  of about 0.2 in either direction on S1, or up to about 0.3 upwards on S2, is not excluded.
- **Retrieved notes: no effect established either.** On S1 the interval contains 0. On S2 it
  excludes 0 by 0.01, which does not hold up: this is one of four comparisons, and corrected
  for that (Bonferroni) the interval is [-0.06, +0.46]; without any correction, removing a
  single debate is enough, for 8 of the 10, to bring 0 back inside. It is a lead to test again
  with more debates.
- **The choice of the single model matters more here than the mix.** Polarization in A goes from
  0.14 to 0.81 on S1 and from 0.19 to 0.74 on S2, and the order of the models changes with the
  topic. A comparison of B with one single model would have shown whatever that model does.
- **Missing replies:** 4 of 4,320, at most 0.8% in a cell, and every reply was served by the
  planned model. A first run on 24 December is not used: the parser rejected citations written
  `[3]`, which lost 17 to 19% of the replies in C and at most 6% elsewhere. The parser was
  fixed and all 120 debates were run again.
- **Limits:** small models, two questions, debates in French, and six synthetic notes written
  for the project. The A debates and the B and C debates come from two sessions of the same
  server, with 4 then 2 parallel requests.

The convergence index is not used here: when the first round is almost unanimous its
denominator is close to 0 and it takes extreme values. All tables are in
[`analysis/open_weights/comparison.md`](analysis/open_weights/comparison.md), one row per debate
in [`runs.csv`](analysis/open_weights/runs.csv), and the raw debates, with the model that served
each reply, in [`debates.tar.gz`](analysis/open_weights/debates.tar.gz).

```bash
# any OpenAI-compatible server; Ollama needs OLLAMA_CONTEXT_LENGTH=16384
uv run python scripts/run_open_weights.py --base-url http://127.0.0.1:11434/v1   # resumable
uv run python scripts/analyze_open_weights.py    # -> analysis/open_weights/
```

### First sweep, June 2026

All 12 agents, max 3 rounds, temperature 0.7, **one run per topic × configuration**:

- **A, homogeneous:** every agent keeps its persona but runs on the same model (GPT-5 mini).
- **B, heterogeneous:** each agent runs on its own model.
- **C, heterogeneous + RAG:** B, plus five retrieved citations in every prompt (default
  lexical embedder, no reranking).

| Config | Topic | Rounds played | Converged | Readable? |
|---|---|---|---|---|
| A | S1: a third world war within 5 years? | 1 | yes | yes |
| B | S1 | 3 | no | yes |
| C | S1 | 2 | yes | yes, but with the misattributed notes |
| A | S2: former question on Iran and Israel | 2 | yes | **no** |
| B | S2 | 2 | yes | **no** |
| C | S2 | 3 | no | **no** |

Read it with these limits:

- **The S2 votes cannot be interpreted.** The question asked two opposite things at once
  (*"can it stay regional, or will it spread?"*) and the prompt did not define the votes,
  so agents who wrote the same thing voted both ways. This also affects the first S2
  recording of the demo (published 8 / 4), now replaced. S2 is 3 of the 6 debates here.
- **Config C used the notes in their former version**, attributed to real institutions
  (see [RAG pipeline](#rag-pipeline-2-layers--optional-rerank)).
- **A failed call counted as an abstention**, which was enough to prevent the unanimity
  of 12 votes that "converged" requires. It is now recorded as missing.
- **Two debates per configuration** cannot separate an effect from chance.

The averages once published here (convergence index, polarization, entropy, communities per
configuration) are kept in
[`analysis/sweep_12agent/comparison.md`](analysis/sweep_12agent/comparison.md) with a
warning: they used the former metrics, which ignored the vote, and **cannot be recomputed**
because the raw debates of that sweep were not kept.

### Does a single model converge?

Rarely, and it depends on the model and the question. In the open-weight comparison, 8 of the
80 single-model debates end unanimous: 7 of 10 for Qwen2.5 on S1, 1 of 10 for Gemma 3 on S2, and
none for the other six cells. With mixed models it is 1 debate of 40.

The five earlier debates in configuration A gave 2 of 5: the two of June (GPT-5 mini), one of
them on the unreadable S2, and none of the three demo debates of December (Gemini 3.5 Flash).

### Metrics

Computed per round (`src/analytics`). Convergence and polarization use each agent's
**signed opinion**: `+conviction` for *probable*, `−conviction` for *improbable*, `0` for an
abstention.

| Metric | Definition |
|---|---|
| Convergence index (IC) | `1 − Var(opinions at round t) / Var(opinions at round 0)`. 1 = everyone holds the same opinion, 0 = same spread as in the first round, below 0 = opinions spread out |
| Polarization | `2 × min(W₊, W₋) / (W₊ + W₋) × (1 − abstentions / n)`, where W₊ and W₋ are the total convictions of the two camps. 0 = a single camp, 1 = two camps of equal weight |
| Shannon entropy | Entropy (bits) of the convictions over 10 bins: how much agents differ in *certainty*, whatever they vote |
| Flip rate | Vote changes / transitions between two consecutive rounds the agent answered |
| Influence | PageRank on the directed graph "agent *i* targeted agent *j*" |
| Communities | Louvain on the same graph (seed 42): who answers whom, not who agrees with whom |

Until 2026-12-22 both used conviction alone, and polarization was Sarle's bimodality
coefficient: a debate that agreed 12 to 0 could score as "two camps", and the published
convergence of S2 and S3 had the wrong sign.

A debate converges when one decisive vote (*probable* / *improbable*) reaches the
threshold, by default every agent who answered.

## Dashboard

`scripts/serve.py` serves the API and the dashboard at <http://127.0.0.1:8000>. Pick a
topic and the agents, start a debate, and each round is streamed over WebSocket: the
agents sit around a polar map (black = *probable*, vermilion = *improbable*, hatching =
abstention, size = conviction, double ring = most influential) and every citation is drawn as
a route from one seat to another. The page exists in French (`/`) and English (`/en.html`); the
agents always debate in French. Selecting a seat isolates its exchanges. Below the map: what
each agent answered, grouped by vote, and the metrics round by round. Seats are evenly spaced;
their place on the map does not stand for a country. Live debates need provider keys in `.env`.

The page is plain HTML, CSS and SVG with no library. The coastlines come from Natural Earth
(public domain) through [`scripts/build_map.mjs`](scripts/build_map.mjs); the typeface is Archivo
([OFL](frontend/assets/archivo-OFL.txt)).

![The dashboard replaying the recorded S3 debate (BRICS): twelve agents around a polar map, coloured by vote, with their citations drawn as routes](docs/img/dashboard-replay.png)

The [live demo](https://12-angry-agents.vercel.app) replays three real debates, recorded
on 2026-12-14 (S1, S3) and 2026-12-22 (S2, new question) with all 12 personas on **gemini-3.5-flash through Vertex AI** (Config A:
same model for everyone, no RAG), up to 3 rounds, consensus threshold = all 12 agents:

| Topic | Final votes (probable / improbable / abstention) | Converged | Final IC | Final polarization | Most influential |
|---|---|---|---|---|---|
| S1: a third world war within 5 years? | 2 / 10 / 0 | no | -0.29 | 0.35 | #2 Pro-Iran |
| S2: will a direct Iran–Israel conflict spread beyond the Middle East? | 10 / 2 / 0 | no | -0.36 | 0.29 | #11 Chinese diplomat |
| S3: will the BRICS replace the Western order? | 3 / 7 / 2 | no | -0.34 | 0.47 | #2 Pro-Iran |

In all three, no camp gains or loses an agent between the first and the last round, while
convictions rise: opinions spread out (negative IC). For S2, the 12 final positions were
reread against their votes, and each vote matches its text.

These are single demo runs, not part of the A/B/C sweep above. They were recorded with
this command (one run per topic or two):

```bash
uv run python scripts/run_experiment.py --configs A --topics S1 S2 S3 \
  --agents 1 2 3 4 5 6 7 8 9 10 11 12 --rounds 3 \
  --homogeneous-model vertex/gemini-3.5-flash --homogeneous-fallback none
uv run python scripts/export_replays.py results/<stamp>/*.json
```

### Replay mode (static demo, no API key)

On a static host, or when the URL has `?replay`, the dashboard is in replay mode (the API
serves the same page marked `data-mode="live"`): it lists the recorded debates found in
`frontend/replays/` and plays them round by round through the same rendering code, without any LLM call.

The English page reads the same recordings, with the answers translated from French by an AI model
(Claude) in `frontend/replays/en/`; votes, convictions and metrics come from the original files. A test
fails if a debate is recorded again without a new translation.

```bash
# build frontend/replays/ from recorded debates
uv run python scripts/export_replays.py results/<stamp>/*.json   # files from run_experiment.py
uv run python scripts/export_replays.py --from-db                 # or every debate in PostgreSQL

python -m http.server -d frontend 8080                           # preview: http://127.0.0.1:8080
```

`frontend/` is then a self-contained static site (e.g. Vercel with *Root Directory*
`frontend` and no build step).

## Quick start

```bash
# 1. Install (Python 3.12)
uv python install 3.12
uv sync                      # core + dev tools (no torch)
uv sync --extra rag          # optional: FastEmbed (ONNX) embeddings + Cohere reranking

# 2. Secrets
cp .env.example .env         # fill in the provider keys you have

# 3. Infrastructure
docker compose up -d         # PostgreSQL, Redis, Qdrant
uv run python scripts/init_db.py

# 4. Try it
uv run python scripts/smoke_rag.py --qdrant          # index the corpus, retrieve (no key needed)
uv run python scripts/smoke_debate.py                # 3 agents, 2 rounds (free Groq key)
uv run python scripts/smoke_debate.py 1 2 3 --topic S3 --model vertex/gemini-3.5-flash --rag
                                                     # same, one model for all + RAG on Qdrant
uv run python scripts/serve.py                       # API + dashboard on :8000
uv run python scripts/run_experiment.py --help       # A/B/C batches

docker compose down          # when done
```

The default agents of `smoke_debate.py` and `run_experiment.py` (5, 7, 9) all run on
Groq's free tier, so a first debate only needs `GROQ_API_KEY`. Models named
`vertex/<name>` go to Gemini on Vertex AI instead (`VERTEX_API_KEY` and `VERTEX_PROJECT`
in `.env`); `--model` seats every agent on one model, as in Config A.

### Tests

```bash
uv run ruff check .
uv run pytest                      # full suite + coverage report
uv run pytest --no-cov -q          # quick run
```

162 tests, all offline: LLM calls go through a fake router, the RAG tests use
an in-memory Qdrant and a dependency-free embedder. The 8 persistence tests
(`tests/test_persistence.py`) need PostgreSQL (`docker compose up -d postgres`)
and are **skipped** when it is not reachable, so the suite is green with or
without Docker (154 passed + 8 skipped vs. 162 passed). CI runs them against a
PostgreSQL service.

## Project layout

```
config/            agents.yaml (12 personas, models, fallbacks) · topics.yaml · sources.yaml
data/corpus/       frozen RAG corpus (6 synthetic notes)
src/models/        Pydantic contracts: AgentResponse, DebateState, configs
src/router/        LiteLLM router: retry, fallback, per-provider concurrency, cost
src/agents/        prompt builder (persona, debate history, SOURCES block)
src/orchestrator/  debate loop, JSON extraction, convergence
src/rag/           corpus loader/chunker, embedders, Qdrant store, reranker, pipeline
src/analytics/     metrics, influence graph, experiment aggregation, export
src/persistence/   SQLAlchemy async models + repository (PostgreSQL)
src/api/           FastAPI app (REST + WebSocket) and debate service
frontend/          dashboard (live or replay), map, recorded debates
scripts/           smoke tests, experiment runner, analysis, server
analysis/          committed results of the June 2026 sweep
```

## Scope note

The reproducibility requirement (spec §2.2) conflicts with *live* scraping: the
repetitions per configuration are only comparable against a **frozen corpus
snapshot**, which is why the corpus is frozen. Live scraping, fine-tuning
(Config D) and the full 120-run campaign remain open.

## License

[MIT](LICENSE) © 2026 Yani Mohellebi
