# 12 Angry Agents

[![CI](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml)

**Live demo: <https://12-angry-agents.vercel.app>.** It replays three recorded 12-agent
debates round by round, with no API key and no LLM call (see [Replay mode](#replay-mode-static-demo-no-api-key)).

Twelve LLM agents with distinct geopolitical personas debate a question in structured
rounds, vote, react to each other, and optionally ground their arguments in a retrieved
media corpus. The system then measures **how their opinions move**: convergence,
entropy, polarization, who influences whom, and which camps form.

The research question: *does model heterogeneity, and grounding by retrieval (RAG),
change how a group of LLM agents converges or polarizes?*

> Academic project — M1 BDIA, Université de Bourgogne. Full design and research
> questions: [`Projet1_12_Angry_Agents_Geopolitique.pdf`](Projet1_12_Angry_Agents_Geopolitique.pdf)
> and [`PLAN.md`](PLAN.md).

## Highlights

- **12 agents, 9 model families, 7 API providers** routed through LiteLLM: GPT-5 mini,
  Claude Haiku 4.5, Gemini 2.5 Flash, Mistral (Nemo, Large), DeepSeek, Grok and GLM via
  OpenRouter, Llama 3.x/4 and Qwen3 via Groq. Each agent has a persona (*Le Réaliste
  pro-US*, *Le Non-Aligné*, *Le Stratège nucléaire*…), a fallback model on a free tier,
  retries with exponential backoff, a per-provider concurrency cap and cost accounting.
- **Strict JSON contract** for every turn (position, conviction 1–10, targeted agents,
  arguments, citations, vote), validated with Pydantic, with one correction retry and
  a safe abstention, so one malformed reply cannot kill a debate.
- **3-layer RAG** (embed → Qdrant vector search → Cohere rerank) over a frozen corpus,
  injected into prompts for Config C.
- **Opinion-dynamics analytics**: convergence index, Shannon entropy, polarization
  (bimodality), flip rates, citation-based influence graph (PageRank), Louvain
  communities.
- **FastAPI REST + WebSocket** API streaming each round live to a **D3 dashboard**,
  with PostgreSQL persistence and JSON/CSV export.
- **Experiment runner** for the A/B/C protocol, plus an aggregation script that
  produces the comparison table below.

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
    API --> UI["D3 dashboard<br/>frontend/index.html"]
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

## RAG pipeline (3 layers)

```mermaid
flowchart LR
    C["data/corpus/<br/>6 frozen documents<br/>(Markdown + frontmatter)"] --> CH["Chunker<br/>overlapping windows"]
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

- **Corpus.** Six short French briefs (about 750 words in total) attributed to RAND,
  International Crisis Group, SIPRI, Chatham House, Carnegie and Reuters, covering the
  three debate topics. It is frozen on purpose: repeated runs are only comparable
  against the same snapshot.
- **Layer ①.** The default `HashEmbedder` (hashed bag-of-words, L2-normalised) needs no
  model download, so the pipeline and its tests run offline. `FastEmbedEmbedder`
  (BGE via ONNX, no torch) is the semantic upgrade (`uv sync --extra rag`).
- **Layer ②.** Qdrant, in-memory for tests or the `docker compose` container.
- **Layer ③.** Optional Cohere reranker: it fetches 4× more candidates, then reorders
  them. Off by default (`RAG_RERANK=false`) so Config C costs nothing extra.
- The citations are retrieved once per debate for the question and shared by all
  agents. Per-agent source lists (`rag_sources` in `config/agents.yaml`) are declared
  but not used for filtering yet.

## Results: comparative experiment (spec §9)

A first sweep with all **12 agents**, on topics **S1** (*Is a third world war likely
within 5 years?*) and **S2** (*Can a direct Iran–Israel conflict stay regional?*),
max 3 rounds, temperature 0.7, **one run per topic × configuration**:

- **A — Homogeneous:** every agent keeps its persona but runs on the same model (GPT-5 mini).
- **B — Heterogeneous:** each agent runs on its own model.
- **C — Heterogeneous + RAG:** B, plus the five retrieved citations in every prompt
  (default lexical embedder, no reranking).

| Config | Description | Runs | Converged | Avg rounds | Avg IC | Avg polarization | Avg entropy | Avg communities |
|---|---|---|---|---|---|---|---|---|
| A | Homogeneous (same model) | 2 | 100% | 1.5 | +0.20±0.20 | 0.43±0.16 | 1.26 | 2.0 |
| B | Heterogeneous | 2 | 50% | 2.5 | +0.08±0.08 | 0.65±0.11 | 1.81 | 3.5 |
| C | Heterogeneous + RAG | 2 | 50% | 2.5 | -0.28±0.24 | 0.68±0.12 | 1.92 | 5.0 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/abc-results-dark.svg">
  <img src="docs/img/abc-results-light.svg" alt="Four small charts comparing configurations A, B and C: convergence index +0.20, +0.08, -0.28; polarization 0.43, 0.65, 0.68; entropy 1.26, 1.81, 1.92; communities 2.0, 3.5, 5.0. Each column is the mean of two debates, shown as dots.">
</picture>

What it suggests: from A to B to C, the group converges less often, its convictions
spread out (higher entropy, lower convergence index), polarization rises and more
distinct camps appear. Same-model agents agree quickly despite different personas;
adding retrieved sources does not pull heterogeneous agents together.

**Caveat:** two runs per configuration. This is a trend to test, not a statistically
significant result. The full protocol (10 repetitions per cell) has not been run yet.

Raw data: [`analysis/sweep_12agent/runs.csv`](analysis/sweep_12agent/runs.csv) (one
row per debate). The table is regenerated from it with:

```bash
mkdir -p /tmp/sweep && cp analysis/sweep_12agent/runs.csv /tmp/sweep/summary.csv
uv run python scripts/analyze_experiment.py --results-dir /tmp/sweep --out /tmp/sweep/out
uv run python scripts/plot_results.py      # the figure above (docs/img/, no plotting deps)
```

### Metrics

Computed per round on the vector of agents' convictions (`src/analytics`):

| Metric | Definition |
|---|---|
| Convergence index (IC) | `1 − Var(conviction at round t) / Var(conviction at round 0)`. 1 = consensus, ≤ 0 = spread grows |
| Shannon entropy | Entropy (bits) of the conviction distribution over 10 bins |
| Polarization | Sarle's bimodality coefficient (> 0.555 ⇒ two camps) |
| Flip rate | Vote changes per agent / number of round transitions |
| Influence | PageRank on the directed graph "agent *i* targeted agent *j*" |
| Communities | Louvain on the same graph (seed 42) |

A debate converges when one decisive vote (*probable* / *improbable*) reaches the
threshold, by default every seated agent.

## Dashboard

`scripts/serve.py` serves the API and the dashboard at <http://127.0.0.1:8000>. Pick a
topic and the agents, start a debate, and each round is streamed over WebSocket: the
agents sit around a D3 "table" (colour = vote, size = conviction, arrows = who answered
whom, gold ring = most influential), with live curves for convergence, polarization
and entropy, and the full transcript. Live debates need provider keys in `.env`.

![The dashboard replaying the recorded S3 debate (BRICS): twelve agents around the table, coloured by vote, with the per-round metrics and the transcript](docs/img/dashboard-replay.png)

The [live demo](https://12-angry-agents.vercel.app) replays three real debates, recorded
on 2026-12-14 with all 12 personas on **gemini-3.5-flash through Vertex AI** (Config A:
same model for everyone, no RAG), up to 3 rounds, consensus threshold = all 12 agents:

| Topic | Final votes (probable / improbable / abstention) | Converged | Final IC | Final polarization | Most influential |
|---|---|---|---|---|---|
| S1: a third world war within 5 years? | 2 / 10 / 0 | no | -0.01 | 0.80 | #2 Pro-Iran |
| S2: can an Iran–Israel conflict stay regional? | 8 / 4 / 0 | no | +0.59 | 0.34 | #3 Pro-Israel |
| S3: will the BRICS replace the Western order? | 3 / 7 / 2 | no | +0.31 | 0.48 | #2 Pro-Iran |

These are single demo runs, not part of the A/B/C sweep above. They were recorded with
this command (run once for S1, then once for S2 and S3):

```bash
uv run python scripts/run_experiment.py --configs A --topics S1 S2 S3 \
  --agents 1 2 3 4 5 6 7 8 9 10 11 12 --rounds 3 \
  --homogeneous-model vertex/gemini-3.5-flash --homogeneous-fallback none
uv run python scripts/export_replays.py results/<stamp>/*.json
```

### Replay mode (static demo, no API key)

When no backend answers (static hosting) or the URL has `?replay`, the dashboard
switches to replay mode: it lists the recorded debates found in `frontend/replays/`
and plays them round by round through the same rendering code, without any LLM call.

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

114 tests, all offline: LLM calls go through a fake router, the RAG tests use
an in-memory Qdrant and a dependency-free embedder. The 8 persistence tests
(`tests/test_persistence.py`) need PostgreSQL (`docker compose up -d postgres`)
and are **skipped** when it is not reachable, so the suite is green with or
without Docker (106 passed + 8 skipped vs. 114 passed). CI runs them against a
PostgreSQL service.

## Project layout

```
config/            agents.yaml (12 personas, models, fallbacks) · topics.yaml · sources.yaml
data/corpus/       frozen RAG corpus (6 documents)
src/models/        Pydantic contracts: AgentResponse, DebateState, configs
src/router/        LiteLLM router: retry, fallback, per-provider concurrency, cost
src/agents/        prompt builder (persona, debate history, SOURCES block)
src/orchestrator/  debate loop, JSON extraction, convergence
src/rag/           corpus loader/chunker, embedders, Qdrant store, reranker, pipeline
src/analytics/     metrics, influence graph, experiment aggregation, export
src/persistence/   SQLAlchemy async models + repository (PostgreSQL)
src/api/           FastAPI app (REST + WebSocket) and debate service
frontend/          single-page D3 dashboard
scripts/           smoke tests, experiment runner, analysis, server
analysis/          committed results of the 12-agent sweep
```

## Scope note

The reproducibility requirement (spec §2.2) conflicts with *live* scraping: the
repetitions per configuration are only comparable against a **frozen corpus
snapshot**, which is why the corpus is frozen. Live scraping, fine-tuning
(Config D) and the full 120-run campaign remain open.

## License

[MIT](LICENSE) © 2026 Yani Mohellebi
