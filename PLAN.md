# Implementation Plan: 12 Angry Agents — Full Project

## Requirements Restatement

Build a multi-agent geopolitical debate simulation system where 12 AI agents (each powered by a different LLM from 7 providers) debate geopolitical questions in structured rounds. Each agent is grounded by a real-time media corpus via RAG. The system must:

1. **Orchestrate debates** between 12 heterogeneous LLM agents with structured JSON output
2. **Scrape 60+ media sources** in real-time across 7 languages
3. **Run a 3-layer RAG pipeline** (static corpus, dynamic scraping, debate memory) with multilingual embeddings
4. **Compute mathematical metrics** in real-time (convergence, polarization, Shannon entropy, influence graph, etc.)
5. **Display a live dashboard** with round table visualization, debate transcript, and real-time graphs
6. **Execute 120 experimental runs** across 4 configurations x 3 subjects x 10 repetitions
7. **Produce statistical analysis** (DTW, CUSUM, Granger causality, bootstrap CIs)

---

## Phase 0: Project Scaffolding & Infrastructure (Sem 1-2)

### 0.1 — Project Structure

- Initialize git repo, Python monorepo with `pyproject.toml` (uv or poetry)
- Directory layout:
  ```
  src/
    agents/          # Agent definitions, system prompts
    orchestrator/    # Foreman logic, debate protocol
    scraping/        # Scrapy spiders, Playwright scrapers
    rag/             # Embedding, Qdrant client, reranking
    router/          # Multi-LLM abstraction (LiteLLM wrapper)
    analytics/       # Metrics engine (NumPy, NetworkX, SciPy)
    api/             # FastAPI endpoints + WebSocket
    models/          # Pydantic schemas (agent response, debate state)
  frontend/          # Next.js + React + D3
  config/            # Agent configs, source lists, debate topics
  scripts/           # Setup, seed data, run experiments
  tests/
  docker-compose.yml
  ```
- Linting (ruff), formatting (black), type checking (pyright)
- Pre-commit hooks

### 0.2 — Docker Infrastructure

- `docker-compose.yml` with services:
  - **PostgreSQL 16** — debate history, metrics, experiment results
  - **Redis 7** — Celery task queue for scraping scheduler
  - **Qdrant** — vector store (self-hosted, 12 collections)
- Database schema v1: `debates`, `rounds`, `agent_responses`, `votes`, `metrics`, `scraped_articles`
- Alembic for migrations

### 0.3 — API Keys & Provider Setup

- Register accounts: OpenAI (GPT-5 Mini), Anthropic (Claude Haiku 4.5), Google (Gemini 2.5 Flash), xAI (Grok 4.1 Fast), DeepSeek (V3.2), Mistral (Large 3)
- `.env` template with all API keys, never committed
- Pydantic Settings for config management

### 0.4 — Local Model Infrastructure

- vLLM or Ollama setup docs for university GPUs (2x 48GB VRAM)
- Model download scripts: Llama 4 Scout, Llama 3.3 70B, Qwen 3 72B, GLM-4.7, Mistral Nemo 12B, Phi-3 Mini 3.8B
- OpenAI-compatible API endpoint for each local model
- **Note**: actual GPU deployment deferred until university access is confirmed; design the router to work with API-only first

**Deliverables**: Running Docker stack, empty Qdrant/PostgreSQL, project scaffolded, CI green.

---

## Phase 1: Media Scraping Engine (Sem 3-4)

### 1.1 — Scrapy Spiders (Static Sites)

- Base spider class with: retry, proxy rotation, user-agent spoofing, rate limiting
- Implement spiders for ~30 static sites: RAND, SIPRI, FAS, JINSA, Amnesty, HRW, UN News, IRNA, Xinhua, etc.
- RSS feed fallback for sites with feeds (RAND, SIPRI, Bloomberg)
- Output: raw HTML + extracted text

### 1.2 — Playwright Scrapers (JS-Heavy Sites)

- Playwright-based scraper for ~15 JS-heavy sites: Al Jazeera, Bloomberg, Al Mayadeen, Reddit, Twitter/X
- Headless browser with stealth plugin
- Cookie consent auto-dismissal

### 1.3 — Content Extraction & Cleaning

- Trafilatura for main content extraction, newspaper3k fallback
- Language detection (langdetect)
- Deduplication via MinHash/LSH (datasketch library)
- Zero-shot geopolitical relevance filter (lightweight classifier)
- Sentiment analysis (VADER for EN, multilingual sentiment model for others)

### 1.4 — Scheduling & Storage

- Celery + Redis for scheduled scraping (frequencies from spec: 30min to 7d per agent)
- Store raw articles in PostgreSQL with metadata
- Monitoring: scraper health dashboard, failure alerts

**Deliverables**: 60+ sources scraped on schedule, articles stored with metadata, dedup working.

---

## Phase 2: RAG Pipeline & Multi-LLM Router (Sem 5-6)

### 2.1 — Embedding Pipeline

- BGE-M3 model loaded locally via sentence-transformers
- Chunking: LangChain `RecursiveCharacterTextSplitter` (500 tokens, 50 overlap)
- Metadata per chunk: `{source, date, lang, sentiment, url, title, agent_id}`
- Batch embedding processor for scraped articles

### 2.2 — Qdrant Setup (12 Collections)

- 12 named collections, one per agent
- Payload indexing on `date`, `source`, `lang`
- TTL enforcement: 7 days for news, 90 days for reports (via scheduled cleanup)
- Separate temporary collection for debate memory (Layer 3)

### 2.3 — Retrieval & Reranking

- Query builder: debate topic + last round summary -> search query
- Retrieval: 20 candidates per agent (40% static, 40% dynamic, 20% debate memory — configurable)
- Reranking: Cohere Rerank API or local cross-encoder (ms-marco-MiniLM-L6)
- Output: top-5 chunks with metadata for prompt injection

### 2.4 — Static Corpus Seeding (Layer 1)

- Script to download and index foundational documents per agent:
  - Agent 1: RAND reports, US National Security Strategy
  - Agent 6: SIPRI yearbooks, FAS nuclear briefs
  - Agent 8: JSTOR historical archives, etc.
- One-time bulk embed + index

### 2.5 — Multi-LLM Router

- LiteLLM as base abstraction for all 7 providers + local models
- Custom router wrapper with:
  - Per-agent model mapping (config-driven)
  - Retry with exponential backoff (max 3)
  - Fallback model per agent (e.g., if Grok fails -> Gemini Flash)
  - Rate limiting per provider
  - Cost tracking per call (input/output tokens, model, price)
  - Structured output enforcement (JSON mode where supported)

**Deliverables**: RAG pipeline end-to-end functional, router calling all 7+ providers, static corpus indexed.

---

## Phase 3: Orchestrator & First Debate (Sem 7-8)

### 3.1 — Agent Definitions

- 12 agent config files in `config/agents/`:
  - `agent_id`, `archetype`, `model`, `provider`, `system_prompt`, `rag_sources`, `fallback_model`
- System prompts: detailed personality prompts (~500-800 tokens each) per spec Section 3
- Pydantic model for agent response JSON (Section 7.2 of spec)

### 3.2 — Debate Orchestrator (Foreman)

- `DebateOrchestrator` class (asyncio-based):
  - `start_debate(topic, config)` -> initializes state
  - `run_round(round_num)` -> parallel LLM calls for all 12 agents
  - `run_vote()` -> collect votes, check convergence (10/12+ = end)
  - `inject_breaking_news(event)` -> mid-debate event injection
  - `run_deliberation()` -> final round + final vote
- Prompt construction pipeline:
  1. System prompt (personality)
  2. RAG chunks (top-5 with source metadata)
  3. Debate transcript (previous rounds)
  4. JSON format instructions
- Response validation: JSON parse, schema check, max 2 retries with correction prompt
- Turn order: random by default, configurable for experiments

### 3.3 — Debate State Management

- Immutable state per round: `DebateState` dataclass with full history
- PostgreSQL persistence: save every round's responses, votes, metrics
- Transcript builder for context injection

### 3.4 — First End-to-End Debate

- Run a single 10-round debate on Subject S1 ("WW3 risk") with Config B (heterogeneous, no RAG)
- Validate: all 12 agents respond, JSON parses, votes work, convergence check works
- Fix issues: prompt tuning, JSON compliance per model, timeout handling

**Deliverables**: Complete debate protocol working end-to-end. First 12-agent debate transcript.

---

## Phase 4: Analytics Engine & Dashboard (Sem 9-10)

### 4.1 — Metrics Engine

Implement all 8 metrics from Section 8.2:

| Metric | Formula |
|--------|---------|
| Convergence Index (IC) | `1 - Var(V(t)) / Var(V(0))` |
| Influence Matrix (W) | Stochastic matrix from citation + conviction deltas |
| Polarization Score (SP) | Ashman bimodality coefficient |
| Personality Index (IP) | Cosine similarity drift of agent embeddings |
| Shannon Entropy (H) | `-Sum(p_k * log2(p_k))` on conviction distribution |
| Eigenvector Centrality | Via NetworkX on influence graph |
| Realism Score (SR) | Pearson correlation with real polls (Pew/Gallup) |
| Flip Rate (TF) | Position changes per agent per round |

Additional graph analytics:
- DeGroot model: compute W matrix, SLEM (second largest eigenvalue modulus)
- Influence graph: directed weighted graph per round (NetworkX)
- Louvain community detection
- PageRank
- Betweenness centrality

### 4.2 — Advanced Statistical Analysis

- DTW (Dynamic Time Warping) for trajectory comparison across runs
- CUSUM for tipping point detection
- Granger Causality tests between agent opinion time series
- Bootstrap confidence intervals (10 runs per config)

### 4.3 — FastAPI Endpoints

- REST:
  - `POST /debates` — start a new debate
  - `GET /debates/{id}` — get debate state
  - `GET /debates/{id}/rounds/{n}` — get round details
  - `GET /debates/{id}/metrics` — get all computed metrics
- WebSocket:
  - `/ws/debates/{id}/live` — real-time broadcast of rounds and metrics
- Export:
  - `GET /debates/{id}/export` -> CSV/JSON of all data

### 4.4 — Frontend Dashboard (Next.js + React + D3)

- **Round Table View**: 12 agents around a table, active speaker highlighted, conviction shown as size/color
- **Debate Transcript**: scrollable chat-like view with agent avatars, RAG citations expandable
- **Metrics Panel**: real-time charts (D3):
  - Convergence index over rounds (line chart)
  - Conviction heatmap (12 agents x N rounds)
  - Influence graph (force-directed D3 graph, animated per round)
  - Polarization & entropy time series
  - Vote results bar chart
- **Control Panel**: start debate, select topic, inject breaking news, pause/resume
- WebSocket connection for live updates

**Deliverables**: Full metrics engine, REST + WebSocket API, interactive dashboard.

---

## Phase 5: Fine-Tuning & Experimental Runs (Sem 11-12)

### 5.1 — Fine-Tuning (Config D)

- Prepare training datasets:
  - Agent 9 (Sceptique): curated corpus of cross-media comparison analyses
  - Agent 12 (Citoyen): Reddit/Twitter opinion posts with geopolitical topics
- LoRA/QLoRA fine-tuning on Llama 3.3 70B and Phi-3 Mini
- Evaluate: IP stability, response coherence pre/post fine-tuning

### 5.2 — Experiment Runner

- Automated experiment script:
  - 4 configs (A, B, C, D) x 3 subjects (S1, S2, S3) x 10 repetitions = **120 runs**
  - Config A: all GPT-5, different prompts, no RAG
  - Config B: heterogeneous models, no RAG
  - Config C: heterogeneous + RAG
  - Config D: heterogeneous + RAG + fine-tuned agents 9/12
- Controlled variables: seed random, temperature 0.7, 500 max tokens, top-5 RAG
- Breaking news injected at round 5 in 50% of runs
- Per-run output: full transcript, all metrics per round, votes, cost log
- Error handling: retry failed runs, log API failures, timeout recovery

### 5.3 — Cost Monitoring

- Per-run cost tracking (API calls + tokens)
- Budget cap enforcement (abort run if cost exceeds threshold)
- Expected total: ~14,400 API calls, 300-600 EUR

**Deliverables**: Fine-tuned models, 120 completed experiment runs, all data collected.

---

## Phase 6: Statistical Analysis & Results (Sem 13-14)

### 6.1 — Hypothesis Testing

| ID | Hypothesis | Test |
|----|-----------|------|
| H1 | Heterogeneity -> +30% Shannon entropy | Mann-Whitney U, Config A vs B |
| H2 | RAG -> personality stability | Compare IP, Config B vs C |
| H3 | Polarized sources -> consensus resistance | Flip rate by source category |
| H4 | Tipping point exists | CUSUM on vote time series |
| H5 | Fine-tuning -> coherence | IP + semantic coherence, Config C vs D |

### 6.2 — Visualization & Figures

- Publication-quality figures:
  - Convergence curves (4 configs overlaid)
  - Heatmaps of influence matrices
  - Community detection evolution over rounds
  - Box plots of metrics across 10 repetitions
  - DTW distance matrices between configs

### 6.3 — Realism Validation

- Collect Pew/Gallup polling data on WW3 risk, Iran-Israel, BRICS
- Compute Realism Score (Pearson correlation)

**Deliverables**: All hypotheses tested, figures generated, statistical results documented.

---

## Phase 7: Report & Open Source (Sem 15-16)

### 7.1 — Report Writing

Follow structure from spec Section 13 (~100 pages total):

| Section | Content | Volume |
|---------|---------|--------|
| Ch.1 — Introduction et Etat de l'Art | Multi-agent debate, LLM-as-judge, opinion models | 15 pages |
| Ch.2 — Modelisation Formelle | State space, transition matrix, convergence theorems | 10 pages |
| Ch.3 — Architecture et Implementation | Technical description, UML diagrams | 15 pages |
| Ch.4 — Protocole Experimental | 4 configs, 3 subjects, 120 runs, variable control | 8 pages |
| Ch.5 — Resultats et Analyse | Tables, graphs, heatmaps, statistical tests | 20 pages |
| Ch.6 — Discussion | Limits, biases, reproducibility, implications | 8 pages |
| Ch.7 — Conclusion | Contributions, open-source, perspectives | 4 pages |
| Annexes | Full transcripts, system prompts, configs, source code | 20+ pages |

### 7.2 — Open Source Package

- Clean code, docstrings, README
- Reproducibility: Docker Compose one-command setup
- Dataset release: 120 debates with annotations

**Deliverables**: Final report, open-source repository, presentation slides.

---

## Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| API downtime / rate limits | HIGH | Fallback models, exponential backoff, distributed runs |
| Persona convergence (all agents sound the same) | HIGH | Strong system prompts, IP monitoring, fine-tuning |
| Scraper blocking (paywalls, bot detection) | MEDIUM | Proxy rotation, RSS fallback, alternative sources |
| API cost overrun | MEDIUM | Budget caps, 6/12 local models, cost tracking |
| RAG reinforcing bias instead of grounding | MEDIUM | Cross-injection of contradictory chunks |
| Local model quality (Phi-3 too weak) | LOW | Expected — Phi-3 deliberately small for "Citoyen Lambda" |
| University GPU access delays | MEDIUM | Design router to work API-only first; add local later |

---

## Critical Path & Dependencies

```
Phase 0 (Infra) ----> Phase 1 (Scraping) ----> Phase 2 (RAG + Router)
                                                       |
Phase 0 (Infra) ----> Phase 2 (Router) ----> Phase 3 (Orchestrator)
                                                       |
                                              Phase 4 (Analytics + Dashboard)
                                                       |
                                              Phase 5 (Fine-tuning + 120 Runs)
                                                       |
                                              Phase 6 (Statistical Analysis)
                                                       |
                                              Phase 7 (Report)
```

Phases 1 and 2 can partially overlap (scraping can start while RAG is being built). Phase 4's frontend can be developed in parallel with Phase 3's backend.

---

## Estimated Complexity: HIGH

- 7 major subsystems (scraping, RAG, router, orchestrator, analytics, API, frontend)
- 7+ LLM providers to integrate
- 60+ media sources to scrape
- 120 experimental runs to manage
- Rigorous mathematical framework
- Budget: 150-220 EUR
