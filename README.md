# 12 Angry Agents

[![CI](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_geopol/actions/workflows/ci.yml)

Multi-agent geopolitical debate simulation: 12 LLM agents (7 providers), each grounded
by its own media corpus via RAG, debate geopolitical questions in structured rounds.
Opinion dynamics are analysed with a DeGroot/Shannon/influence-graph framework.

> Academic project — M1 BDIA, Université de Bourgogne. See `PLAN.md` and
> `Projet1_12_Angry_Agents_Geopolitique.pdf` for the full design and research questions.

## Status

**Phase 0 — scaffolding (API-only first).** Core data contracts, config loading, and the
first metrics are in place with tests. Local GPU models are wired via fallback API models
until a university endpoint is confirmed.

## Quick start

```bash
# 1. Install (needs Python 3.12 — 3.13/3.14 lack ML wheels)
uv python install 3.12
uv sync                      # core deps
uv sync --extra scraping     # + scraping engine (Phase 1)
uv sync --extra ml           # + embeddings / local inference

# 2. Secrets
cp .env.example .env         # fill in provider API keys

# 3. Infrastructure (needs Docker Desktop running)
docker compose up -d         # Postgres + Redis + Qdrant

# 4. Checks
uv run ruff check .
uv run pytest
```

### Tests

```bash
uv run pytest                      # full suite + coverage report
uv run pytest --no-cov -q          # quick run
```

105 tests, all offline: LLM calls go through a fake router, the RAG tests use
an in-memory Qdrant and a dependency-free embedder. The 8 persistence tests
(`tests/test_persistence.py`) need PostgreSQL (`docker compose up -d postgres`)
and are **skipped** when it is not reachable, so the suite is green with or
without Docker (97 passed + 8 skipped vs. 105 passed).

## Architecture (spec §4)

| Subsystem        | Package            | Phase |
|------------------|--------------------|-------|
| Multi-LLM router | `src/router`       | 2     |
| RAG pipeline     | `src/rag`          | 2     |
| Scraping engine  | `src/scraping`     | 1     |
| Orchestrator     | `src/orchestrator` | 3     |
| Agents / prompts | `src/agents`       | 3     |
| Analytics        | `src/analytics`    | 4     |
| API (REST + WS)  | `src/api`          | 4     |
| Schemas          | `src/models`       | 0 ✓   |
| Frontend         | `frontend/`        | 4     |

Config data lives in `config/` (`agents.yaml`, `sources.yaml`, `topics.yaml`).

## Scope note (read before building further)

The reproducibility variable (spec §2.2) conflicts with *live* scraping: the 10
repetitions per config are only comparable against a **frozen corpus snapshot**.
Recommended MVP path: router → orchestrator → 1 debate → metrics → dashboard on
Configs **A/B/C** with a frozen corpus; treat live scraping, fine-tuning (Config D),
and the full 120-run campaign as stretch goals.
