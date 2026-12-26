# 12 Angry Agents — geopolitical debate simulation

**Tagline.** Twelve LLM agents with geopolitical personas debate a closed question, vote,
and the system measures how their opinions move.

**Description.** The 12 agents run on 9 model families from 7 API providers (LiteLLM), or
all on one model. Every turn follows a JSON contract validated with Pydantic. An optional
RAG step (Qdrant) injects notes from a small frozen corpus, written for the project. A D3
dashboard shows each round: votes, convergence and polarization on signed opinions,
entropy, influence (PageRank) and communities (Louvain).

**Status.** Working prototype, with a [replay demo](https://12-angry-agents.vercel.app) of
three recorded debates. In a comparison of 120 debates on four open-weight models, no effect
of the model mix or of RAG on polarization is established. Live media scraping and fine-tuned agents were planned and have not been built.

**Tech stack.** Python, FastAPI, WebSocket, LiteLLM, Pydantic, Qdrant, PostgreSQL,
SQLAlchemy, NumPy, SciPy, NetworkX, D3.js, Docker, pytest, GitHub Actions.

**Link.** <https://github.com/yanimohellebi26/12_angry_man_geopol>
