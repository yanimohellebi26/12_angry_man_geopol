# 12 Angry Agents — Geopolitical Debate Simulation

## Tagline
Multi-agent LLM debate system where 12 AI agents argue geopolitics, grounded by real-time media via RAG.

## Description
A research-grade multi-agent system where 12 heterogeneous LLM agents (GPT, Claude, Gemini, Grok, DeepSeek, Llama, Qwen…) debate geopolitical questions. Each agent is grounded by a 3-layer RAG pipeline pulling from 60+ multilingual media sources. The system measures opinion dynamics, convergence, and polarization using mathematical metrics (Shannon entropy, Granger causality, DTW).

## Motivation
Studying how AI agents with different architectures and training data form, shift, and polarize opinions on real-world issues — a computational laboratory for opinion dynamics research.

## Tech Stack
- **Backend**: Python, FastAPI, Celery, Redis
- **AI/ML**: LangGraph, LiteLLM, Qdrant (vector DB), Scrapy, Playwright
- **Analysis**: NumPy, SciPy, NetworkX, D3.js
- **Frontend**: Next.js, React, D3.js
- **Database**: PostgreSQL, Qdrant
- **DevOps**: Docker

## Key Features
- 12 heterogeneous LLM agents with distinct reasoning profiles
- 60+ multilingual media source scraping engine (RSS + Playwright)
- 3-layer RAG pipeline (static corpus, dynamic scraping, debate memory)
- Real-time convergence metrics (Shannon entropy, Granger causality, DTW)
- 120 experimental runs with statistical analysis and bootstrap confidence intervals

## Skills Demonstrated
- Multi-agent orchestration with LangGraph
- Advanced RAG architecture design
- Statistical analysis and research methodology
- Web scraping at scale
- Async Python and distributed task processing

## Category
`AI/ML` · `Research` · `NLP` · `Multi-Agent Systems`

## Status
In Progress

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/12_angry_man_geopol
