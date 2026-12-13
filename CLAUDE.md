# Agentic-Document-Searcher

## Project

An agentic RAG system that retrieves and answers questions over a document
corpus, built to demonstrate production-grade RAG engineering skills for
AI/ML engineering job applications.

## Goal

Benchmark retrieval quality, latency, and cost between Pinecone and Weaviate
as vector DB backends, and build a full evaluation harness (RAGAS + DeepEval)
with a golden Q&A dataset, wired into CI.

## Stack

- Python 3.11+
- LangGraph for agent orchestration
- LangChain for retrieval utilities
- Pinecone and Weaviate as vector DB backends
- RAGAS / DeepEval for evaluation
- GitHub Actions for CI
- MCP for exposing the system as a tool server

## Architecture

- `src/ingestion/` — chunking, embedding, and loading into both DBs
- `src/retrieval/` — hybrid search + reranking, with a swappable backend
- `src/agent/` — the LangGraph agent that decides when/what to retrieve
- `src/eval/` — the evaluation harness
- `src/mcp_server/` — exposes retrieval + eval as MCP tools

## Conventions

Standard Python conventions, type hints everywhere, ruff for linting/formatting,
pytest for testing.

## Workflow rules

- `main` is protected: never push to it directly. Make changes on a new
  branch, push the branch, and open a pull request with `gh pr create`. The
  maintainer merges it once CI passes.
- Run live eval jobs one at a time, never in parallel: the Cohere trial key
  allows 10 calls per minute.
- Before any live run, check the services with `python -m src.health_check`
  (it costs a fraction of a cent and almost no Pinecone egress).
- Pinecone is on the free tier with a 1 GB monthly egress limit. Avoid
  unnecessary Pinecone reads, and prefer dense mode for live checks.
- Don't commit files from `eval_results/`; baselines go in
  `eval_data/baselines/` deliberately.
- M4 evidence lives in `eval_data/m4/`.
- The live eval (eval.yml) defaults to Pinecone dense, gated against
  eval_data/baselines/ci/pinecone_dense.json. If you change the default
  backend or mode, commit a matching baseline in the same PR.

## Current milestone
M1–M4 done; README published. Next, in order:
1. Guardrails / red-teaming: add injection, investment-advice and off-topic
   question types to the golden set, scored like negatives; measure before
   and after adding defenses; update the README.
2. MCP server (src/mcp_server/): thin wrapper over answer_question with
   search and answer tools; README section.
3. Long write-up.
Notes: Weaviate sandbox expires ~Dec 26, 2026. Re-ingesting after Jan 1,
2027 needs --years-back 4. Future work: q09 discovery step + fiscal-year
filter; re-judge with a different model; repeat single-run configs.

## Corpus

Public financial filings (10-Ks and earnings reports). The initial dataset
will be SEC filings pulled via EDGAR's public API/full-text search, likely
starting with a handful of companies across a couple of sectors to keep the
eval set manageable.
