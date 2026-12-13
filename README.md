# Agentic Document Searcher

[![CI](https://github.com/azmidanishkamal/Agentic-Document-Searcher/actions/workflows/ci.yml/badge.svg)](https://github.com/azmidanishkamal/Agentic-Document-Searcher/actions/workflows/ci.yml)

An agentic RAG system that answers questions about SEC annual filings, built to compare **Pinecone and Weaviate** as vector database backends. It measures answer quality, retrieval quality, latency and cost with an evaluation harness that runs in CI.

**Key takeaway:** at this scale, the choice of vector database barely changes answer quality: in every retrieval mode, Pinecone and Weaviate get the same 19 of 20 questions right in their comparison runs. What changes what the agent *finds* is the retrieval method (hybrid search, reranking) and the agent's grade-and-retry loop. The one question no setup answers, q09, needs multi-step search: first discover which items the question is about, then look each one up.

**At a glance**

- **Corpus:** the last three annual reports (10-K, or 40-F for Cameco) of four nuclear-energy companies: **Constellation Energy, Cameco, NuScale Power and Centrus Energy**. That's 12 filings for fiscal years 2023–2025, split into 3,475 chunks and loaded into both backends.
- **Agent:** a LangGraph loop that retrieves, **grades whether the evidence covers every part of the question**, rewrites the search for whatever is missing, and then answers with citations, or declines if the filings don't say.
- **Benchmark:** 2 backends × 3 retrieval modes (dense, hybrid, hybrid + Cohere rerank), scored on a 20-question golden set that was checked by hand against the filings.
- **Result:** every config answers **19/20** questions correctly in its comparison run. Retrieval ranges from 14/17 to 16/17, and **reranking brings both backends to 16/17**. A full 20-question run costs **$0.83–$1.01**.
- **Stack:** Python 3.11+, LangGraph, OpenAI (`gpt-5.4`, `text-embedding-3-small`), Pinecone, Weaviate, Cohere Rerank, `rank_bm25`, GitHub Actions.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (src/ingestion)"]
        A[SEC EDGAR<br/>10-K / 40-F] --> B[Parse HTML]
        B --> C[Chunk<br/>700 tokens, 100 overlap]
        C --> D[Embed<br/>text-embedding-3-small]
        D --> P[(Pinecone)]
        D --> W[(Weaviate)]
    end

    subgraph Retrieval["Retrieval (src/retrieval)"]
        Q[Search query] --> DE[Dense<br/>cosine similarity]
        Q --> WKW[Keyword, Weaviate:<br/>native BM25]
        Q --> PKW[Keyword, Pinecone:<br/>local rank_bm25 index<br/>over cached chunk text]
        DE --> F[RRF fusion]
        WKW --> F
        PKW --> F
        F --> R[Cohere rerank<br/>hybrid_reranked only]
    end

    P -.-> DE
    W -.-> DE
    W -.-> WKW
    P -. "text cached once<br/>in .cache/bm25" .-> PKW
```

The agent (`src/agent`) wraps retrieval in a grade-and-retry loop:

```mermaid
flowchart LR
    S([Question]) --> RT[retrieve]
    RT --> G{grade}
    G -- "sufficient" --> GEN[generate]
    G -- "insufficient,<br/>retries left" --> RF[reformulate]
    RF --> RT
    G -- "insufficient,<br/>retries used up" --> GEN
    GEN --> E([Answer + citations<br/>or decline])
```

- **retrieve** searches the chosen backend in one of three modes, returning 5 results:
  - **dense:** vector similarity only.
  - **hybrid:** dense plus BM25 keyword search, merged with reciprocal rank fusion (RRF, k=60).
  - **hybrid_reranked:** hybrid, then Cohere `rerank-v3.5` reorders the merged results.

  Fusion is the same code for both backends. Only the keyword search differs: Weaviate has native BM25, and Pinecone uses a local `rank_bm25` index whose corpus is cached on disk.
- **grade** splits the question into required parts (each company, each fiscal year, each metric). It judges the evidence sufficient only if every part is supported.
- **reformulate** writes a new search aimed only at the unsupported parts. Chunks the grader already accepted are kept across retries, so a narrow retry doesn't lose the half of the answer already found. There are at most 2 retries.
- **generate** answers from the retrieved chunks. Citations (company, fiscal year, form, URL) are built from chunk metadata, never from model output, so they can't be invented. If the filings don't contain the answer, the agent declines.

## Results

All runs use the same 20-question golden set with `gpt-5.4` as both agent and judge. The full comparison, with sources, per-question verdicts and the judge's reasons, is in [`eval_data/m4_comparison.md`](eval_data/m4_comparison.md).

| Backend | Retrieval mode | Answers | Retrieval | Mean latency | Cost / run |
|---|---|---|---|---|---|
| Weaviate | dense | 19/20 | 14/17 | 8.54 s | $0.90 |
| Pinecone | dense | 19/20 | 14/17 | 9.00 s | $0.83 |
| Weaviate | hybrid | 19/20 | 16/17 | 9.29 s | $0.92 |
| Pinecone | hybrid | 19/20* | 14/17* | 7.68 s† | $0.87 |
| Weaviate | hybrid + rerank | 19/20 | 16/17 | 10.04 s | $1.01 |
| Pinecone | hybrid + rerank | 19/20 | 16/17 | 10.14 s | $0.99 |

Every row is a single comparison run. Pinecone hybrid also has two repeat runs:

- \* Across its three runs, Pinecone hybrid scored 19, 18 and 19/20 on answers and 14, 15 and 14/17 on retrieval.
- † Mean of the two repeat runs. The comparison run's mean (10.97 s) is inflated because its first question also built the BM25 cache, a one-off step of about 69 s. These runs were measured two months after the other rows, so compare their latency with caution.

In every config's comparison run, the one answer miss is q09; one Pinecone hybrid repeat also missed q12. Retrieval is scored on the 17 answerable questions, since the 3 unanswerable ones have nothing to find.

**Findings**

1. **Reranking makes the two backends equal.** With dense retrieval both backends score 14/17 on retrieval, and with hybrid + rerank both score 16/17. The Pinecone hybrid + rerank result held across three repeated runs. In between, plain hybrid on Pinecone scored 14, 15 and 14/17 across three runs, below Weaviate hybrid's 16/17 each time. However, **Weaviate hybrid ran only once**, and the questions Pinecone hybrid misses change from run to run, so the gap is consistent but small and unconfirmed. The fusion code is shared, so if the gap is real it comes from the keyword search (Weaviate's native BM25 vs the local `rank_bm25` index).
2. **Hybrid search helps with exact figures in tables.** Question q15 asks how Cameco's uranium production changed from 2023 to 2024. The full answer needs Cameco's per-mine production table (McArthur River/Key Lake 9.4 → 14.2 M lbs, Cigar Lake 8.2 → 9.2 M lbs). Dense retrieval missed that table on both backends. Weaviate hybrid and hybrid + rerank on both backends found it, and plain Pinecone hybrid found it in 1 of its 3 runs. Simple single-figure table questions (q02–q05) pass in every config, dense included.
3. **The retry loop rescues q12, when the grader triggers it.** q12 compares how Constellation and Cameco describe nuclear fuel supply risk. In all 4 hybrid + rerank runs, the grader sent q12 back for one targeted retry, and retrieval then passed. Without reranking, the grader never asked for a retry. The first search found Constellation's statement that it doesn't expect trouble getting fuel in only 1 of 6 dense and hybrid runs. When the statement was missing, retrieval failed, and in one Pinecone hybrid run the answer failed too.
4. **q09 is a known multi-hop limitation.** It asks for Constellation's largest growth initiatives and the dollar size of each, without naming them. The agent has to discover the Crane restart and the Calpine acquisition before it can look up their scale. Instead its retries latch onto an older capital-spending excerpt. It fails in every config, and the agent declines rather than guess. A prompt change to fix it was tried and reverted. The comparison doc describes the cause and two planned fixes: a discovery step before lookup, and filtering by fiscal year.

## How evaluation works

The harness lives in `src/eval`.

- **Golden set** ([`eval_data/golden_set.jsonl`](eval_data/golden_set.jsonl)): 20 questions across 7 types. Each answer was checked by hand against the source filing and is stored with the supporting text and chunk IDs.

  | Question type | Count |
  |---|---|
  | Single-fact lookup | 3 |
  | Single-fact lookup from a table | 4 |
  | Multi-chunk synthesis | 3 |
  | Cross-company comparison | 2 |
  | Exact-term keyword | 2 |
  | Change over time | 3 |
  | Unanswerable (e.g. "Does Centrus have lithium mining operations?") | 3 |

- **Three ways to score an answer:**
  - **Reference** (15 questions): an LLM judge compares the answer with the verified golden answer.
  - **Rubric** (2 open-ended questions): the answer must cover every required point. Optional credit points can add credit but never cause a fail.
  - **Negative** (3 unanswerable questions): the answer passes only if the agent declines. Answering is counted as making things up.
- **Retrieval score:** for the 17 answerable questions, a judge checks whether the retrieved chunks actually contain the facts the answer needs, separately from whether the answer passed.
- **Repeated runs:** GPT-5 models don't take a temperature setting, so runs vary. `--runs N` repeats a config and writes an aggregate with the pass-rate range and the questions whose verdict flips. How much a config varies differs a lot:
  - The Pinecone hybrid + rerank baseline scored 19/20 answers and 16/17 retrieval in all three of its runs, with no flipping questions and q09 failing every time.
  - Plain Pinecone hybrid flipped verdicts on q12, q15 and q16 across its three runs.
- **Cost and latency:** every run records token usage, rerank calls, latency (mean, p50 and max) and dollar cost (pricing in `src/eval/cost.py`).

## CI and the live eval

- **CI** ([`ci.yml`](.github/workflows/ci.yml)) runs on every push and PR: `ruff check`, `ruff format --check` and `pytest` on Python 3.11 and 3.14. Network access is blocked and there are no API keys, so unit tests can never reach a live service.
- **Live eval** ([`eval.yml`](.github/workflows/eval.yml)) is started manually because it costs real money (about $0.30 per run by default). By default it runs Pinecone dense on 7 golden questions, one per type (q09 excluded), and compares the results with a committed baseline in `eval_data/baselines/ci/`.
  - **Fails when** any question that passed in the baseline now fails. A failing question is rerun once first, since one LLM run can flip on a borderline question.
  - **One at a time:** live runs never run in parallel, because the Cohere trial key allows 10 calls per minute.
  - **Least-privilege secrets:** only the chosen backend's credentials are exposed to the job.
- **Health check:** `python -m src.health_check` is a pre-flight check that costs a fraction of a cent. Run it before any live run. It checks:
  - the OpenAI model and embeddings
  - the Cohere key, without spending a rerank call
  - Pinecone's index config, vector count and one minimal query; a 429 here means the free tier's monthly read limit is used up
  - the local BM25 cache
  - Weaviate's collection and object count

  `--require-weaviate` fails if Weaviate is unreachable; `--skip-weaviate` skips it, since the sandbox expires every 14 days.

## Running it locally

```bash
pip install -e ".[dev]"
cp .env.example .env    # OpenAI, Pinecone, Weaviate and Cohere keys, plus an EDGAR User-Agent

# Unit tests and lint (no network, no keys needed)
pytest
ruff check . && ruff format --check .

# Check the live services before spending anything
python -m src.health_check

# Ingest: --dry-run fetches, parses and chunks without embedding (no API cost)
python -m src.ingestion.cli --dry-run
python -m src.ingestion.cli --stores pinecone,weaviate

# Evaluate one backend + retrieval mode on the golden set
python -m src.eval.cli --backend pinecone --retrieval-mode hybrid_reranked
python -m src.eval.cli --backend pinecone --retrieval-mode dense --questions q01,q02 --runs 3
```

To ask the agent a question from Python:

```python
from dotenv import load_dotenv
from src.agent.graph import answer_question

load_dotenv()
result = answer_question(
    "How did Cameco's total uranium production change from 2023 to 2024?",
    retrieval_mode="hybrid_reranked",
    backend="pinecone",
)
print(result["answer"])
for citation in result["citations"]:
    print(citation["company"], citation["fiscal_year"], citation["source_url"])
```

Pinecone's free tier has a 1 GB monthly read limit. Pinecone hybrid search downloads the index's text once to build its BM25 corpus, then caches it in `.cache/bm25/`. Dense mode avoids that download entirely.

## Repository layout

| Path | What's there |
|---|---|
| `src/ingestion/` | EDGAR client, HTML parsing, chunking, embedding, and loading into both backends |
| `src/retrieval/` | Dense / hybrid / reranked search with a swappable backend, RRF fusion, BM25 |
| `src/agent/` | LangGraph agent: retrieve → grade → reformulate → generate |
| `src/eval/` | Golden-set runner, LLM judges, scoring, cost, aggregation over repeated runs, CI regression check |
| `src/health_check.py` | Pre-flight check of the live services |
| `eval_data/` | Golden set, backend comparison, committed baselines |
| `tests/` | Unit tests (offline; no API calls) |

## Limitations

- **Small eval set:** 20 questions, 17 of them with a retrieval verdict. One question moves answer accuracy by 5 points and retrieval by about 6, so small differences between configs shouldn't be over-read.
- **Same model as agent and judge:** `gpt-5.4` answers the questions and also judges them, so the judge may favor answers phrased the way it would phrase them (self-preference). Judging against hand-checked reference answers and rubrics limits this but doesn't remove it. Unanswerable questions don't depend on the judge: they're scored on whether the agent declined.
- **Most configs ran once:** only Pinecone hybrid and Pinecone hybrid + rerank have repeated runs. The other four results are single runs.
- **Latency isn't production latency:** it includes OpenAI API calls and was measured against free-tier Pinecone and a Weaviate Cloud sandbox from a local machine. Treat it as a relative comparison between configs, not as expected production response times.

## Roadmap

- **Guardrails and red-teaming:** input and output guardrails for the agent, plus adversarial testing of them.
- **MCP server:** expose retrieval and evaluation as MCP tools so other agents can search the filings and run evals (`src/mcp_server/`).
