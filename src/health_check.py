"""Pre-flight health check for the live services the agent and evals depend on.

    python -m src.health_check [--skip-weaviate] [--require-weaviate]

Cheap by design, so it's safe to run before any live eval:

- OpenAI: looks up the agent model (free) and embeds one short probe query
  (a fraction of a cent).
- Cohere: looks up the rerank model, which validates the key without using
  any of the trial key's rerank calls.
- Pinecone: reads index config and stats, then runs one top_k=1 dense query
  without metadata, so it costs almost no egress. A 429 here means the monthly
  read/egress limit hasn't reset yet.
- BM25 cache: checks the local Pinecone keyword-search cache. Without it, the
  first hybrid run downloads the whole index, embeddings included.
- Weaviate: connects, checks the collection and its object count. Optional by
  default because the sandbox expires every 14 days.

Exit code 0 if every required check passed (warnings allowed), 1 otherwise.
Secrets are never printed: only whether each variable is set."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from src.agent.llm import agent_model
from src.ingestion.config import (
    EmbeddingConfig,
    IndexConfig,
    PineconeConfig,
    WeaviateConfig,
)
from src.retrieval.reranking import DEFAULT_COHERE_RERANK_MODEL

# Chunks loaded by M1 ingestion into both backends.
EXPECTED_CHUNKS = 3475
PROBE_QUERY = "Cameco uranium production"

Status = Literal["OK", "WARN", "FAIL", "SKIP"]

REQUIRED_ENV = ("OPENAI_API_KEY", "PINECONE_API_KEY", "COHERE_API_KEY")
WEAVIATE_ENV = ("WEAVIATE_URL", "WEAVIATE_API_KEY")


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    required: bool = True

    @property
    def blocking(self) -> bool:
        return self.required and self.status == "FAIL"


def _http_status(exc: BaseException) -> int | None:
    """HTTP status from an SDK exception: Pinecone uses `status`, OpenAI and
    Cohere use `status_code`."""
    for attr in ("status", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _brief(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text[:200]}"


# --- individual checks -------------------------------------------------------


def check_env(env: dict[str, str] | None = None) -> CheckResult:
    env = dict(os.environ) if env is None else env
    missing = [name for name in REQUIRED_ENV if not env.get(name)]
    weaviate_set = [name for name in WEAVIATE_ENV if env.get(name)]
    weaviate_note = (
        "Weaviate vars set"
        if len(weaviate_set) == len(WEAVIATE_ENV)
        else "Weaviate vars not set (Weaviate check will be skipped)"
    )
    if missing:
        return CheckResult(
            "env", "FAIL", f"missing: {', '.join(missing)}; {weaviate_note}"
        )
    return CheckResult("env", "OK", f"required keys set; {weaviate_note}")


def check_openai(
    client: Any, model: str, config: EmbeddingConfig
) -> tuple[CheckResult, list[float] | None]:
    """Returns the probe embedding too, so the Pinecone check can reuse it
    instead of paying for a second embedding call."""
    try:
        client.models.retrieve(model)
    except Exception as exc:
        status = _http_status(exc)
        hint = " (model not available to this key?)" if status == 404 else ""
        return CheckResult(
            "openai", "FAIL", f"model {model!r}: {_brief(exc)}{hint}"
        ), None
    try:
        response = client.embeddings.create(
            model=config.model, input=[PROBE_QUERY], dimensions=config.dimensions
        )
        vector = list(response.data[0].embedding)
    except Exception as exc:
        return CheckResult("openai", "FAIL", f"embedding: {_brief(exc)}"), None
    if len(vector) != config.dimensions:
        return (
            CheckResult(
                "openai",
                "FAIL",
                f"embedding has {len(vector)} dims, index expects {config.dimensions}",
            ),
            None,
        )
    return (
        CheckResult(
            "openai", "OK", f"model {model!r} available; {config.model} embeds OK"
        ),
        vector,
    )


def check_cohere(client: Any, model: str = DEFAULT_COHERE_RERANK_MODEL) -> CheckResult:
    """Looks up the rerank model: proves the key works and the model is still
    served, without spending one of the trial key's 10 rerank calls/minute."""
    try:
        client.models.get(model)
    except Exception as exc:
        status = _http_status(exc)
        hint = {401: " (key rejected)", 404: " (model not found)"}.get(status, "")
        return CheckResult("cohere", "FAIL", f"model {model!r}: {_brief(exc)}{hint}")
    return CheckResult(
        "cohere", "OK", f"key valid, {model!r} available (no rerank call made)"
    )


def check_pinecone(
    client: Any,
    index_config: IndexConfig,
    probe_vector: list[float] | None,
    expected_chunks: int = EXPECTED_CHUNKS,
) -> tuple[CheckResult, int | None]:
    """Returns the index's vector count too, for the BM25 cache check."""
    name = index_config.name
    try:
        description = client.describe_index(name)
    except Exception as exc:
        hint = " (index missing?)" if _http_status(exc) == 404 else ""
        return CheckResult(
            "pinecone", "FAIL", f"describe_index: {_brief(exc)}{hint}"
        ), None

    problems = []
    if description.dimension != index_config.dimension:
        problems.append(
            f"dimension {description.dimension} != {index_config.dimension}"
        )
    if description.metric != index_config.metric:
        problems.append(f"metric {description.metric!r} != {index_config.metric!r}")
    if not description.status["ready"]:
        problems.append("index not ready")
    if problems:
        return CheckResult("pinecone", "FAIL", "; ".join(problems)), None

    index = client.Index(name)
    try:
        try:
            count = int(index.describe_index_stats().total_vector_count)
        except Exception as exc:
            return CheckResult("pinecone", "FAIL", f"stats: {_brief(exc)}"), None

        if probe_vector is None:
            query_note = "probe query skipped (no embedding: see openai check)"
            query_status: Status = "WARN"
        else:
            try:
                response = index.query(
                    vector=probe_vector, top_k=1, include_metadata=False
                )
            except Exception as exc:
                if _http_status(exc) == 429:
                    return (
                        CheckResult(
                            "pinecone",
                            "FAIL",
                            "query rate-limited (429): the monthly read/egress "
                            "limit has probably not reset yet",
                        ),
                        count,
                    )
                return CheckResult("pinecone", "FAIL", f"query: {_brief(exc)}"), count
            if not response.matches:
                return CheckResult(
                    "pinecone", "FAIL", "query returned no matches"
                ), count
            query_note = "probe query OK (egress available)"
            query_status = "OK"
    finally:
        close = getattr(index, "close", None)
        if callable(close):
            close()

    if count != expected_chunks:
        return (
            CheckResult(
                "pinecone",
                "WARN",
                f"{count} vectors, expected {expected_chunks}; {query_note}",
            ),
            count,
        )
    return CheckResult(
        "pinecone", query_status, f"{count} vectors; {query_note}"
    ), count


def check_bm25_cache(
    cache_dir: Path | None, index_name: str, vector_count: int | None
) -> CheckResult:
    # Imported here so this module doesn't need the Pinecone SDK just to
    # define its checks.
    from src.ingestion.vector_stores.pinecone_store import _read_bm25_cache

    name = "bm25 cache"
    if cache_dir is None:
        return CheckResult(
            name, "WARN", "disabled (PineconeConfig.bm25_cache_dir=None)", False
        )
    if vector_count is None:
        return CheckResult(name, "SKIP", "needs the Pinecone vector count", False)
    path = cache_dir / f"{index_name}_{vector_count}.json"
    documents = _read_bm25_cache(path, index_name, vector_count)
    if documents is None:
        return CheckResult(
            name,
            "WARN",
            f"no valid cache at {path.as_posix()}: the next Pinecone hybrid run "
            "downloads the whole index (embeddings included) to rebuild it",
            False,
        )
    return CheckResult(name, "OK", f"{path.as_posix()} ({len(documents)} docs)", False)


def check_weaviate(
    connect: Callable[[], Any],
    collection_name: str,
    expected_chunks: int = EXPECTED_CHUNKS,
    required: bool = False,
) -> CheckResult:
    try:
        client = connect()
    except Exception as exc:
        return CheckResult(
            "weaviate",
            "FAIL",
            f"cannot connect ({_brief(exc)}): the sandbox has probably expired; "
            "recreate it, update WEAVIATE_URL/WEAVIATE_API_KEY and re-ingest",
            required,
        )
    try:
        if not client.is_ready():
            return CheckResult("weaviate", "FAIL", "cluster not ready", required)
        if not client.collections.exists(collection_name):
            return CheckResult(
                "weaviate",
                "FAIL",
                f"collection {collection_name!r} missing: re-ingest into Weaviate",
                required,
            )
        collection = client.collections.get(collection_name)
        count = collection.aggregate.over_all(total_count=True).total_count
    except Exception as exc:
        return CheckResult("weaviate", "FAIL", _brief(exc), required)
    finally:
        client.close()
    if count != expected_chunks:
        return CheckResult(
            "weaviate", "WARN", f"{count} objects, expected {expected_chunks}", required
        )
    return CheckResult("weaviate", "OK", f"{count} objects", required)


# --- orchestration -----------------------------------------------------------


def _connect_weaviate() -> Any:
    import weaviate
    from weaviate.classes.init import AdditionalConfig, Auth, Timeout

    return weaviate.connect_to_weaviate_cloud(
        cluster_url=os.environ["WEAVIATE_URL"],
        auth_credentials=Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
        additional_config=AdditionalConfig(timeout=Timeout(init=15, query=30)),
    )


def run_checks(
    *,
    skip_weaviate: bool = False,
    require_weaviate: bool = False,
    expected_chunks: int = EXPECTED_CHUNKS,
) -> list[CheckResult]:
    results = [check_env()]

    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI

        openai_result, vector = check_openai(OpenAI(), agent_model(), EmbeddingConfig())
    else:
        openai_result, vector = CheckResult("openai", "SKIP", "no OPENAI_API_KEY"), None
    results.append(openai_result)

    if os.environ.get("COHERE_API_KEY"):
        import cohere

        results.append(
            check_cohere(cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"]))
        )
    else:
        results.append(CheckResult("cohere", "SKIP", "no COHERE_API_KEY"))

    index_config = IndexConfig()
    if os.environ.get("PINECONE_API_KEY"):
        from pinecone import Pinecone

        client = Pinecone()
        try:
            pinecone_result, count = check_pinecone(
                client, index_config, vector, expected_chunks
            )
        finally:
            client.close()
    else:
        pinecone_result, count = (
            CheckResult("pinecone", "SKIP", "no PINECONE_API_KEY"),
            None,
        )
    results.append(pinecone_result)
    results.append(
        check_bm25_cache(PineconeConfig().bm25_cache_dir, index_config.name, count)
    )

    if skip_weaviate:
        results.append(CheckResult("weaviate", "SKIP", "--skip-weaviate", False))
    elif not all(os.environ.get(name) for name in WEAVIATE_ENV):
        results.append(
            CheckResult(
                "weaviate",
                "FAIL" if require_weaviate else "SKIP",
                "WEAVIATE_URL / WEAVIATE_API_KEY not set",
                require_weaviate,
            )
        )
    else:
        results.append(
            check_weaviate(
                _connect_weaviate,
                WeaviateConfig().collection_name,
                expected_chunks,
                require_weaviate,
            )
        )
    return results


def format_report(results: list[CheckResult]) -> str:
    width = max(len(r.name) for r in results)
    lines = []
    for r in results:
        optional = "" if r.required else " (optional)"
        lines.append(f"{r.status:<4}  {r.name:<{width}}  {r.detail}{optional}")
    blocking = [r.name for r in results if r.blocking]
    lines.append("")
    lines.append(
        f"FAILED: {', '.join(blocking)}" if blocking else "All required checks passed."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-weaviate", action="store_true")
    group.add_argument(
        "--require-weaviate",
        action="store_true",
        help="Fail if Weaviate is unreachable (default: report it, don't fail).",
    )
    parser.add_argument("--expected-chunks", type=int, default=EXPECTED_CHUNKS)
    args = parser.parse_args(argv)

    results = run_checks(
        skip_weaviate=args.skip_weaviate,
        require_weaviate=args.require_weaviate,
        expected_chunks=args.expected_chunks,
    )
    print(format_report(results))
    return 1 if any(r.blocking for r in results) else 0


if __name__ == "__main__":
    load_dotenv()
    sys.exit(main())
