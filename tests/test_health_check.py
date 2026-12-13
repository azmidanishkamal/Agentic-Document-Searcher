import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import health_check as hc
from src.health_check import CheckResult
from src.ingestion.config import EmbeddingConfig, IndexConfig

_INDEX = IndexConfig()
_EMBED = EmbeddingConfig()


class _ApiError(Exception):
    def __init__(self, message: str, *, status: int | None = None, status_code=None):
        super().__init__(message)
        self.status = status
        self.status_code = status_code


# --- env -----------------------------------------------------------------------


def test_env_ok_without_weaviate() -> None:
    env = {name: "x" for name in hc.REQUIRED_ENV}
    result = hc.check_env(env)
    assert result.status == "OK"
    assert "Weaviate check will be skipped" in result.detail


def test_env_reports_missing_keys_without_values() -> None:
    result = hc.check_env({"OPENAI_API_KEY": "sk-secret"})
    assert result.status == "FAIL"
    assert "PINECONE_API_KEY" in result.detail and "COHERE_API_KEY" in result.detail
    assert "sk-secret" not in result.detail


# --- openai --------------------------------------------------------------------


def _openai(dims: int = _EMBED.dimensions) -> MagicMock:
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1] * dims)]
    )
    return client


def test_openai_ok_returns_probe_vector() -> None:
    result, vector = hc.check_openai(_openai(), "gpt-5.4", _EMBED)
    assert result.status == "OK"
    assert vector is not None and len(vector) == _EMBED.dimensions


def test_openai_missing_model_fails_without_embedding() -> None:
    client = _openai()
    client.models.retrieve.side_effect = _ApiError("not found", status_code=404)
    result, vector = hc.check_openai(client, "gpt-5.4", _EMBED)
    assert result.status == "FAIL" and "not available" in result.detail
    assert vector is None
    client.embeddings.create.assert_not_called()


def test_openai_wrong_dimensions_fails() -> None:
    result, vector = hc.check_openai(_openai(dims=3072), "gpt-5.4", _EMBED)
    assert result.status == "FAIL" and vector is None


# --- cohere --------------------------------------------------------------------


def test_cohere_ok_without_rerank_call() -> None:
    client = MagicMock()
    assert hc.check_cohere(client).status == "OK"
    client.models.get.assert_called_once_with("rerank-v3.5")
    client.rerank.assert_not_called()


def test_cohere_bad_key() -> None:
    client = MagicMock()
    client.models.get.side_effect = _ApiError("invalid api token", status_code=401)
    result = hc.check_cohere(client)
    assert result.status == "FAIL" and "key rejected" in result.detail


# --- pinecone ------------------------------------------------------------------


def _pinecone(
    *,
    count: int = hc.EXPECTED_CHUNKS,
    dimension: int = _INDEX.dimension,
    query_error: Exception | None = None,
) -> tuple[MagicMock, MagicMock]:
    client = MagicMock()
    client.describe_index.return_value = SimpleNamespace(
        dimension=dimension, metric=_INDEX.metric, status={"ready": True}
    )
    index = MagicMock()
    index.describe_index_stats.return_value = SimpleNamespace(total_vector_count=count)
    if query_error is not None:
        index.query.side_effect = query_error
    else:
        index.query.return_value = SimpleNamespace(matches=[SimpleNamespace(id="c1")])
    client.Index.return_value = index
    return client, index


def test_pinecone_ok_runs_one_small_query() -> None:
    client, index = _pinecone()
    result, count = hc.check_pinecone(client, _INDEX, [0.1] * _INDEX.dimension)
    assert result.status == "OK" and count == hc.EXPECTED_CHUNKS
    kwargs = index.query.call_args.kwargs
    assert kwargs["top_k"] == 1 and kwargs["include_metadata"] is False
    index.close.assert_called_once()


def test_pinecone_429_points_at_egress_limit() -> None:
    client, index = _pinecone(query_error=_ApiError("Too Many Requests", status=429))
    result, _ = hc.check_pinecone(client, _INDEX, [0.1] * _INDEX.dimension)
    assert result.status == "FAIL" and "egress" in result.detail
    index.close.assert_called_once()


def test_pinecone_count_mismatch_warns() -> None:
    client, _ = _pinecone(count=3000)
    result, count = hc.check_pinecone(client, _INDEX, [0.1] * _INDEX.dimension)
    assert result.status == "WARN" and count == 3000


def test_pinecone_dimension_mismatch_fails_before_querying() -> None:
    client, index = _pinecone(dimension=3072)
    result, _ = hc.check_pinecone(client, _INDEX, [0.1] * _INDEX.dimension)
    assert result.status == "FAIL" and "dimension" in result.detail
    index.query.assert_not_called()


def test_pinecone_without_probe_vector_warns_and_skips_query() -> None:
    client, index = _pinecone()
    result, _ = hc.check_pinecone(client, _INDEX, None)
    assert result.status == "WARN"
    index.query.assert_not_called()


# --- bm25 cache ----------------------------------------------------------------


def _write_cache(cache_dir: Path, count: int) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "index": _INDEX.name,
        "vector_count": count,
        "documents": [{"id": f"c{i}", "metadata": {"text": "x"}} for i in range(count)],
    }
    (cache_dir / f"{_INDEX.name}_{count}.json").write_text(json.dumps(payload))


def test_bm25_cache_present(tmp_path: Path) -> None:
    _write_cache(tmp_path, 3)
    result = hc.check_bm25_cache(tmp_path, _INDEX.name, 3)
    assert result.status == "OK" and not result.required


def test_bm25_cache_missing_warns(tmp_path: Path) -> None:
    result = hc.check_bm25_cache(tmp_path, _INDEX.name, 3)
    assert result.status == "WARN" and "downloads the whole index" in result.detail


def test_bm25_cache_stale_count_warns(tmp_path: Path) -> None:
    _write_cache(tmp_path, 2)
    assert hc.check_bm25_cache(tmp_path, _INDEX.name, 3).status == "WARN"


# --- weaviate ------------------------------------------------------------------


def _weaviate(count: int = hc.EXPECTED_CHUNKS, exists: bool = True) -> MagicMock:
    client = MagicMock()
    client.is_ready.return_value = True
    client.collections.exists.return_value = exists
    client.collections.get.return_value.aggregate.over_all.return_value = (
        SimpleNamespace(total_count=count)
    )
    return client


def test_weaviate_unreachable_is_not_blocking_by_default() -> None:
    def connect():
        raise ConnectionError("name resolution failed")

    result = hc.check_weaviate(connect, "SEC10KFilings")
    assert result.status == "FAIL" and "expired" in result.detail
    assert not result.blocking


def test_weaviate_unreachable_blocks_when_required() -> None:
    def connect():
        raise ConnectionError("down")

    assert hc.check_weaviate(connect, "SEC10KFilings", required=True).blocking


def test_weaviate_ok_and_closes_client() -> None:
    client = _weaviate()
    result = hc.check_weaviate(lambda: client, "SEC10KFilings")
    assert result.status == "OK"
    client.close.assert_called_once()


def test_weaviate_missing_collection() -> None:
    client = _weaviate(exists=False)
    result = hc.check_weaviate(lambda: client, "SEC10KFilings")
    assert result.status == "FAIL" and "re-ingest" in result.detail
    client.close.assert_called_once()


# --- report / exit code --------------------------------------------------------


def test_report_and_exit_code(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    results = [
        CheckResult("pinecone", "OK", "fine"),
        CheckResult("weaviate", "FAIL", "expired", required=False),
    ]
    monkeypatch.setattr(hc, "run_checks", lambda **_: results)
    assert hc.main([]) == 0
    out = capsys.readouterr().out
    assert "(optional)" in out and "All required checks passed." in out

    results.append(CheckResult("cohere", "FAIL", "bad key"))
    assert hc.main([]) == 1
    assert "FAILED: cohere" in capsys.readouterr().out
