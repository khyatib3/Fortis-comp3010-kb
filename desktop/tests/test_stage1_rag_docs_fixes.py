"""Stage 1 RAG/docs batch regressions: the flat report path must stay
inside MAX_CONTEXT_TOKENS / the model window (otherwise route to
map-reduce), and user-facing docs must describe the actual tier list,
first-use downloads, and standard-level reranking."""
import asyncio
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(rel):
    with open(os.path.join(_ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _routing_setup(monkeypatch, max_context, threshold=100000):
    import core.analysis as analysis
    from core.config import settings
    monkeypatch.setattr(analysis.vectorstore, "list_engagement_files", lambda eid: ["a.txt"])
    monkeypatch.setattr(analysis.vectorstore, "get_document_chunks",
                        lambda eid, fn: ["some document text " * 20])
    monkeypatch.setattr(analysis, "_framework_context_block", lambda: "framework")
    monkeypatch.setattr(settings, "hierarchical_threshold_tokens", threshold)
    monkeypatch.setattr(settings, "max_context_tokens", max_context)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    calls = []

    async def fake_flat(eid, focus=""):
        calls.append("flat")
        return "flat-report"

    async def fake_mr(eid, focus=""):
        calls.append("map_reduce")
        return "mr-report"

    monkeypatch.setattr(analysis, "_generate_flat", fake_flat)
    monkeypatch.setattr(analysis, "_generate_map_reduce", fake_mr)
    return analysis, calls


def test_flat_path_used_when_prompt_fits_budget(monkeypatch):
    analysis, calls = _routing_setup(monkeypatch, max_context=100000)
    out = asyncio.run(analysis._generate_security_report_inner("eng-1"))
    assert out == "flat-report"
    assert calls == ["flat"]


def test_flat_path_avoids_overflow_by_using_map_reduce(monkeypatch):
    # Tiny MAX_CONTEXT_TOKENS: even a small document plus system prompt
    # and framework block busts the budget, so flat must be skipped.
    analysis, calls = _routing_setup(monkeypatch, max_context=10)
    out = asyncio.run(analysis._generate_security_report_inner("eng-1"))
    assert out == "mr-report"
    assert calls == ["map_reduce"]


def test_readme_lists_all_nine_tiers_and_no_stale_9b():
    readme = _read("README.md")
    for needle in ("Qwen3.5 0.8B", "Qwen3.5 2B", "Qwen3.5 4B", "Llama 3.2 3B",
                   "Qwen2.5-Coder 1.5B", "Qwen2.5-Coder 3B", "Llama 3.1 8B",
                   "Qwen2.5-Coder 7B", "DeepSeek-R1 Distill 7B"):
        assert needle in readme, needle
    assert "| 9B |" not in readme


def test_readme_standard_level_documents_reranking_and_downloads():
    readme = _read("README.md")
    assert "Pure Python, no" not in readme
    assert "RERANK_BACKEND=none" in readme
    assert "bge-reranker-base" in readme
    assert "bge-small-en-v1.5" in readme


def test_env_example_has_no_stale_ollama_settings():
    env = _read(".env.example")
    assert not [ln for ln in env.splitlines() if ln.startswith("OLLAMA_")]
    assert "MAX_CONTEXT_TOKENS=6000" in env
    assert "hash-stub" in env


def test_setup_scripts_describe_actual_download_flow():
    for rel in ("setup.ps1", "setup.sh"):
        text = _read(rel)
        assert "First chat message downloads" not in text, rel
        assert "Model dialog" in text, rel
