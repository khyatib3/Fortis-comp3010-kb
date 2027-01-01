"""Stage 1 model-batch regression tests: CPU-tier gating via RAM floors,
unified tier matching, real download progress, tier n_ctx application on
download/select/startup-load, busy-download handling, recursive model
discovery, and non-blocking first load. All offline/mocked."""
import asyncio
import os
import threading

import pytest


@pytest.fixture
def restore_n_ctx():
    from core.config import settings
    saved = settings.n_ctx
    yield settings
    settings.n_ctx = saved


def _hw(ram, vram):
    from engine.hardware import Hardware
    return Hardware(ram_gb=ram, vram_gb=vram, has_nvidia=vram > 0)


# ---- tier_fits_hardware -----------------------------------------------------

def test_tier_fits_cpu_only_with_enough_ram():
    from engine.model_manager import TIERS, tier_fits_hardware
    hw = _hw(16.0, 0.0)
    assert tier_fits_hardware(TIERS["4b"], hw) is True
    assert tier_fits_hardware(TIERS["8b-llama"], hw) is True


def test_tier_rejected_cpu_only_without_ram():
    from engine.model_manager import TIERS, tier_fits_hardware
    hw = _hw(8.0, 0.0)
    assert tier_fits_hardware(TIERS["4b"], hw) is False
    assert tier_fits_hardware(TIERS["8b-llama"], hw) is False
    assert tier_fits_hardware(TIERS["2b"], hw) is True


def test_tier_fits_via_vram_even_with_low_ram():
    from engine.model_manager import TIERS, tier_fits_hardware
    hw = _hw(4.0, 6.0)
    assert tier_fits_hardware(TIERS["8b-llama"], hw) is True
    assert tier_fits_hardware(TIERS["7b-r1"], hw) is True


def test_tier_status_runnable_uses_ram_on_cpu_machine(tmp_path, monkeypatch):
    from core.config import settings
    from engine.model_manager import tier_status
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    st = tier_status(_hw(16.0, 0.0))
    assert st["4b"]["runnable"] is True
    assert st["4b"]["min_ram_gb"] == 16
    st8 = tier_status(_hw(8.0, 0.0))
    assert st8["4b"]["runnable"] is False
    assert st8["0.8b"]["runnable"] is True


# ---- unified tier matching ---------------------------------------------------

def test_find_downloaded_tier_uses_match_patterns(tmp_path, monkeypatch):
    from core.config import settings
    from engine.model_manager import find_downloaded_tier
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    f = tmp_path / "Llama-3.1-8B-Q3_K_M-GGUF.gguf"
    f.write_bytes(b"fake")
    assert find_downloaded_tier("8b-llama") == str(f)
    assert find_downloaded_tier("7b-coder") is None


# ---- download_tier progress + concurrency ------------------------------------

def test_download_tier_reports_progress_and_applies_context(tmp_path, monkeypatch, restore_n_ctx):
    import engine.model_manager as mm
    from core.config import settings
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    monkeypatch.setattr(mm, "_pick_gguf_file", lambda repo, quant="q4_k_m": "model.gguf")
    dest = tmp_path / "model.gguf"
    dest.write_bytes(b"fake gguf")
    seen = {}
    fractions = []

    def fake_download(repo_id, filename, local_dir, tqdm_class=None, **kw):
        seen["tqdm_class"] = tqdm_class
        seen["kw"] = kw
        bar = tqdm_class(total=100, initial=0, desc="model.gguf", unit="B")
        bar.update(40)
        fractions.append(dict(mm._DOWNLOADING)["progress"])
        bar.update(60)
        fractions.append(dict(mm._DOWNLOADING)["progress"])
        return str(dest)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    try:
        path = mm.download_tier("8b-llama")
        assert path == str(dest)
        assert seen["tqdm_class"] is not None
        assert "resume_download" not in seen["kw"]
        assert fractions == [pytest.approx(0.4), pytest.approx(1.0)]
        assert mm.download_progress()["done"] is True
        assert mm.download_progress()["progress"] == 1.0
        assert settings.n_ctx == 12288
        assert mm.current_tier() == "8b-llama" or mm.current_selection() == str(dest)
    finally:
        mm._DOWNLOADING.update(tier=None, progress=0.0, error=None, done=True)


def test_download_tier_rejects_concurrent(monkeypatch):
    import engine.model_manager as mm
    mm._DOWNLOADING.update(tier="2b", progress=0.5, error=None, done=False)
    try:
        with pytest.raises(RuntimeError, match="already in progress"):
            mm.download_tier("4b")
        assert mm.download_progress()["tier"] == "2b"
    finally:
        mm._DOWNLOADING.update(tier=None, progress=0.0, error=None, done=True)


# ---- server endpoints ----------------------------------------------------------

def test_download_endpoint_busy_for_other_tier(monkeypatch, tmp_path):
    import engine.model_manager as mm
    from core.config import settings
    from fastapi.testclient import TestClient
    from server.app import app
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    monkeypatch.setattr(mm, "find_downloaded_tier", lambda tier: None)
    monkeypatch.setattr(mm, "download_progress",
                        lambda: {"tier": "2b", "progress": 0.5, "error": None, "done": False})
    with TestClient(app) as client:
        r = client.post("/api/model/download/4b")
    assert r.status_code == 200
    assert r.json() == {"status": "busy", "active_tier": "2b"}


def test_download_endpoint_already_downloaded_selects_and_sets_ctx(monkeypatch, tmp_path, restore_n_ctx):
    import engine.model_manager as mm
    from core.config import settings
    from fastapi.testclient import TestClient
    from server.app import app
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    f = tmp_path / "Llama-3.1-8B-Q3_K_M-GGUF.gguf"
    f.write_bytes(b"fake")
    try:
        with TestClient(app) as client:
            r = client.post("/api/model/download/8b-llama")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "already_downloaded"
        assert body["path"] == str(f)
        assert settings.n_ctx == 12288
        assert mm.current_selection() == str(f)
    finally:
        mm.remove_model(str(f))


def test_model_status_endpoint_tiers_have_runnable(monkeypatch, tmp_path):
    from core.config import settings
    from fastapi.testclient import TestClient
    from server.app import app
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    with TestClient(app) as client:
        r = client.get("/api/model/status")
    assert r.status_code == 200
    tiers = r.json()["tiers"]
    for entry in tiers.values():
        assert "runnable" in entry and "min_ram_gb" in entry


# ---- recursive discovery + load-time context -----------------------------------

def test_current_model_path_finds_nested_gguf(tmp_path, monkeypatch):
    from core.config import settings
    import engine.llama_engine as le
    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    monkeypatch.delenv("FORTIS_MODEL_PATH", raising=False)
    sub = tmp_path / "unsloth" / "Qwen"
    sub.mkdir(parents=True)
    nested = sub / "model.gguf"
    nested.write_bytes(b"fake")
    assert le.current_model_path() == str(nested)


def test_load_sync_applies_tier_n_ctx(tmp_path, monkeypatch, restore_n_ctx):
    import sys, types
    import engine.llama_engine as le
    from core.config import settings
    model_path = tmp_path / "Llama-3.1-8B-Q3_K_M-GGUF.gguf"
    model_path.write_bytes(b"x" * 1024)
    monkeypatch.setattr(le, "current_model_path", lambda: str(model_path))
    monkeypatch.delenv("FORTIS_N_CTX", raising=False)
    saved = dict(le._STATE)
    le._STATE.update(model=None, path=None, error=None, offload_level=None)
    constructed = {}

    class FakeLlama:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "ok"}}]}

    fake = types.ModuleType("llama_cpp")
    fake.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setattr(settings, "n_ctx", 8192)
    monkeypatch.setattr(settings, "n_gpu_layers", 0)
    try:
        with le._LOCK:
            le._load_sync()
        assert constructed["n_ctx"] == 12288
        assert settings.n_ctx == 12288
    finally:
        le._STATE.clear()
        le._STATE.update(saved)


def test_ensure_loaded_runs_off_event_loop_thread(monkeypatch):
    import engine.llama_engine as le
    main_ident = threading.get_ident()
    seen = {}

    class FakeLLM:
        def create_chat_completion(self, messages, max_tokens, temperature, stop, stream=False):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_ensure():
        seen["ident"] = threading.get_ident()

    monkeypatch.setattr(le, "ensure_loaded", fake_ensure)
    monkeypatch.setattr(le, "_STATE", {"model": FakeLLM(), "path": "fake.gguf", "error": None, "offload_level": None})
    out = asyncio.run(le.chat([{"role": "user", "content": "hi"}]))
    assert out == "ok"
    assert seen["ident"] != main_ident


def test_model_status_warning_lists_current_tiers(monkeypatch):
    import engine.llama_engine as le
    monkeypatch.setattr(le, "current_model_path", lambda: None)
    monkeypatch.setitem(le._STATE, "model", None)
    monkeypatch.setitem(le._STATE, "error", None)
    msg = le.model_status()
    assert msg is not None
    assert "9B" not in msg
    assert "0.8B" in msg
