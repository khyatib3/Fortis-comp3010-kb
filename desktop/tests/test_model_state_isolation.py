"""Regression tests for test-suite isolation from real user Fortis data.

Running pytest (including via setup.ps1) must never read or overwrite the
real %APPDATA%/Fortis model selection state or data directories.
"""
import os


def test_suite_data_paths_are_inside_temp_root():
    from core.config import settings

    data_root = os.path.abspath(os.environ["FORTIS_DATA_DIR"])
    paths = [
        settings.models_dir,
        settings.chroma_persist_dir,
        settings.upload_dir,
        settings.report_dir,
        settings.db_path,
    ]
    for path in paths:
        assert os.path.commonpath([data_root, os.path.abspath(path)]) == data_root


def test_set_selection_uses_monkeypatched_models_dir(tmp_path, monkeypatch):
    from core.config import settings
    from engine import model_manager

    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    model_path = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    model_path.write_bytes(b"fake gguf")

    assert model_manager.current_selection() is None
    model_manager.set_selection(str(model_path))

    state_file = tmp_path / "active_model.json"
    assert state_file.is_file()
    assert model_manager.current_selection() == os.path.abspath(str(model_path))
    assert model_manager.current_tier() == "4b"


def test_remove_selected_model_deletes_state_in_same_dir(tmp_path, monkeypatch):
    from core.config import settings
    from engine import model_manager

    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    model_path = tmp_path / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    model_path.write_bytes(b"fake gguf")
    model_manager.set_selection(str(model_path))

    model_manager.remove_model(str(model_path))

    assert not model_path.exists()
    assert not (tmp_path / "active_model.json").exists()
    assert model_manager.current_selection() is None
