"""
GGUF model catalog + download manager for Fortis Desktop.

Tiers are GGUFs from unsloth's HF repos, which publish one file per tier —
small enough to fetch individually, with HTTP resume support via huggingface_hub.

    0.8b      -> unsloth/Qwen3.5-0.8B-GGUF              (~1.0 GB)
    2b        -> unsloth/Qwen3.5-2B-GGUF                (~2.7 GB)
    4b        -> unsloth/Qwen3.5-4B-GGUF                (~3.4 GB)   default tier
    3b-llama  -> bartowski/Llama-3.2-3B-Instruct-GGUF     (~2.0 GB)
    1.5b-coder-> unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF (~1.0 GB)
    3b-coder  -> unsloth/Qwen2.5-Coder-3B-Instruct-GGUF (~1.9 GB)
    8b-llama  -> unsloth/Llama-3.1-8B-Instruct-GGUF      (~3.9 GB)
    7b-coder  -> unsloth/Qwen2.5-Coder-7B-Instruct-GGUF (~3.7 GB)
    7b-r1     -> unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF (~3.6 GB)

Downloads go to core.config.settings.models_dir. The repo file list is
queried at download time so we always grab the actual quantized filename even
if it changes upstream. The active model is recorded in a small JSON state
file next to the weights so the engine knows what to load after restart.
"""
import json
import logging
import os
import threading
from typing import Callable, Dict, List, Optional

from core.config import settings

logger = logging.getLogger(__name__)

TIERS: Dict[str, dict] = {
    "0.8b": {
        "repo": "unsloth/Qwen3.5-0.8B-GGUF",
        "quant": "q4_k_m",
        "size_gb": 1.0,
        "min_vram_gb": 0.0,
        "min_ram_gb": 4,
        "n_ctx": 8192,
        "roles": ["chat"],
        "label": "Qwen3.5 0.8B (fastest, any laptop)",
        "match": ["0.8b"],
    },
    "2b": {
        "repo": "unsloth/Qwen3.5-2B-GGUF",
        "quant": "q4_k_m",
        "size_gb": 2.7,
        "min_vram_gb": 0.0,
        "min_ram_gb": 8,
        "n_ctx": 8192,
        "roles": ["chat", "osint"],
        "label": "Qwen3.5 2B (light)",
        "match": ["-2b", "_2b"],
    },
    "4b": {
        "repo": "unsloth/Qwen3.5-4B-GGUF",
        "quant": "q4_k_m",
        "size_gb": 3.4,
        "min_vram_gb": 3.5,
        "min_ram_gb": 16,
        "n_ctx": 8192,
        "roles": ["chat", "grc", "osint"],
        "label": "Qwen3.5 4B (recommended default)",
        "match": ["-4b", "_4b"],
    },
    "3b-llama": {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "quant": "q4_k_m",
        "size_gb": 1.9,
        "min_vram_gb": 2.0,
        "min_ram_gb": 8,
        "n_ctx": 8192,
        "roles": ["grc", "chat"],
        "label": "Llama 3.2 3B (low-VRAM laptops, long policy context)",
        "match": ["llama-3.2-3b"],
    },
    "1.5b-coder": {
        "repo": "unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "quant": "q4_k_m",
        "size_gb": 1.0,
        "min_vram_gb": 0.0,
        "min_ram_gb": 4,
        "n_ctx": 8192,
        "roles": ["code"],
        "label": "Qwen2.5-Coder 1.5B (code review on CPU-only machines)",
        "match": ["coder-1.5b"],
    },
    "3b-coder": {
        "repo": "unsloth/Qwen2.5-Coder-3B-Instruct-GGUF",
        "quant": "q4_k_m",
        "size_gb": 1.9,
        "min_vram_gb": 2.0,
        "min_ram_gb": 8,
        "n_ctx": 8192,
        "roles": ["code"],
        "label": "Qwen2.5-Coder 3B (code review, 2GB+ VRAM)",
        "match": ["coder-3b"],
    },
    "8b-llama": {
        "repo": "unsloth/Llama-3.1-8B-Instruct-GGUF",
        "quant": "q3_k_m",
        "size_gb": 3.9,
        "min_vram_gb": 5.5,
        "min_ram_gb": 16,
        "n_ctx": 12288,
        "roles": ["chat", "grc", "cti"],
        "label": "Llama 3.1 8B Q3 (RTX 4050-class, 12k context)",
        "match": ["llama-3.1-8b"],
    },
    "7b-coder": {
        "repo": "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        "quant": "q3_k_m",
        "size_gb": 3.7,
        "min_vram_gb": 5.5,
        "min_ram_gb": 16,
        "n_ctx": 12288,
        "roles": ["code"],
        "label": "Qwen2.5-Coder 7B Q3 (deep code analysis)",
        "match": ["coder-7b"],
    },
    "7b-r1": {
        "repo": "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "quant": "q3_k_m",
        "size_gb": 3.6,
        "min_vram_gb": 5.5,
        "min_ram_gb": 16,
        "n_ctx": 8192,
        "roles": ["osint", "cti"],
        "label": "DeepSeek-R1 Distill 7B Q3 (OSINT/CTI reasoning)",
        "match": ["r1-distill-qwen-7b"],
    },
}

_DOWNLOADING: dict = {"tier": None, "progress": 0.0, "error": None, "done": True}
_LOCK = threading.Lock()


# ---- Active model state ---------------------------------------------------
# reads the settings' models directory at call time
def _state_file() -> str:
    """Resolve the state file from current settings so tests/overrides that
    change settings.models_dir never write to the real user model folder."""
    return os.path.join(settings.models_dir, "active_model.json")

# reads the saved path without needing the file to exist
def _stored_selection() -> Optional[str]:
    """Path recorded in active_model.json, regardless of whether it exists."""
    try:
        with open(_state_file()) as f:
            return json.load(f).get("path")
    except Exception:
        return None


def current_selection() -> Optional[str]:
    """Absolute path of the selected GGUF, if it exists on disk."""
    path = _stored_selection()
    if path and os.path.isfile(path):
        return path
    return None


def current_tier() -> Optional[str]:
    path = current_selection()
    if not path:
        return None
    name = os.path.basename(path).lower()
    for tier_id, info in TIERS.items():
        if any(m in name for m in info["match"]):
            return tier_id
    return "custom"


def set_selection(path: str) -> None:
    os.makedirs(settings.models_dir, exist_ok=True)
    with open(_state_file(), "w") as f:
        json.dump({"path": os.path.abspath(path)}, f)


def list_local_models() -> list:
    """All GGUFs already downloaded (recursive scan)."""
    models = []
    try:
        for root, dirs, files in os.walk(settings.models_dir):
            for f in files:
                if f.lower().endswith(".gguf"):
                    full_path = os.path.join(root, f)
                    models.append({
                        "path": full_path,
                        "name": f,
                        "size_gb": round(os.path.getsize(full_path) / 1024 ** 3, 2),
                    })
        return sorted(models, key=lambda m: m["name"])
    except OSError:
        return []


def tier_fits_hardware(info: dict, hw) -> bool:
    """True when a machine with hardware `hw` can run this tier.

    Tiers advertise a VRAM floor for GPU offload and a RAM floor for
    CPU inference. A tier is runnable when the GPU floor is met OR the
    RAM floor is met, so CPU-only machines can still run larger tiers
    slowly instead of being locked out entirely. Tiers with no VRAM
    floor (min_vram_gb == 0) are CPU-first and require the RAM floor.
    `hw` is an engine.hardware.Hardware (or None = unknown = fits)."""
    if hw is None:
        return True
    ram = getattr(hw, "ram_gb", 0.0) or 0.0
    vram = getattr(hw, "vram_gb", 0.0) or 0.0
    min_ram = info.get("min_ram_gb", 0) or 0
    min_vram = info.get("min_vram_gb", 0.0) or 0.0
    if min_vram <= 0:
        return ram >= min_ram
    return vram >= min_vram or ram >= min_ram


def tier_for_path(path: Optional[str]) -> Optional[str]:
    """Tier id whose `match` patterns describe this GGUF filename, else None."""
    if not path:
        return None
    name = os.path.basename(path).lower()
    for tier_id, info in TIERS.items():
        if any(m.lower() in name for m in info.get("match", [])):
            return tier_id
    return None


def apply_tier_context_for_path(path: Optional[str]) -> Optional[int]:
    """Sets settings.n_ctx from the tier this file belongs to. Returns it."""
    tier_id = tier_for_path(path)
    if tier_id and "n_ctx" in TIERS[tier_id]:
        settings.n_ctx = TIERS[tier_id]["n_ctx"]
        return settings.n_ctx
    return None


def apply_tier_context(tier_id: str) -> Optional[int]:
    info = TIERS.get(tier_id)
    if info and "n_ctx" in info:
        settings.n_ctx = info["n_ctx"]
        return settings.n_ctx
    return None


def find_downloaded_tier(tier_id: str) -> Optional[str]:
    """Path of an already-downloaded GGUF for this tier, matched with the
    same `match` patterns tier_status uses (case-insensitive). Single
    source of truth for download-reuse and model/select."""
    info = TIERS.get(tier_id)
    if not info:
        return None
    patterns = [m.lower() for m in info.get("match", [])]
    for m in list_local_models():
        name = m["name"].lower()
        if any(p in name for p in patterns):
            return m["path"]
    return None


def tier_status(hw=None) -> dict:
    """tier_id -> {label, size_gb, downloaded, active, roles, min_vram_gb,
    min_ram_gb, runnable, n_ctx} for the UI picker. `runnable` reflects
    tier_fits_hardware against `hw` (detected here when not supplied)."""
    if hw is None:
        try:
            from engine.hardware import detect
            hw = detect()
        except Exception:
            hw = None
    local = {m["name"].lower() for m in list_local_models()}
    active = current_selection()
    sel = active and os.path.basename(active).lower()
    out = {}
    for tier_id, info in TIERS.items():
        downloaded = any(all(m in name for m in info["match"]) for name in local)
        active_match = False
        if sel and downloaded:
            active_match = any(m in sel for m in info["match"])
        out[tier_id] = {
            "label": info["label"],
            "size_gb": info["size_gb"],
            "downloaded": downloaded,
            "active": bool(active_match),
            "roles": info["roles"],
            "min_vram_gb": info["min_vram_gb"],
            "min_ram_gb": info.get("min_ram_gb", 0),
            "runnable": tier_fits_hardware(info, hw),
            "n_ctx": info["n_ctx"],
        }
    return out


# ---- Download --------------------------------------------------------------

def _pick_gguf_file(repo_id: str, quant: str = "q4_k_m") -> str:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo_id, repo_type="model")
    quant_lower = quant.lower()
    candidates = [
        f for f in files
        if f.lower().endswith(".gguf") and quant_lower in f.lower() and "imatrix" not in f.lower()
    ]
    if not candidates:
        candidates = [f for f in files if f.lower().endswith(".gguf")]
    if not candidates:
        raise RuntimeError(f"No GGUF files found in {repo_id}")
    candidates.sort(key=len)
    return candidates[0]


def download_progress() -> dict:
    return dict(_DOWNLOADING)


def _make_progress_tqdm_class(report: Callable[[float], None]):
    """A silent tqdm_class for hf_hub_download that reports fractions.

    huggingface_hub instantiates tqdm_class(total=..., initial=...) for
    both the HTTP path (update(n) per chunk) and the Xet path (which
    additionally calls update_transfer on an aggregated bar). Subclassing
    HF's tqdm keeps its constructor contract (name/disable handling);
    rendering is forced off since progress goes to the UI instead.
    update_transfer is a no-op so Xet transfer bytes do not double-count
    against the reconstruction bytes reported via update()."""
    try:
        from huggingface_hub.utils.tqdm import tqdm as _BaseTqdm
    except Exception:  # pragma: no cover - very old huggingface_hub
        from tqdm import tqdm as _BaseTqdm  # type: ignore

    class _ProgressTqdm(_BaseTqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            kwargs["disable"] = True
            try:
                super().__init__(*args, **kwargs)
            except TypeError:
                kwargs.pop("disable", None)
                super().__init__(*args, **kwargs)

        def update(self, n=1):
            # The bar is disabled (rendering suppressed), and a disabled
            # tqdm ignores update() entirely, so advance the counter here.
            if n is None:
                n = 1
            try:
                self.n = (getattr(self, "n", 0) or 0) + n
            except Exception:
                pass
            total = getattr(self, "total", None)
            if total:
                frac = max(0.0, min(1.0, (getattr(self, "n", 0) or 0) / total))
                try:
                    report(frac)
                except Exception:
                    pass

        def update_transfer(self, n=1):
            pass

    return _ProgressTqdm


def download_tier(tier_id: str, progress_cb: Optional[Callable[[float], None]] = None) -> str:
    """Downloads the tier's GGUF (resumable) and selects it. Blocking; call
    from a worker thread. Returns the local path. Raises RuntimeError if
    another tier download is already in progress, so concurrent requests
    cannot clobber the single shared progress state."""
    if tier_id not in TIERS:
        raise ValueError(f"Unknown tier '{tier_id}'. Valid: {list(TIERS)}")
    repo = TIERS[tier_id]["repo"]
    with _LOCK:
        if not _DOWNLOADING.get("done", True):
            raise RuntimeError(
                f"Another model download is already in progress ({_DOWNLOADING.get('tier')}); "
                "wait for it to finish or fail first."
            )
        _DOWNLOADING.update(tier=tier_id, progress=0.0, error=None, done=False)
    try:
        from huggingface_hub import hf_hub_download

        filename = _pick_gguf_file(repo, TIERS[tier_id]["quant"])

        def report(frac: float) -> None:
            _DOWNLOADING["progress"] = frac
            if progress_cb:
                progress_cb(frac)

        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=settings.models_dir,
            tqdm_class=_make_progress_tqdm_class(report),
        )
        apply_tier_context(tier_id)
        set_selection(path)
        _DOWNLOADING.update(progress=1.0, done=True)
        logger.info("Downloaded %s -> %s", filename, path)
        return path
    except Exception as e:
        _DOWNLOADING.update(error=str(e), done=True)
        logger.exception("Download failed for tier %s", tier_id)
        raise


def remove_model(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
    # Check the stored path rather than current_selection(): the file we just
    # deleted no longer exists, which would make current_selection() return None.
    stored = _stored_selection()
    if stored and os.path.abspath(stored) == os.path.abspath(path):
        try:
            os.remove(_state_file())
        except OSError:
            pass
