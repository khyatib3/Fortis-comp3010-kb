#!/usr/bin/env bash
# Fortis Desktop setup (macOS / Linux)
# Usage:  bash setup.sh
set -euo pipefail

echo ""
echo "  Fortis - Cybersecurity Advisor : setup"
echo "  ----------------------------------------"

# 1. Python check
PY=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then
        v="$("$c" --version 2>&1 | grep -oE 'Python 3\.[0-9]+' || true)"
        if [ -n "$v" ]; then PY="$c"; break; fi
    fi
done
if [ -z "$PY" ]; then
    echo "  [X] Python 3 not found. Install python3 (https://www.python.org/downloads/)"
    echo "      or via brew: brew install python"
    exit 1
fi
echo "  [ok] $("$PY" --version)"

# 2. venv
cd "$(dirname "$0")"
if [ ! -x ".venv/bin/python" ]; then
    echo "  [..] Creating virtual environment (one-time)..."
    "$PY" -m venv .venv
fi
echo "  [ok] Virtual environment ready"
VPY=".venv/bin/python"

# 3. dependencies
if ! "$VPY" -c "import fastapi, chromadb, fitz, docx, pptx, openpyxl, reportlab, huggingface_hub, uvicorn, multipart, rank_bm25, matplotlib, webview, pytest" >/dev/null 2>&1; then
    echo "  [..] Installing dependencies (first run only, ~5 min)..."
    "$VPY" -m pip install --disable-pip-version-check -r requirements-dev.txt || {
        echo "  [X] Dependency install failed - check internet connection"
        exit 1
    }
    echo "  [ok] Dependencies installed"
else
    echo "  [ok] Dependencies present"
fi

# 4. llama-cpp-python
#    Prebuilt wheels only, from the llama.cpp wheel indexes (PyPI has no
#    wheels for this package - just the sdist). macOS on Apple Silicon and
#    Linux get wheels from the CPU index; NVIDIA machines try CUDA first.
#    A wheel counts as verified CUDA only when llama_supports_gpu_offload()
#    is true; importing it is not enough (PyPI serves CPU wheels too).
MARKER="$(dirname "$0")/.llama-cuda-ok"
rm -f "$MARKER"

HAS_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    HAS_NVIDIA=1
fi

llama_import_ok() {
    "$VPY" -c "from engine.hardware import prepare_cuda_dll_search_path; prepare_cuda_dll_search_path(); import llama_cpp" >/dev/null 2>&1
}

llama_cuda_ok() {
    "$VPY" -c "from engine.hardware import prepare_cuda_dll_search_path, llama_cpp_supports_gpu; prepare_cuda_dll_search_path(); raise SystemExit(0 if llama_cpp_supports_gpu() else 1)" >/dev/null 2>&1
}

if llama_import_ok && { [ "$HAS_NVIDIA" = "0" ] || llama_cuda_ok; }; then
    if [ "$HAS_NVIDIA" = "1" ] && llama_cuda_ok; then
        echo "  [ok] AI engine present (GPU-accelerated)"
        touch "$MARKER"
    else
        echo "  [ok] AI engine present (CPU)"
    fi
else
    if llama_import_ok; then
        echo "  [..] Existing AI engine is CPU-only on an NVIDIA machine - upgrading to the CUDA build..."
    else
        echo "  [..] Installing the local AI engine (llama.cpp)..."
    fi
    OK=0
    "$VPY" -m pip uninstall --disable-pip-version-check --yes llama_cpp_python >/dev/null 2>&1 || true
    if [ "$HAS_NVIDIA" = "1" ]; then
        echo "       NVIDIA GPU detected - trying the CUDA wheel first..."
        if "$VPY" -m pip install --disable-pip-version-check --quiet --no-deps --only-binary :all: \
            --index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 llama-cpp-python \
            && "$VPY" -m pip install --disable-pip-version-check --quiet typing-extensions numpy diskcache jinja2 \
            && llama_cuda_ok; then
            OK=1
            touch "$MARKER"
            echo "  [ok] Engine installed (GPU-accelerated, verified CUDA support)"
        else
            echo "       CUDA wheel failed verification - cleaning up and falling back to CPU (slower but works)..."
            "$VPY" -m pip uninstall --disable-pip-version-check --yes llama_cpp_python >/dev/null 2>&1 || true
        fi
    fi
    if [ "$OK" = "0" ]; then
        echo "       Trying the prebuilt CPU wheel (llama.cpp CPU index)..."
        if "$VPY" -m pip install --disable-pip-version-check --quiet --no-deps --only-binary :all: \
            --index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python \
            && "$VPY" -m pip install --disable-pip-version-check --quiet typing-extensions numpy diskcache jinja2 \
            && llama_import_ok; then
            OK=1
            echo "  [ok] Engine installed (CPU)"
        else
            echo "       CPU wheel unavailable - cleaning up..."
            "$VPY" -m pip uninstall --disable-pip-version-check --yes llama_cpp_python >/dev/null 2>&1 || true
        fi
    fi
    if [ "$OK" != "1" ]; then
        echo "  [X] No prebuilt llama-cpp-python wheel for this system."
        echo "      Options:"
        echo "        1. Install Visual Studio Build Tools / build-essential + CMake and rerun (builds from source)."
        echo "        2. Check https://abetlen.github.io/llama-cpp-python/whl/ for available wheels."
        exit 1
    fi
fi

# 5. offline self-test
echo "  [..] Running offline sanity tests..."
EMBEDDING_BACKEND=hash-stub "$VPY" -m pytest desktop/tests/ -q --no-header | tail -n 15 || {
    echo "  [X] Self-test failed - see output above"
    exit 1
}
echo "  [ok] Self-tests passed"

echo ""
echo "  Setup complete. Starting Fortis..."
echo "  (In the app, pick a tier in the Model dialog to download the AI model once;"
echo "   first document use may also download the embedding/reranker models.)"
echo ""
exec "$VPY" desktop/app.py
