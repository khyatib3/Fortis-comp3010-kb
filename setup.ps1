# Fortis Desktop setup script (Windows)
# Usage:  right-click -> Run with PowerShell, or:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Optional: add -NoLaunch to run setup and self-tests without opening the app.

param([switch]$NoLaunch)

# global error handling variable means any error will cause the script to terminate immediately
$ErrorActionPreference = "Stop"

# helper function which  lets native programs to keep running 
# ignoring the any errors and disregarding the global error handling variable
# first saves the current action prefernce and sets it to "CONTINUe"
#then executes the command
# then restores the previous action preference
function Invoke-Native {
    param([scriptblock]$Command)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
}

Write-Host ""
Write-Host "  Fortis - Cybersecurity Advisor : setup" -ForegroundColor Cyan
Write-Host "  ----------------------------------------" -ForegroundColor DarkGray

# 1. Python check
$py = $null
foreach ($c in @("python", "py")) {
    try {
        $v = & $c --version 2>$null
        if ($v -match "Python 3\.(1[0-4]|[0-9])") { $py = $c; break }
    } catch {}
}
if (-not $py) {
    Write-Host ""
    Write-Host "  [X] Python 3.10+ not found." -ForegroundColor Red
    Write-Host "      Install it from https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "      IMPORTANT: tick 'Add python.exe to PATH' in the installer." -ForegroundColor Yellow
    Read-Host "  Press Enter to exit"
    exit 1
}
Write-Host "  [ok] $(& $py --version)"

# 2. venv
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "  [..] Creating virtual environment (one-time)..."
    & $py -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "  [X] venv creation failed" -ForegroundColor Red; Read-Host "  Press Enter to exit"; exit 1 }
} else {
    Write-Host "  [ok] Virtual environment exists"
}
$venvPy = ".\.venv\Scripts\python.exe"

# 3. dependencies (skipped when already present)
$probe = Invoke-Native { & $venvPy -c "import fastapi, chromadb, fitz, docx, pptx, openpyxl, reportlab, huggingface_hub, uvicorn, multipart, rank_bm25, matplotlib, webview, pytest" 2>$null }
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [..] Installing dependencies (first run only, ~5 min)..."
    & $venvPy -m pip install --disable-pip-version-check -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "  [X] Dependency install failed - check internet connection" -ForegroundColor Red; Read-Host "  Press Enter to exit"; exit 1 }
    Write-Host "  [ok] Dependencies installed"
} else {
    Write-Host "  [ok] Dependencies present"
}

# 4. llama-cpp-python: prebuilt CUDA wheel if GPU, else prebuilt CPU wheel
#    (never builds from source - that needs MSVC/CMake which we can't assume)
#    A wheel counts as verified CUDA only when llama_supports_gpu_offload()
#    is true; importing it is not enough (PyPI serves CPU wheels too).
$marker = Join-Path $PSScriptRoot ".llama-cuda-ok"
if (Test-Path $marker) { Remove-Item -Force $marker }

$hasNvidia = $false
try {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        Invoke-Native { & nvidia-smi -L 2>$null } | Out-Null
        if ($LASTEXITCODE -eq 0) { $hasNvidia = $true }
    }
} catch {}

function Test-LlamaImport {
    Invoke-Native { & $venvPy -c "from engine.hardware import prepare_cuda_dll_search_path; prepare_cuda_dll_search_path(); import llama_cpp" 2>$null } | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Test-LlamaCuda {
    Invoke-Native { & $venvPy -c "from engine.hardware import prepare_cuda_dll_search_path, llama_cpp_supports_gpu; prepare_cuda_dll_search_path(); raise SystemExit(0 if llama_cpp_supports_gpu() else 1)" 2>$null } | Out-Null
    return ($LASTEXITCODE -eq 0)
}

$haveLlama = Test-LlamaImport
$haveCuda = $false
if ($haveLlama -and $hasNvidia) { $haveCuda = Test-LlamaCuda }

if ($haveLlama -and (-not $hasNvidia -or $haveCuda)) {
    if ($haveCuda) {
        Write-Host "  [ok] AI engine present (GPU-accelerated)"
        New-Item -ItemType File -Path $marker -Force | Out-Null
    } else {
        Write-Host "  [ok] AI engine present (CPU)"
    }
} else {
    if ($haveLlama) {
        Write-Host "  [..] Existing AI engine is CPU-only on an NVIDIA machine - upgrading to the CUDA build..."
    } else {
        Write-Host "  [..] Installing the local AI engine (llama.cpp)..."
    }

    $ok = $false
    $gpuOk = $false

    Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null | Out-Null }
    $LASTEXITCODE = 0

    if ($hasNvidia) {
        Write-Host "       NVIDIA GPU detected - installing the CUDA wheel and CUDA 12 runtime (one-time, ~1.2 GB)..."
        # The CUDA wheel links against cublas/cudart DLLs that a driver-only
        # machine does not have; install them from PyPI unless already present.
        & $venvPy -m pip install --disable-pip-version-check --quiet --only-binary :all: nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
        if ($LASTEXITCODE -eq 0) {
            # Use --index-url (not --extra-index-url) and --no-deps so pip
            # cannot prefer the newer CPU wheel published on PyPI.
            & $venvPy -m pip install --disable-pip-version-check --quiet --no-deps --only-binary :all: --index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 llama-cpp-python
            if ($LASTEXITCODE -eq 0) {
                & $venvPy -m pip install --disable-pip-version-check --quiet typing-extensions numpy diskcache jinja2
                if ((Test-LlamaCuda)) { $gpuOk = $true }
            }
        }
        if ($gpuOk) {
            $ok = $true
            New-Item -ItemType File -Path $marker -Force | Out-Null
            Write-Host "  [ok] Engine installed (GPU-accelerated, verified CUDA support)"
        } else {
            Write-Host "       CUDA wheel failed verification - cleaning up and falling back to CPU (slower but works)..."
            Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null | Out-Null }
            $LASTEXITCODE = 0
        }
    }

    if (-not $ok) {
        Write-Host "       Trying the prebuilt CPU wheel (llama.cpp CPU index)..."
        & $venvPy -m pip install --disable-pip-version-check --quiet --no-deps --only-binary :all: --index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python
        if ($LASTEXITCODE -eq 0) {
            & $venvPy -m pip install --disable-pip-version-check --quiet typing-extensions numpy diskcache jinja2
            if ((Test-LlamaImport)) { $ok = $true }
        }
        if ($ok) {
            Write-Host "  [ok] Engine installed (CPU)"
        } else {
            Write-Host "       CPU wheel unavailable - cleaning up and trying PyPI (may build from source)..."
            Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null | Out-Null }
            $LASTEXITCODE = 0
            $hasMsvc = $false
            try {
                $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
                if (Test-Path $vswhere) {
                    $vs = Invoke-Native { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null }
                    if ($vs) { $hasMsvc = $true }
                }
                if (-not $hasMsvc -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) { $hasMsvc = $true }
            } catch {}
            if ($hasMsvc) {
                Write-Host "       No prebuilt wheel - compiling from source with the detected MSVC toolchain (needs CMake+nmake)..."
                & $venvPy -m pip install --disable-pip-version-check --quiet llama-cpp-python
                if ((Test-LlamaImport)) { $ok = $true }
            }
            if ($ok) {
                Write-Host "  [ok] Engine installed (CPU, built from source)"
            } else {
                Write-Host "  [X] No prebuilt llama-cpp-python wheel for $(& $py --version) on this system." -ForegroundColor Red
                Write-Host "      Options:" -ForegroundColor Yellow
                Write-Host "        1. Install Python 3.13 (has prebuilt wheels) and rerun setup." -ForegroundColor Yellow
                Write-Host "        2. Install Visual Studio Build Tools (Desktop development with C++) and rerun." -ForegroundColor Yellow
                Write-Host "        3. Use the community Windows wheel collection (cp314) from: llama-cpp-wheels on Hugging Face." -ForegroundColor Yellow
                Read-Host "  Press Enter to exit"
                exit 1
            }
        }
    }
}

# 5. offline self-test (fast, no model download)
Write-Host "  [..] Running offline sanity tests..." # reached this checkpoint
$env:EMBEDDING_BACKEND = "hash-stub"
Invoke-Native { & $venvPy -m pytest desktop\tests\ -q --no-header 2>&1 } | Select-Object -Last 15
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [X] Self-test failed - see output above" -ForegroundColor Red
    Read-Host "  Press Enter to exit"
    exit 1
}
Remove-Item Env:EMBEDDING_BACKEND -ErrorAction SilentlyContinue
Write-Host "  [ok] Self-tests passed"

Write-Host ""
Write-Host "  Setup complete. Starting Fortis..." -ForegroundColor Green
Write-Host "  (In the app, pick a tier in the Model dialog to download the AI model once;"
Write-Host "   first document use may also download the embedding/reranker models.)"
Write-Host ""
if ($NoLaunch) {
    Write-Host "  Launch skipped (-NoLaunch). Run: $venvPy desktop\app.py"
} else {
    & $venvPy desktop\app.py
}
