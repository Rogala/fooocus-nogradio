#!/usr/bin/env bash
# Fooocus launcher for Linux and macOS. Extra arguments are passed through, e.g.:
#   ./run.sh --preset realistic
#   ./run.sh --listen --port 7865
# The first start creates a Python environment in venv/ and one in e.g. venv-cu132/ inside this folder (Python 3.10 or
# newer must be installed), installs the PyTorch build for this computer - NVIDIA (CUDA), AMD (ROCm),
# Intel Arc (XPU), Apple Silicon (MPS) or CPU - and the other packages. To uninstall, delete the folder.
set -e

# Windows (e.g. a double-click opens .sh files in Git Bash): this launcher would build a second Python
# environment next to the embedded one, so stop here.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        echo "This is the Linux / macOS launcher. On Windows start run.bat instead."
        read -r -p "Press Enter to close..." _ || true
        exit 1 ;;
esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Keep all temp files and caches inside this folder. The system temp folders are remembered for the
# web browser that Fooocus opens, so the browser keeps its own temp files where they were.
if [ -z "${FOOOCUS_RESTARTED:-}" ]; then   # after a restart from the interface they already point to .cache
    export FOOOCUS_SYSTEM_TEMP="${TEMP:-}" FOOOCUS_SYSTEM_TMP="${TMP:-}" FOOOCUS_SYSTEM_TMPDIR="${TMPDIR:-}"
fi
export CACHE="$ROOT/.cache"
export TMPDIR="$CACHE/temp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PIP_CACHE_DIR="$CACHE/pip"
export HF_HOME="$CACHE/huggingface"
export TORCH_HOME="$CACHE/torch"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR"

PY="$ROOT/venv/bin/python"
# "pip --version": without the python3-venv package (Debian, Ubuntu) a failed attempt leaves venv/ without pip
if [ ! -x "$PY" ] || ! "$PY" -m pip --version >/dev/null 2>&1; then
    SYS_PY="$(command -v python3 || true)"
    if [ -z "$SYS_PY" ] || ! "$SYS_PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        echo "Python 3.10 or newer is required. Install it (e.g. 'sudo apt install python3 python3-venv' or from python.org) and run again."
        exit 1
    fi
    echo "=== First start: creating the Python environment in venv/"
    if ! "$SYS_PY" -m venv "$ROOT/venv"; then
        echo "Could not create the Python environment. On Debian / Ubuntu run 'sudo apt install python3-venv', then start again."
        exit 1
    fi
    "$PY" -m pip install --upgrade pip
fi

export FOOOCUS_LAUNCHER=1   # the packages can be changed when another graphics card is chosen in the interface
# Picks (and the first time installs) the Python folder with the PyTorch build for the graphics card, e.g. venv-cu132
"$PY" "$ROOT/setup_env.py" "$@"
exec "$ROOT/$(cat "$CACHE/python_env.txt")/bin/python" "$ROOT/launch.py" "$@"
