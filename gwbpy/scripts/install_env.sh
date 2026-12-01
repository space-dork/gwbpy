#!/usr/bin/env bash
# gwbpy: create the physics environment at ~/.gwbpy/dynamics-env
# (pyseobnr + lalsuite on Python 3.11).
# Run directly or via gwbpy.setup().
#   usage: install_env.sh [--force]
# Exit codes: 0 = ready, 1 = failed, 2 = system packages missing.

ENV_DIR="$HOME/.gwbpy/dynamics-env"
BOOT_DIR="$HOME/.gwbpy/bootstrap"
APT_LINE="sudo apt update && sudo apt install -y python3-venv libgsl-dev swig build-essential libfftw3-dev libhdf5-dev"

echo "[gwbpy] Checking system requirements..."
missing=""
command -v python3 >/dev/null 2>&1 || missing="$missing python3"
python3 -c "import ensurepip, venv" >/dev/null 2>&1 || missing="$missing python3-venv"
command -v gsl-config >/dev/null 2>&1 || missing="$missing libgsl-dev"
command -v swig >/dev/null 2>&1 || missing="$missing swig"
command -v gcc >/dev/null 2>&1 || missing="$missing build-essential"

if [ -n "$missing" ]; then
  echo "[gwbpy] Missing system packages:$missing"
  echo "[gwbpy] Run this once in a Linux/WSL terminal, then call setup() again:"
  echo "    $APT_LINE"
  exit 2
fi

if [ "${1:-}" = "--force" ]; then
  echo "[gwbpy] --force: removing existing environment"
  rm -rf "$ENV_DIR"
fi

if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c "import pyseobnr" >/dev/null 2>&1; then
  echo "[gwbpy] Found working environment at $ENV_DIR, skipping setup."
  echo "[gwbpy] (use setup(force=True) to rebuild)"
  exit 0
fi
rm -rf "$ENV_DIR"   # clear out any broken leftovers

mkdir -p "$HOME/.gwbpy"
if [ ! -x "$BOOT_DIR/bin/uv" ]; then
  echo "[gwbpy] Installing the uv helper..."
  python3 -m venv "$BOOT_DIR" || exit 1
  "$BOOT_DIR/bin/pip" install --progress-bar off uv || exit 1
fi
UV="$BOOT_DIR/bin/uv"

echo "[gwbpy] Creating Python 3.11 environment (downloads Python if needed)..."
"$UV" venv "$ENV_DIR" --python 3.11 || exit 1
PY="$ENV_DIR/bin/python"

echo "[gwbpy] Installing packages (first time takes about 10 minutes)..."
# pygsl-lite (a pyseobnr dependency) has an old build script that breaks
# under the newest setuptools. Build it without isolation, using the older
# setuptools installed here, plus setuptools-scm for its version number.
"$UV" pip install --python "$PY" "setuptools<70" "setuptools-scm[toml]>=3.4.3" wheel numpy || exit 1
"$UV" pip install --python "$PY" --no-build-isolation-package pygsl-lite pyseobnr==0.3.7 lalsuite==7.26.16 || exit 1

echo "[gwbpy] Verifying..."
"$PY" -c "from pyseobnr.generate_waveform import generate_modes_opt" || exit 1
echo "[gwbpy] Setup complete: $PY"
