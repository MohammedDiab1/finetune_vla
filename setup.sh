#!/usr/bin/env bash
# One-time setup, on macOS or Linux:
#   ./setup.sh
# Finds Python 3.10 to 3.13, creates a private environment in .venv, and installs everything the demo needs.
# (A Mac's built-in python3 is 3.9, which is too old for current MuJoCo.)
set -euo pipefail
cd "$(dirname "$0")"
OS="$(uname)"

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
    PY="$(command -v "$c")"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10, 3.11, 3.12 or 3.13 is needed, but none was found."
  if [ "$OS" = "Darwin" ]; then
    echo "  Install one with Homebrew:  brew install python@3.12"
    echo "  or from https://www.python.org/downloads/  then run ./setup.sh again."
  else
    echo "  Ubuntu or Debian:  sudo apt-get install python3.12 python3.12-venv   (or your distribution's equivalent)"
  fi
  exit 1
fi
echo "Using $PY ($("$PY" --version))"

rm -rf .venv
if ! "$PY" -m venv .venv; then
  echo "Could not create the environment. On Ubuntu or Debian install the venv module, for example:"
  echo "  sudo apt-get install python3-venv   (or python3.12-venv to match your Python)"
  exit 1
fi
.venv/bin/python -m pip install --quiet --upgrade pip

if [ "$OS" = "Linux" ]; then
  # The demo runs on the CPU, so install PyTorch's much smaller CPU-only build.
  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -r requirements.txt

if [ "$OS" = "Linux" ] && ! ldconfig -p 2>/dev/null | grep -q "libEGL.so.1"; then
  echo
  echo "Note: MuJoCo renders the camera image with EGL, which was not found. Install it with:"
  echo "  sudo apt-get install libegl1 libgl1-mesa-dri"
fi

.venv/bin/python -c "import torch, peft, mujoco; print('Installed: torch', torch.__version__, '| peft', peft.__version__, '| mujoco', mujoco.__version__)"
echo
echo "Setup done. Run the demo with:  ./run.sh"
