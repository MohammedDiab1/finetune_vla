#!/usr/bin/env bash
# Run the demo with the right launcher for this computer (run ./setup.sh once first).
#
#   ./run.sh                          the full demo; MuJoCo's viewer opens at the end
#   ./run.sh --strategy lora          any of the demo's options
#   ./run.sh watch                    replay the trained policies in MuJoCo's viewer
#   ./run.sh watch --record out.mp4   save a video instead of opening a window
#
# On macOS, MuJoCo's viewer must be started with mjpython instead of python; this script does that for you.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
MODULE=minivla.finetune_demo
if [ "${1:-}" = "watch" ]; then MODULE=minivla.watch; shift; fi
if [ "$(uname)" = "Darwin" ]; then
  exec .venv/bin/mjpython -m "$MODULE" "$@"
else
  exec .venv/bin/python -m "$MODULE" "$@"
fi
