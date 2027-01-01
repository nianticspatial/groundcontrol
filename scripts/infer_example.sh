#!/usr/bin/env bash
# Run GroundControl inference on the bundled example scene (or pass --scene <path>).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="${CONFIG:-src/groundcontrol/configs/infer_example.yaml}"
python -m groundcontrol.training.eval --config "$CONFIG" "$@"
