#!/usr/bin/env bash
# Runs one config. Usage: experiments/run_example.sh experiments/configs/example.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:?usage: $0 path/to/config.yaml}"
echo "Running $CONFIG"
# TODO: dispatch on the config's method, e.g.
# python -m baselines.full_context --config "$CONFIG"
