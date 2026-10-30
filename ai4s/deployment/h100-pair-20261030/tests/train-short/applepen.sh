#!/usr/bin/env bash
set -euo pipefail
exec python3 /public-mixed/yanglei/Ai4s/deploy/h100_launch.py /public-mixed/yanglei/Ai4s/tests/train-short/site.json "$@"
