#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts" && pwd)"
exec python3 "$ROOT/site_launch.py" infer "$@"
