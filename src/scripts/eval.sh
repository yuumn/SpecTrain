#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$project/.venv/bin/activate"
cd "$project"
exec spectrain eval --datasets eval-example.jsonl "$@"
