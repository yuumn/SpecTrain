#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$project/.venv/bin/activate"
cd "$project"
exec spectrain train --target Qwen3-4B --draft EAGLE3 --dataset train-example.jsonl "$@"
