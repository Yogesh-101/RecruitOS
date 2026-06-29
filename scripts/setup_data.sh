#!/usr/bin/env bash
# Link Redrob hackathon candidate data into data/ for local reproduction.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHALLENGE_DIR="${1:-$HOME/Documents/[PUB] India_runs_data_and_ai_challenge/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge}"

mkdir -p "$ROOT/data"

link() {
  local src="$1" dest="$2"
  if [[ ! -f "$src" ]]; then
    echo "Missing: $src"
    echo "Pass the challenge bundle path as the first argument."
    exit 1
  fi
  ln -sf "$src" "$dest"
  echo "Linked $dest -> $src"
}

link "$CHALLENGE_DIR/candidates.jsonl" "$ROOT/data/candidates.jsonl"
link "$CHALLENGE_DIR/sample_candidates.json" "$ROOT/data/sample_candidates.json"

echo "Data setup complete."
