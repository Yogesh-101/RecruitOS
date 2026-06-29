#!/usr/bin/env bash
# Deploy RecruitOS Gradio demo to Hugging Face Spaces.
#
# Prerequisites:
#   1. source .venv/bin/activate
#   2. pip install -U huggingface_hub
#   3. hf auth login   (or export HF_TOKEN=hf_...)
#
# Usage:
#   ./scripts/deploy_hf_space.sh
#   ./scripts/deploy_hf_space.sh Neo-01/recruitos-ranker

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPACE_NAME="${1:-recruitos-ranker}"

cd "$ROOT"
source .venv/bin/activate

if ! command -v hf >/dev/null 2>&1; then
  echo "Installing huggingface_hub..."
  pip install -U huggingface_hub -q
fi

if ! hf auth whoami -q >/dev/null 2>&1; then
  echo "Not logged in to Hugging Face."
  echo "Run:  hf auth login"
  echo "Or:   export HF_TOKEN=hf_your_token_here"
  exit 1
fi

# Resolve namespace from logged-in user (quiet mode = username only)
HF_USER="$(hf auth whoami -q 2>/dev/null | tr -d '[:space:]')"
if [[ -z "$HF_USER" ]]; then
  echo "Could not detect Hugging Face username."
  echo "Run:  hf auth login"
  exit 1
fi

if [[ "$SPACE_NAME" == */* ]]; then
  SPACE_ID="$SPACE_NAME"
else
  SPACE_ID="${HF_USER}/${SPACE_NAME}"
fi

echo "Logged in as: $HF_USER"
echo "Creating Space (if needed): $SPACE_ID"
hf repos create "$SPACE_ID" --type space --space-sdk gradio 2>/dev/null || true

echo "Uploading app/ to Space root..."
hf upload "$SPACE_ID" app/ . --repo-type space \
  --commit-message "Deploy RecruitOS IntentRank Gradio demo"

echo ""
echo "Done! Space URL: https://huggingface.co/spaces/${SPACE_ID}"
echo ""
echo "Update submission_metadata.yaml sandbox_link to:"
echo "  https://huggingface.co/spaces/${SPACE_ID}"
