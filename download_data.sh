#!/usr/bin/env bash
# Download the public SummEval human annotations (Fabbri et al., 2021).
#
# Canonical source (Salesforce research bucket):
#   https://storage.googleapis.com/sfr-summarization-repo-research/model_annotations.aligned.jsonl
#
# The file contains 1600 model-summary units, each with 3 expert and 5 crowd
# ordinal (1-5) ratings on coherence, consistency, fluency, and relevance.
#
# We do NOT redistribute the file; this script fetches it from the original host.
set -euo pipefail

OUT="model_annotations.aligned.jsonl"
URL="https://storage.googleapis.com/sfr-summarization-repo-research/model_annotations.aligned.jsonl"

if [ -f "$OUT" ]; then
  echo "$OUT already present."
  exit 0
fi

echo "Downloading SummEval annotations..."
if command -v wget >/dev/null 2>&1; then
  wget -O "$OUT" "$URL"
else
  curl -L -o "$OUT" "$URL"
fi

echo "Done. $(wc -l < "$OUT") records written to $OUT"
