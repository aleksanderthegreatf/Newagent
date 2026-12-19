#!/usr/bin/env bash
# Deploy the agent to a Hugging Face Space.
# Usage: ./scripts/deploy_hf.sh <hf-username> <space-name>
set -e

HF_USER="${1:?usage: deploy_hf.sh <hf-username> <space-name>}"
SPACE="${2:?usage: deploy_hf.sh <hf-username> <space-name>}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"

git clone "https://huggingface.co/spaces/${HF_USER}/${SPACE}" "$WORK/space"
cd "$WORK/space"

mkdir -p src/ai_agent/local_model checkpoints corpus
cp "$REPO_ROOT/huggingface/app.py" "$REPO_ROOT/huggingface/README.md" .
cp "$REPO_ROOT/huggingface/requirements.txt" .
cp "$REPO_ROOT"/src/ai_agent/*.py src/ai_agent/
cp "$REPO_ROOT"/src/ai_agent/local_model/*.py src/ai_agent/local_model/
cp "$REPO_ROOT"/checkpoints/model_v2.part000 "$REPO_ROOT"/checkpoints/model_v2.json checkpoints/
cp "$REPO_ROOT"/corpus/wiki_bulk.txt "$REPO_ROOT"/corpus/simplewiki_text.txt \
   "$REPO_ROOT"/corpus/web_corpus.txt "$REPO_ROOT"/corpus/dictionary_words.txt corpus/

git add .
git commit -m "Deploy from-scratch AI agent" || echo "nothing to commit"
git push
echo "Deployed. Your Space will build at https://huggingface.co/spaces/${HF_USER}/${SPACE}"
