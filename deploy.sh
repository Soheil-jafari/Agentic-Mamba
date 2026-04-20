#!/usr/bin/env bash
#
# deploy.sh — build and deploy Agentic-Mamba to Google Cloud Run.
#
# Usage:
#   ./deploy.sh <PROJECT_ID>
#   PROJECT_ID=my-project ./deploy.sh
#
# Prerequisites:
#   - gcloud SDK installed and authenticated (`gcloud auth login`)
#   - A GCP project with billing enabled
#   - Cloud Build + Cloud Run + Artifact Registry APIs enabled (see DEPLOYMENT.md)
#

set -euo pipefail

# ── Resolve PROJECT_ID from arg or env ─────────────────────────
PROJECT_ID="${1:-${PROJECT_ID:-}}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: PROJECT_ID is required."
  echo "Usage: ./deploy.sh <PROJECT_ID>"
  echo "   or: PROJECT_ID=my-project ./deploy.sh"
  exit 1
fi

# ── Config (override via env vars if needed) ───────────────────
SERVICE_NAME="${SERVICE_NAME:-agentic-mamba}"
REGION="${REGION:-europe-west2}"          # London — low latency for UK
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"
MEMORY="${MEMORY:-2Gi}"
CPU="${CPU:-2}"
TIMEOUT="${TIMEOUT:-300}"
MAX_INSTANCES="${MAX_INSTANCES:-3}"        # Caps spend
MIN_INSTANCES="${MIN_INSTANCES:-0}"        # Scale-to-zero

echo "──────────────────────────────────────────────────────────"
echo " Deploying Agentic-Mamba to Cloud Run"
echo "──────────────────────────────────────────────────────────"
echo "  Project       : ${PROJECT_ID}"
echo "  Service       : ${SERVICE_NAME}"
echo "  Region        : ${REGION}"
echo "  Image         : ${IMAGE}"
echo "  Memory / CPU  : ${MEMORY} / ${CPU}"
echo "  Max instances : ${MAX_INSTANCES}"
echo "──────────────────────────────────────────────────────────"

gcloud config set project "${PROJECT_ID}" >/dev/null

# ── 1. Build image with Cloud Build (remote — no local Docker needed) ──
echo ""
echo "[1/2] Building image with Cloud Build…"
gcloud builds submit --tag "${IMAGE}" --timeout=1200s .

# ── 2. Deploy to Cloud Run ─────────────────────────────────────
echo ""
echo "[2/2] Deploying to Cloud Run…"
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE}" \
  --platform managed \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory "${MEMORY}" \
  --cpu "${CPU}" \
  --timeout "${TIMEOUT}" \
  --max-instances "${MAX_INSTANCES}" \
  --min-instances "${MIN_INSTANCES}" \
  --port 8080 \
  --set-env-vars "CHECKPOINT_PATH=checkpoints/mamba_rul.pt,DB_URL=sqlite:///data/assets.db"

URL=$(gcloud run services describe "${SERVICE_NAME}" \
        --region "${REGION}" \
        --format 'value(status.url)')

echo ""
echo "──────────────────────────────────────────────────────────"
echo " Deployed."
echo "──────────────────────────────────────────────────────────"
echo "  URL       : ${URL}"
echo "  Health    : curl ${URL}/health"
echo "  API docs  : ${URL}/docs"
echo "──────────────────────────────────────────────────────────"
