# Deploying Agentic-Mamba to Google Cloud Run

A step-by-step walkthrough for deploying the FastAPI backend to Google Cloud Run. Assumes **no prior `gcloud` experience**.

At the end you will have:

- A public HTTPS URL like `https://agentic-mamba-xxxxxxxx-nw.a.run.app`
- `/health`, `/predict`, `/mas/run` all working
- A service that auto-scales to zero between requests (≈ **$0/month** for demo traffic)

---

## TL;DR — if you've done this before

```bash
# One-time: install gcloud, log in, create/select a project
gcloud auth login
gcloud config set project <YOUR_PROJECT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com containerregistry.googleapis.com

# Deploy
chmod +x deploy.sh
./deploy.sh <YOUR_PROJECT_ID>
```

The script prints the public URL at the end.

**Expected wall-clock time, first deploy:** ~10–15 minutes (most of it is Cloud Build pulling the PyTorch wheel).

---

## 0. Prerequisites

### 0.1 Install the `gcloud` CLI

- **Windows:** download the installer from <https://cloud.google.com/sdk/docs/install#windows> and run it. The installer adds `gcloud` to PATH.
- **macOS:** `brew install --cask google-cloud-sdk`
- **Linux:** follow <https://cloud.google.com/sdk/docs/install#deb> or `sudo snap install google-cloud-cli --classic`.

Verify:

```bash
gcloud --version
# Google Cloud SDK 470.x.x (or newer)
```

### 0.2 A Google Cloud project with billing enabled

1. Go to <https://console.cloud.google.com/>.
2. Click the project picker at the top → **New Project**. Name it something like `agentic-mamba-demo`.
3. Note the **Project ID** (it's shown under the project name and looks like `agentic-mamba-demo-12345`). You'll need it below.
4. Link a billing account: <https://console.cloud.google.com/billing>. Cloud Run's free tier covers demo usage — you won't be charged, but a card on file is required to enable the Cloud Build and Cloud Run APIs.

### 0.3 Authenticate locally

```bash
gcloud auth login
gcloud config set project <YOUR_PROJECT_ID>
```

---

## 1. Enable the APIs you need

One-time per project:

```bash
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  containerregistry.googleapis.com
```

This takes about 30 seconds.

---

## 2. (Optional) Set up OpenAI key as a Cloud Run env var

The core `/predict` and `/mas/run` endpoints work **without** an OpenAI key — the MAS coordinator falls back to rule-based rationale. Only set the key if you want `/mas/run` with `use_llm: true` or the `/agent/intervene` endpoint.

**Never bake the key into the image.** Pass it at deploy time:

```bash
# Add this to your deploy.sh command, OR run it once after initial deploy
gcloud run services update agentic-mamba \
  --region europe-west2 \
  --set-env-vars OPENAI_API_KEY=sk-...
```

For production you'd store it in Secret Manager and mount it with `--set-secrets OPENAI_API_KEY=openai-key:latest` — out of scope for this demo.

---

## 3. Deploy

From the project root:

```bash
chmod +x deploy.sh
./deploy.sh <YOUR_PROJECT_ID>
```

Or with the env var form:

```bash
PROJECT_ID=<YOUR_PROJECT_ID> ./deploy.sh
```

### What the script does

1. `gcloud builds submit --tag gcr.io/<PROJECT>/agentic-mamba` — uploads the source, builds the Docker image remotely on Cloud Build (no local Docker required), and pushes it to Container Registry. **This is the slow step** — 8–12 minutes first time, because Cloud Build downloads the ~700 MB PyTorch wheel.
2. `gcloud run deploy agentic-mamba` — creates/updates the Cloud Run service with:

   | Flag | Value | Why |
   |---|---|---|
   | `--region` | `europe-west2` | London, low latency from the UK |
   | `--memory` | `2Gi` | Mamba inference + SHAP fit comfortably |
   | `--cpu` | `2` | Speeds up parallel MAS agents |
   | `--timeout` | `300s` | `/mas/run` with 10 engines takes ~30–60 s cold |
   | `--max-instances` | `3` | Hard cap to prevent runaway spend |
   | `--min-instances` | `0` | Scale-to-zero = free when idle |
   | `--allow-unauthenticated` | — | Public URL (portfolio demo) |

3. Prints the live URL.

### Re-deploying after code changes

Just rerun the same command — Cloud Build caches layers, so subsequent builds are ~3–5 min.

---

## 4. Verify the deployment

```bash
URL=$(gcloud run services describe agentic-mamba --region europe-west2 --format 'value(status.url)')
echo $URL

# Health check — should return JSON with status=ok
curl $URL/health

# Interactive API docs
open $URL/docs            # macOS
xdg-open $URL/docs        # Linux
start $URL/docs           # Windows

# Hit the flagship demo
curl -X POST $URL/mas/run \
  -H 'Content-Type: application/json' \
  -d '{"cycle": 1, "n_workers": 4}'
```

First call is a cold start (~15 s). Second call on the same instance is sub-second.

---

## 5. Troubleshooting

### 5.1 Tail the logs

```bash
gcloud run services logs tail agentic-mamba --region europe-west2
```

Or view in the console: <https://console.cloud.google.com/run> → click the service → **Logs** tab.

### 5.2 "Service Unavailable" or "Container failed to start"

The most common cause is the container not listening on `$PORT` (Cloud Run requires it to listen on `0.0.0.0:$PORT`, default 8080). The Dockerfile in this repo handles that correctly — if you've modified it, make sure the `CMD` expands `${PORT:-8080}`.

Check startup logs:

```bash
gcloud run services logs read agentic-mamba --region europe-west2 --limit 100
```

### 5.3 "Memory limit exceeded"

Happens if `/mas/run` is called with `n_workers` > 8 on a cold instance. Either lower the worker count or bump `--memory 4Gi` in `deploy.sh`.

### 5.4 Build fails with "permission denied"

You probably skipped step 1. Run:

```bash
gcloud services enable cloudbuild.googleapis.com
```

Also make sure the Cloud Build default service account has Cloud Run Admin + Service Account User roles — the Cloud Build UI prompts for this on first run, or run:

```bash
PROJECT_NUMBER=$(gcloud projects describe <YOUR_PROJECT_ID> --format='value(projectNumber)')
gcloud projects add-iam-policy-binding <YOUR_PROJECT_ID> \
  --member "serviceAccount:${PROJECT_NUMBER}@cloudbuild.gserviceaccount.com" \
  --role roles/run.admin
gcloud projects add-iam-policy-binding <YOUR_PROJECT_ID> \
  --member "serviceAccount:${PROJECT_NUMBER}@cloudbuild.gserviceaccount.com" \
  --role roles/iam.serviceAccountUser
```

### 5.5 Cold starts feel slow

Normal — PyTorch import is ~3 s, first-inference JIT is ~5 s, model load is ~1 s. Total cold start is ~10–15 s. If it matters for demo day, set `--min-instances 1` (but that costs ~$10/month kept warm).

---

## 6. Deleting everything (zero ongoing cost)

When you're done with the demo, delete the service and the container image so there's no bill next month:

```bash
# 1. Delete the Cloud Run service
gcloud run services delete agentic-mamba --region europe-west2 --quiet

# 2. Delete the container images
gcloud container images delete gcr.io/<YOUR_PROJECT_ID>/agentic-mamba --force-delete-tags --quiet

# 3. (Optional nuclear option) Delete the whole project
gcloud projects delete <YOUR_PROJECT_ID>
```

Cloud Run's free tier already covers demo-level traffic, so even leaving it running typically costs $0 — but if you also delete the project you remove any chance of surprise billing.

---

## 7. Known caveats of the serverless deployment

| Caveat | Impact | Workaround |
|---|---|---|
| **Ephemeral filesystem** | `save_prediction()` writes to SQLite on the instance's tmpfs — rows disappear when the instance scales to zero. | Set `DB_URL=postgresql://…` pointing at a Cloud SQL instance for persistence. |
| **No persistent background workers** | Agents run inside request handlers, not long-lived processes. | Fine for the current synchronous `/mas/run` flow; for real-time fleets use Cloud Run Jobs + Pub/Sub. |
| **Cold starts** | First request after idle takes ~15 s. | `--min-instances 1` for always-warm (costs ~$10/mo). |
| **Per-request timeout = 300 s** | Very large `/mas/run` (>50 engines) may time out. | Reduce fleet size or deploy as a Cloud Run Job instead of a Service. |
| **No GPU** | CPU-only inference. Mamba is small enough it doesn't matter here. | `gcloud run deploy --gpu ...` if you ever need it (Nvidia L4, region-gated). |

---

## 8. Optional: automated deploy on `git push`

A GitHub Actions workflow is included at `.github/workflows/deploy.yml`. To enable it:

1. Create a Google Cloud service account with Cloud Run Admin + Cloud Build Editor + Storage Admin roles.
2. Generate a JSON key: `gcloud iam service-accounts keys create key.json --iam-account=<sa-email>`.
3. In GitHub → Settings → Secrets → Actions, add:
   - `GCP_PROJECT_ID` — your project ID
   - `GCP_SA_KEY` — the full contents of `key.json`
4. `git push origin main` → the workflow builds and deploys.

Details and the exact commands are in `.github/workflows/deploy.yml`.
