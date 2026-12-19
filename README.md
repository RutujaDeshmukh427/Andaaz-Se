# Andaaz Se — Dadi's Cooking Video to Beginner-Ready Recipe

Turn a grandmother's (Dadi's) Hinglish cooking video into a beginner-friendly recipe where every vague phrase (*"thoda sa"*, *"bas itna"*, *"aise"*) and pan checkpoint (*"jab rang badal jaye"*) is grounded in actual video frames.

**Core idea: Audio gives WHEN, video gives WHAT.**

---

## Architecture

- **Frontend (`web/`)**: Next.js (App Router) + TypeScript + Tailwind CSS.
  - Uploads video directly to Amazon S3 via presigned `PUT` URL (`/api/upload-url`).
  - Proxies processing & polls job status every 3 s (`/api/process`, `/api/status/[sid]`).
  - Renders a sticky video player beside step cards with clickable timestamps (`MM:SS`), calibrated quantity ranges, confidence badges, *"Don't move on until…"* visual checkpoints, reference frames (presigned S3 `GET` URLs), agent tool traces, and quantity evaluation (`EvalTable`).
- **Backend (`backend/`)**: Python 3.11 + FastAPI + Strands Agents + `ffmpeg` + OpenCV.
  - Kept separate from Next.js serverless routes because `strands-agents`, `ffmpeg`, and OpenCV run natively in Python.
  - **Transcription** (`transcribe_job.py`): Amazon Transcribe with a single-language retry. If Amazon Transcribe denies the request, Faster-Whisper transcribes the downloaded video locally. Both produce pause-delimited utterance segments.
  - **Cue-aware frame inspection** (`frames.py`, `tools.py`): computes asymmetric windows for `quantity`, `state_before_action`, and `state_to_reach`, extracts frames via `ffmpeg`, drops blurry/steam frames using OpenCV Laplacian sharpness (`pick_best`), and inspects them in parallel (`ThreadPoolExecutor(max_workers=6)`).
  - **Amazon Bedrock Multimodal Vision + Strands Agent** (`vision.py`, `agent.py`): multimodal model (e.g. Amazon Nova Pro) answers targeted frame questions via Bedrock `Converse`, and a Strands Agent (e.g. Claude Sonnet) orchestrates `get_transcript`, batched `inspect_moments` (plus one retry for `low` confidence), and schema-validated `save_recipe`.
- **Evaluation (`eval/`)**: `ground_truth.json` + `evaluate.py` comparing estimated ranges (converted to grams via density table) against weighed bowls.

> Note: The earlier local PyTorch/Streamlit benchmark prototype remains archived in place (`andaaz_se/`, `app.py`, `benchmark_data/`, `checkpoints/`, `tests/`).

---

## Required AWS Services & Prerequisites

1. **Amazon S3**: An S3 bucket (`S3_BUCKET`) in `AWS_REGION` with a CORS rule allowing `PUT`, `GET`, and `HEAD` from your web origin (`http://localhost:3000`):
   ```json
   [
     {
       "AllowedHeaders": ["*"],
       "AllowedMethods": ["GET", "PUT", "HEAD"],
       "AllowedOrigins": ["http://localhost:3000"],
       "ExposeHeaders": ["ETag"]
     }
   ]
   ```
2. **Amazon Transcribe**: Permissions to run `StartTranscriptionJob` and `GetTranscriptionJob` in `AWS_REGION` (supports `hi-IN` + `en-IN` multi-language ID or `hi-IN` fallback).
3. **Amazon Bedrock (Multimodal Vision + Agent)**: Enable model access in `BEDROCK_REGION` for:
   - A **multimodal vision model** via Bedrock `Converse` (e.g., `us.amazon.nova-pro-v1:0`).
   - An **agent reasoning model** (e.g., `us.anthropic.claude-sonnet-4-5-20250929-v1:0`).
   - Use any active inference profile IDs enabled in your Bedrock region (verify with `aws bedrock list-inference-profiles --region $BEDROCK_REGION`).
4. **System tools**: Python 3.11+, Node.js 20+, and `ffmpeg` installed on the backend host.

---

## Environment Setup

Copy `.env.example` to `.env` at the repository root and configure your bucket, regions, and model IDs:

```bash
cp .env.example .env
```

```env
AWS_REGION=ap-south-1
BEDROCK_REGION=us-east-1
S3_BUCKET=andaaz-se-<unique>
VISION_MODEL_ID=us.amazon.nova-pro-v1:0
AGENT_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
BACKEND_URL=http://127.0.0.1:8000
FRONTEND_ORIGIN=http://localhost:3000
```

Both `backend/config.py` and `web/lib/env.ts` automatically read the root `.env` file (you can also set `web/.env.local` if deploying `web/` independently).

---

## Running Locally

### 1. Start the Python FastAPI Backend

```bash
python3.11 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt

uvicorn backend.main:app --reload --port 8000
```

### 2. Start the Next.js Frontend

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:3000`, drag and drop an MP4 cooking video, and watch the live pipeline timeline (`uploaded -> transcribing -> analyzing -> writing -> done`).

---

## CLI Smoke Tests & Evaluation

```bash
# Run backend unit tests
backend/.venv/bin/python -m pytest backend/tests/test_backend.py -v

# Run individual backend pipeline stages from CLI
backend/.venv/bin/python -m backend.transcribe_job --sid <sid>
backend/.venv/bin/python -m backend.frames --video benchmark_data/val/ep_val_00.mp4 --start 1 --end 6
backend/.venv/bin/python -m backend.vision --video benchmark_data/val/ep_val_00.mp4 --start 1 --end 6
backend/.venv/bin/python -m backend.agent --sid <sid>

# Evaluate a generated recipe.json against weighed bowls
backend/.venv/bin/python eval/evaluate.py --recipe /path/to/recipe.json --ground-truth eval/ground_truth.json
```

---

## S3 Key Layout

```text
videos/{sid}/raw.mp4
transcripts/{sid}/raw.json
transcripts/{sid}/segments.json
frames/{sid}/{mm_ss}.jpg
recipes/{sid}/recipe.json
```
