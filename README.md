# Andaaz Se — Dadi's Cooking Video to Beginner-Ready Recipe

Turn a grandmother's (Dadi's) Hinglish cooking video into a beginner-friendly recipe where every vague phrase (*"thoda sa"*, *"bas itna"*, *"aise"*) and pan checkpoint (*"jab rang badal jaye"*) is grounded in actual video frames.

**Core idea: Audio gives WHEN, video gives WHAT.**

---

## Architecture

- **Frontend (`web/`)**: Next.js (App Router) + TypeScript + Tailwind CSS.
  - Uploads video directly to Amazon S3 via presigned `PUT` URL (`/api/upload-url`).
  - Proxies processing & polls job status every 3 s (`/api/process`, `/api/status/[sid]`).
  - Renders a sticky video player beside step cards with clickable timestamps (`MM:SS`), calibrated quantity ranges, confidence badges, *"Don't move on until…"* visual checkpoints, reference frames (presigned S3 `GET` URLs), agent tool traces, and quantity evaluation (`EvalTable`).
- **Backend (`backend/`)**: Python 3.11 + FastAPI + Strands Agents + Faster-Whisper + `ffmpeg` + OpenCV.
  - Kept separate from Next.js serverless routes because Faster-Whisper, `strands-agents`, `ffmpeg`, and OpenCV run natively in Python.
  - **Pipeline**: Upload video → **Amazon S3** → **Faster-Whisper (local subprocess)** → **FFmpeg / OpenCV (local)** → **Amazon Bedrock (Mantle or Runtime)** (frame understanding) → **Strands Agent + Bedrock model** → **Save recipe to S3** → **Next.js displays recipe**.
  - **Transcription** (`transcribe_job.py`): defaults to local **Faster-Whisper** (`TRANSCRIBE_PROVIDER=local`) executed in an isolated subprocess so PyAV and OpenCV never share a process, splitting output into cue-sized utterance segments by pauses, sentence endings (`।`, `.`, `!`, `?`), and length caps. Optional Amazon Transcribe mode (`TRANSCRIBE_PROVIDER=aws`) remains available with a timeout and local fallback on `AccessDenied`.
  - **Cue-aware frame inspection** (`frames.py`, `tools.py`): computes asymmetric windows for `quantity`, `state_before_action`, and `state_to_reach`, extracts frames via `ffmpeg` into auto-cleaned temp directories, drops blurry/steam frames using OpenCV Laplacian sharpness (`pick_best`), and inspects them in parallel (`ThreadPoolExecutor(max_workers=6)`).
  - **Amazon Bedrock Multimodal Vision + Strands Agent** (`vision.py`, `agent.py`): supports both **Bedrock Mantle** (`BEDROCK_PROVIDER=mantle` with `BEDROCK_API_KEY`, OpenAI-compatible endpoint e.g. `qwen.qwen3-vl-235b-a22b-instruct` + `qwen.qwen3-next-80b-a3b-instruct`) and **Bedrock Runtime** (`BEDROCK_PROVIDER=runtime` via IAM Converse, e.g. Amazon Nova Pro/Lite).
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
2. **Amazon Bedrock (Multimodal Vision + Agent)**:
   - **Mantle API key mode** (`BEDROCK_PROVIDER=mantle`, auto-selected when `BEDROCK_API_KEY` or legacy `API` is set): targets `https://bedrock-mantle.<BEDROCK_REGION>.api.aws/v1` with `qwen.qwen3-vl-235b-a22b-instruct` (vision) and `qwen.qwen3-next-80b-a3b-instruct` (agent).
   - **IAM Runtime mode** (`BEDROCK_PROVIDER=runtime`): uses first-party Amazon Nova (`apac.amazon.nova-pro-v1:0` / `apac.amazon.nova-lite-v1:0`) via `bedrock-runtime` `Converse` — no Anthropic/Claude or third-party Marketplace form required.
3. **Optional — Amazon Transcribe**: Only required if you set `TRANSCRIBE_PROVIDER=aws` (`StartTranscriptionJob` and `GetTranscriptionJob` permissions in `AWS_REGION`). By default (`TRANSCRIBE_PROVIDER=local`), transcription runs locally with Faster-Whisper.
4. **System tools**: Python 3.11+, Node.js 20+, and `ffmpeg` installed on the backend host.

---

## Environment Setup

Copy `.env.example` to `.env` at the repository root and configure your bucket, regions, and model IDs:

```bash
cp .env.example .env
```

```env
AWS_REGION=ap-southeast-2
BEDROCK_REGION=ap-southeast-2
S3_BUCKET=andaaz-se-<unique>
BEDROCK_PROVIDER=mantle
BEDROCK_API_KEY=<your-bedrock-mantle-key>
VISION_MODEL_ID=qwen.qwen3-vl-235b-a22b-instruct
AGENT_MODEL_ID=qwen.qwen3-next-80b-a3b-instruct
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
