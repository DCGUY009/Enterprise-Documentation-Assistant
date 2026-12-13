# Enterprise Documentation Helper

Human-guided application for turning a screen recording and timestamped transcript into polished, reusable documentation with approved screenshots, DOCX export, and PDF export.

The transcript is source material, not the document. The application first interprets the user's purpose, proposes a section-based document plan and useful video moments, and asks the human to approve, move, remove, or add screenshot markers. Only after that review does the authoring pass write plain-English documentation. The draft remains editable and supports scoped AI revision requests before export.

## Quick Start

Requires Docker with the Compose plugin.

```bash
git clone --recurse-submodules https://github.com/DCGUY009/Enterprise-Documentation-Assistant.git
cd Enterprise-Documentation-Assistant
cp .env.example .env          # defaults to LLM_PROVIDER=mock: no API key needed
docker compose up --build
```

Open `http://localhost:3000`. To use a real model, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` (see [LLM Configuration](#llm-configuration)).

The frontend lives in its own repository, [Enterprise-Documentation-Assist-Frontend](https://github.com/DCGUY009/Enterprise-Documentation-Assist-Frontend), and is included here as a git submodule.

## Repository Layout

- `backend/` — FastAPI application (planning, frame extraction, authoring, revision, DOCX/PDF export).
- `doc-assist-frontend/` — **the DocPilot UI (git submodule, primary frontend)**: jobs dashboard, new-job wizard, live analysis progress, moment review, document editor with copilot revisions, real server exports, plus a working Insights page computed from real jobs. Clone with `git clone --recurse-submodules`, or run `git submodule update --init` in an existing checkout.
- `frontend/` — the original Next.js UI, now **legacy**. It still works against the same backend but receives no new features; run it only via the `legacy` Compose profile.

In the new UI, every page is functional: the full job workflow (create → analyze → review → edit → export), Templates, Insights, Settings (profile and new-job defaults stored in the browser, plus live server diagnostics from `GET /system`), and Help. Custom templates are stored in the browser and applied to jobs through the planning instructions; meeting-tool integrations are roadmap items shown as such.

## What Is Implemented

- Jobs dashboard plus a staged Create -> Review plan -> Edit document -> Export workflow.
- Purpose, audience, document type, and special instructions are captured before analysis.
- Timestamped transcript parsing for VTT, SRT, timestamped TXT, and timestamped JSON.
- A cost-conscious planning call creates the outline and screenshot suggestions from the transcript plus a screen-change timeline (local ffmpeg scene detection, no image is sent to an LLM).
- A deterministic coverage pass then retimes captures onto settled screens and adds moments the plan missed: where the speaker points at the screen, the result of a narrated action, and new screens that stay up. Every suggestion records why it was proposed and still needs human approval.
- One ffmpeg frame is captured per proposed marker. The default workflow does not send images to an LLM.
- AI cost tracking: every model call records the token usage the API reports, priced per model, split into the first draft and later changes (per job, per revision, and workspace-wide in Insights).
- Cost estimates before each AI step (calibrated from your own recorded calls) and an optional per-job AI budget the server enforces.
- Screenshots are cropped to the shared screen of meeting recordings (participant strip and name labels removed; switchable per job).
- Review can step a screenshot to the previous/next screen or the video playhead; an optional low-detail AI check flags meeting video and empty screens.
- A job glossary fixes names the transcript gets wrong ("N8 N -> n8n") before any model reads it, and enforces exact spellings in every AI step.
- Recordings without a transcript are transcribed automatically (OpenAI; whisper-1 segment timestamps by default).
- The review workspace shows the video and marker timeline beside concise rationale, nearby transcript, proposed content, and human feedback controls.
- A separate authoring call writes section-based prose only after the human resolves the markers.
- Word-like draft editing, scoped AI revision requests, and revision history.
- Timestamps and transcript evidence remain internal provenance and do not appear in normal authored exports.
- Built-in documentation templates: step-by-step guide, SOP, and troubleshooting guide.
- DOCX generation with embedded screenshots and PDF conversion through LibreOffice.
- Pluggable LLM provider layer for `mock`, `openai`, and `azure_openai`.

## Run Natively On Windows (No Docker)

Install Python 3.12 or newer, Node.js 20 or newer, ffmpeg, and LibreOffice. These commands must work from a new PowerShell window before starting the backend:

```powershell
python --version
node --version
ffmpeg -version
soffice --version
```

Create isolated dependencies from the repository root:

```powershell
git submodule update --init
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Set-Location doc-assist-frontend
npm ci
Set-Location ..
```

Configure `.env`. The normal OpenAI setup only needs:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_PLANNING_MODEL=gpt-5.6-luna
OPENAI_AUTHORING_MODEL=gpt-5.6-terra
FFMPEG_PATH=C:\Tools\ffmpeg\bin\ffmpeg.exe
LIBREOFFICE_PATH=C:\Program Files\LibreOffice\program\soffice.com
```

Start the backend and frontend in separate PowerShell windows.

Backend:

```powershell
Set-Location backend   # from the repository root
$env:APP_DATA_DIR="$PWD\data"
$env:CORS_ORIGINS="http://localhost:5173,http://localhost:3000"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file ..\.env
```

Frontend (DocPilot UI):

```powershell
Set-Location doc-assist-frontend   # from the repository root
npm run dev
```

Open `http://localhost:3000` (the dev server is pinned to port 3000, matching Docker, and
fails loudly if the port is taken); API documentation is at `http://localhost:8000/docs`.

The UI reaches the backend through its same-origin `/api/backend` proxy (Vite in dev,
nginx in Docker), so no backend hostname is baked into the browser bundle. If the
backend runs somewhere other than `http://localhost:8000`, set `BACKEND_INTERNAL_URL`
before `npm run dev`.

## Run With Docker

Docker is the primary runtime for this project because it packages Python, Node, ffmpeg, LibreOffice, and app dependencies together.

```powershell
git submodule update --init
Copy-Item .env.example .env
docker compose up --build
```

Linux/macOS shell:

```bash
git submodule update --init
cp .env.example .env
docker compose up --build
```

Open:

- UI: `http://localhost:3000`
- API: `http://localhost:8000`
- API health: `http://localhost:8000/health`

The `frontend` service builds the DocPilot UI from the `doc-assist-frontend` submodule and
serves it with nginx. Browser requests use the UI's same-origin `/api/backend` prefix, which
nginx proxies to the `backend` service over the Compose network. No public backend hostname is
baked into the browser bundle, so the UI also works when opened with a remote server hostname
or IP address.

The legacy Next.js UI is still available on port `3001` behind a Compose profile:

```bash
docker compose --profile legacy up --build frontend-legacy
```

The default `LLM_PROVIDER=mock` lets the pipeline run without API keys. It uses transcript heuristics to propose screenshot moments. Set `LLM_PROVIDER=openai` or `LLM_PROVIDER=azure_openai` in `.env` to use a cloud LLM.

## Run On A Linux Machine With Docker

This is the intended setup when Docker is blocked on a Windows VM but allowed on a Linux machine. You do not need to install Python packages, Node packages, ffmpeg, or LibreOffice directly on the Linux host; the containers handle those dependencies.

### 1. Install Docker on the Linux machine

Install Docker Engine with the Docker Compose plugin using your enterprise-approved Linux package source. After installation, verify Docker is reachable:

```bash
docker --version
docker compose version
docker info
```

If your Linux image uses the older standalone Compose binary, this repo's scripts also support `docker-compose`.

### 2. Configure environment

From the repository root on the Linux machine:

```bash
chmod +x scripts/linux/*.sh
./scripts/linux/check-docker.sh
cp .env.example .env
```

The default `.env` uses mock LLM mode and needs no API keys:

```env
LLM_PROVIDER=mock
```

For OpenAI or Azure OpenAI, edit `.env` before starting the containers.

### 3. Start both containers

Recommended:

```bash
./scripts/linux/start-all.sh
```

Equivalent raw command:

```bash
docker compose up --build
```

Open:

- UI: `http://localhost:3000`
- API: `http://localhost:8000`
- API health: `http://localhost:8000/health`

If you are connecting from another machine, replace `localhost` with the Linux machine hostname or IP address. Only port `3000` is required for the UI and its proxied API traffic. Port `8000` is exposed for direct API access and diagnostics, but does not need to be opened publicly for the application UI.

### 4. Start services separately if needed

Most of the time, use `start-all.sh`. If you specifically want separate terminals for container logs:

Terminal 1:

```bash
./scripts/linux/start-backend.sh
```

Terminal 2:

```bash
./scripts/linux/start-frontend.sh
```

These still run Docker containers through Compose. They do not start native Python or Node servers on the Linux host.

Stop everything:

```bash
./scripts/linux/stop-all.sh
```

### 5. Native Linux fallback

Native Linux without Docker is not the recommended path for this project. It is only useful if Docker is also blocked on Linux. In that case, manually install Python 3.12+, Node.js 20+, ffmpeg, LibreOffice, backend Python packages, and frontend npm packages, then run FastAPI and Next.js separately.

## Transcript Inputs

The MVP requires timestamps. Supported formats:

- `.vtt`
- `.srt`
- `.txt` with lines like `[00:05 - 00:08] Click Save`
- `.json` with a list or `segments` array containing `start`, `end`, and `text`

Plain untimestamped text is rejected because screenshots cannot be mapped reliably to the recording.

## Local Backend Tests

The parser tests require only Python plus the backend dependencies.

```powershell
cd backend
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Docker includes ffmpeg and LibreOffice, so the full media/export pipeline should be tested through Docker when possible.

## LLM Configuration

Mock mode:

```env
LLM_PROVIDER=mock
```

OpenAI mode:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_PLANNING_MODEL=gpt-5.6-luna
OPENAI_AUTHORING_MODEL=gpt-5.6-terra
FFMPEG_PATH=C:\Tools\ffmpeg\bin\ffmpeg.exe
LIBREOFFICE_PATH=C:\Program Files\LibreOffice\program\soffice.com
```

Azure OpenAI mode:

```env
LLM_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://...
AZURE_OPENAI_DEPLOYMENT=...
AZURE_OPENAI_API_VERSION=2024-10-21
```

Screenshot coverage and cost settings (all optional):

```env
# Scan the recording for screen changes and backfill missed moments (default true).
SCREENSHOT_COVERAGE_ENABLED=true
# Cap on suggested moments per job, planner + coverage (default 60, 5-150).
PLAN_MAX_SCREENSHOTS=60
# Reasoning effort for the planning call: none|low|medium|high (default low).
OPENAI_PLANNING_REASONING_EFFORT=low
# Crop screenshots to the shared screen of meeting recordings (default true).
AUTO_CROP_ENABLED=true
# Speech-to-text for recordings uploaded without a transcript. whisper-1 returns
# segment timestamps (best screenshot timing) but OpenAI retires it on 2027-02-26;
# text-only models such as gpt-transcribe are timed by silence-split chunks.
OPENAI_TRANSCRIPTION_MODEL=whisper-1
# Image model for the optional screenshot check (defaults to the planning model).
OPENAI_VISION_MODEL=gpt-5.6-luna
# Price models the built-in table does not know, e.g. an Azure deployment name.
# USD per 1M tokens; cached_input and long_* tiers are optional.
MODEL_PRICING_JSON={"my-deployment": {"input": 2.0, "cached_input": 0.2, "output": 12.0}}
```

Built-in rates cover `gpt-5.6-luna` and `gpt-5.6-terra` (OpenAI Standard tier, including the >272K-input long-context tier) as of 2026-11-05; costs are estimates from API-reported token counts, and your invoice is authoritative. Jobs created before cost tracking show "not recorded" rather than $0.

## Current MVP Boundaries

- Single-user Docker-first runtime; native Linux is only a fallback if Docker is also blocked.
- Built-in templates only (custom templates are stored in the browser).
- Automatic transcription requires the OpenAI provider.
- No authentication, SSO, rate limiting, upload/cost quotas, audit logging, or shared enterprise storage yet. Do not expose this build directly to untrusted public users until those controls are added.

## Architecture Diagrams

Open the [architecture diagram index](docs/architecture/README.md) for interactive Archify diagrams of the system, Docker deployment, and document workflow, plus source evidence and regeneration instructions.

## Contributing

Issues and pull requests are welcome. Please run the backend tests (`python -m unittest discover -s tests` from `backend/`) and, for frontend changes, `npm test` and `npm run build` in `doc-assist-frontend/` before opening a pull request.

## License

[MIT](LICENSE)
