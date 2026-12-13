# Architecture diagrams

These diagrams describe the repository as inspected on **2026-10-07**. Open the HTML files locally in a browser. Each file is self-contained, supports light and dark themes, and includes an Export menu for image and SVG downloads.

| View | Interactive diagram | Editable specification |
| --- | --- | --- |
| System architecture | [Open overview](../../.archify/architecture-system-overview-20261007-122452/system-overview.html) | [JSON](../../.archify/architecture-system-overview-20261007-122452/candidate.json) |
| Docker containers, proxies and storage | [Open deployment](../../.archify/architecture-docker-deployment-20261007-122452/docker-deployment.html) | [JSON](../../.archify/architecture-docker-deployment-20261007-122452/candidate.json) |
| Recording, human review, authoring and export | [Open workflow](../../.archify/workflow-document-workflow-20261007-122452/document-workflow.html) | [JSON](../../.archify/workflow-document-workflow-20261007-122452/candidate.json) |

The diagrams were generated with [Archify v3.0.1](https://github.com/tt-a1i/archify/tree/v3.0.1), an MIT-licensed diagram renderer and agent skill. Its [authoring skill](https://github.com/tt-a1i/archify/blob/v3.0.1/archify/SKILL.md) turns an authored JSON specification into validated interactive HTML. The JSON here was written after tracing this repository's code; regenerating it renders the existing specification and does not automatically rediscover the architecture. The bundled viewer's [Archify license](ARCHIFY-LICENSE.txt) is retained here.

## What the views show

- **System:** DocPilot runs in the browser and calls FastAPI through a same-origin proxy. The backend owns job state in SQLite and project files on disk. Its provider adapter chooses local mock behavior or configured OpenAI/Azure OpenAI calls. Browser settings and custom templates use localStorage.
- **Deployment:** Compose starts the nginx frontend on host port 3000 and FastAPI on port 8000. nginx proxies `/api/backend` to `backend:8000`. The optional `legacy` profile adds the Next.js UI on port 3001. The `backend-data` volume mounts at `/data`; ffmpeg and LibreOffice run inside the backend container. Native development uses the Vite proxy instead of nginx.
- **Workflow:** A recording and timestamped transcript become a text-only plan and proposed frames. The human resolves every marker; approved screenshots must exist before authoring proceeds. The draft supports manual edits and scoped AI revisions, then DOCX/PDF generation and download.

Planning, authoring and revision use FastAPI `BackgroundTasks` in the same Uvicorn process. Live writing snapshots are held in memory and delivered over SSE; the UI also polls persisted job state. Export runs in the API request. The normal `/analyze` route calls `_plan_project_job`; the older scene-detection and visual-analysis code is outside this default path. These views describe the current single-user implementation.

## Source evidence

The diagrams were generated from a pre-release revision of this repository and its frontend submodule; the commit IDs recorded in the generated files refer to that earlier history and are not present in the published repository. Regenerate the diagrams to pin them to a current commit.

Archify verifies node source paths and line ranges against committed bytes at the parent revision. `link_mode: local-only` keeps source references as repository paths without assuming the remote is publicly accessible. A node's `SRC` control exposes those references. The source locations support human review; automated checks do not prove the semantic truth of every architecture claim.

The primary frontend is a separate Git submodule. Parent-diagram frontend citations point to the parent README and Compose contract. Its implementation was also inspected directly at the submodule revision, as recorded below; those files are not misrepresented as parent-repository blobs.

| Responsibility | Inspected source |
| --- | --- |
| Containers, ports and persistent volume | [docker-compose.yml](../../docker-compose.yml), [backend/Dockerfile](../../backend/Dockerfile) |
| API operations and state transitions | [backend/app/main.py](../../backend/app/main.py), especially lines 163-221, 395-649, 665-985 and 2152-2189 |
| SQLite schema and transactional writes | [backend/app/db.py](../../backend/app/db.py) |
| Data paths and provider configuration | [backend/app/config.py](../../backend/app/config.py) |
| Transcript parsing and frame capture | [transcript_parser.py](../../backend/app/transcript_parser.py), [screenshots.py](../../backend/app/screenshots.py) |
| Planning, authoring and revision providers | [providers.py](../../backend/app/llm/providers.py), especially lines 436-540 and 807-851 |
| DOCX and PDF generation | [document_generator.py](../../backend/app/document_generator.py), especially lines 585-700 and 1243-1310 |
| In-process live progress | [live.py](../../backend/app/live.py), [SSE endpoint](../../backend/app/main.py) lines 527-557 |
| Primary proxy and native dev proxy (submodule) | [nginx.conf](../../doc-assist-frontend/nginx.conf) lines 12-22, [vite.config.js](../../doc-assist-frontend/vite.config.js) |
| Browser requests, SSE and polling (submodule) | [api.js](../../doc-assist-frontend/src/lib/api.js) lines 13-104, [App.jsx](../../doc-assist-frontend/src/App.jsx) lines 80-100 |
| Local preferences and custom templates (submodule) | [settings.js](../../doc-assist-frontend/src/lib/settings.js) lines 20-49, [templates.js](../../doc-assist-frontend/src/data/templates.js) lines 77-92 |
| Legacy Next.js proxy | [next.config.mjs](../../frontend/next.config.mjs) |

## Validation

[validation.json](validation.json) records the current specification and HTML hashes, gate results, and paths to full Archify receipts. All three diagrams passed source validation, delivery, all nine artifact checks, and the headless Chrome browser gate with zero errors and warnings. Browser checks cover 1440x900, 1600x1000, 1920x1080 and 2048x1320, including light/dark theme checks.

[visual-review.json](visual-review.json) separately records the exact artifact hashes and captures inspected for visual review. Source badges, labels, node fit and arrow routes were inspected in light mode at 1440x900 and dark mode at 2048x1320. The workflow retains three automatic route detours reported as advisory by Archify; their directions remain traceable. Deployment and workflow notes are below the diagram and may require page scrolling. No application runtime tests were run because only documentation and its generation script changed.

## Regenerate

Requirements: Node.js 18+, Git, Chrome/Chromium, and a local Archify v3.0.1 checkout. This does not require an LLM API key or running the application. From the repository root, download the tool once into the ignored `.tmp` directory:

```sh
git clone --depth 1 --branch v3.0.1 https://github.com/tt-a1i/archify.git .tmp/archify
node scripts/generate-architecture.mjs
```

The tool checkout used here is commit `2ab3cae7ac2c2a55d7386ca789d03c4fcd31816c`. No global skill installation or npm dependency installation is needed. To use an existing checkout:

```sh
node scripts/generate-architecture.mjs /path/to/archify/archify/bin/archify.mjs
```

The script reads [diagrams.json](diagrams.json), runs Archify `finalize` for each candidate, and updates `validation.json`. Each run creates a new `checks/` directory beside each diagram so earlier browser evidence stays intact. It exits unsuccessfully if any gate fails. Generated HTML is the deliverable; edit `candidate.json` rather than the HTML.

When the application changes, trace the affected behavior, update the JSON topology and source ranges, and pin the appropriate committed repository revision before regenerating. Refresh this source map when the frontend submodule changes. A changed artifact also requires fresh visual review; the old visual-review hash only applies to the inspected bytes. Archify's optional `visual-check` command can capture that new output in a fresh directory.
