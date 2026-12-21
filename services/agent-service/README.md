# Agent Service

A FastAPI API for collecting agent examples, curating datasets, recording feedback, and managing model weight artifacts. Includes PostgreSQL persistence, Swagger, migrations, a container image.

## What works now

- Full create/read/list/replace/delete for entries, datasets, feedback, models, model versions, prompts and skills.
- Arbitrary JSON entry content, attributes and tags. Entries need not belong to a dataset.
- Many-to-many dataset membership; retry-safe add/remove; paginated member listing.
- JSONL dataset export, streamed from the database.
- Numeric scores/rewards, corrected responses, chosen/rejected preferences, and comments.
- Model version metadata plus single-file weight upload, checksum, download and explicit deletion.
- Idempotent Ollama model discovery and authenticated chat through the installed Ollama service.
- Bearer API key required for every data operation. Swagger and OpenAPI describe the API publicly; they expose no stored records.
- Database liveness/readiness checks, Alembic migrations, tests and CI/image publishing.

Prompts and skills are editable text records in v1. Their revision history, training jobs, and dataset snapshots are future work. Ollama model discovery and chat are supported; no training or model modification happens automatically.

## Local start

Requires Python 3.12+, uv and Docker with Compose. The demo uses an isolated
local PostgreSQL database, not an existing shared database.

```bash
docker compose up -d --wait postgres
cp .env.example .env
uv sync --frozen
uv run alembic upgrade head
uv run server
```

Set `AGENT_API_KEY` in the local, Git-ignored `.env` file to a fresh random
value. Open http://127.0.0.1:8000/docs and use **Authorize** with that value.
Ollama is optional for the CRUD API; if installed locally, its default URL
is http://127.0.0.1:11434.

## API

All resource routes begin with `/api/v1`. IDs are server-generated UUID strings. JSON bodies reject unknown top-level fields. PUT replaces the full editable representation; omitted default fields reset. There is no PATCH in v1. Lists use `offset` and `limit` (default 50, maximum 200), with stable ordering. Missing records return 404, conflicts 409, validation errors 422.

| Resource | Paths | Body |
| --- | --- | --- |
| Entries | `/entries`, `/entries/{id}` | `kind`, `content`, optional `attributes`, `tags` |
| Datasets | `/datasets`, `/datasets/{id}` | `name`, optional `description`, `attributes` |
| Feedback | `/feedback`, `/feedback/{id}` | `entry_id`, `kind`, `payload` |
| Models | `/models`, `/models/{id}` | `name`, optional `description`, `attributes` |
| Model versions | `/model-versions`, `/model-versions/{id}` | `model_id`, `version`, `format`, optional `base_model`, `provenance` |
| Prompts | `/prompts`, `/prompts/{id}` | `name`, `content`, optional `attributes` |
| Skills | `/skills`, `/skills/{id}` | `name`, `content`, optional `attributes` |

Each collection supports POST and GET; each individual record supports GET, PUT and DELETE. Names are unique per resource; model version labels are unique within their model.

| Operation | Endpoint |
| --- | --- |
| Add entry to dataset | `PUT /datasets/{dataset_id}/entries/{entry_id}` |
| Remove entry from dataset | `DELETE /datasets/{dataset_id}/entries/{entry_id}` |
| List dataset entries | `GET /datasets/{dataset_id}/entries` |
| Export current entry records | `GET /datasets/{dataset_id}/export` |
| List entry annotations | `GET /entries/{entry_id}/feedback` |
| Upload weight file | `POST /model-versions/{id}/artifact` (multipart `file`) |
| Download weight file | `GET /model-versions/{id}/artifact` |
| Delete weight file | `DELETE /model-versions/{id}/artifact` |
| Sync installed Ollama models | `POST /models/sync-ollama` |
| Chat with an Ollama model version | `POST /model-versions/{id}/chat` |

Ollama models are stored in `models` and `model_versions`; syncing is idempotent and records the Ollama tag, digest, size, and model details. Call the sync endpoint after adding models to Ollama. Use the returned `version_id` to chat:

```json
{"messages":[{"role":"user","content":"Explain this Python error"}]}
```

Send that body to `POST /api/v1/model-versions/{version_id}/chat` with the bearer API key. The response is Ollama's non-streaming `/api/chat` response.

### Capture and annotate

In Swagger, create an entry:

```json
{
  "kind": "conversation",
  "content": {
    "messages": [
      {"role": "user", "content": "Explain this error"},
      {"role": "assistant", "content": "The problem is..."}
    ]
  },
  "attributes": {
    "conversation_id": "abc123",
    "message_ids": ["m12", "m13"],
    "model": "local-model:v1",
    "prompt_version": "v3"
  },
  "tags": ["debugging"]
}
```

Capture only the selected section, or use `attributes` to retain source message IDs/character offsets. Then create feedback with the returned `entry_id`:

```json
{"entry_id":"ENTRY_ID","kind":"score","payload":{"value":0.8,"comment":"Correct but verbose"}}
```

Other payloads:

```json
{"entry_id":"ENTRY_ID","kind":"reward","payload":{"value":1}}
{"entry_id":"ENTRY_ID","kind":"correction","payload":{"response":"A better response"}}
{"entry_id":"ENTRY_ID","kind":"preference","payload":{"chosen":"Concise answer","rejected":"Verbose answer"}}
{"entry_id":"ENTRY_ID","kind":"comment","payload":{"text":"Review before training"}}
```

Scores have no imposed scale; retain scale/rubric information in the payload. Feedback is editable through explicit PUT/DELETE; multiple annotations are preserved as separate records. Deleting an entry cascades its annotations and memberships. Deleting a dataset deletes memberships, not entries.

### Model artifacts

Create a model, then a version (e.g. `format: gguf`, `safetensors` or `lora`). Upload a file using Swagger. For multi-file checkpoints, upload an archive; v1 stores opaque bytes and never loads or executes them.

Weight bytes are immutable while attached; a second upload returns 409. To replace weights, create a new version. The explicit artifact DELETE permits removing bytes while retaining version metadata. A version with attached bytes cannot be deleted; a model with versions cannot be deleted.

Postgres holds IDs, metadata, provenance and SHA-256; the PVC holds bytes. Artifact names are generated internally, independent of user filenames. Uploads use chunked reads into a temporary file and atomic rename. FastAPI's multipart parser may spool the incoming request to temporary disk before this application limit runs. Default application limit is 20 GiB; allow enough temporary disk and PVC capacity. There is no storage quota or content-format verification in v1.

The DB and filesystem cannot share one transaction. Failed upload commits remove the new file; process termination can leave orphan files. Artifact deletion clears the DB reference before removing bytes, also potentially leaving an orphan on interruption. Back up both stores; don't automatically delete unreferenced files without review.

## Container deployment

Build with `docker build -t agent-service:local .`. Configure a dedicated
PostgreSQL database, a strong bearer key, the Ollama URL (if needed), and a
persistent artifact directory. Run Alembic migrations before starting the API.
Cluster-specific deployment and credential scripts remain in the original service
repository and are not included in this public portfolio.

## Development

```bash
uv sync --frozen
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests default to temporary SQLite for quick local checks. The upstream CI sets `AGENT_TEST_DATABASE_URL` to a disposable PostgreSQL 17 database and runs the same API tests there. Tests DROP ALL application tables in that test database. NEVER point this variable at your real database.

Migrations:

```bash
uv run alembic revision --autogenerate -m "Describe change"
uv run alembic upgrade head
uv run alembic check
```

Review generated migrations. The application never runs `create_all` on startup.

## Structure and next steps

`src/agent_service/`: config, SQLAlchemy models, request schemas, reusable CRUD routes, relationship/artifact endpoints, filesystem storage, application/authentication. `migrations/`: versioned schema. `tests/`: API behavior and artifact lifecycle. No queue, worker, GPU dependency or training framework is required yet.

Dataset export is a current raw-data export, not a frozen reproducible training snapshot, and doesn't automatically embed feedback. Next implement snapshot/version tables and explicit SFT/preference export validation. Then add prompt/skill revisions, training runs referencing snapshots and base weight versions, and evaluation results. Keep training execution in a separate worker/GPU Job; keep this API the control and metadata service.

## Validation of this delivered project

See `VALIDATION.md` for checks performed in the creation environment and checks that require a deployment.
