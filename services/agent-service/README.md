# Agent Service

FastAPI service for collecting examples and feedback, managing datasets,
registering model versions and artifacts, and routing inference to Ollama.

```mermaid
flowchart LR
    Client --> API[FastAPI]
    API --> DB[(PostgreSQL)]
    API --> Store[Artifact storage]
    API --> Ollama[Ollama API]
    Ollama --> GPU[GPU]
```

## Setup

Requires Python 3.12+, uv and Docker with Compose. Use a dedicated local PostgreSQL database.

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

## Development

```bash
uv sync --frozen
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests default to temporary SQLite for quick local checks. CI sets `AGENT_TEST_DATABASE_URL` to a disposable PostgreSQL 17 database and runs the same API tests there. Tests DROP ALL application tables in that test database. NEVER point this variable at your real database.

Migrations:

```bash
uv run alembic revision --autogenerate -m "Describe change"
uv run alembic upgrade head
uv run alembic check
```

Review generated migrations. The application never runs `create_all` on startup.

## Limitations

Dataset export streams current entry records; it does not freeze a dataset snapshot
or join feedback into training examples. Prompts and skills are mutable records.
Model training and deployment are separate from the service.


## Portfolio chat

Enable with `AGENT_PORTFOLIO_CHAT_ENABLED=true` and set
`AGENT_PORTFOLIO_MODEL=hector-portfolio:latest`. The public
`POST /api/portfolio-chat` accepts a bounded alternating message history and
an optional `contribute` boolean. Its model and inference limits are fixed
server-side. Only consented question/answer pairs are saved as training
candidates; the authenticated registry and data endpoints are not exposed
by the website ingress.

[Training workflow](../../training/portfolio-chat/README.md)
