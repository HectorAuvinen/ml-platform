# ML Platform

**Parameter-efficient fine-tuning, controllable text generation and model-serving infrastructure.**

A portfolio monorepo by Hector Auvinen, bringing together experimental NLP
research and Python backend engineering. The research components preserve the
original experiment code; the serving platform is a separately runnable API.

## Research highlights

My MSc research investigated augmenting Disentangled Controllable Generation
(DCG) with bottleneck adapters, LoRA, IA³ and SSF on GPT-2. Experiments covered
Yelp and Mixture, under original and few-shot compositional protocols.

| Metric (average over thesis experiments) | DCG baseline | DCG + bottleneck adapter |
|---|---:|---:|
| Attribute control accuracy ↑ | 75.47% | 79.21% |
| Perplexity ↓ | 70.44 | 46.87 |

The bottleneck adapter achieved a **3.74 percentage-point accuracy improvement**
and **23.57 lower perplexity**. A reduced-parameter variant retained improvements
over DCG even after a 75% reduction in adapter parameter complexity. These are
historical thesis results, not benchmarks rerun during the monorepo migration.

## Projects

| Project | Scope | Status |
|---|---|---|
| [Adapter experiments](research/adapter-experiments/) | Configurable Houlsby/Pfeiffer adapter training, fine-tuning baselines, classification evaluation and statistical analysis | Research code |
| [PEFT-MCTG](research/peft-mctg/) | DCG + bottleneck adapters, LoRA, IA³ and SSF; training and evaluation scripts | MSc research |
| [CG4MCTG baseline](research/cg4mctg-baseline/) | Benchmark reproduction and multi-attribute generation baselines | Upstream-derived research |
| [Agent service](services/agent-service/) | Authenticated FastAPI API, dataset curation/JSONL export, feedback, model registry, artifact storage, Ollama model discovery and chat, PostgreSQL and Alembic | Implemented service |
| [PEFT API](services/peft-api/) | Early FastAPI service scaffold | Prototype |

## Architecture

```mermaid
flowchart LR
  A[Adapter experiments] --> R[Research evaluation]
  B[PEFT-MCTG] --> R
  C[CG4MCTG benchmark] --> R
  A -. future integration .-> D[Agent service]
  B -. future integration .-> D
  D --> E[(PostgreSQL metadata)]
  D --> F[Weight artifact storage]
  D --> G[Ollama inference]
  H[PEFT API prototype] -. future integration .-> D
```

Solid lines represent existing capabilities at component level; dotted lines
are planned integration. There is not yet a unified training pipeline.

## Run the service

```bash
cd services/agent-service
docker compose up -d --wait postgres
cp .env.example .env
uv sync --frozen
uv run alembic upgrade head
uv run server
```

Set a fresh local API key in `.env`; use it in the interactive OpenAPI docs at
http://127.0.0.1:8000/docs. See the [service README](services/agent-service/README.md)
for API and test instructions.

Research projects retain independent environments because their model/library
versions differ. Use their respective README files to reproduce experiments.

## Verification

The imported agent service passes **9 automated tests** (SQLite and mocked
Ollama) and Ruff. Python source syntax checks passed across all components.
PostgreSQL, live Ollama and GPU training have not been retested during this migration.

## Provenance and reproducibility

See [source provenance](PROVENANCE.md) for the exact upstream revisions,
migration decisions, licenses and omitted artifacts. The public monorepo
does not contain actual service credentials, model checkpoints, cached Arrow
datasets or a live deployment configuration. Research notebooks have cleared
outputs. Original repositories remain unchanged.

Portfolio: [hectorauvinen.com](https://hectorauvinen.com).
