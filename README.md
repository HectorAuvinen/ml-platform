# ML Platform

Parameter-efficient fine-tuning, multi-aspect controllable text generation and
model-serving infrastructure.

## Architecture

```mermaid
flowchart LR
    subgraph Research
        A[Adapter experiments] --> E[Evaluation]
        B[PEFT-MCTG] --> E
        C[CG4MCTG] --> E
    end

    subgraph Serving
        S[Portfolio website] --> D[Agent service]
        D --> M[(PostgreSQL)]
        D --> W[Artifact storage]
        D --> G[Ollama]
        G --> GPU[GPU]
    end

    B -. training integration .-> D
    P[PEFT API] -. training integration .-> D
    M --> T[Reviewed training dataset]
    T --> L[Portfolio LoRA training]
    L -. evaluated adapter .-> G
```

Dotted edges represent planned integrations.

## Research

Experiments augment Disentangled Controllable Generation (DCG) on GPT-2 with
bottleneck adapters, LoRA, IA³ and SSF across Yelp and Mixture under original
and few-shot compositional protocols.

| Metric (MSc thesis, averaged across experiments) | DCG | DCG + bottleneck adapter |
|---|---:|---:|
| Attribute control accuracy ↑ | 75.47% | 79.21% |
| Perplexity ↓ | 70.44 | 46.87 |

A variant using 75% fewer adapter parameters also improved over DCG.

| Component | Description |
|---|---|
| [Adapter experiments](research/adapter-experiments/) | Houlsby/Pfeiffer adapters, full fine-tuning baselines and statistical analysis |
| [PEFT-MCTG](research/peft-mctg/) | Training and evaluation of PEFT-augmented controllable generation |
| [CG4MCTG](research/cg4mctg-baseline/) | Benchmark reproduction |
| [Agent service](services/agent-service/) | Dataset curation, feedback, model registry, artifact storage and Ollama inference |
| [Portfolio model training](training/portfolio-chat/) | Consent-based dataset curation and QLoRA adaptation for the website assistant |
| [PEFT API](services/peft-api/) | Training and inference API scaffold |

## Development

```bash
cd services/agent-service
docker compose up -d --wait postgres
cp .env.example .env
uv sync --frozen
uv run alembic upgrade head
uv run server
```

Set `AGENT_API_KEY` in `.env` and open [OpenAPI documentation](http://127.0.0.1:8000/docs).
For remote GPU inference, configure `AGENT_OLLAMA_BASE_URL` with the Ollama
endpoint.

Research dependencies and experiment commands are documented per component.
See [provenance and benchmark data](PROVENANCE.md).
