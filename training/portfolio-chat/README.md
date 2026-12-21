# Portfolio model training

The serving model is `hector-portfolio:latest`, based on Qwen2.5 3B Instruct.
Training uses the corresponding Hugging Face base model and QLoRA.

## Curate

Use the authenticated agent API:

1. List entries tagged `portfolio-chat`; inspect each candidate for accuracy and personal information.
2. Create a dataset and add only selected, consented entries.
3. Attach a `correction` feedback record containing the reviewed target answer to each selected entry.
4. Export the reviewed dataset.

```bash
curl -H "Authorization: Bearer $AGENT_API_KEY" \
  "http://127.0.0.1:8000/api/v1/portfolio-training/$DATASET_ID/export" \
  -o portfolio-training.jsonl
```

The exporter excludes entries without explicit consent or a correction.
Remove sensitive information from selected user messages before export. Do not
train on unreviewed output or include private visitor data.

## Train

Run on the GPU node during a maintenance window, with sufficient free VRAM.
Stop concurrent Ollama inference if memory is insufficient.

```bash
uv run python train.py --data portfolio-training.jsonl --output adapters/portfolio-v1
```

The output contains the adapter and tokenizer. Evaluate on a separate held-out
set before promoting. Register the adapter in the agent service model registry
as a new version. Import a compatible adapter into Ollama using a separate
model tag; update `AGENT_PORTFOLIO_MODEL` only after evaluation and compatibility
checks. See https://docs.ollama.com/import.

No training runs automatically on visitor requests.
