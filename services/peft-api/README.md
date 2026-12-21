# PEFT API prototype

An early FastAPI scaffold for exposing adapter training and inference.
Currently implements a health endpoint only; model training and inference routes
are not implemented.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.main.server --factory --host 127.0.0.1
```

Open http://127.0.0.1:8000/docs or call `curl http://127.0.0.1:8000/health`.
