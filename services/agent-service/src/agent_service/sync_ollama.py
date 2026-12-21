from sqlalchemy.orm import Session

from .db import get_engine
from .model_registry import sync_ollama_models


def main():
    with Session(get_engine()) as session:
        models = sync_ollama_models(session)
        session.commit()
    for model in models:
        print(
            f"Registered {model['tag']} as model {model['model_id']} / version {model['version_id']}"
        )


if __name__ == "__main__":
    main()
