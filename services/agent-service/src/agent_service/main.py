import os

import uvicorn

from .app import create_app

app = create_app()


def run():
    uvicorn.run(
        "agent_service.main:app",
        host=os.getenv("AGENT_HOST", "127.0.0.1"),
        port=int(os.getenv("AGENT_PORT", "8000")),
    )
