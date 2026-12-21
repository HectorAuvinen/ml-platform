from fastapi import FastAPI
from src.main.api.endpoints import router


def create_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return app
