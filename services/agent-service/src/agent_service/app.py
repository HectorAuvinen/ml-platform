import secrets

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .api import router
from .config import get_settings
from .health import router as health_router
from .portfolio import public_router, training_router

bearer = HTTPBearer(auto_error=False)


def authenticate(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None or not secrets.compare_digest(
        credentials.credentials, get_settings().api_key
    ):
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})


def create_app():
    app = FastAPI(title="Agent Service", version="0.1.0")
    app.include_router(health_router)
    app.include_router(router, dependencies=[Depends(authenticate)])
    app.include_router(training_router, dependencies=[Depends(authenticate)])
    app.include_router(public_router)
    return app
