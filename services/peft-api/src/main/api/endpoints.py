from fastapi import APIRouter, status
from pydantic import BaseModel

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: int # add real type

@router.get("/health",response_model=HealthResponse, status_code=status.HTTP_200_OK, summary="TODO")
def health_check() -> HealthResponse:
    return HealthResponse(status=status.HTTP_200_OK)
