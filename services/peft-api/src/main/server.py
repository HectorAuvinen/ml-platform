import argparse
import uvicorn
from src.main.api.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FastAPI server.")
    parser.add_argument("--host", default="0.0.0.0", help="Host")
    parser.add_argument("--port", type=int, default=8000, help="Port")
    parser.add_argument("--reload", action="store_true", help="Reload")
    parser.add_argument("--factory", action="store_true", help="Factory")
    args = parser.parse_args()

    uvicorn.run(
        "src.main.api.app:create_app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=args.factory,
    )


if __name__ == "__main__":
    main()
