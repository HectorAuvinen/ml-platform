import hashlib
import os
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile


class LocalArtifactStore:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        if Path(key).name != key or key.startswith("."):
            raise ValueError("Invalid artifact key")
        return self.root / key

    def save(self, upload: UploadFile, max_bytes: int):
        key = str(uuid4())
        destination = self.path(key)
        temporary = self.root / f".{key}.part"
        digest = hashlib.sha256()
        size = 0
        try:
            with temporary.open("xb") as output:
                while chunk := upload.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(413, "Artifact exceeds upload limit")
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if size == 0:
                raise HTTPException(422, "Empty artifact")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return key, digest.hexdigest(), size

    def delete(self, key):
        self.path(key).unlink(missing_ok=True)
