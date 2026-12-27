"""Downloads with retries and checksums."""
import hashlib
import os
import time
from pathlib import Path

import requests


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def get(url: str, tries: int = 6, **kwargs) -> requests.Response:
    """GET that waits and tries again on network errors, 429 and 5xx."""
    for attempt in range(tries):
        wait = 2 ** attempt
        try:
            r = requests.get(url, timeout=60, **kwargs)
            if r.status_code == 200:
                return r
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
            wait = max(wait, int(r.headers.get("Retry-After", 0) or 0))
            problem = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = type(e).__name__
        if attempt < tries - 1:
            time.sleep(wait)
    raise RuntimeError(f"could not download {url}: {problem}")


def download(url: str, path, checksum: str | None = None) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        with get(url, stream=True) as r, open(part, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
        part.replace(path)
    if checksum and sha256(path) != checksum:
        raise RuntimeError(f"checksum failed for {path}: delete it and run again")
    return path
