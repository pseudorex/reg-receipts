from datetime import datetime, timezone
import json
from pathlib import Path

from src.config import RagConfig

RELEASE_DIR = Path("release")
ACTIVE_PATH = RELEASE_DIR / "active.json"

def save_release(version, config, metrics, status, reasons = None, release_dir = RELEASE_DIR):
    release_dir.mkdir(parents=True, exist_ok=True)
    path = release_dir / f"{version}.json"
    if path.exists():
        raise FileExistsError(f"Release '{version}' already exists and is immutable.")

    manifest = {
        "version": version,
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reasons": reasons or [],
        "config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "embedding_model": config.embedding_model,
            "prompt_version": config.prompt_version,
            "min_score": config.min_score,
        },
        "metrics": metrics,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path

def load_release(versions, releases_dir = RELEASE_DIR):
    path = releases_dir / f"{versions}.json"
    if not path.exists():
        raise FileNotFoundError(f"Release '{versions}' not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def config_from_release(release: dict) -> RagConfig:
    return RagConfig(**release["config"])

def set_active(version: str, releases_dir: Path = RELEASE_DIR) -> None:
    """Point active.json to an existing release version."""
    load_release(version, releases_dir)  # ensure it exists
    active_file = releases_dir / "active.json"
    active_file.write_text(json.dumps({"version": version}, indent=2), encoding="utf-8")


def get_active(releases_dir: Path = RELEASE_DIR) -> dict | None:
    active_file = releases_dir / "active.json"
    if not active_file.exists():
        return None
    version = json.loads(active_file.read_text(encoding="utf-8"))["version"]
    return load_release(version, releases_dir)


def list_releases(releases_dir: Path = RELEASE_DIR) -> list[dict]:
    if not releases_dir.exists():
        return []
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(releases_dir.glob("*.json"))
        if p.name != "active.json"
    ]
