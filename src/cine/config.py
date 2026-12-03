from __future__ import annotations

import json
import os
from pathlib import Path
import re
import unicodedata


DATA_DIR = Path(os.environ.get("CINE_DATA_DIR", str(Path.home() / ".cine")))
RAW_DIR = DATA_DIR / "raw"
CATALOG_DB = DATA_DIR / "catalog.db"
TRAKT_MODEL = DATA_DIR / "trakt_svd.npz"
LB_MODEL = DATA_DIR / "lb_svd.npz"
PROFILE_PATH = DATA_DIR / "profile.json"
CONFIG_PATH = DATA_DIR / "config.json"

USER_AGENT = "cine-cli/0.1"

DATASET_URLS = {
    "title.ratings.tsv.gz": "https://datasets.imdbws.com/title.ratings.tsv.gz",
    "title.basics.tsv.gz": "https://datasets.imdbws.com/title.basics.tsv.gz",
    "trakt_0.parquet": (
        "https://huggingface.co/datasets/jahb57/trakt_users_12k/resolve/main/"
        "data/train-00000-of-00002.parquet"
    ),
    "trakt_1.parquet": (
        "https://huggingface.co/datasets/jahb57/trakt_users_12k/resolve/main/"
        "data/train-00001-of-00002.parquet"
    ),
    "letterboxd.parquet": (
        "https://huggingface.co/datasets/titouann/letterboxd-10m-movies-ratings-2025/"
        "resolve/main/train.parquet"
    ),
}


def load_user_config() -> dict[str, str]:
    """Load optional user config from DATA_DIR/config.json."""
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_user_config(cfg: dict[str, str]) -> None:
    """Save optional user config to DATA_DIR/config.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CONFIG_PATH)


def get_movies_md_path() -> Path | None:
    """Return optional markdown ratings file path from env or config."""
    raw = os.environ.get("CINE_MOVIES_MD") or load_user_config().get("movies_md")
    return Path(raw).expanduser() if raw else None


def get_env_file_path() -> Path | None:
    """Return optional .env file path from env or config."""
    raw = os.environ.get("CINE_ENV_FILE") or load_user_config().get("env_file")
    return Path(raw).expanduser() if raw else None


def slugify(text: str) -> str:
    """Normalize a title or slug into a canonical ASCII hyphenated slug."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKD", text)
    ascii_text = norm.encode("ascii", "ignore").decode("ascii").lower()
    ascii_text = ascii_text.replace("'", "").replace("\u2019", "").replace("`", "")
    ascii_text = ascii_text.replace("&", " and ")
    ascii_text = re.sub(r"[^a-z0-9]+", "-", ascii_text)
    return ascii_text.strip("-")


def read_env_key(name: str) -> str | None:
    """Look up an API key from os.environ or optional configured .env file."""
    val = os.environ.get(name)
    if val:
        return val.strip()
    env_path = get_env_file_path()
    if not env_path or not env_path.exists():
        return None
    try:
        with env_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
    except OSError:
        return None
    return None
