from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .config import DATA_DIR, PROFILE_PATH, get_movies_md_path
from .recommender import CineEngine


VAULT_ENTRY_RE = re.compile(
    r"^##\s+(.+?)\s*\((\d{4})\)\s*[—–-]\s*(\d+(?:\.\d+)?)/10\s*$"
)


def load_raw_profile() -> dict[str, Any]:
    if not PROFILE_PATH.exists():
        return {"ratings": {}, "seen": [], "skipped": []}
    try:
        with PROFILE_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("ratings", {})
        data.setdefault("seen", [])
        data.setdefault("skipped", [])
        return data
    except (OSError, json.JSONDecodeError):
        return {"ratings": {}, "seen": [], "skipped": []}


def save_raw_profile(data: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    tmp.replace(PROFILE_PATH)


def parse_markdown_ratings(engine: CineEngine) -> dict[str, dict[str, Any]]:
    """Read optional external markdown watch log (`## Title (Year) — X/10`)."""
    movies_md = get_movies_md_path()
    if not movies_md or not movies_md.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        lines = movies_md.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    for line in lines:
        m = VAULT_ENTRY_RE.match(line.strip())
        if not m:
            continue
        title, year, score_s = m.group(1), m.group(2), m.group(3)
        rec = engine.resolve(f"{title} ({year})")
        if rec is None:
            continue
        out[rec.imdb_id] = {
            "score": float(score_s),
            "title": rec.title,
            "year": rec.year,
            "media_type": rec.media_type,
            "source": "markdown",
        }
    return out


def get_effective_profile(engine: CineEngine) -> dict[str, Any]:
    local = load_raw_profile()
    md_ratings = parse_markdown_ratings(engine)
    merged_ratings = dict(md_ratings)
    for iid, info in local["ratings"].items():
        merged_ratings[iid] = {**info, "source": "local"}
    return {
        "ratings": merged_ratings,
        "seen": set(local.get("seen", [])),
        "skipped": set(local.get("skipped", [])),
    }


def rate_title(engine: CineEngine, query: str, score: float, note: str | None = None):
    rec = engine.resolve(query)
    if rec is None:
        return None
    data = load_raw_profile()
    entry: dict[str, Any] = {
        "score": float(score),
        "title": rec.title,
        "year": rec.year,
        "media_type": rec.media_type,
    }
    if note:
        entry["note"] = note
    data["ratings"][rec.imdb_id] = entry
    save_raw_profile(data)
    return rec


def add_flag(engine: CineEngine, query: str, field: str):
    rec = engine.resolve(query)
    if rec is None:
        return None
    data = load_raw_profile()
    lst = data.setdefault(field, [])
    if rec.imdb_id not in lst:
        lst.append(rec.imdb_id)
    save_raw_profile(data)
    return rec


def remove_flag(engine: CineEngine, query: str, field: str):
    rec = engine.resolve(query)
    if rec is None:
        return None
    data = load_raw_profile()
    lst = data.get(field, [])
    if rec.imdb_id in lst:
        lst.remove(rec.imdb_id)
        save_raw_profile(data)
    return rec


def import_csv_file(engine: CineEngine, csv_path: Path) -> tuple[int, int]:
    """Import Letterboxd (ratings.csv / watched.csv) or IMDb export CSV."""
    data = load_raw_profile()
    imported_ratings = 0
    imported_seen = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])

        if "Const" in cols:
            for row in reader:
                iid = (row.get("Const") or "").strip()
                if not iid.startswith("tt"):
                    continue
                yr_raw = row.get("Your Rating")
                recs = engine.get_by_ids([iid])
                rec = recs.get(iid)
                if yr_raw and yr_raw.strip():
                    data["ratings"][iid] = {
                        "score": float(yr_raw.strip()),
                        "title": rec.title if rec else row.get("Title", iid),
                        "year": rec.year if rec else None,
                        "media_type": rec.media_type if rec else "movie",
                    }
                    imported_ratings += 1
                else:
                    if iid not in data["seen"]:
                        data["seen"].append(iid)
                        imported_seen += 1

        elif "Name" in cols:
            for row in reader:
                name = (row.get("Name") or "").strip()
                year = (row.get("Year") or "").strip()
                if not name:
                    continue
                q = f"{name} ({year})" if year else name
                rec = engine.resolve(q, media_type="movie")
                if rec is None:
                    continue
                r_raw = row.get("Rating")
                if r_raw and r_raw.strip():
                    score_10 = round(float(r_raw.strip()) * 2.0, 1)
                    data["ratings"][rec.imdb_id] = {
                        "score": score_10,
                        "title": rec.title,
                        "year": rec.year,
                        "media_type": rec.media_type,
                    }
                    imported_ratings += 1
                else:
                    if rec.imdb_id not in data["seen"]:
                        data["seen"].append(rec.imdb_id)
                        imported_seen += 1
        else:
            raise ValueError(
                "Unrecognized CSV format. Expected Letterboxd (Name,Year[,Rating]) "
                "or IMDb (Const[,Your Rating])."
            )

    save_raw_profile(data)
    return imported_ratings, imported_seen
