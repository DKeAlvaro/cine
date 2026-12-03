from __future__ import annotations

import json
import sys
from typing import Any

from .profile import add_flag, get_effective_profile, rate_title
from .recommender import CineEngine, Recommendation


def _rec_dict(r: Recommendation) -> dict[str, Any]:
    rec = r.record
    return {
        "imdb_id": rec.imdb_id,
        "title": rec.title,
        "year": rec.year,
        "media_type": rec.media_type,
        "runtime": rec.runtime,
        "genres": rec.genres,
        "imdb_rating": rec.imdb_rating,
        "imdb_votes": rec.imdb_votes,
        "cross_genre": r.cross_genre,
        "gem": r.gem,
        "director": r.director,
        "country": r.country,
        "description": rec.description,
        "why": r.why,
    }


TOOLS = [
    {
        "name": "cine_like",
        "description": "Recommend non-obvious, cross-genre or cross-media movies/series from seed titles using real Letterboxd + Trakt collaborative spaces.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seeds": {"type": "array", "items": {"type": "string"}},
                "unlike": {"type": "array", "items": {"type": "string"}},
                "media_type": {"type": "string", "enum": ["any", "movie", "series"], "default": "any"},
                "cross_genre": {"type": "boolean", "default": True},
                "pure_cross_genre": {"type": "boolean", "default": False},
                "obscurity": {"type": "number", "default": 0.45},
                "vibe": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["seeds"],
        },
    },
    {
        "name": "cine_for_me",
        "description": "Recommend movies/series tailored to the user's saved profile ratings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_type": {"type": "string", "enum": ["any", "movie", "series"], "default": "any"},
                "cross_genre": {"type": "boolean", "default": False},
                "obscurity": {"type": "number", "default": 0.45},
                "vibe": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "cine_search",
        "description": "Search movies and TV series in the IMDb/Trakt/Letterboxd catalog.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "media_type": {"type": "string", "enum": ["any", "movie", "series"], "default": "any"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "cine_info",
        "description": "Get metadata, synopsis, closest neighbors, and cross-genre neighbors for a title.",
        "inputSchema": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    },
    {
        "name": "cine_rate",
        "description": "Save a 1-10 rating for a movie or series in the user's local profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "score": {"type": "number"},
                "note": {"type": "string"},
            },
            "required": ["title", "score"],
        },
    },
    {
        "name": "cine_skip",
        "description": "Mark a title as skipped so it never shows up in future recommendations.",
        "inputSchema": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    },
]


def _handle_tool(engine: CineEngine, name: str, args: dict[str, Any]) -> Any:
    if name == "cine_like":
        prof = get_effective_profile(engine)
        pos = []
        for s in args.get("seeds", []):
            rec = engine.resolve(s)
            if rec:
                pos.append((rec.imdb_id, 1.0))
        if not pos:
            return {"error": "No matching seed titles found"}
        neg = []
        for s in args.get("unlike", []):
            rec = engine.resolve(s)
            if rec:
                neg.append((rec.imdb_id, 1.0))
        exclude = set(prof["ratings"].keys()) | prof["seen"] | prof["skipped"]
        recs = engine.recommend(
            pos_seeds=pos,
            neg_seeds=neg,
            exclude_ids=exclude,
            media_type=args.get("media_type", "any"),
            obscurity=float(args.get("obscurity", 0.45)),
            cross_genre=bool(args.get("cross_genre", True)),
            pure_cross_genre=bool(args.get("pure_cross_genre", False)),
            vibe=args.get("vibe"),
            top_k=int(args.get("limit", 10)),
        )
        return [_rec_dict(r) for r in recs]

    if name == "cine_for_me":
        prof = get_effective_profile(engine)
        pos, neg = [], []
        for iid, info in prof["ratings"].items():
            sc = float(info["score"])
            if sc >= 7.5:
                pos.append((iid, (sc - 6.0) / 4.0))
            elif sc <= 5.5:
                neg.append((iid, (6.0 - sc) / 4.0))
        if not pos:
            return {"error": "No positive ratings (>=7.5) in profile yet"}
        exclude = set(prof["ratings"].keys()) | prof["seen"] | prof["skipped"]
        recs = engine.recommend(
            pos_seeds=pos,
            neg_seeds=neg,
            exclude_ids=exclude,
            media_type=args.get("media_type", "any"),
            obscurity=float(args.get("obscurity", 0.45)),
            cross_genre=bool(args.get("cross_genre", False)),
            vibe=args.get("vibe"),
            top_k=int(args.get("limit", 10)),
        )
        return [_rec_dict(r) for r in recs]

    if name == "cine_search":
        hits = engine.search(
            args["query"],
            media_type=args.get("media_type", "any"),
            limit=int(args.get("limit", 10)),
        )
        return [
            {
                "imdb_id": r.imdb_id,
                "title": r.title,
                "year": r.year,
                "media_type": r.media_type,
                "genres": r.genres,
                "imdb_rating": r.imdb_rating,
                "imdb_votes": r.imdb_votes,
            }
            for r in hits
        ]

    if name == "cine_info":
        rec = engine.resolve(args["title"])
        if not rec:
            return {"error": f"Title not found: {args['title']}"}
        meta = engine.enrich_metadata([rec]).get(rec.imdb_id, {})
        cross = engine.recommend(
            pos_seeds=[(rec.imdb_id, 1.0)],
            cross_genre=True,
            pure_cross_genre=True,
            top_k=5,
            fetch_meta=False,
        )
        return {
            "imdb_id": rec.imdb_id,
            "title": rec.title,
            "year": rec.year,
            "media_type": rec.media_type,
            "genres": rec.genres,
            "imdb_rating": rec.imdb_rating,
            "imdb_votes": rec.imdb_votes,
            "meta": meta,
            "cross_genre_neighbors": [_rec_dict(r) for r in cross],
        }

    if name == "cine_rate":
        rec = rate_title(engine, args["title"], float(args["score"]), args.get("note"))
        if not rec:
            return {"error": f"Title not found: {args['title']}"}
        return {"ok": True, "imdb_id": rec.imdb_id, "title": rec.title, "score": args["score"]}

    if name == "cine_skip":
        rec = add_flag(engine, args["title"], "skipped")
        if not rec:
            return {"error": f"Title not found: {args['title']}"}
        return {"ok": True, "imdb_id": rec.imdb_id, "title": rec.title}

    raise ValueError(f"Unknown tool: {name}")


def main() -> int:
    engine: CineEngine | None = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if req_id is None:
            continue

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "cine", "version": "0.1.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                if engine is None:
                    engine = CineEngine()
                out = _handle_tool(engine, params["name"], params.get("arguments") or {})
                result = {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]
                }
            else:
                result = {}
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    if engine is not None:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
