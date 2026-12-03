from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .build_index import build_all
from .config import (
    CONFIG_PATH,
    DATA_DIR,
    get_env_file_path,
    get_movies_md_path,
    load_user_config,
    save_user_config,
)
from .profile import (
    add_flag,
    get_effective_profile,
    import_csv_file,
    rate_title,
    remove_flag,
)
from .recommender import CineEngine, Recommendation, TitleRecord


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _fmt_votes(v: int) -> str:
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.0f}k"
    return str(v)


def _rec_to_dict(r: Recommendation) -> dict:
    rec = r.record
    return {
        "imdb_id": rec.imdb_id,
        "title": rec.title,
        "original_title": rec.original_title,
        "year": rec.year,
        "media_type": rec.media_type,
        "runtime": rec.runtime,
        "genres": rec.genres,
        "imdb_rating": rec.imdb_rating,
        "imdb_votes": rec.imdb_votes,
        "score": round(r.score, 4),
        "collab_score": round(r.collab_score, 4),
        "lb_sim": round(r.lb_sim, 4) if r.lb_sim is not None else None,
        "trakt_sim": round(r.trakt_sim, 4) if r.trakt_sim is not None else None,
        "genre_overlap": round(r.genre_overlap, 3),
        "cross_genre": r.cross_genre,
        "gem": r.gem,
        "director": r.director,
        "writer": r.writer,
        "country": r.country,
        "awards": r.awards,
        "description": r.description,
        "why": r.why,
    }


def _print_recs(
    recs: list[Recommendation],
    pos_resolved: list[TitleRecord],
    neg_resolved: list[TitleRecord],
) -> None:
    if pos_resolved:
        seeds_str = ", ".join(f"{s.title} ({s.year or '?'})" for s in pos_resolved)
        print(f"Seeds: {seeds_str}")
    if neg_resolved:
        neg_str = ", ".join(f"{s.title} ({s.year or '?'})" for s in neg_resolved)
        print(f"Unlike: {neg_str}")
    if not recs:
        print("No recommendations matched those filters.")
        return

    print()
    for idx, r in enumerate(recs, 1):
        rec = r.record
        yr = rec.year or "?"
        rt = f"{rec.runtime}m" if rec.runtime else "-"
        rat = f"{rec.imdb_rating:.1f}" if rec.imdb_rating is not None else "-"
        genres = ", ".join(rec.genres) if rec.genres else "-"

        badges = []
        if r.cross_genre:
            badges.append("cross-genre")
        if r.gem:
            badges.append("gem")
        badge_str = f" [{' | '.join(badges)}]" if badges else ""

        sims = []
        if r.lb_sim is not None:
            sims.append(f"LB:{r.lb_sim:.2f}")
        if r.trakt_sim is not None:
            sims.append(f"Trakt:{r.trakt_sim:.2f}")
        sim_str = " ".join(sims)

        print(
            f"{idx:2d}. {rec.title} ({yr}) [{rec.media_type}]  "
            f"IMDb {rat} ({_fmt_votes(rec.imdb_votes)}) | {rt}{badge_str}"
        )
        meta_bits = [genres]
        if rec.original_title and rec.original_title != rec.title:
            meta_bits.append(f"orig: {rec.original_title}")
        if r.director:
            meta_bits.append(f"dir: {r.director}")
        elif r.writer:
            meta_bits.append(f"by: {r.writer}")
        if r.country:
            meta_bits.append(r.country)
        if sim_str:
            meta_bits.append(sim_str)
        meta_bits.append(rec.imdb_id)
        print(f"    {' | '.join(meta_bits)}")

        if r.why:
            print(f"    -> {r.why}")
        elif r.description:
            desc = " ".join(r.description.split())
            if len(desc) > 190:
                desc = desc[:187].rstrip() + "..."
            print(f"    {desc}")
        print()


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--unlike", nargs="+", default=[], help="Titles to move away from")
    p.add_argument("--type", choices=["any", "movie", "series"], default="any")
    p.add_argument(
        "--cross-genre",
        action="store_true",
        help="Push away from overlapping genres to find cross-field picks",
    )
    p.add_argument(
        "--pure-cross-genre",
        action="store_true",
        help="Hard-drop high genre overlap candidates",
    )
    p.add_argument(
        "--obscurity",
        type=float,
        default=0.45,
        help="0.0 = allow mainstream, 1.0 = strong deep-cut bias (default: 0.45)",
    )
    p.add_argument("--include-docs", action="store_true", help="Include documentaries")
    p.add_argument("--vibe", type=str, default=None, help="Freeform mood rerank via LLM")
    p.add_argument("--min-rating", type=float, default=6.8)
    p.add_argument("--min-votes", type=int, default=1500)
    p.add_argument("--max-votes", type=int, default=None)
    p.add_argument("--since", type=int, default=None)
    p.add_argument("--before", type=int, default=None)
    p.add_argument("--max-runtime", type=int, default=None)
    p.add_argument("--allow-franchise", action="store_true")
    p.add_argument("-n", "--limit", type=int, default=12)
    p.add_argument("--no-meta", action="store_true", help="Skip Cinemeta enrichment")
    p.add_argument("--json", action="store_true", help="Output JSON")


def _cmd_like(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        prof = get_effective_profile(engine)
        pos_recs: list[TitleRecord] = []
        pos_seeds: list[tuple[str, float]] = []
        for q in args.seeds:
            rec = engine.resolve(q)
            if rec is None:
                print(f"Could not find title: {q}", file=sys.stderr)
                return 1
            pos_recs.append(rec)
            pos_seeds.append((rec.imdb_id, 1.0))

        neg_recs: list[TitleRecord] = []
        neg_seeds: list[tuple[str, float]] = []
        for q in args.unlike:
            rec = engine.resolve(q)
            if rec is None:
                print(f"Warning: could not find --unlike title: {q}", file=sys.stderr)
                continue
            neg_recs.append(rec)
            neg_seeds.append((rec.imdb_id, 1.0))

        exclude = set(prof["ratings"].keys()) | prof["seen"] | prof["skipped"]
        recs = engine.recommend(
            pos_seeds=pos_seeds,
            neg_seeds=neg_seeds,
            exclude_ids=exclude,
            media_type=args.type,
            obscurity=args.obscurity,
            cross_genre=args.cross_genre,
            pure_cross_genre=args.pure_cross_genre,
            include_docs=args.include_docs,
            min_rating=args.min_rating,
            min_votes=args.min_votes,
            max_votes=args.max_votes,
            since=args.since,
            before=args.before,
            max_runtime=args.max_runtime,
            allow_franchise=args.allow_franchise,
            top_k=args.limit,
            vibe=args.vibe,
            fetch_meta=not args.no_meta,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "seeds": [r.imdb_id for r in pos_recs],
                        "unlike": [r.imdb_id for r in neg_recs],
                        "results": [_rec_to_dict(r) for r in recs],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            _print_recs(recs, pos_recs, neg_recs)
        return 0
    finally:
        engine.close()


def _cmd_for_me(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        prof = get_effective_profile(engine)
        pos_seeds: list[tuple[str, float]] = []
        neg_seeds: list[tuple[str, float]] = []
        pos_recs: list[TitleRecord] = []
        neg_recs: list[TitleRecord] = []

        rated_ids = list(prof["ratings"].keys())
        id_map = engine.get_by_ids(rated_ids)

        for iid, info in prof["ratings"].items():
            score = float(info["score"])
            rec = id_map.get(iid)
            if score >= 7.5:
                w = (score - 6.0) / 4.0
                pos_seeds.append((iid, w))
                if rec:
                    pos_recs.append(rec)
            elif score <= 5.5:
                w = (6.0 - score) / 4.0
                neg_seeds.append((iid, w))
                if rec:
                    neg_recs.append(rec)

        for q in args.unlike:
            rec = engine.resolve(q)
            if rec:
                neg_seeds.append((rec.imdb_id, 1.0))
                neg_recs.append(rec)

        if not pos_seeds:
            msg = (
                "No positive ratings (>=7.5/10) in your profile yet. "
                'Rate favorites with: cine rate "Parasite" 9 '
                'or query directly: cine like "Parasite" "Whiplash" --cross-genre'
            )
            if args.json:
                print(json.dumps({"error": msg, "results": []}, ensure_ascii=False))
            else:
                print(msg)
            return 1

        exclude = set(prof["ratings"].keys()) | prof["seen"] | prof["skipped"]
        recs = engine.recommend(
            pos_seeds=pos_seeds,
            neg_seeds=neg_seeds,
            exclude_ids=exclude,
            media_type=args.type,
            obscurity=args.obscurity,
            cross_genre=args.cross_genre,
            pure_cross_genre=args.pure_cross_genre,
            include_docs=args.include_docs,
            min_rating=args.min_rating,
            min_votes=args.min_votes,
            max_votes=args.max_votes,
            since=args.since,
            before=args.before,
            max_runtime=args.max_runtime,
            allow_franchise=args.allow_franchise,
            top_k=args.limit,
            vibe=args.vibe,
            fetch_meta=not args.no_meta,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "seeds": [r.imdb_id for r in pos_recs],
                        "unlike": [r.imdb_id for r in neg_recs],
                        "results": [_rec_to_dict(r) for r in recs],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            _print_recs(recs, pos_recs, neg_recs)
        return 0
    finally:
        engine.close()


def _cmd_search(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        hits = engine.search(args.query, media_type=args.type, limit=args.limit)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "imdb_id": r.imdb_id,
                            "title": r.title,
                            "year": r.year,
                            "media_type": r.media_type,
                            "genres": r.genres,
                            "imdb_rating": r.imdb_rating,
                            "imdb_votes": r.imdb_votes,
                            "in_lb": r.in_lb,
                            "in_trakt": r.in_trakt,
                        }
                        for r in hits
                    ],
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        if not hits:
            print("No matches.")
            return 0
        for r in hits:
            rat = f"{r.imdb_rating:.1f}" if r.imdb_rating is not None else "-"
            spaces = "+".join(
                [s for s, ok in (("LB", r.in_lb), ("Trakt", r.in_trakt)) if ok]
            ) or "catalog"
            print(
                f"{r.imdb_id}  {r.title} ({r.year or '?'}) [{r.media_type}]  "
                f"IMDb {rat} ({_fmt_votes(r.imdb_votes)}) | {', '.join(r.genres) or '-'} | {spaces}"
            )
        return 0
    finally:
        engine.close()


def _cmd_info(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        rec = engine.resolve(args.title)
        if rec is None:
            print(f"Not found: {args.title}", file=sys.stderr)
            return 1
        meta_map = engine.enrich_metadata([rec]) if not args.no_meta else {}
        meta = meta_map.get(rec.imdb_id, {})

        closest = engine.recommend(
            pos_seeds=[(rec.imdb_id, 1.0)],
            obscurity=0.25,
            cross_genre=False,
            top_k=5,
            fetch_meta=False,
        )
        cross = engine.recommend(
            pos_seeds=[(rec.imdb_id, 1.0)],
            obscurity=0.35,
            cross_genre=True,
            pure_cross_genre=True,
            top_k=5,
            fetch_meta=False,
        )

        if args.json:
            print(
                json.dumps(
                    {
                        "imdb_id": rec.imdb_id,
                        "title": rec.title,
                        "original_title": rec.original_title,
                        "year": rec.year,
                        "media_type": rec.media_type,
                        "runtime": rec.runtime,
                        "genres": rec.genres,
                        "imdb_rating": rec.imdb_rating,
                        "imdb_votes": rec.imdb_votes,
                        "lb_ratings": rec.lb_ratings,
                        "lb_mean": rec.lb_mean,
                        "trakt_users": rec.trakt_users,
                        "meta": meta,
                        "closest_neighbors": [_rec_to_dict(r) for r in closest],
                        "cross_genre_neighbors": [_rec_to_dict(r) for r in cross],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        rat = f"{rec.imdb_rating:.1f}" if rec.imdb_rating is not None else "-"
        print(f"{rec.title} ({rec.year or '?'}) [{rec.media_type}] — {rec.imdb_id}")
        print(
            f"IMDb: {rat} ({_fmt_votes(rec.imdb_votes)}) | Runtime: {rec.runtime or '-'}m | "
            f"Genres: {', '.join(rec.genres) or '-'}"
        )
        print(
            f"Spaces: Letterboxd={rec.lb_ratings:,} ratings (mean {rec.lb_mean or '-'}) | "
            f"Trakt={rec.trakt_users:,} users"
        )
        if meta.get("director"):
            print(f"Director: {meta['director']}")
        if meta.get("writer"):
            print(f"Writer: {meta['writer']}")
        if meta.get("country"):
            print(f"Country: {meta['country']}")
        if meta.get("awards"):
            print(f"Awards: {meta['awards']}")
        if meta.get("description"):
            print(f"Synopsis: {meta['description']}")

        if closest:
            print("\nClosest collaborative neighbors:")
            for r in closest:
                c = r.record
                print(
                    f"  - {c.title} ({c.year or '?'}) [{c.media_type}] "
                    f"IMDb {c.imdb_rating or '-'} | {', '.join(c.genres)} | score {r.collab_score:.2f}"
                )
        if cross:
            print("\nCross-genre neighbors (different field, similar taste):")
            for r in cross:
                c = r.record
                print(
                    f"  - {c.title} ({c.year or '?'}) [{c.media_type}] "
                    f"IMDb {c.imdb_rating or '-'} | {', '.join(c.genres)} | score {r.collab_score:.2f}"
                )
        return 0
    finally:
        engine.close()


def _cmd_rate(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        rec = rate_title(engine, args.title, args.score, args.note)
        if rec is None:
            print(f"Not found: {args.title}", file=sys.stderr)
            return 1
        print(f"Rated {rec.title} ({rec.year or '?'}) [{rec.imdb_id}]: {args.score}/10")
        return 0
    finally:
        engine.close()


def _cmd_flag(args: argparse.Namespace, field: str, remove: bool = False) -> int:
    engine = CineEngine()
    try:
        rec = remove_flag(engine, args.title, field) if remove else add_flag(engine, args.title, field)
        if rec is None:
            print(f"Not found: {args.title}", file=sys.stderr)
            return 1
        verb = "Removed from" if remove else "Added to"
        print(f"{verb} {field}: {rec.title} ({rec.year or '?'}) [{rec.imdb_id}]")
        return 0
    finally:
        engine.close()


def _cmd_profile(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        prof = get_effective_profile(engine)
        ratings = prof["ratings"]
        if args.json:
            print(
                json.dumps(
                    {
                        "ratings": ratings,
                        "seen": sorted(prof["seen"]),
                        "skipped": sorted(prof["skipped"]),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        print(
            f"Ratings: {len(ratings)} | Seen: {len(prof['seen'])} | Skipped: {len(prof['skipped'])}"
        )
        if ratings:
            print("\nRated titles:")
            ordered = sorted(
                ratings.items(), key=lambda kv: (-float(kv[1]["score"]), kv[1].get("title", ""))
            )
            for iid, info in ordered:
                src = f" [{info['source']}]" if info.get("source") == "markdown" else ""
                note = f" — {info['note']}" if info.get("note") else ""
                print(
                    f"  {float(info['score']):4.1f}/10  {info.get('title', iid)} "
                    f"({info.get('year') or '?'}) [{iid}]{src}{note}"
                )
        return 0
    finally:
        engine.close()


def _cmd_import_csv(args: argparse.Namespace) -> int:
    engine = CineEngine()
    try:
        r_cnt, s_cnt = import_csv_file(engine, Path(args.path))
        print(f"Imported {r_cnt} ratings and {s_cnt} seen entries.")
        return 0
    finally:
        engine.close()


def _cmd_config(args: argparse.Namespace) -> int:
    cfg = load_user_config()
    changed = False
    if args.movies_md is not None:
        if args.movies_md == "":
            cfg.pop("movies_md", None)
        else:
            cfg["movies_md"] = str(Path(args.movies_md).expanduser())
        changed = True
    if args.env_file is not None:
        if args.env_file == "":
            cfg.pop("env_file", None)
        else:
            cfg["env_file"] = str(Path(args.env_file).expanduser())
        changed = True
    if changed:
        save_user_config(cfg)

    movies_md = get_movies_md_path()
    env_file = get_env_file_path()
    out = {
        "data_dir": str(DATA_DIR),
        "config_path": str(CONFIG_PATH),
        "movies_md": str(movies_md) if movies_md else None,
        "env_file": str(env_file) if env_file else None,
    }
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        for k, v in out.items():
            print(f"{k}: {v or '(unset)'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="cine",
        description="Cross-genre, cross-media movie & series recommender powered by Letterboxd + Trakt + IMDb.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Download datasets and build local index")
    p_build.add_argument("--keep-raw", action="store_true")

    p_like = sub.add_parser("like", help="Recommend based on liked seed titles")
    p_like.add_argument("seeds", nargs="+", help="Seed movie/series titles")
    _add_filter_args(p_like)

    p_me = sub.add_parser("for-me", help="Recommend based on your rated profile")
    _add_filter_args(p_me)

    p_search = sub.add_parser("search", help="Search the catalog")
    p_search.add_argument("query")
    p_search.add_argument("--type", choices=["any", "movie", "series"], default="any")
    p_search.add_argument("-n", "--limit", type=int, default=15)
    p_search.add_argument("--json", action="store_true")

    p_info = sub.add_parser("info", help="Show title details and closest/cross-genre neighbors")
    p_info.add_argument("title")
    p_info.add_argument("--no-meta", action="store_true", help="Skip Cinemeta enrichment")
    p_info.add_argument("--json", action="store_true")

    p_rate = sub.add_parser("rate", help="Rate a title 1-10")
    p_rate.add_argument("title")
    p_rate.add_argument("score", type=float)
    p_rate.add_argument("--note", default=None)

    p_seen = sub.add_parser("seen", help="Mark title as seen (excluded from recs)")
    p_seen.add_argument("title")

    p_skip = sub.add_parser("skip", help="Hide title from future recs")
    p_skip.add_argument("title")

    p_unskip = sub.add_parser("unskip", help="Remove title from skip list")
    p_unskip.add_argument("title")

    p_prof = sub.add_parser("profile", help="Show current taste profile")
    p_prof.add_argument("--json", action="store_true")

    p_imp = sub.add_parser("import-csv", help="Import Letterboxd or IMDb CSV export")
    p_imp.add_argument("path")

    p_cfg = sub.add_parser("config", help="Show or set optional markdown log / .env paths")
    p_cfg.add_argument("--movies-md", default=None, help="Path to markdown watch log (empty to clear)")
    p_cfg.add_argument("--env-file", default=None, help="Path to .env file for --vibe (empty to clear)")
    p_cfg.add_argument("--json", action="store_true")

    args = parser.parse_args()
    if args.cmd == "build":
        build_all(keep_raw=args.keep_raw)
        return 0
    if args.cmd == "like":
        return _cmd_like(args)
    if args.cmd == "for-me":
        return _cmd_for_me(args)
    if args.cmd == "search":
        return _cmd_search(args)
    if args.cmd == "info":
        return _cmd_info(args)
    if args.cmd == "rate":
        return _cmd_rate(args)
    if args.cmd == "seen":
        return _cmd_flag(args, "seen")
    if args.cmd == "skip":
        return _cmd_flag(args, "skipped")
    if args.cmd == "unskip":
        return _cmd_flag(args, "skipped", remove=True)
    if args.cmd == "profile":
        return _cmd_profile(args)
    if args.cmd == "import-csv":
        return _cmd_import_csv(args)
    if args.cmd == "config":
        return _cmd_config(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
