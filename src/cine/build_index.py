from __future__ import annotations

from collections import defaultdict
import gzip
import math
import re
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

from .config import (
    CATALOG_DB,
    DATA_DIR,
    DATASET_URLS,
    LB_MODEL,
    RAW_DIR,
    TRAKT_MODEL,
    USER_AGENT,
    slugify,
)


YEAR_SUFFIX_RE = re.compile(r"^(.+)-(\d{4})$")


def _download_file(name: str, url: str, dest: Path) -> None:
    """Stream-download a file with resume/skip support when size matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}

    remote_size = None
    try:
        head = requests.head(url, headers=headers, allow_redirects=True, timeout=15)
        if head.ok and head.headers.get("Content-Length"):
            remote_size = int(head.headers["Content-Length"])
    except requests.RequestException:
        pass

    if dest.exists() and remote_size and dest.stat().st_size == remote_size:
        print(f"[skip] {name} already downloaded ({remote_size / 1e6:.1f} MB)")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    resume_pos = part.stat().st_size if part.exists() else 0
    if remote_size and resume_pos >= remote_size:
        part.replace(dest)
        return
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    print(f"[download] {name} -> {dest.name}")
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416 and part.exists() and remote_size:
            part.replace(dest)
            return
        if resp.status_code == 200 and resume_pos > 0:
            resume_pos = 0
        resp.raise_for_status()
        total = remote_size
        if not total and resp.headers.get("Content-Length"):
            total = resume_pos + int(resp.headers["Content-Length"])
        mode = "ab" if resume_pos > 0 and resp.status_code == 206 else "wb"
        written = resume_pos if mode == "ab" else 0
        last_report = time.monotonic()
        with part.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 5.0:
                    pct = f" ({100 * written / total:.0f}%)" if total else ""
                    print(f"  {name}: {written / 1e6:.1f} MB{pct}")
                    last_report = now
    part.replace(dest)
    print(f"  done: {name} ({dest.stat().st_size / 1e6:.1f} MB)")


def _load_imdb(ratings_path: Path, basics_path: Path):
    """Parse IMDb ratings and basics into compact lookup structures."""
    print("[imdb] loading title.ratings.tsv.gz...")
    ratings: dict[str, tuple[float, int]] = {}
    with gzip.open(ratings_path, "rt", encoding="utf-8", errors="replace") as fh:
        next(fh, None)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                ratings[parts[0]] = (float(parts[1]), int(parts[2]))
            except ValueError:
                continue
    print(f"[imdb] loaded {len(ratings):,} ratings")

    print("[imdb] streaming title.basics.tsv.gz...")
    # Keep metadata for >=300 votes, plus lighter slug index for >=50 votes movies.
    # For items referenced by Trakt/Letterboxd with <300 votes, we still keep them
    # if we do a 2nd pass or retain light info; simpler & RAM-safe: store all >=50 votes
    # movie/series rows in compact parallel structures (~250k rows, very small in RAM).
    imdb_meta: dict[str, tuple[str, str, str, int | None, int | None, str, float, int]] = {}
    slug_only: dict[str, tuple[str, int]] = {}
    slug_year: dict[tuple[str, int], tuple[str, int]] = {}

    allowed_types = {"movie", "tvSeries", "tvMiniSeries", "tvMovie"}
    kept = 0
    with gzip.open(basics_path, "rt", encoding="utf-8", errors="replace") as fh:
        next(fh, None)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            tconst, ttype, primary, original, is_adult, start_yr, _, runtime_s, genres_s = parts[:9]
            if is_adult != "0" or ttype not in allowed_types:
                continue
            r_info = ratings.get(tconst)
            if r_info is None:
                continue
            rating, votes = r_info
            if votes < 50:
                continue

            media_type = "series" if ttype in ("tvSeries", "tvMiniSeries") else "movie"
            year = int(start_yr) if start_yr.isdigit() else None
            runtime = int(runtime_s) if runtime_s.isdigit() else None
            genres = "" if genres_s == "\\N" else genres_s

            if votes >= 200:
                imdb_meta[tconst] = (
                    primary,
                    original,
                    media_type,
                    year,
                    runtime,
                    genres,
                    rating,
                    votes,
                )
                kept += 1

            if media_type == "movie":
                for title_variant in (primary, original):
                    if not title_variant or title_variant == "\\N":
                        continue
                    s = slugify(title_variant)
                    if not s:
                        continue
                    prev = slug_only.get(s)
                    if prev is None or votes > prev[1]:
                        slug_only[s] = (tconst, votes)
                    if year is not None:
                        prev_y = slug_year.get((s, year))
                        if prev_y is None or votes > prev_y[1]:
                            slug_year[(s, year)] = (tconst, votes)

    print(f"[imdb] kept {kept:,} >=200-vote titles; movie slug index: {len(slug_only):,}")
    del ratings
    return imdb_meta, slug_only, slug_year


def _extract_trakt_and_build_svd(
    parquet_paths: list[Path],
    imdb_meta: dict,
):
    """Parse Trakt 12k users and fit 128-d cross-media SVD item embeddings."""
    print("[trakt] reading parquet files...")
    user_interactions: list[dict[str, float]] = []
    item_users: dict[str, int] = defaultdict(int)
    trakt_movie_slug_to_imdb: dict[str, tuple[str, int]] = {}
    fallback_meta: dict[str, tuple[str, int | None, str]] = {}

    cols = ["ratings_json", "watched_movies_json", "watched_shows_json", "watchlist_json"]

    for ppath in parquet_paths:
        table = pq.read_table(ppath, columns=cols)
        n_rows = table.num_rows
        r_col = table["ratings_json"].to_pylist()
        wm_col = table["watched_movies_json"].to_pylist()
        ws_col = table["watched_shows_json"].to_pylist()
        wl_col = table["watchlist_json"].to_pylist()

        for i in range(n_rows):
            u_scores: dict[str, float] = {}

            # 1. Explicit ratings
            r_list = r_col[i] or []
            explicit_vals: list[float] = []
            parsed_ratings: list[tuple[str, float]] = []
            for entry in r_list:
                if not isinstance(entry, dict):
                    continue
                etype = entry.get("type")
                if etype not in ("movie", "show"):
                    continue
                obj = entry.get("movie") if etype == "movie" else entry.get("show")
                if not isinstance(obj, dict):
                    continue
                ids = obj.get("ids") or {}
                imdb_id = ids.get("imdb")
                rating = entry.get("rating")
                if not imdb_id or not isinstance(imdb_id, str) or not imdb_id.startswith("tt"):
                    continue
                if rating is None:
                    continue
                r_f = float(rating)
                explicit_vals.append(r_f)
                parsed_ratings.append((imdb_id, r_f))
                _record_trakt_item_meta(obj, etype, imdb_id, imdb_meta, trakt_movie_slug_to_imdb, fallback_meta)

            user_mean = float(np.mean(explicit_vals)) if len(explicit_vals) >= 3 else 7.0
            for imdb_id, r_f in parsed_ratings:
                val = float(np.clip((r_f - user_mean) / 2.5, -1.6, 1.6))
                if abs(val) < 0.05:
                    val = 0.15 if r_f >= 7.0 else -0.15
                u_scores[imdb_id] = val

            # 2. Watched movies
            for entry in (wm_col[i] or []):
                if not isinstance(entry, dict):
                    continue
                obj = entry.get("movie")
                if not isinstance(obj, dict):
                    continue
                ids = obj.get("ids") or {}
                imdb_id = ids.get("imdb")
                if not imdb_id or not isinstance(imdb_id, str) or not imdb_id.startswith("tt"):
                    continue
                _record_trakt_item_meta(obj, "movie", imdb_id, imdb_meta, trakt_movie_slug_to_imdb, fallback_meta)
                if imdb_id not in u_scores:
                    plays = max(int(entry.get("plays") or 1), 1)
                    u_scores[imdb_id] = 0.40 + 0.15 * min(math.log1p(plays), 2.5)

            # 3. Watched shows
            for entry in (ws_col[i] or []):
                if not isinstance(entry, dict):
                    continue
                obj = entry.get("show")
                if not isinstance(obj, dict):
                    continue
                ids = obj.get("ids") or {}
                imdb_id = ids.get("imdb")
                if not imdb_id or not isinstance(imdb_id, str) or not imdb_id.startswith("tt"):
                    continue
                _record_trakt_item_meta(obj, "show", imdb_id, imdb_meta, trakt_movie_slug_to_imdb, fallback_meta)
                if imdb_id not in u_scores:
                    plays = max(int(entry.get("plays") or 1), 1)
                    u_scores[imdb_id] = 0.40 + 0.15 * min(math.log1p(plays), 2.5)

            # 4. Watchlist
            for entry in (wl_col[i] or []):
                if not isinstance(entry, dict):
                    continue
                etype = entry.get("type")
                if etype not in ("movie", "show"):
                    continue
                obj = entry.get("movie") if etype == "movie" else entry.get("show")
                if not isinstance(obj, dict):
                    continue
                ids = obj.get("ids") or {}
                imdb_id = ids.get("imdb")
                if not imdb_id or not isinstance(imdb_id, str) or not imdb_id.startswith("tt"):
                    continue
                _record_trakt_item_meta(obj, etype, imdb_id, imdb_meta, trakt_movie_slug_to_imdb, fallback_meta)
                if imdb_id not in u_scores:
                    u_scores[imdb_id] = 0.15

            if u_scores:
                user_interactions.append(u_scores)
                for iid in u_scores:
                    item_users[iid] += 1

    kept_ids = [iid for iid, cnt in item_users.items() if cnt >= 8]
    kept_ids.sort()
    id_to_col = {iid: idx for idx, iid in enumerate(kept_ids)}
    print(f"[trakt] {len(user_interactions):,} active users, {len(kept_ids):,} items (>=8 users)")

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    data_vals: list[float] = []
    for u_idx, u_scores in enumerate(user_interactions):
        for iid, val in u_scores.items():
            c_idx = id_to_col.get(iid)
            if c_idx is not None:
                rows_idx.append(u_idx)
                cols_idx.append(c_idx)
                data_vals.append(val)

    n_users = len(user_interactions)
    n_items = len(kept_ids)
    del user_interactions

    mat = sparse.csr_matrix(
        (
            np.asarray(data_vals, dtype=np.float32),
            (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32)),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    del rows_idx, cols_idx, data_vals

    counts = np.asarray([item_users[iid] for iid in kept_ids], dtype=np.int32)
    col_w = (n_users / np.maximum(counts.astype(np.float32), 1.0)) ** 0.25
    mat = mat @ sparse.diags(col_w, format="csr", dtype=np.float32)

    print("[trakt] running randomized_svd (128 dims)...")
    _, s_vals, vt = randomized_svd(mat, n_components=128, n_iter=7, random_state=42)
    del mat

    emb = vt.T * np.sqrt(s_vals)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = (emb / norms).astype(np.float16)

    np.savez_compressed(
        TRAKT_MODEL,
        ids=np.asarray(kept_ids, dtype="U16"),
        vectors=emb,
        counts=counts,
    )
    print(f"[trakt] saved {TRAKT_MODEL} ({TRAKT_MODEL.stat().st_size / 1e6:.1f} MB)")

    trakt_counts = {iid: int(cnt) for iid, cnt in zip(kept_ids, counts)}
    trakt_slug_map = {slug: pair[0] for slug, pair in trakt_movie_slug_to_imdb.items()}
    return trakt_counts, trakt_slug_map, fallback_meta


def _record_trakt_item_meta(
    obj: dict,
    etype: str,
    imdb_id: str,
    imdb_meta: dict,
    trakt_movie_slug_to_imdb: dict[str, tuple[str, int]],
    fallback_meta: dict[str, tuple[str, int | None, str]],
) -> None:
    title = obj.get("title") or ""
    year = obj.get("year")
    year_int = int(year) if isinstance(year, (int, np.integer)) and 1880 <= int(year) <= 2030 else None
    if imdb_id not in imdb_meta and title and imdb_id not in fallback_meta:
        mtype = "series" if etype == "show" else "movie"
        fallback_meta[imdb_id] = (str(title), year_int, mtype)

    if etype == "movie":
        ids = obj.get("ids") or {}
        slug = ids.get("slug")
        if isinstance(slug, str) and slug:
            votes = imdb_meta[imdb_id][7] if imdb_id in imdb_meta else 0
            prev = trakt_movie_slug_to_imdb.get(slug)
            if prev is None or votes > prev[1]:
                trakt_movie_slug_to_imdb[slug] = (imdb_id, votes)


def _match_lb_slug(
    slug: str,
    trakt_slug_map: dict[str, str],
    slug_only: dict[str, tuple[str, int]],
    slug_year: dict[tuple[str, int], tuple[str, int]],
) -> str | None:
    if not slug:
        return None
    if slug in trakt_slug_map:
        return trakt_slug_map[slug]
    if slug in slug_only:
        return slug_only[slug][0]

    m = YEAR_SUFFIX_RE.match(slug)
    if m:
        base, yr_str = m.group(1), m.group(2)
        yr = int(yr_str)
        if 1890 <= yr <= 2027:
            for y_try in (yr, yr - 1, yr + 1):
                hit = slug_year.get((base, y_try))
                if hit is not None:
                    return hit[0]
            if base in trakt_slug_map:
                return trakt_slug_map[base]
            if base in slug_only:
                return slug_only[base][0]
    return None


def _extract_lb_and_build_svd(
    lb_path: Path,
    trakt_slug_map: dict[str, str],
    slug_only: dict[str, tuple[str, int]],
    slug_year: dict[tuple[str, int], tuple[str, int]],
):
    """Parse Letterboxd 10M ratings, match slugs to IMDb IDs, and fit 128-d SVD."""
    print("[letterboxd] reading train.parquet...")
    table = pq.read_table(lb_path, columns=["user", "movie_id", "title", "rating"])
    users = table["user"].to_numpy(zero_copy_only=False).astype(np.int32)
    movie_ids = table["movie_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    ratings = table["rating"].to_numpy(zero_copy_only=False).astype(np.float32)
    titles_arr = table["title"].to_pylist()
    del table

    print(f"[letterboxd] loaded {len(ratings):,} raw ratings")

    # Compute per-user mean & std across ALL their ratings first
    max_user = int(users.max()) + 1
    u_count = np.bincount(users, minlength=max_user).astype(np.float64)
    u_sum = np.bincount(users, weights=ratings, minlength=max_user)
    u_sq = np.bincount(users, weights=ratings * ratings, minlength=max_user)
    u_mean = np.divide(u_sum, np.maximum(u_count, 1.0))
    u_var = np.maximum(np.divide(u_sq, np.maximum(u_count, 1.0)) - u_mean * u_mean, 0.0)
    u_std = np.maximum(np.sqrt(u_var), 0.5)

    # Count ratings per movie_id & record representative slug
    uniq_mids, first_idx, mid_counts = np.unique(movie_ids, return_index=True, return_counts=True)
    kept_mask = mid_counts >= 25
    cand_mids = uniq_mids[kept_mask]
    cand_first = first_idx[kept_mask]
    cand_counts = mid_counts[kept_mask]
    print(f"[letterboxd] {len(cand_mids):,} movies with >=25 ratings; matching slugs to IMDb...")

    imdb_best_mid: dict[str, tuple[int, int]] = {}
    mid_to_imdb: dict[int, str] = {}
    matched_movies = 0
    for mid, f_idx, cnt in zip(cand_mids.tolist(), cand_first.tolist(), cand_counts.tolist()):
        slug = titles_arr[f_idx] or ""
        imdb_id = _match_lb_slug(slug, trakt_slug_map, slug_only, slug_year)
        if imdb_id is None:
            continue
        matched_movies += 1
        prev = imdb_best_mid.get(imdb_id)
        if prev is None or cnt > prev[1]:
            imdb_best_mid[imdb_id] = (mid, cnt)

    for imdb_id, (mid, _) in imdb_best_mid.items():
        mid_to_imdb[mid] = imdb_id

    match_rate = 100.0 * matched_movies / max(len(cand_mids), 1)
    print(
        f"[letterboxd] matched {matched_movies:,}/{len(cand_mids):,} movies "
        f"({match_rate:.1f}%), {len(mid_to_imdb):,} unique IMDb IDs"
    )
    del titles_arr

    # Build sparse matrix over kept mid -> col
    kept_imdb_ids = sorted(imdb_best_mid.keys())
    imdb_to_col = {iid: idx for idx, iid in enumerate(kept_imdb_ids)}
    mid_arr_col = np.full(int(movie_ids.max()) + 1, -1, dtype=np.int32)
    for mid, iid in mid_to_imdb.items():
        mid_arr_col[mid] = imdb_to_col[iid]

    col_for_row = mid_arr_col[movie_ids]
    valid_mask = col_for_row >= 0
    del mid_arr_col

    f_users = users[valid_mask]
    f_cols = col_for_row[valid_mask]
    f_ratings = ratings[valid_mask]
    del users, movie_ids, col_for_row, valid_mask, ratings

    # Z-score ratings per user
    z_vals = np.clip((f_ratings - u_mean[f_users]) / u_std[f_users], -3.0, 3.0).astype(np.float32)

    n_items = len(kept_imdb_ids)
    # Per-item stats (count, mean, std)
    lb_counts = np.bincount(f_cols, minlength=n_items).astype(np.int32)
    r_sum = np.bincount(f_cols, weights=f_ratings, minlength=n_items)
    r_sq = np.bincount(f_cols, weights=f_ratings * f_ratings, minlength=n_items)
    lb_means = np.divide(r_sum, np.maximum(lb_counts, 1)).astype(np.float32)
    lb_vars = np.maximum(np.divide(r_sq, np.maximum(lb_counts, 1)) - lb_means * lb_means, 0.0)
    lb_stds = np.sqrt(lb_vars).astype(np.float32)
    del f_ratings

    mat = sparse.csr_matrix(
        (z_vals, (f_users, f_cols)),
        shape=(max_user, n_items),
        dtype=np.float32,
    )
    del z_vals, f_users, f_cols

    col_w = (max_user / np.maximum(lb_counts.astype(np.float32), 1.0)) ** 0.25
    mat = mat @ sparse.diags(col_w, format="csr", dtype=np.float32)

    print("[letterboxd] running randomized_svd (128 dims)...")
    _, s_vals, vt = randomized_svd(mat, n_components=128, n_iter=7, random_state=42)
    del mat

    emb = vt.T * np.sqrt(s_vals)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = (emb / norms).astype(np.float16)

    np.savez_compressed(
        LB_MODEL,
        ids=np.asarray(kept_imdb_ids, dtype="U16"),
        vectors=emb,
        counts=lb_counts,
        means=lb_means,
        stds=lb_stds,
    )
    print(f"[letterboxd] saved {LB_MODEL} ({LB_MODEL.stat().st_size / 1e6:.1f} MB)")

    lb_stats = {
        iid: (int(cnt), float(mean))
        for iid, cnt, mean in zip(kept_imdb_ids, lb_counts, lb_means)
    }
    return lb_stats


def _write_catalog_db(
    imdb_meta: dict,
    fallback_meta: dict,
    trakt_counts: dict[str, int],
    lb_stats: dict[str, tuple[int, float]],
) -> None:
    print("[catalog] building SQLite + FTS5 catalog.db...")
    tmp_db = CATALOG_DB.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    # Preserve existing meta_cache if rebuilding
    cached_meta_rows = []
    if CATALOG_DB.exists():
        try:
            old_conn = sqlite3.connect(CATALOG_DB)
            cached_meta_rows = old_conn.execute(
                "SELECT imdb_id, fetched_at, description, director, writer, country, awards, poster FROM meta_cache"
            ).fetchall()
            old_conn.close()
        except sqlite3.Error:
            cached_meta_rows = []

    conn = sqlite3.connect(tmp_db)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")

    conn.execute(
        """
        CREATE TABLE titles (
            imdb_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            original_title TEXT,
            media_type TEXT NOT NULL,
            year INTEGER,
            runtime INTEGER,
            genres TEXT,
            imdb_rating REAL,
            imdb_votes INTEGER,
            in_trakt INTEGER NOT NULL DEFAULT 0,
            in_lb INTEGER NOT NULL DEFAULT 0,
            trakt_users INTEGER NOT NULL DEFAULT 0,
            lb_ratings INTEGER NOT NULL DEFAULT 0,
            lb_mean REAL,
            slug TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE titles_fts USING fts5(
            imdb_id UNINDEXED,
            title,
            original_title,
            slug
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE meta_cache (
            imdb_id TEXT PRIMARY KEY,
            fetched_at INTEGER NOT NULL,
            description TEXT,
            director TEXT,
            writer TEXT,
            country TEXT,
            awards TEXT,
            poster TEXT
        )
        """
    )

    all_ids = set(trakt_counts.keys()) | set(lb_stats.keys())
    for iid, row in imdb_meta.items():
        if row[7] >= 1000:
            all_ids.add(iid)

    title_rows = []
    fts_rows = []
    for iid in all_ids:
        t_cnt = trakt_counts.get(iid, 0)
        lb_pair = lb_stats.get(iid)
        lb_cnt = lb_pair[0] if lb_pair else 0
        lb_mean = round(lb_pair[1], 3) if lb_pair else None

        meta = imdb_meta.get(iid)
        if meta is not None:
            primary, original, media_type, year, runtime, genres, rating, votes = meta
        else:
            fb = fallback_meta.get(iid)
            if fb is None:
                continue
            primary, year, media_type = fb
            original = primary
            runtime = None
            genres = ""
            rating = None
            votes = 0

        s = slugify(primary)
        title_rows.append(
            (
                iid,
                primary,
                original,
                media_type,
                year,
                runtime,
                genres,
                rating,
                votes,
                1 if t_cnt > 0 else 0,
                1 if lb_cnt > 0 else 0,
                t_cnt,
                lb_cnt,
                lb_mean,
                s,
            )
        )
        fts_rows.append((iid, primary, original or "", s))

    conn.executemany(
        """
        INSERT INTO titles (
            imdb_id, title, original_title, media_type, year, runtime, genres,
            imdb_rating, imdb_votes, in_trakt, in_lb, trakt_users, lb_ratings, lb_mean, slug
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        title_rows,
    )
    conn.executemany(
        "INSERT INTO titles_fts (imdb_id, title, original_title, slug) VALUES (?, ?, ?, ?)",
        fts_rows,
    )
    if cached_meta_rows:
        conn.executemany(
            """
            INSERT OR IGNORE INTO meta_cache
            (imdb_id, fetched_at, description, director, writer, country, awards, poster)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cached_meta_rows,
        )

    conn.execute("CREATE INDEX idx_titles_type_votes ON titles(media_type, imdb_votes DESC)")
    conn.execute("CREATE INDEX idx_titles_slug ON titles(slug)")
    conn.commit()
    conn.close()

    if CATALOG_DB.exists():
        CATALOG_DB.unlink()
    tmp_db.replace(CATALOG_DB)
    print(
        f"[catalog] saved {CATALOG_DB} with {len(title_rows):,} titles "
        f"({CATALOG_DB.stat().st_size / 1e6:.1f} MB)"
    )


def build_all(keep_raw: bool = False) -> None:
    t0 = time.monotonic()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    paths = {}
    for fname, url in DATASET_URLS.items():
        dest = RAW_DIR / fname
        _download_file(fname, url, dest)
        paths[fname] = dest

    imdb_meta, slug_only, slug_year = _load_imdb(
        paths["title.ratings.tsv.gz"],
        paths["title.basics.tsv.gz"],
    )
    trakt_counts, trakt_slug_map, fallback_meta = _extract_trakt_and_build_svd(
        [paths["trakt_0.parquet"], paths["trakt_1.parquet"]],
        imdb_meta,
    )
    lb_stats = _extract_lb_and_build_svd(
        paths["letterboxd.parquet"],
        trakt_slug_map,
        slug_only,
        slug_year,
    )
    _write_catalog_db(imdb_meta, fallback_meta, trakt_counts, lb_stats)

    if not keep_raw and RAW_DIR.exists():
        print("[cleanup] removing raw downloaded files...")
        shutil.rmtree(RAW_DIR, ignore_errors=True)

    elapsed = time.monotonic() - t0
    total_mb = sum(
        p.stat().st_size for p in (CATALOG_DB, TRAKT_MODEL, LB_MODEL) if p.exists()
    ) / 1e6
    print(f"[build] finished in {elapsed:.1f}s. Total index size: {total_mb:.1f} MB")
