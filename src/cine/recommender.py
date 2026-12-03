from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import re
import sqlite3
import time
from typing import Any

import numpy as np
import requests

from .config import (
    CATALOG_DB,
    LB_MODEL,
    TRAKT_MODEL,
    USER_AGENT,
    read_env_key,
    slugify,
)


FRANCHISE_NUM_RE = re.compile(
    r"\b(?:part|vol|volume|chapter|episode|season)?\s*(?:[ivxlcdm]+|\d+)$",
    re.IGNORECASE,
)
QUERY_YEAR_RE = re.compile(r"^(.*?)\s*\(?((?:19|20)\d{2})\)?\s*$")

GENRE_WEIGHTS = {
    "Drama": 0.30,
}


@dataclass
class TitleRecord:
    imdb_id: str
    title: str
    original_title: str | None
    media_type: str
    year: int | None
    runtime: int | None
    genres: list[str]
    imdb_rating: float | None
    imdb_votes: int
    in_trakt: bool
    in_lb: bool
    trakt_users: int
    lb_ratings: int
    lb_mean: float | None
    slug: str


@dataclass
class Recommendation:
    record: TitleRecord
    score: float
    collab_score: float
    lb_sim: float | None
    trakt_sim: float | None
    genre_overlap: float
    cross_genre: bool
    gem: bool
    description: str | None = None
    director: str | None = None
    writer: str | None = None
    country: str | None = None
    awards: str | None = None
    why: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class SpaceIndex:
    """In-memory normalized SVD embeddings for a collaborative space."""

    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.ids: np.ndarray = data["ids"]
        self.vectors: np.ndarray = data["vectors"].astype(np.float32)
        self.counts: np.ndarray = data["counts"].astype(np.int32)
        self.id_to_idx: dict[str, int] = {
            str(iid): idx for idx, iid in enumerate(self.ids.tolist())
        }
        # De-bias embeddings by removing global popularity direction and mean vector
        logc = np.log1p(self.counts.astype(np.float32))
        w_pop = logc - logc.mean()
        pop_dir = (self.vectors * w_pop[:, None]).mean(axis=0)
        pnorm = float(np.linalg.norm(pop_dir))
        if pnorm > 0:
            pop_dir /= pnorm
            self.vectors = self.vectors - np.outer(self.vectors @ pop_dir, pop_dir)
        self.vectors = self.vectors - self.vectors.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = self.vectors / np.maximum(norms, 1e-6)


class CineEngine:
    def __init__(self):
        if not CATALOG_DB.exists() or not TRAKT_MODEL.exists() or not LB_MODEL.exists():
            raise FileNotFoundError(
                "Index not built yet. Run `cine build` first."
            )
        self.conn = sqlite3.connect(CATALOG_DB)
        self.conn.row_factory = sqlite3.Row
        self.trakt = SpaceIndex(TRAKT_MODEL)
        self.lb = SpaceIndex(LB_MODEL)

    def close(self) -> None:
        self.conn.close()

    def _row_to_record(self, row: sqlite3.Row) -> TitleRecord:
        genres_raw = row["genres"] or ""
        genres = [g.strip() for g in genres_raw.split(",") if g.strip()]
        return TitleRecord(
            imdb_id=row["imdb_id"],
            title=row["title"],
            original_title=row["original_title"],
            media_type=row["media_type"],
            year=row["year"],
            runtime=row["runtime"],
            genres=genres,
            imdb_rating=row["imdb_rating"],
            imdb_votes=int(row["imdb_votes"] or 0),
            in_trakt=bool(row["in_trakt"]),
            in_lb=bool(row["in_lb"]),
            trakt_users=int(row["trakt_users"] or 0),
            lb_ratings=int(row["lb_ratings"] or 0),
            lb_mean=row["lb_mean"],
            slug=row["slug"] or "",
        )

    def get_by_ids(self, imdb_ids: list[str]) -> dict[str, TitleRecord]:
        if not imdb_ids:
            return {}
        out: dict[str, TitleRecord] = {}
        chunk_size = 500
        for i in range(0, len(imdb_ids), chunk_size):
            chunk = imdb_ids[i : i + chunk_size]
            placeholders = ",".join("?" * len(chunk))
            rows = self.conn.execute(
                f"SELECT * FROM titles WHERE imdb_id IN ({placeholders})", chunk
            ).fetchall()
            for row in rows:
                rec = self._row_to_record(row)
                out[rec.imdb_id] = rec
        return out

    def search(
        self, query: str, media_type: str = "any", limit: int = 15
    ) -> list[TitleRecord]:
        q = query.strip()
        if not q:
            return []

        if re.fullmatch(r"tt\d{5,10}", q):
            row = self.conn.execute(
                "SELECT * FROM titles WHERE imdb_id = ?", (q,)
            ).fetchone()
            return [self._row_to_record(row)] if row else []

        target_year: int | None = None
        m = QUERY_YEAR_RE.match(q)
        base_q = q
        if m and m.group(1).strip():
            base_q = m.group(1).strip()
            target_year = int(m.group(2))

        q_slug = slugify(base_q)
        q_slug_full = slugify(q)
        candidates: dict[str, sqlite3.Row] = {}

        # 1. Exact slug lookup
        for s_try in {q_slug, q_slug_full} - {""}:
            for row in self.conn.execute(
                "SELECT * FROM titles WHERE slug = ?", (s_try,)
            ).fetchall():
                candidates[row["imdb_id"]] = row

        # 2. FTS5 token query
        tokens = [t for t in q_slug.split("-") if t]
        if tokens:
            fts_expr = " ".join(f'"{t}"*' for t in tokens[:6])
            try:
                for row in self.conn.execute(
                    """
                    SELECT t.* FROM titles_fts f
                    JOIN titles t ON t.imdb_id = f.imdb_id
                    WHERE titles_fts MATCH ?
                    LIMIT 120
                    """,
                    (fts_expr,),
                ).fetchall():
                    candidates[row["imdb_id"]] = row
            except sqlite3.OperationalError:
                pass

        # 3. Fallback LIKE if still sparse
        if len(candidates) < 5:
            like_pat = f"%{base_q}%"
            for row in self.conn.execute(
                """
                SELECT * FROM titles
                WHERE title LIKE ? OR original_title LIKE ?
                ORDER BY imdb_votes DESC
                LIMIT 60
                """,
                (like_pat, like_pat),
            ).fetchall():
                candidates[row["imdb_id"]] = row

        # Also try full query string in FTS if year was actually part of the title (e.g. 2001)
        if target_year is not None and len(candidates) < 5:
            like_full = f"%{q}%"
            for row in self.conn.execute(
                """
                SELECT * FROM titles
                WHERE title LIKE ? OR original_title LIKE ?
                ORDER BY imdb_votes DESC
                LIMIT 40
                """,
                (like_full, like_full),
            ).fetchall():
                candidates[row["imdb_id"]] = row

        def rank_key(row: sqlite3.Row) -> float:
            r_slug = row["slug"] or ""
            orig_slug = slugify(row["original_title"] or "")
            score = math.log10(max(int(row["imdb_votes"] or 0), 10))
            if r_slug == q_slug_full or orig_slug == q_slug_full:
                score += 18.0
            elif r_slug == q_slug or orig_slug == q_slug:
                score += 14.0
            elif r_slug.startswith(q_slug) and q_slug:
                score += 5.0
            if target_year is not None and row["year"] is not None:
                if int(row["year"]) == target_year:
                    score += 10.0
                elif abs(int(row["year"]) - target_year) == 1:
                    score += 4.0
            if row["in_trakt"] or row["in_lb"]:
                score += 3.0
            if media_type != "any" and row["media_type"] != media_type:
                score -= 20.0
            return score

        filtered = list(candidates.values())
        if media_type != "any":
            typed = [r for r in filtered if r["media_type"] == media_type]
            if typed:
                filtered = typed
        filtered.sort(key=rank_key, reverse=True)
        return [self._row_to_record(r) for r in filtered[:limit]]

    def resolve(self, query: str, media_type: str = "any") -> TitleRecord | None:
        hits = self.search(query, media_type=media_type, limit=1)
        return hits[0] if hits else None

    @staticmethod
    def _franchise_stem(title: str) -> str:
        t = title.split(":", 1)[0].strip()
        t = re.sub(r"\s*\([^)]*\)\s*$", "", t).strip()
        t = FRANCHISE_NUM_RE.sub("", t).strip()
        return slugify(t)

    @staticmethod
    def _genre_overlap(seed_genres: set[str], cand_genres: list[str]) -> float:
        if not seed_genres or not cand_genres:
            return 0.0
        cand_set = set(cand_genres)
        inter = seed_genres & cand_set
        union = seed_genres | cand_set
        w_inter = sum(GENRE_WEIGHTS.get(g, 1.0) for g in inter)
        w_union = sum(GENRE_WEIGHTS.get(g, 1.0) for g in union)
        return w_inter / w_union if w_union > 0 else 0.0

    def _score_space(
        self,
        space: SpaceIndex,
        pos_seeds: list[tuple[str, float]],
        neg_seeds: list[tuple[str, float]],
        shrink_k: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        pos_in = [(space.id_to_idx[iid], w) for iid, w in pos_seeds if iid in space.id_to_idx]
        if not pos_in:
            return None, None

        vecs = np.stack([space.vectors[idx] for idx, _ in pos_in], axis=0)
        weights = np.asarray([w for _, w in pos_in], dtype=np.float32)[:, None]
        q_pos = (vecs * weights).sum(axis=0)
        nrm = float(np.linalg.norm(q_pos))
        if nrm == 0:
            return None, None
        q_pos /= nrm

        sim_pos = space.vectors @ q_pos

        if len(pos_in) >= 2:
            per_seed = space.vectors @ vecs.T
            sim_pos = 0.72 * sim_pos + 0.28 * per_seed.min(axis=1)

        neg_in = [(space.id_to_idx[iid], w) for iid, w in neg_seeds if iid in space.id_to_idx]
        if neg_in:
            n_vecs = np.stack([space.vectors[idx] for idx, _ in neg_in], axis=0)
            n_w = np.asarray([w for _, w in neg_in], dtype=np.float32)[:, None]
            q_neg = (n_vecs * n_w).sum(axis=0)
            nnrm = float(np.linalg.norm(q_neg))
            if nnrm > 0:
                q_neg /= nnrm
                sim_pos = sim_pos - 0.55 * (space.vectors @ q_neg)

        cnts = space.counts.astype(np.float32)
        conf = cnts / (cnts + float(shrink_k))
        return sim_pos * conf, q_pos

    def recommend(
        self,
        pos_seeds: list[tuple[str, float]],
        neg_seeds: list[tuple[str, float]] | None = None,
        exclude_ids: set[str] | None = None,
        media_type: str = "any",
        obscurity: float = 0.45,
        cross_genre: bool = False,
        pure_cross_genre: bool = False,
        include_docs: bool = False,
        min_rating: float = 6.8,
        min_votes: int = 1500,
        max_votes: int | None = None,
        since: int | None = None,
        before: int | None = None,
        max_runtime: int | None = None,
        allow_franchise: bool = False,
        top_k: int = 12,
        vibe: str | None = None,
        fetch_meta: bool = True,
    ) -> list[Recommendation]:
        neg_seeds = neg_seeds or []
        exclude_ids = set(exclude_ids or set())
        for iid, _ in pos_seeds:
            exclude_ids.add(iid)
        for iid, _ in neg_seeds:
            exclude_ids.add(iid)

        seed_records = self.get_by_ids([iid for iid, _ in pos_seeds])
        seed_genres: set[str] = set()
        seed_stems: set[str] = set()
        for iid, _ in pos_seeds:
            rec = seed_records.get(iid)
            if rec:
                seed_genres.update(rec.genres)
                stem = self._franchise_stem(rec.title)
                if len(stem) >= 4:
                    seed_stems.add(stem)

        lb_scores, _ = self._score_space(self.lb, pos_seeds, neg_seeds, shrink_k=80.0)

        # If asking for series (or any) and none of pos_seeds are in Trakt,
        # bridge 1 hop via top LB neighbors that exist in Trakt.
        trakt_pos = pos_seeds
        if not any(iid in self.trakt.id_to_idx for iid, _ in pos_seeds) and lb_scores is not None:
            top_lb_idx = np.argsort(lb_scores)[::-1][:40]
            bridged: list[tuple[str, float]] = []
            for idx in top_lb_idx:
                cand_id = str(self.lb.ids[idx])
                if cand_id not in exclude_ids and cand_id in self.trakt.id_to_idx:
                    bridged.append((cand_id, max(float(lb_scores[idx]), 0.1)))
                    if len(bridged) >= 5:
                        break
            if bridged:
                trakt_pos = bridged

        trakt_scores, _ = self._score_space(self.trakt, trakt_pos, neg_seeds, shrink_k=45.0)

        # Gather union of top scored candidates from active spaces
        cand_ids: set[str] = set()
        if lb_scores is not None and media_type in ("any", "movie"):
            top_lb = np.argsort(lb_scores)[::-1][:1800]
            for idx in top_lb:
                iid = str(self.lb.ids[idx])
                if iid not in exclude_ids:
                    cand_ids.add(iid)
        if trakt_scores is not None:
            top_tr = np.argsort(trakt_scores)[::-1][:1800]
            for idx in top_tr:
                iid = str(self.trakt.ids[idx])
                if iid not in exclude_ids:
                    cand_ids.add(iid)

        records = self.get_by_ids(list(cand_ids))
        raw_cands: list[tuple[float | None, float | None, float, TitleRecord]] = []
        for iid, rec in records.items():
            if media_type != "any" and rec.media_type != media_type:
                continue
            if rec.imdb_rating is None or rec.imdb_rating < min_rating:
                continue
            if rec.imdb_votes < min_votes:
                continue
            if max_votes is not None and rec.imdb_votes > max_votes:
                continue
            if since is not None and (rec.year is None or rec.year < since):
                continue
            if before is not None and (rec.year is None or rec.year > before):
                continue
            if max_runtime is not None and rec.runtime is not None and rec.runtime > max_runtime:
                continue
            if not include_docs and "Documentary" in rec.genres and "Documentary" not in seed_genres:
                continue

            if not allow_franchise and seed_stems:
                c_stem = self._franchise_stem(rec.title)
                if len(c_stem) >= 4 and c_stem in seed_stems:
                    continue

            lb_s = (
                float(lb_scores[self.lb.id_to_idx[iid]])
                if lb_scores is not None and iid in self.lb.id_to_idx
                else None
            )
            tr_s = (
                float(trakt_scores[self.trakt.id_to_idx[iid]])
                if trakt_scores is not None and iid in self.trakt.id_to_idx
                else None
            )

            # Enforce minimum collaborative support in active spaces
            if lb_s is None:
                if tr_s is None or rec.trakt_users < 25:
                    continue
            else:
                if rec.lb_ratings < 50 and not (tr_s is not None and rec.trakt_users >= 25):
                    continue

            g_overlap = self._genre_overlap(seed_genres, rec.genres)
            if pure_cross_genre and g_overlap > 0.35:
                continue

            raw_cands.append((lb_s, tr_s, g_overlap, rec))

        lb_pos = [x[0] for x in raw_cands if x[0] is not None and x[0] > 0]
        tr_pos = [x[1] for x in raw_cands if x[1] is not None and x[1] > 0]
        lb_scale = max(float(np.percentile(lb_pos, 98)), 0.25) if lb_pos else 1.0
        tr_scale = max(float(np.percentile(tr_pos, 98)), 0.15) if tr_pos else 1.0

        g_w = 0.35 if cross_genre else 0.15
        scored_pool: list[tuple[float, float, float | None, float | None, float, TitleRecord]] = []
        for lb_s, tr_s, g_overlap, rec in raw_cands:
            lb_n = (lb_s / lb_scale) if lb_s is not None else None
            tr_n = (tr_s / tr_scale) if tr_s is not None else None
            if lb_n is not None and tr_n is not None:
                collab = 0.60 * lb_n + 0.40 * tr_n
            elif lb_n is not None:
                collab = lb_n
            elif tr_n is not None:
                collab = tr_n
            else:
                continue

            if collab < 0.35:
                continue

            g_mult = 1.0 - g_w * g_overlap
            lv = math.log10(max(rec.imdb_votes, 500))
            pop_z = float(np.clip((lv - 3.6) / 2.6, 0.0, 1.0))
            pop_mult = max(0.35, 1.0 - obscurity * 0.55 * (pop_z ** 1.35))
            qual_mult = 1.0 + 0.08 * float(np.clip((rec.imdb_rating - 7.0) / 2.0, -0.5, 1.0))
            final_score = collab * g_mult * pop_mult * qual_mult
            scored_pool.append((final_score, collab, lb_s, tr_s, g_overlap, rec))

        scored_pool.sort(key=lambda x: x[0], reverse=True)
        pool = scored_pool[:250]
        if not pool:
            return []

        # MMR Diversity Re-ranking
        pool_size = min(40 if vibe else top_k, len(pool))
        s_min = pool[-1][0]
        s_max = pool[0][0]
        s_span = max(s_max - s_min, 1e-6)

        emb_vecs: list[np.ndarray | None] = []
        genre_tuples: list[tuple[str, ...]] = []
        stems: list[str] = []
        for _, _, _, _, _, rec in pool:
            if rec.imdb_id in self.lb.id_to_idx:
                v = self.lb.vectors[self.lb.id_to_idx[rec.imdb_id]]
            elif rec.imdb_id in self.trakt.id_to_idx:
                v = self.trakt.vectors[self.trakt.id_to_idx[rec.imdb_id]]
            else:
                v = None
            emb_vecs.append(v)
            genre_tuples.append(tuple(sorted(rec.genres)))
            stems.append(self._franchise_stem(rec.title))

        mega_cap = max(2, pool_size // 5) if (obscurity >= 0.30 and max_votes is None) else pool_size
        mega_used = 0
        selected_indices: list[int] = []
        used_stems: set[str] = set()
        remaining = list(range(len(pool)))

        for enforce_mega_cap in (True, False):
            while remaining and len(selected_indices) < pool_size:
                best_i = None
                best_mmr = -1e9
                for idx in remaining:
                    rec = pool[idx][5]
                    if enforce_mega_cap and rec.imdb_votes >= 500_000 and mega_used >= mega_cap:
                        continue
                    stem = stems[idx]
                    if not allow_franchise and len(stem) >= 4 and stem in used_stems:
                        continue
                    norm_s = (pool[idx][0] - s_min) / s_span
                    max_cos = 0.0
                    same_genres = 0.0
                    v_i = emb_vecs[idx]
                    g_i = genre_tuples[idx]
                    for s_idx in selected_indices:
                        v_j = emb_vecs[s_idx]
                        if v_i is not None and v_j is not None:
                            cos = float(np.dot(v_i, v_j))
                            if cos > max_cos:
                                max_cos = cos
                        if g_i and g_i == genre_tuples[s_idx]:
                            same_genres = 1.0
                    mmr = 0.72 * norm_s - 0.28 * max_cos - 0.08 * same_genres
                    if mmr > best_mmr:
                        best_mmr = mmr
                        best_i = idx
                if best_i is None:
                    break
                selected_indices.append(best_i)
                remaining.remove(best_i)
                if pool[best_i][5].imdb_votes >= 500_000:
                    mega_used += 1
                if len(stems[best_i]) >= 4:
                    used_stems.add(stems[best_i])
            if len(selected_indices) >= pool_size:
                break

        recs: list[Recommendation] = []
        for idx in selected_indices:
            final_s, collab_s, lb_s, tr_s, g_ov, rec = pool[idx]
            is_cross = bool(seed_genres) and g_ov <= 0.35
            is_gem = rec.imdb_votes < 80000 and (rec.imdb_rating or 0) >= 7.3
            recs.append(
                Recommendation(
                    record=rec,
                    score=final_s,
                    collab_score=collab_s,
                    lb_sim=lb_s,
                    trakt_sim=tr_s,
                    genre_overlap=g_ov,
                    cross_genre=is_cross,
                    gem=is_gem,
                )
            )

        if fetch_meta or vibe:
            self.enrich_metadata([r.record for r in recs], recs)

        if vibe:
            recs = self._vibe_rerank(
                recs,
                pos_seeds=[seed_records[iid] for iid, _ in pos_seeds if iid in seed_records],
                neg_seeds=[
                    self.get_by_ids([iid]).get(iid)
                    for iid, _ in neg_seeds
                ],
                vibe=vibe,
                top_k=top_k,
            )

        return recs[:top_k]

    def enrich_metadata(
        self, records: list[TitleRecord], recs: list[Recommendation] | None = None
    ) -> dict[str, dict[str, str | None]]:
        """Fetch and SQLite-cache synopsis/director/writer/country/awards from Cinemeta."""
        ids = [r.imdb_id for r in records]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        cached: dict[str, dict[str, str | None]] = {}
        for row in self.conn.execute(
            f"SELECT * FROM meta_cache WHERE imdb_id IN ({placeholders})", ids
        ).fetchall():
            cached[row["imdb_id"]] = {
                "description": row["description"],
                "director": row["director"],
                "writer": row["writer"],
                "country": row["country"],
                "awards": row["awards"],
                "poster": row["poster"],
            }

        missing = [r for r in records if r.imdb_id not in cached]
        if missing:
            def _fetch_one(rec: TitleRecord):
                mtype = "series" if rec.media_type == "series" else "movie"
                url = f"https://v3-cinemeta.strem.io/meta/{mtype}/{rec.imdb_id}.json"
                try:
                    resp = requests.get(
                        url, headers={"User-Agent": USER_AGENT}, timeout=5
                    )
                    if not resp.ok:
                        return rec.imdb_id, None
                    meta = resp.json().get("meta") or {}
                    dirs = meta.get("director") or []
                    writers = meta.get("writer") or []
                    return rec.imdb_id, {
                        "description": meta.get("description") or None,
                        "director": ", ".join(dirs[:3]) if isinstance(dirs, list) else str(dirs or ""),
                        "writer": ", ".join(writers[:3]) if isinstance(writers, list) else str(writers or ""),
                        "country": meta.get("country") or None,
                        "awards": meta.get("awards") or None,
                        "poster": meta.get("poster") or None,
                    }
                except Exception:
                    return rec.imdb_id, None

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_fetch_one, missing))

            now = int(time.time())
            to_insert = []
            for iid, info in results:
                if info is None:
                    continue
                cached[iid] = info
                to_insert.append(
                    (
                        iid,
                        now,
                        info["description"],
                        info["director"],
                        info["writer"],
                        info["country"],
                        info["awards"],
                        info["poster"],
                    )
                )
            if to_insert:
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO meta_cache
                    (imdb_id, fetched_at, description, director, writer, country, awards, poster)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    to_insert,
                )
                self.conn.commit()

        if recs:
            for r in recs:
                info = cached.get(r.record.imdb_id)
                if info:
                    r.description = info.get("description")
                    r.director = info.get("director") or None
                    r.writer = info.get("writer") or None
                    r.country = info.get("country") or None
                    r.awards = info.get("awards") or None

        return cached

    def _vibe_rerank(
        self,
        candidates: list[Recommendation],
        pos_seeds: list[TitleRecord],
        neg_seeds: list[TitleRecord | None],
        vibe: str,
        top_k: int,
    ) -> list[Recommendation]:
        """Rerank the 40 collaborative candidates via Gemini/Groq/OpenRouter for a vibe."""
        cand_map = {c.record.imdb_id: c for c in candidates}
        cand_payload = [
            {
                "imdb_id": c.record.imdb_id,
                "title": c.record.title,
                "year": c.record.year,
                "type": c.record.media_type,
                "genres": c.record.genres,
                "imdb_rating": c.record.imdb_rating,
                "imdb_votes": c.record.imdb_votes,
                "runtime": c.record.runtime,
                "cross_genre": c.cross_genre,
                "director": c.director,
                "synopsis": (c.description or "")[:160],
            }
            for c in candidates
        ]
        pos_names = [f"{s.title} ({s.year})" for s in pos_seeds]
        neg_names = [f"{s.title} ({s.year})" for s in neg_seeds if s is not None]

        prompt = (
            "You are reranking pre-vetted collaborative-filtering recommendations.\n"
            f"Liked seeds: {pos_names}\n"
            f"Disliked seeds: {neg_names}\n"
            f"User mood / vibe request: {vibe}\n\n"
            f"Pick the {min(top_k, len(candidates))} BEST matches strictly from the candidate list below.\n"
            "Prioritize candidates that genuinely satisfy the requested mood AND feel like non-obvious, "
            "high-craft picks rather than generic clones.\n"
            "Return ONLY a JSON array (no markdown fences) of objects with keys "
            '"imdb_id" and "why" (1 crisp sentence in Spanish explaining the non-obvious link and why it fits).\n\n'
            f"Candidates:\n{json.dumps(cand_payload, ensure_ascii=False)}"
        )

        raw_text = self._call_llm_json(prompt)
        if not raw_text:
            return candidates[:top_k]

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)

        try:
            picked = json.loads(cleaned)
        except json.JSONDecodeError:
            m = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if not m:
                return candidates[:top_k]
            try:
                picked = json.loads(m.group(0))
            except json.JSONDecodeError:
                return candidates[:top_k]

        if not isinstance(picked, list):
            return candidates[:top_k]

        ordered: list[Recommendation] = []
        seen: set[str] = set()
        for item in picked:
            if not isinstance(item, dict):
                continue
            iid = item.get("imdb_id")
            if iid in cand_map and iid not in seen:
                rec = cand_map[iid]
                why = item.get("why")
                if isinstance(why, str) and why.strip():
                    rec.why = why.strip()
                ordered.append(rec)
                seen.add(iid)

        for c in candidates:
            if len(ordered) >= top_k:
                break
            if c.record.imdb_id not in seen:
                ordered.append(c)
                seen.add(c.record.imdb_id)

        return ordered[:top_k]

    @staticmethod
    def _call_llm_json(prompt: str) -> str | None:
        gemini_key = read_env_key("GEMINI_API_KEY")
        if gemini_key:
            for model in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
                try:
                    url = (
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model}:generateContent?key={gemini_key}"
                    )
                    resp = requests.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {
                                "temperature": 0.3,
                                "responseMimeType": "application/json",
                                "thinkingConfig": {"thinkingBudget": 0},
                            },
                        },
                        timeout=45,
                    )
                    if resp.ok:
                        data = resp.json()
                        parts = data["candidates"][0]["content"]["parts"]
                        return parts[0]["text"]
                except Exception:
                    pass

        groq_key = read_env_key("GROQ_API_KEY")
        if groq_key:
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json={
                        "model": "openai/gpt-oss-120b",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                    },
                    timeout=35,
                )
                if resp.ok:
                    return resp.json()["choices"][0]["message"]["content"]
            except Exception:
                pass

        or_key = read_env_key("OPENROUTER_API_KEY")
        if or_key:
            try:
                resp = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {or_key}"},
                    json={
                        "model": "google/gemini-2.5-flash",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                    },
                    timeout=25,
                )
                if resp.ok:
                    return resp.json()["choices"][0]["message"]["content"]
            except Exception:
                pass

        return None
