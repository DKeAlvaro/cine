from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from cine.config import slugify
from cine.recommender import CineEngine


DATA_READY = (Path(os.environ.get("CINE_DATA_DIR", Path.home() / ".cine")) / "catalog.db").exists()


class CineUnitTests(unittest.TestCase):
    def test_slugify(self) -> None:
        self.assertEqual(slugify("2001: A Space Odyssey"), "2001-a-space-odyssey")
        self.assertEqual(slugify("Amélie & Friends'"), "amelie-and-friends")

    def test_franchise_stem(self) -> None:
        self.assertEqual(CineEngine._franchise_stem("Dune: Part Two"), "dune")
        self.assertEqual(CineEngine._franchise_stem("The Godfather Part II"), "the-godfather")

    def test_genre_overlap_downweights_drama(self) -> None:
        g1 = {"Drama", "Crime", "Thriller"}
        g2 = ["Drama", "Romance"]
        ov = CineEngine._genre_overlap(g1, g2)
        self.assertLess(ov, 0.25)


@unittest.skipUnless(DATA_READY, "Local ~/.cine index not built")
class CineIntegrationTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> dict | list:
        proc = subprocess.run(
            [sys.executable, "-m", "cine.cli", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout)

    def test_search_and_info(self) -> None:
        hits = self._run_cli("search", "Parasite", "--type", "movie", "--json", "-n", "5")
        self.assertTrue(any(h["imdb_id"] == "tt6751668" for h in hits))

        info = self._run_cli("info", "tt6751668", "--no-meta", "--json")
        self.assertEqual(info["title"], "Parasite")
        self.assertGreater(len(info["cross_genre_neighbors"]), 0)

    def test_cross_genre_movie_recs(self) -> None:
        res = self._run_cli(
            "like", "Oldboy", "Burning", "--cross-genre", "--no-meta", "--json", "-n", "8"
        )
        items = res["results"]
        self.assertEqual(len(items), 8)
        self.assertTrue(all("Documentary" not in r["genres"] for r in items))
        self.assertTrue(any(r["cross_genre"] for r in items))

    def test_series_to_movie_cross_media(self) -> None:
        res = self._run_cli(
            "like", "Severance", "Dark", "--type", "movie", "--cross-genre", "--no-meta", "--json", "-n", "6"
        )
        items = res["results"]
        self.assertEqual(len(items), 6)
        self.assertTrue(all(r["media_type"] == "movie" for r in items))

    def test_movie_to_series_cross_media(self) -> None:
        res = self._run_cli(
            "like", "Prisoners", "Sicario", "--type", "series", "--obscurity", "0.45", "--no-meta", "--json", "-n", "6"
        )
        items = res["results"]
        self.assertEqual(len(items), 6)
        self.assertTrue(all(r["media_type"] == "series" for r in items))

    def test_unlike_excludes_and_steers(self) -> None:
        res = self._run_cli(
            "like", "Whiplash", "--unlike", "2001: A Space Odyssey", "--no-meta", "--json", "-n", "5"
        )
        self.assertEqual(res["unlike"], ["tt0062622"])
        self.assertTrue(all(r["imdb_id"] != "tt0062622" for r in res["results"]))

    def test_mcp_server_roundtrip(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "cine_search",
                    "arguments": {"query": "Severance", "media_type": "series", "limit": 3},
                },
            },
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "cine.mcp_server"],
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "cine")
        self.assertGreaterEqual(len(lines[1]["result"]["tools"]), 5)
        payload = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertTrue(any(p["imdb_id"] == "tt11280740" for p in payload))


if __name__ == "__main__":
    unittest.main()
