<p align="center"><img src=".github/logo.svg" width="88" alt="cine"></p>
<h1 align="center">cine</h1>
<p align="center">Local cross-genre, cross-media movie &amp; TV recommender CLI powered by real human taste.</p>

Ask an LLM for movie or series recommendations and it collapses to the same 20 Reddit answers, matching plot keywords instead of real taste. `cine` builds a **36.6 MB local index** from 10.4M Letterboxd ratings, 12k Trakt cross-media histories, and IMDb metadata, then de-biases popularity and genre overlap so you get non-obvious picks in under a second with zero API keys.

Because movies and TV series share the same Trakt latent space, you can query `series -> movies`, `movies -> series`, or mix both.

## Why a CLI (and not just an MCP)

A plain CLI with `--json` works in your terminal and in any coding agent (`Claude Code`, `Codex`, `Antigravity`, `Pi`) without stuffing tool schemas into every session's context window. Your agent runs `cine like ... --json -n 40`, gets 40 de-biased collaborative candidates grounded in real ratings (`-n 12` by default), and filters them for your mood. An optional `cine-mcp` stdio server is still included if you want it.

## Quick start

Requires Python 3.10+.

```sh
pip install git+https://github.com/DKeAlvaro/cine.git
cine build
```

Or tell your coding agent:

> Install https://github.com/DKeAlvaro/cine following [INSTALL.md](INSTALL.md) and set it up for me.

`cine build` downloads public Letterboxd, Trakt, and IMDb dumps once, fits two 128-dim SVD spaces, builds a 73k-title SQLite FTS5 catalog in `~/.cine` (override with `CINE_DATA_DIR`), and deletes the raw downloads.

## Examples

Cross-genre discovery (`Oldboy` + `Burning`, pushing away from identical crime/thriller picks):

```sh
$ cine like "Oldboy" "Burning" --cross-genre --no-meta -n 5
Seeds: Oldboy (2003), Burning (2018)

 1. In the Mood for Love (2000) [movie]  IMDb 8.0 (193k) | 98m [cross-genre]
    Drama, Romance | orig: Fa yeung nin wah | LB:0.63 Trakt:0.43 | tt0118694

 2. Sympathy for Lady Vengeance (2005) [movie]  IMDb 7.5 (95k) | 115m [cross-genre]
    Crime, Drama, Thriller | orig: Chinjeolhan Geumjassi | Trakt:0.32 | tt0451094

 3. Memories of Murder (2003) [movie]  IMDb 8.1 (280k) | 131m
    Crime, Drama, Mystery | orig: Salinui chueok | LB:0.68 Trakt:0.52 | tt0353969

 4. Come and See (1985) [movie]  IMDb 8.3 (129k) | 142m [cross-genre]
    Drama, Thriller, War | orig: Idi i smotri | LB:0.41 Trakt:0.40 | tt0091251

 5. The Host (2006) [movie]  IMDb 7.1 (146k) | 120m [cross-genre]
    Drama, Horror, Sci-Fi | orig: Goemool | LB:0.48 Trakt:0.36 | tt0468492
```

Jump from TV series to movies:

```sh
$ cine like "Severance" "Dark" --type movie --cross-genre --no-meta -n 5
Seeds: Severance (2022), Dark (2017)

 1. The Man from Earth (2007) [movie]  IMDb 7.8 (223k) | 87m [cross-genre]
    Drama, Fantasy, Mystery | Trakt:0.29 | tt0756683

 2. Coherence (2013) [movie]  IMDb 7.1 (182k) | 89m
    Mystery, Sci-Fi, Thriller | Trakt:0.29 | tt2866360

 3. Predestination (2014) [movie]  IMDb 7.4 (344k) | 97m [cross-genre]
    Action, Drama, Sci-Fi | Trakt:0.28 | tt2397535

 4. Her (2013) [movie]  IMDb 7.9 (739k) | 126m [cross-genre]
    Drama, Romance, Sci-Fi | Trakt:0.24 | tt1798709

 5. Memento (2000) [movie]  IMDb 8.4 (1.5M) | 113m [cross-genre]
    Mystery, Thriller | Trakt:0.21 | tt0209144
```

Jump from movies to TV series:

```sh
$ cine like "Prisoners" "Sicario" --type series --obscurity 0.45 --no-meta -n 5
Seeds: Prisoners (2013), Sicario (2015)

 1. Black Bird (2022) [series]  IMDb 8.1 (151k) | 58m [cross-genre]
    Biography, Crime, Drama | Trakt:0.26 | tt4301160

 2. Generation Kill (2008) [series]  IMDb 8.4 (66k) | 60m [cross-genre | gem]
    Drama, War | Trakt:0.19 | tt0995832

 3. True Detective (2014) [series]  IMDb 8.8 (781k) | 60m
    Crime, Drama, Mystery | Trakt:0.25 | tt2356777

 4. ZeroZeroZero (2019) [series]  IMDb 8.1 (34k) | 60m [cross-genre | gem]
    Crime, Drama, Thriller | Trakt:0.17 | tt8332438

 5. Waco (2018) [series]  IMDb 7.8 (29k) | 49m [cross-genre | gem]
    Crime, Drama, History | Trakt:0.18 | tt6040674
```

Omit `--no-meta` to fetch synopses, directors, writers, and countries from Cinemeta (cached locally in SQLite). `[gem]` marks titles with under 80k IMDb votes and rating `>= 7.3`.

## Commands

- `cine like <seeds...> [--unlike ...] [--type any|movie|series] [--cross-genre] [--pure-cross-genre] [--obscurity 0.45] [--vibe "..."] [-n 12] [--json]`
  - `--obscurity` (`0.0–1.0`, default `0.45`): higher values push harder against popular blockbusters.
  - `--vibe "..."`: optional standalone LLM rerank (requires `GEMINI_API_KEY` or `GROQ_API_KEY` in env or configured `.env`; core queries need zero API keys).
- `cine for-me [filters...]` — recommend from your saved ratings (`--unlike`, seen, and skipped titles are excluded automatically)
- `cine rate <title> <1-10>` / `cine seen <title>` / `cine skip <title>`
- `cine info <title>` — metadata, synopsis, closest neighbors, and cross-genre neighbors
- `cine search <query>` — search the 73k-title catalog
- `cine import-csv <path>` — import Letterboxd (`ratings.csv` / `watched.csv`) or IMDb CSV exports
- `cine config [--movies-md <path>] [--env-file <path>]` — link an optional markdown watch log (`## Title (Year) — 8/10`) or `.env`

## License

MIT
