<p align="center"><img src=".github/logo.svg" width="88" alt="cine"></p>
<h1 align="center">cine</h1>
<p align="center">Local cross-genre, cross-media movie &amp; TV recommender CLI powered by real human taste.</p>

Ask an LLM for movie or series recommendations and it collapses to the same 20 Reddit answers, matching plot keywords instead of real taste. `cine` builds a **36.6 MB local index** from 10.4M Letterboxd ratings, 12k Trakt cross-media histories, and IMDb metadata, then de-biases popularity and genre overlap so you get non-obvious picks in under a second with zero API keys.

Because movies and TV series share the same Trakt latent space, you can query `series -> movies`, `movies -> series`, or mix both.

## Why a CLI (and not just an MCP)

A plain CLI with `--json` works in your terminal and in any coding agent (`Claude Code`, `Codex`, `Antigravity`, `Pi`) without stuffing tool schemas into every session's context window. Your agent runs `cine like ... --json`, gets 40 de-biased collaborative candidates grounded in real ratings, and filters them for your mood. An optional `cine-mcp` stdio server is still included if you want it.

## Quick start

```sh
pip install git+https://github.com/DKeAlvaro/cine.git
cine build
```

Or tell your coding agent:

> Install https://github.com/DKeAlvaro/cine following INSTALL.md and set it up for me.

`cine build` downloads public Letterboxd, Trakt, and IMDb dumps once, fits two 128-dim SVD spaces, builds a 73k-title SQLite FTS5 catalog in `~/.cine`, and deletes the raw downloads.

## Examples

Cross-genre discovery (`Oldboy` + `Burning`, pushing away from identical crime/thriller picks):

```sh
$ cine like "Oldboy" "Burning" --cross-genre -n 5
1. In the Mood for Love (2000) [movie]  IMDb 8.0 (193k) | Drama, Romance        [cross-genre]
2. Sympathy for Lady Vengeance (2005)   IMDb 7.5 (95k)  | Crime, Drama, Thriller [cross-genre]
3. Memories of Murder (2003) [movie]    IMDb 8.1 (280k) | Crime, Drama, Mystery
4. Come and See (1985) [movie]          IMDb 8.3 (129k) | Drama, Thriller, War  [cross-genre]
5. The Host (2006) [movie]              IMDb 7.1 (146k) | Drama, Horror, Sci-Fi [cross-genre]
```

Jump from TV series to movies:

```sh
$ cine like "Severance" "Dark" --type movie --cross-genre -n 5
1. The Man from Earth (2007) [movie]  IMDb 7.8 (223k) | Drama, Fantasy, Mystery [cross-genre]
2. Coherence (2013) [movie]           IMDb 7.1 (182k) | Mystery, Sci-Fi, Thriller
3. Predestination (2014) [movie]      IMDb 7.4 (344k) | Action, Drama, Sci-Fi   [cross-genre]
4. Her (2013) [movie]                 IMDb 7.9 (739k) | Drama, Romance, Sci-Fi  [cross-genre]
5. Memento (2000) [movie]             IMDb 8.4 (1.5M) | Mystery, Thriller       [cross-genre]
```

Jump from movies to TV series:

```sh
$ cine like "Prisoners" "Sicario" --type series --obscurity 0.45 -n 5
1. Black Bird (2022) [series]       IMDb 8.1 (151k) | Biography, Crime, Drama [cross-genre]
2. Generation Kill (2008) [series]  IMDb 8.4 (66k)  | Drama, War              [cross-genre | gem]
3. True Detective (2014) [series]   IMDb 8.8 (781k) | Crime, Drama, Mystery
4. ZeroZeroZero (2019) [series]     IMDb 8.1 (34k)  | Crime, Drama, Thriller  [cross-genre | gem]
5. Waco (2018) [series]             IMDb 7.8 (29k)  | Crime, Drama, History   [cross-genre | gem]
```

## Commands

- `cine like <seeds...> [--unlike ...] [--type any|movie|series] [--cross-genre] [--pure-cross-genre] [--obscurity 0.45] [--vibe "..."] [--json]`
- `cine for-me [filters...]` — recommend from your saved ratings (`--unlike` / seen / skipped excluded automatically)
- `cine rate <title> <1-10>` / `cine seen <title>` / `cine skip <title>`
- `cine info <title>` — metadata, synopsis, closest neighbors, and cross-genre neighbors
- `cine search <query>` — search the 73k-title catalog
- `cine import-csv <path>` — import Letterboxd (`ratings.csv` / `watched.csv`) or IMDb CSV exports
- `cine config [--movies-md <path>] [--env-file <path>]` — link an optional markdown watch log or `.env` (for `--vibe`)

## License

MIT
