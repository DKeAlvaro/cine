<p align="center"><img src=".github/logo.svg" width="88" alt="cine"></p>
<h1 align="center">cine</h1>
<p align="center">Find great movies and shows outside your usual genres, powered by real human taste.</p>

Ask an AI what to watch and you get the same 20 movies everyone already knows, matched by plot keywords instead of taste. **cine** learns from millions of real Letterboxd ratings and Trakt watch histories to surface films and shows loved by the same audiences — across genres, or jumping straight from TV to film and back.

It runs locally on your machine in under a second. No accounts, no API keys.

## What it finds

**Across genres** — Loved *Oldboy* and *Burning*? Instead of just more Korean thrillers:
- **In the Mood for Love** (2000) — Drama, Romance
- **Come and See** (1985) — Drama, War
- **Synecdoche, New York** (2008) — Drama

**Shows to movies** — Loved *Severance* and *Dark*?
- **The Man from Earth** (2007) — Drama, Fantasy, Mystery
- **Coherence** (2013) — Mystery, Sci-Fi, Thriller
- **Predestination** (2014) — Action, Drama, Sci-Fi

**Movies to shows** — Loved *Prisoners* and *Sicario*?
- **Black Bird** (2022) — Crime, Drama
- **Generation Kill** (2008) — Drama, War
- **ZeroZeroZero** (2019) — Crime, Drama, Thriller

## Try it

Requires Python 3.10+.

```sh
pip install git+https://github.com/DKeAlvaro/cine.git
cine build  # builds local index (~37 MB, once)
```

Then ask for something to watch:

```sh
cine like "Oldboy" "Burning" --cross-genre
cine like "Severance" "Dark" --type movie
```

You can also rate what you watch, import your Letterboxd or IMDb history, and run `cine for-me` for personal picks.

Using an AI assistant? Point it to [INSTALL.md](INSTALL.md).

## License

MIT
