# Installing and Using `cine` (Agent Guide)

## Setup

1. Install the package in editable or standard mode (Python >= 3.10):
   ```sh
   pip install git+https://github.com/DKeAlvaro/cine.git
   ```
   (Or clone locally and run `pip install -e .`.)

2. Build the local collaborative index (~37 MB stored in `~/.cine`, takes a few minutes once):
   ```sh
   cine build
   ```
   Set `CINE_DATA_DIR` to customize storage location.

3. Optional integrations:
   - If the user keeps a markdown watch log with headings like `## Title (Year) — 8/10`, link it:
     ```sh
     cine config --movies-md /path/to/movies.md
     ```
   - To enable `cine like ... --vibe "..."` standalone LLM reranking, set `GEMINI_API_KEY` or `GROQ_API_KEY` in the environment or point to an `.env` file via `cine config --env-file /path/to/.env`.

## How Coding Agents Should Call `cine`

Prefer calling the CLI with `--json` instead of guessing recommendations from memory:

```sh
cine like "Parasite" "Whiplash" --cross-genre --json -n 20
cine like "Severance" "Dark" --type movie --cross-genre --json -n 15
cine like "Prisoners" "Sicario" --type series --obscurity 0.55 --json -n 15
```

- Always inspect `--no-meta` only when speed matters; by default `cine` enriches candidates with Cinemeta synopses, directors, writers, and countries.
- Use `--unlike <title...>` to steer away from movies the user disliked.
- Use `cine rate "<title>" <score>` and `cine skip "<title>"` to keep the user's profile accurate across sessions.
- Act as the conversational reranker on top of `cine`'s JSON output: explain the non-obvious taste bridge and filter for pacing, length, or mood.
