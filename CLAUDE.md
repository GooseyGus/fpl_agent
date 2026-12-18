# fpl_hq

Fantasy Premier League analysis package. The manual in `docs/` (chapters 01–17) is the source of truth for structure, data, workflows, analysis methods and known issues. It supersedes `README.md` where they disagree.

## Manual: read before working, update after changing

- Chapter 1 is imported below. It holds the safety rules, status board, "Where to look" table and maintenance protocol.
- Before a task, use the "Where to look" table (§1.5) and read the chapters it points to.
- After any change to code, data layout, commands, dependencies, results or known issues, update the affected chapters **in the same change** (§1.6). End every task by stating which chapters you updated, or why none needed updating.

@docs/01_start_here.md

## Commands

- Setup: `pip install -r requirements.txt && pip install -e .`
- Tests: `pytest tests` (smoke test that every module imports, so run it after moving or renaming files). Plain `pytest` also collects a legacy test in `archive/` that calls the live FPL API.
- Run modules as `python -m fpl_hq.<subpackage>.<module>` **from the repo root**. iCloud can hide the editable-install `.pth` file in `.venv`, so imports only work from there.

## Conventions

- One branch, `main` (single maintainer): commit straight to it and don't create feature branches.
- All file locations come from `fpl_hq/paths.py`. Never hard-code paths. The season is set by `SEASON` there.
- `data/` is not in git, except `data/reference/`. Much of it can be regenerated, but not the paid `*_cache/` results or `data/history/2025-26_snapshots/` (see `docs/05_data_layout.md`). `name_aliases.json` is hand-curated, so don't overwrite it.
- `archive/` is legacy code for reference only. Don't edit it or import from it.
- Scripts in `apps/` and `pipelines/` add the repo root to `sys.path` themselves.
- LLM (OpenAI) calls belong only in `fpl_hq/consensus/`. Report generation must stay deterministic.
- OpenAI results are cached in `data/<season>/gameweeks/gwN/*_cache/`. Avoid anything that clears these, because re-running costs money.
- Secrets live in `.env` (`OPENAI_API_KEY`, Reddit keys). Never print or commit them.
