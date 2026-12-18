# 3 · Setup and Environment

> **Read this when:** setting up a machine, taking over the repo, adding a dependency, or when imports fail.
> **Last verified:** 2026-12-18 · `b30795e`.

## 3.1 Specifications

| Item | Requirement |
|---|---|
| OS | Developed on macOS (zsh). Nothing is macOS-only apart from the iCloud caveat (§3.3). `run_optimiser` opens its report with `open`, `start` or `xdg-open` to suit the OS. |
| Python | ≥ 3.12 (`pyproject.toml`). The current `.venv` runs 3.12.16. |
| Disk | About 250 MB for `data/history/`. A gameweek folder takes about 4 MB of statistics files, or 5.5–27 MB with NLP inputs, caches and outputs (GW5 is the largest). |
| Accounts | **OpenAI API key** (paid; consensus pipeline only). **Reddit app** credentials: required by `discover_text reddit`, optional for `fetch_text` (§3.4). The **FPL API** needs no account. |
| Network | `fantasy.premierleague.com`, YouTube, the FPL websites listed in `data/reference/text_sources.json`, Reddit, OpenAI |
| Solver | CBC, bundled with PuLP (no separate install) |

## 3.2 Installation

```zsh
git clone <repo-url> fpl_hq     # the GitHub repo is named fpl_agent; the local folder is fpl_hq
cd fpl_hq
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                # editable install of the fpl_hq package
pytest tests                    # expect: 56 passed
```

`pyproject.toml` reads its dependencies from `requirements.txt`. Add new dependencies there, never in `pyproject.toml`.

> [!NOTE]
> A fresh clone has **no data**. `data/` (except `data/reference/`) and `archive/` are gitignored. Without them:
> - the dashboard still works (it reads the live API);
> - the historical backtests, the consensus report for past gameweeks, and anything that reads `data/history/` will fail.
>
> See the handover checklist in §3.6.

## 3.3 The iCloud caveat: run from the repo root

If the repo sits in an iCloud-synced folder, iCloud can set the macOS "hidden" flag on files inside `.venv`. Python skips hidden `.pth` files, so the editable install (`__editable__.fpl_hq-0.1.0.pth`) stops working. `import fpl_hq` then only succeeds when the current directory is the repo root.

- **Rule:** run every `python -m fpl_hq.…` command from the repo root.
- The scripts in `apps/` and `pipelines/` add their parent's parent folder (the repo root) to `sys.path`. `apps/fpl_dashboard.py` needs none, because it imports only its pages. The three `notebooks/pipeline/*.ipynb` find the root by looking for `pyproject.toml`. The research notebooks do neither (KI-47).
- **Check:** `ls -lO .venv/lib/python3.12/site-packages/ | grep editable`. A `hidden` flag means the file is affected (it was clear on 2026-12-18).
- **Fix:** `chflags nohidden .venv/lib/python3.12/site-packages/__editable__*.pth`, or keep the venv outside iCloud.

## 3.4 Secrets and configuration

`.env` at the repo root (gitignored; path `fpl_hq.paths.ENV_FILE`):

| Variable | Needed by | If missing |
|---|---|---|
| `OPENAI_API_KEY` | Consensus stages (notebooks and `5_comparisons`), the legacy `fpl_report_v2` summary | The LLM stages fail. Everything else works. |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | `gather/fetch_text`, `gather/discover_text` (Reddit) | `fetch_text` falls back to Reddit's public `.json` endpoints, which are more likely to be rate-limited. `discover_text reddit` exits with an error. |

How `.env` gets loaded:
- The LLM CLIs (`5_comparisons`, the `consensus/text/*` modules), `fetch_text` and `fpl_report_v2` call `load_dotenv(ENV_FILE)`.
- `discover_text` calls `load_dotenv()` with no path; python-dotenv finds the root `.env` by walking up from the module.
- `transcripts_processor.ipynb` calls `load_dotenv(PROJECT_ROOT / ".env")` and passes an OpenAI client to the transcript stages. `text_processor.ipynb` relies on the text-stage modules, which load `.env` when imported.

> [!WARNING]
> Never print, log or commit `.env` values. When debugging, check that a key is present (`python -c "import os,dotenv;dotenv.load_dotenv('.env');print(bool(os.getenv('OPENAI_API_KEY')))"`), never its value.

Other settings that are effectively hard-coded configuration ([Ch. 14 §14.4](14_operating_procedures.md) lists them all):

| Setting | Where | Notes |
|---|---|---|
| Season | `SEASON` in `fpl_hq/paths.py` | Several modules ignore it (KI-07) |
| Owner's FPL team ID | `DEFAULT_TEAM_ID` in `fpl_hq/gather/my_team.py` **and** `my_team_id` in `notebooks/pipeline/statistics_processor.ipynb` | A new owner must change both (KI-08). Every CLI and app that needs a team accepts `--team-id` or has an input box. |
| LLM model | `MODEL` in `fpl_hq/consensus/llm.py` (`gpt-6-luna`) | Changing it invalidates every cache ([Ch. 7](07_consensus_nlp_pipeline.md)) |
| Gameweek in notebooks | `gameweek = 7` cell in each pipeline notebook | Edit before every run |

## 3.5 Dependencies

| Package | Range in `requirements.txt` | Installed 2026-12-18 | Used by |
|---|---|---|---|
| openai | ≥1.0, <2 | 1.109.1 | `consensus/*`, legacy `reports/fpl_report_v2.py` |
| python-dotenv | ≥1.0, <2 | 1.2.4 | `.env` loading |
| requests | ≥2.0, <3 | 2.34.2 | FPL API, Reddit, sitemaps and page requests. RSS goes through feedparser and article pages through trafilatura. |
| feedparser | ≥6.0, <7 | 6.0.14 | `gather/discover_text.py`, `gather/fetch_text.py` (RSS) |
| trafilatura | ≥1.12, <2 | 1.12.2 | `gather/fetch_text.py` (article extraction) |
| youtube-transcript-api | ≥0.6, <2 | 1.2.4 | `gather/fetch_transcript.py`. **Needs ≥1.0**: the code uses the 1.x interface (KI-44). |
| streamlit | ≥1.40, <2 | 1.66.0 | `apps/*` |
| pandas | ≥3.0, <4 | 3.0.6 | Everywhere |
| numpy | ≥2.4, <3 | 2.5.4 | Statistics, Bradley–Terry |
| pulp | ≥2.9, <3 | 2.9.0 | `optimiser/*` (CBC solver) |
| matplotlib, seaborn | ≥3.10 / ≥0.13 | 3.11.2 / 0.13.2 | matplotlib: research notebooks. seaborn: nothing imports it (KI-44). |
| jupyter, ipykernel | ≥1.1 / ≥7.2 | 1.1.1 / 7.4.0 | Notebooks |
| pytest | ≥8, <9 | 8.4.2 | `tests/` |

**Used but not declared** (KI-44):
- `altair` 6.3.0: imported by `apps/fixture_run.py` and installed only as a dependency of Streamlit.
- `torch` (for `notebooks/research/neural_network.ipynb`) and `scikit-learn` (for that notebook and `expected_points.ipynb`). Not installed.
- `tabulate`: needed by `notebooks/research/Transfer_Squad_Selection.ipynb`. Not installed.

There is no lock file. Versions float within the ranges above.

## 3.6 Handover checklist (new owner)

| # | Item | How |
|---|---|---|
| 1 | Code | `git clone`. There is one branch, `main`, and work is committed straight to it. First check `git status` on the old machine: anything uncommitted or unpushed there is not in the clone. |
| 2 | `data/history/` (246 MB) | Copy it from the old machine. `vaastav/` (221 MB) can be re-downloaded from the vaastav GitHub archive ([Ch. 6 §6.9](06_fpl_api_and_data_gathering.md)). **`2025-26_snapshots/` is irreplaceable.** |
| 3 | `data/<season>/` | Copy it. The `*_cache/` folders hold paid LLM results, and the reports, optimiser and backtest outputs live here. |
| 4 | `archive/` | Optional, for reference only ([Ch. 15](15_history_and_archive.md)). Not in git. |
| 5 | `.env` | Create it with **your own** keys (§3.4) |
| 6 | Team ID | Change both locations in §3.4 to your FPL entry ID (the number in the URL of your team's points page on the FPL site) |
| 7 | Editor | `.vscode/` is gitignored. The original `.vscode/settings.json` set `python.terminal.useEnvFile`, which loads `.env` into terminals. Select `.venv` as the interpreter and the Jupyter kernel. |
| 8 | Smoke test | `pytest tests` (56 pass), `python -m fpl_hq.stats.feasible_players`, `streamlit run apps/fpl_dashboard.py` |
| 9 | Know what's broken | Read the status board ([Ch. 1 §1.4](01_start_here.md)) and [Ch. 16](16_known_issues_and_roadmap.md) before relying on any output |

## 3.7 Tests

`tests/test_imports.py` walks every module under `fpl_hq` with `pkgutil.walk_packages` and imports it (56 cases). That is the repo's only test. It catches broken imports after a move or rename, but checks no behaviour (KI-43). Run `pytest tests` from the repo root. Plain `pytest` has no `testpaths` setting, so when `archive/` is present it also collects `archive/legacy/FPL_Monitor/test_validator.py`, which calls the live FPL API.
