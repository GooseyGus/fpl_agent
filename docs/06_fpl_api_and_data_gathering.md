# 6 · FPL API and Data Gathering

> **Read this when:** fetching data, touching `fpl_hq/gather/` or `fpl_hq/stats/fpl_data.py`, adding a source, or debugging API errors.
> **Last verified:** 2026-12-18 · `b30795e`.

## 6.1 FPL API essentials

- **Base URL:** `https://fantasy.premierleague.com/api/`. Public JSON, no authentication for the endpoints used here, no published rate limit.
- **Current season only.** Past seasons disappear at rollover, which is why `data/history/` exists ([Ch. 5 §5.3](05_data_layout.md)).
- **Vocabulary** (see also [Ch. 17](17_glossary.md)):
  - `element` = player;
  - `element_type` = position (1 GKP, 2 DEF, 3 MID, 4 FWD);
  - `event` = gameweek;
  - `entry` = a manager's team;
  - prices are in tenths of a million (`now_cost` 105 = £10.5m).
- **Gameweek flags** on `bootstrap-static` `events[]`:
  - `is_previous`, `is_current` (deadline passed, matches may still be playing), `is_next` (the next deadline);
  - `finished` (all matches played);
  - `data_checked` (points finalised; only then is the live data final).
- **Fixture flags:** `finished_provisional` (played, bonus not final), `finished`, `team_h_difficulty` and `team_a_difficulty` (FPL's 1–5 FDR).

> [!CAUTION]
> For "the gameweek I am planning for", always use `is_next`. `is_current` is the gameweek whose deadline has already passed. `pipelines/run_optimiser_week.py` gets this wrong (KI-36).

## 6.2 Endpoints used

| Endpoint | Returns | Used by |
|---|---|---|
| `bootstrap-static/` | All players (`elements`, including `ep_next`, `form`, `now_cost`, `status`, `chance_of_playing_next_round`), `teams`, `events`, `element_types` | `stats/fpl_data`, `gather/api_interact`, `fixture_interact`, `my_team`, `overall_player_data_25_26`, `optimiser/run_transfer_optimiser`, `run_dual_optimiser`, `run_consensus_optimiser`, `backtest/data`, `pipelines/run_optimiser_week`, statistics and `get_data` notebooks |
| `fixtures/` and `fixtures?event=N` | Every fixture, or one gameweek's: kickoff, teams, scores, difficulty, `stats` | `stats/fpl_data`, `gather/fixture_interact`, `fill_text_folder` (publish window), `run_dual_optimiser`, statistics and `get_data` notebooks |
| `event/N/live/` | For every player in gameweek N: `stats` (totals) and `explain` (per fixture: minutes, points breakdown) | `stats/fpl_data.live`, `backtest/data.load_final_points` |
| `element-summary/<id>/` | One player's per-match history this season, upcoming fixtures, `history_past` | Statistics notebook (cell 8), `get_data` notebook |
| `entry/<team>/history/` | A manager's gameweek history (points, bank, `event_transfers`), chips used | `gather/my_team` |
| `entry/<team>/transfers/` | Every transfer, with `element_in_cost` and time | `gather/my_team` |
| `entry/<team>/event/N/picks/` | The manager's 15 picks for a **completed** gameweek | `gather/my_team`, statistics notebook |

> [!NOTE]
> There is no shared HTTP client. About ten modules each define their own `FPL_API`, `BASE_URL` or `FPL_BOOTSTRAP_URL` constant and fetch helpers (KI-06). Timeouts:
> - 30 s: `stats/fpl_data`, `my_team`, `backtest/data`, `run_transfer_optimiser`, `run_consensus_optimiser`;
> - **none** (can hang indefinitely): `api_interact`, `fixture_interact`, `overall_player_data_25_26`, `run_dual_optimiser`, `pipelines/run_optimiser_week`.
>
> No FPL API call is retried, except in the `get_data` notebook, which retries forever (KI-10).

## 6.3 `stats/fpl_data.py`, the dashboard loader

The cleanest API module. Use it for new work.

| Function | Does |
|---|---|
| `get(endpoint)` | GET with a 30 s timeout and `raise_for_status()` |
| `live(gw, data_checked)` | Returns `event/gw/live/`. If the gameweek is `data_checked`, it is read from or written to `gwN/data/gw_N_live.json`; unfinalised gameweeks are always fetched fresh. |
| `is_played(fixture)` | `finished` or `finished_provisional` |
| `load_player_matches(bootstrap, fixtures)` | One row per player per played fixture, from `explain`: minutes and xG. In a double gameweek, xG is split between the fixtures by minutes share. Players listed with 0 minutes are kept, so an injury counts as a short match. `team` is `None` if the player has since changed club; those rows are left out of team xG. |
| `load_all()` | `{bootstrap, fixtures, player_matches}`. The first call fetches live data for every played gameweek (cached afterwards). |

## 6.4 Season tables: `api_interact.py` and `fixture_interact.py`

**Intended:** keep a season-long history in `data/<season>/season_data/`. `player_data_26_27.csv` gets one block of rows per round, and `fixture_data_26_27.csv` the same.

**How it works:**
- With no argument:
  - first run → saves **round 0** (pre-season);
  - later runs → find the last saved round, and if the next gameweek has `finished`, append it.
- With an argument `N`, `force_gw=N` is set. If gameweek N isn't finished, it prints a message and returns. Otherwise it saves today's snapshot labelled round N.
- `fixture_interact`: round 0 holds every unstarted fixture; later rounds append that gameweek's finished fixtures. Fixture ids therefore appear twice.

> [!CAUTION]
> **A "round N" row is a snapshot of `bootstrap-static` taken whenever the script runs.** It is not gameweek N's stats:
> - totals are cumulative;
> - `form` is the current value;
> - `ep_next` is FPL's projection for the gameweek after the latest deadline.
>
> Running it late, or with `force_gw`, gives a mislabelled snapshot (KI-02). It hasn't been run since pre-season: both files hold **only round 0** (KI-01).
>
> The season string `"2026-27"` and the `_26_27` file names are hard-coded rather than taken from `paths.SEASON` (KI-07).

## 6.5 `gather/my_team.py`, the live squad

`fetch_my_squad(team_id)` returns a `SquadState` (from `optimiser/squad_state.py`): 15 `player_ids` (11 starters then 4 bench, in pick order), `gameweek` (= `is_next`), `bank`, `free_transfers` and `selling_prices`. It is used by `run_transfer_optimiser` and by the dashboard to star "my" players.

| Rule | Implementation |
|---|---|
| Free transfers | `free_transfers(history)`: 1 after the first gameweek. Then, for each gameweek: subtract `event_transfers` (floored at 0; Wildcard and Free Hit weeks are skipped), then add 1, capped at `MAX_FREE_TRANSFERS = 5`. |
| Selling price | `selling_price(purchase, now)`: FPL keeps half of any rise, rounded down to £0.1m, and all of any fall |
| Purchase price | The latest transfer-in cost, ignoring Free Hit weeks. Players held since GW1 cost `now_cost − cost_change_start`. |
| Free Hit revert | If the last finished gameweek used Free Hit, the squad is read from the gameweek before it |

**Limitations:**
- Only completed gameweeks are public. Transfers already made for the upcoming deadline, and a chip activated for it, are invisible. Use `--free-transfers` / `--bank` on the optimiser to override.
- After GW38 there is no `is_next`, and `fetch_my_squad` raises `StopIteration`.
- `DEFAULT_TEAM_ID` is the original owner's entry (KI-08).

## 6.6 YouTube transcripts: `gather/fetch_transcript.py`

1. A human writes video URLs, one per line (`#` comments allowed), into `data/<season>/gameweeks/gwN/transcripts/transcript_urls.txt`.
2. `python -m fpl_hq.gather.fetch_transcript --gameweek N --method text_file`:
   - de-duplicates by video id and skips ids whose `<id>.txt` already exists;
   - prefers manually created captions over auto-generated ones, in `--languages` order (default `en`);
   - sleeps a **random 30–90 s between videos**;
   - stops immediately on `IpBlocked` / `RequestBlocked`.
3. Output: `<video_id>.txt`, made of paragraphs of about 15 s, each `[mm:ss] text`. Segmentation ([Ch. 7](07_consensus_nlp_pipeline.md)) depends on this format.

Single-video mode: `python -m fpl_hq.gather.fetch_transcript <url_or_id> [--gameweek N | --out FILE] [--name STEM]`. With no destination it prints to stdout.

> [!CAUTION]
> YouTube blocks IPs that fetch too fast, and cloud IPs are often blocked outright. Keep the delay. If you are blocked, wait or change network; the URL list resumes where it stopped.

There is no automated YouTube discovery. Channels are chosen by hand each week ([Ch. 16 §16.4](16_known_issues_and_roadmap.md)).

## 6.7 Articles: discover, fill, fetch

| Module | Role |
|---|---|
| `discover_text.py` | **Search.** Subcommands: `rss` (given feeds), `hybrid` (the curated catalog in `data/reference/text_sources.json`: RSS, sitemaps, link scraping from `page_urls`, filtered by `allowed_url_prefixes`), `reddit` (Reddit search). Ranking: gameweek mentioned, then recency, then RSS over sitemap, capped at 4 results per source. Blocks URLs containing `ucl` and category, tag and author pages. Prints JSON. |
| `fill_text_folder.py` | **Search and save.** Works out the publish window from the fixtures endpoint: from the previous gameweek's last kickoff minus 1 day, to this gameweek's first kickoff. Runs a hybrid search inside it and saves the top `--limit` as `gwN/text/<prefix>_NN.txt` through `fetch_text`. A re-run **overwrites** `batch_01…`, possibly with different articles (KI-09). |
| `fetch_text.py` | **Fetch.** Modes: `url`, `reddit` (thread plus comments), `rss-item` (entry `--index` of a feed matching `--match`), `--method text_file` (every URL in `gwN/text/text_urls.txt`). Extraction uses trafilatura (`include_comments=True`). `--min-year` rejects old articles. Each save is recorded in `gwN/data/gw_N_source_manifest.json`. |

**Reddit:** both modules use OAuth client-credentials from `REDDIT_CLIENT_ID`/`SECRET`. Without them, `fetch_text` falls back to the public `.json` endpoints, but `discover_text reddit` exits with an error. The session setup, user agent and gameweek regex are duplicated between `discover_text` and `fetch_text` (KI-06). The user agent is a placeholder (`fpl-agent/1.0 (+https://github.com/)`).

**Adding a website:** append an object to `text_sources.json` → `websites` with `id`, `name`, `base_url`, `rss_url` (or `null`), `sitemap_urls`, `allowed_url_prefixes` and `max_metadata_fetches`, plus `page_urls` if needed. Test with `python -m fpl_hq.gather.discover_text hybrid --query fpl --gameweek N`.

## 6.8 Statistics snapshot (notebook)

`notebooks/pipeline/statistics_processor.ipynb` is a gathering step too. It builds the pre-deadline player snapshot that the consensus pipeline and the report need. See [Ch. 8 §8.4](08_statistics.md) and [Ch. 13](13_notebooks.md).

## 6.9 Historical data

| Data | Source | How it got here | Re-creating it |
|---|---|---|---|
| `data/history/vaastav/<season>/` | The community vaastav "Fantasy-Premier-League" GitHub repository (one folder per season) | Copied by hand from the predecessor project. There is no download script in the package. | Download the season folders from the vaastav repository into `data/history/vaastav/<season>/` with the same file names. `Transfer_Squad_Selection.ipynb` shows the raw-file URL pattern. |
| `data/history/fpl_api/`, `history_past.csv` | The FPL API at the end of a season | `notebooks/research/get_data.ipynb` (hard-coded to 2025-26, old paths) | **Only possible before the season rolls over.** See the end-of-season procedure in [Ch. 14 §14.5](14_operating_procedures.md). |

> [!WARNING]
> Archive the current season from the FPL API **before** the next season starts (late July). Afterwards the API serves the new season and the old data is gone (KI-10).
