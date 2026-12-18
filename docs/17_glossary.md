# 17 · Glossary

> **Read this when:** a term is unfamiliar. Add new terms whenever you introduce them.
> **Last verified:** 2026-12-18.

## 17.1 FPL terms

| Term | Meaning |
|---|---|
| **Gameweek (GW)** | One round of Premier League fixtures. There are 38 per season. N in this manual is a gameweek number. |
| **Deadline** | Time by which transfers and lineups lock, 90 minutes before the gameweek's first kickoff |
| **DGW / BGW** | Double gameweek (a team plays twice) / blank gameweek (a team doesn't play) |
| **Squad** | 15 players: 2 GK, 5 DEF, 5 MID, 3 FWD, at most 3 per club, within £100m. 11 start, 4 sit on the bench. |
| **Free transfer (FT)** | One per gameweek, bankable up to 5 (`MAX_FREE_TRANSFERS`). Extra transfers cost a **hit** of −4 points each. |
| **Selling price** | What you get for a player: the purchase price plus half of any rise (rounded down to £0.1m), or the current price after a fall |
| **Bank** | Unspent money |
| **Captain / vice** | The captain scores double; the vice-captain takes over if the captain doesn't play |
| **Chips** | Wildcard (unlimited free transfers, permanent), Free Hit (unlimited for one week; the squad reverts), Bench Boost (bench players score), Triple Captain (captain ×3) |
| **Auto-sub** | A bench player replaces a starter who didn't play |
| **Element / element_type** | API names for a player and a position (1 GKP, 2 DEF, 3 MID, 4 FWD) |
| **Entry** | API name for a manager's team. Its id is the "team ID". |
| **Event** | API name for a gameweek. Flags: `is_previous`, `is_current`, `is_next`, `finished`, `data_checked`. |
| **bootstrap-static** | The main API endpoint: every player, team and gameweek, as of *now* |
| **`ep_next` / `ep_this`** | FPL's own expected points for the next / current gameweek |
| **FDR** | Fixture Difficulty Rating, set by FPL, 1 (easy) to 5 (hard) |
| **xG / xA / xGI / xGC** | Expected goals / assists / goal involvements (xG + xA) / goals conceded |
| **Bonus / BPS** | Bonus points (3, 2, 1) awarded from the Bonus Points System score |
| **`finished_provisional`** | Match over, but bonus points not yet final |
| **`data_checked`** | Gameweek points finalised. Only then is live data cached. |
| **`now_cost`, `cost_change_start`** | Current price and change since the season started, in tenths of £1m |
| **`chance_of_playing_next_round`, `status`** | Availability: status `a` available, `d` doubtful, `i` injured, `s` suspended, `u`/`n` unavailable |
| **Ownership** | `selected_by_percent`, the share of managers who own a player |
| **Net transfers** | Transfers in minus out this gameweek |

## 17.2 Repository terms

| Term | Meaning | Chapter |
|---|---|---|
| **Source** | One YouTube video or one article | 7 |
| **Mention** | One extracted recommendation record | 7 |
| **Stance** | A 1–5 score for "should a manager bring this player in now?" (3 = neutral/hold). The wording differs between transcripts and text (KI-15). | 7 §7.7 |
| **Extraction** | The LLM stage that produces stances with quotes | 7 |
| **Segmentation / filter** | Labelling text as FPL or non-FPL content | 7 |
| **Selection filter** | Dropping retrospective sections (previous-gameweek reviews) | 7 |
| **Name resolution / name corrections** | Mapping spoken or written names to canonical FPL names | 7 §7.5 |
| **Alias** | An entry in `name_aliases.json`: a squashed lowercase variant → the canonical full name | 7 §7.5 |
| **Prompt version** | `*_PROMPT_VERSION` constant. Bump it when a prompt changes (cache key). | 7 §7.3 |
| **Cache key** | First 24 hex characters of the SHA-256 of stage, version, model and inputs. The name of a cached JSON. | 5 §5.8 |
| **Comparison** | A head-to-head judgement, "A better/equal B", with certainty 1–2 and a horizon | 7 |
| **Bradley–Terry (BT)** | A model that turns pairwise comparisons into strengths. Davidson's variant handles ties. Stances act as matches against `__neutral__`. | 7 §7.8 |
| **Consensus score** | A source-level mean stance shrunk towards 3 with a 2-source prior: (Σ + 6)/(n + 2) | 9 §9.4 |
| **Combined consensus** | The consensus over transcript and text sources pooled | 9 |
| **Aggregated player form** | `gw_N_aggregated_player_form.json`, the pre-deadline player snapshot from the statistics notebook | 5 §5.6 |
| **Season tables** | `season_data/player_data_26_27.csv` and `fixture_data_26_27.csv` | 5 §5.4 |
| **Round 0 / round N** | Rows in the season tables. Round 0 is pre-season; "round N" is a snapshot taken whenever the script ran (KI-02). | 6 §6.4 |
| **Feasible player** | A player meeting the minutes rule (default 75+ minutes in each of the last 5 matches, one 60+ forgiven) | 8 §8.2 |
| **Short match** | A match below the minutes target that is still forgiven if it reaches the short-match floor | 8 §8.2 |
| **Fixture run** | A team's upcoming fixtures over a window, rated for ease | 8 §8.3 |
| **Ease (attacker / defender)** | How much the opponent concedes / how little it creates, relative to the league (1.00 = average) | 8 §8.3 |
| **Own rating** | A team's own attack (for) or defence (against) average | 8 §8.3 |
| **Combined view** | Own rating × ease, giving expected goals or clean-sheet chance (`cs = exp(−conceded)`) | 8 §8.3 |
| **Decay / home strength / venue weight / lookback** | Fixture-run tuners: how much nearer gameweeks count; how strongly home advantage applies; how much weight the opponent's home/away record gets; how many gameweeks rate the teams | 8 §8.3 |
| **Robustness** | Re-running the fixture run with the uncertain tuners sampled at random, to see how stable the ranks are | 8 §8.3 |
| **`gus_ep_next`** | Naive expected points = `total_points / 38`, a variant in `run_dual_optimiser` | 10 |
| **`opp` / `adv_opp`** | `gus_ep_next` × an FDR multiplier for the next fixture / the next five | 10 |
| **`SquadState`** | Dataclass for 15 player ids, bank, free transfers and selling prices | 10 §10.5 |
| **`min_gain` / `hit_cost`** | Transfer-model penalties per transfer / per paid transfer, in the score's units | 10 §10.3 |
| **Universe** | The set of players a backtest scores: `compared`, `mentioned`, `active` | 11 §11.2 |
| **Spearman ρ** | Rank correlation between a signal and the outcome (0 = none, 1 = perfect order) | 11 |
| **`top10_points` / `top5`** | Mean actual points of a signal's top 10 players / actual per-match outcome of the predictor's top 5 teams | 11 |
| **Hot players** | Players in the top N by recent form, in the hot-players backtest | 11 §11.4 |
| **Point-in-time** | Data as it was known before a decision. Required for honest backtests. | 11 §11.6 |
| **Look-ahead / leak** | Using information that wasn't available at decision time | 11, 13 |
| **vaastav** | The community GitHub archive of past FPL seasons, stored in `data/history/vaastav/` | 5 §5.3 |
| **Status words** | WORKING, PARTIAL, STALE, BROKEN, LEGACY, ORPHAN, EMPTY, PAUSED, AT RISK | 1 §1.6 |
| **KI-nn** | Known-issue ID | 16 |
