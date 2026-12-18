# 10 · Optimisers

> **Read this when:** changing squad or transfer optimisation, constraints, the objective, `SquadState`, or `pipelines/run_optimiser_week.py`.
> **Last verified:** 2026-12-18 · `b30795e`.

## 10.1 Overview

Every optimiser is a mixed-integer linear program in PuLP, solved by the bundled CBC solver (`PULP_CBC_CMD(msg=False)`). Mixed-integer linear means yes/no choices with a linear score and linear limits.

| Runner | Picks | Score maximised | Data | Status |
|---|---|---|---|---|
| `run_transfer_optimiser` | Transfers for your **live** squad | Sum of starters' **consensus stance** | Consensus CSV + live API | WORKING (KI-37) |
| `run_optimiser` | A 15-man squad (GW1) or transfers from a saved squad | Starters' `ep_next` | `season_data/player_data_26_27.csv` | STALE DATA (KI-01, KI-34) |
| `run_dual_optimiser` | Four squads, one per expected-points variant | `ep_next` and three variants | Same, plus live fixtures | STALE DATA (KI-35) |
| `run_consensus_optimiser` | A 15-man squad | Sum of consensus | Old-schema consensus CSV | BROKEN (KI-31) |
| `pipelines/run_optimiser_week.py` | Refreshes data, then runs `run_dual_optimiser` | — | — | BROKEN (KI-36) |

## 10.2 FPL rules encoded (`optimiser/constraints/`)

| Constraint | File | Rule |
|---|---|---|
| Budget | `budget_constraints.py` | Σ value ≤ cap (default 100.0). Prices in tenths are divided by `value_scale`. |
| Squad size | `team_size_constraints.py` | 15 selected, 11 starters |
| Club limit | `max_3_from_same_team.py` | ≤ 3 per club |
| Positions | `position_constraints.py` | Squad 2 GK / 5 DEF / 5 MID / 3 FWD. Starters: 1 GK, 3–5 DEF, 3–5 MID, 1–3 FWD. |
| Force bench | `force_bench.py` | Named players (by `web_name`) must be on the bench |
| GW1 bench quality | `gw1_bench_quality.py` | Minimum bench quality from last season × 0.85: GK ≥ 3.315 points per game and ≥ 85 points. Each outfield player ≥ 2.55 points per game and ≥ 68 points. Outfield average ≥ 3.655 points per game and ≥ 114 total (the comment says 114.75; `int()` makes it 114). |

**Objective** (`objective_function.build_starter_xp_objective`): maximise Σ starters' `ep_next` (or `xP`).
- **Bench players are worth 0.**
- **There is no captain variable.** The captain is chosen after solving (§10.4).

`transfer_optimizer.py` re-implements formation, budget and club limits internally, rather than reusing `constraints/`.

## 10.3 The transfer model (`transfer_optimizer.build_transfer_model`)

**Signature:** `build_transfer_model(pool, current_squad: SquadState, budget_cap=None, free_transfers=1, ep_column="ep_next", min_gain=0.0, hit_cost=4.0)`. It returns the solved pool, or `None` if the problem is infeasible.

**Variables:** 12 binary state variables per player:
- `transfer_in_{starting|bench}_{free|paid}`;
- `transfer_out_{starting|bench}_{free|paid}`;
- `stay_starting`, `stay_bench`, `bench_to_starting`, `starting_to_bench`.

**Objective:**
```
maximise  Σ score_i × (in_starting_free + in_starting_paid + stay_starting + bench_to_starting)
        − min_gain × (#free transfers in)
        − (min_gain + hit_cost) × (#paid transfers in)
```

**Constraints:**
- Each player is in at most one state. A player who is neither owned nor bought has none.
- Only current starters can stay starting, move to the bench, or be sold from the XI. The same applies to bench players.
- Owned players can't be re-bought.
- Transfers in = transfers out, for free and paid separately (starting and bench pooled).
- Free transfers in ≤ `free_transfers`.
- Formation, budget and club limits as in §10.2.

**Budget:** owned players are valued at their **selling price** (`SquadState.selling_prices`). If no cap is given, the budget is bank + the squad's selling value, which is exactly what FPL allows.

**Limitations:**
- **Single gameweek (myopic).** There is no planning horizon and no value for banking a free transfer.
- There are no chips, and the bench is worth 0.
- `min_gain` and `hit_cost` are in the units of the score column. A −4 hit is 4 points when the score is `ep_next`, but 1.0 by default in `run_transfer_optimiser`, where the score is a stance (KI-37).

## 10.4 Runners

### `run_transfer_optimiser.py`, the current weekly tool

```
python -m fpl_hq.optimiser.run_transfer_optimiser --gameweek N [--team-id ID] [--free-transfers K] [--bank B] [--min-gain 0.5] [--hit-cost 1.0]
```
1. Gets the live squad, bank, free transfers and selling prices with `gather.my_team.fetch_my_squad` ([Ch. 6 §6.5](06_fpl_api_and_data_gathering.md)). `--free-transfers` and `--bank` override them, which is useful when transfers were already made for this deadline.
2. Builds the pool from `bootstrap-static`.
3. **Score** = `combined_consensus` from `reports/gw_N/gw_N_consensus.csv`. Players nobody mentioned get `NEUTRAL_STANCE = 3.0`. Players with `chance_of_playing_next_round` < 50 get 0.
4. Solves the model, plus a 0-transfer baseline for comparison.
5. Captain and vice-captain are the two highest scores in the XI.
6. Writes `optimiser/transfer_plan_gwN.txt` (example: `transfer_plan_gw7.txt` recommended no transfers with 5 free transfers).

> [!CAUTION]
> The score is "how positive the experts are", not expected points. Fixtures, minutes, price value, and players nobody discussed (all 3.0) are invisible to it (KI-37). Read the plan alongside the dashboard.

### `run_optimiser.py`

```
python -m fpl_hq.optimiser.run_optimiser --gameweek N [--budget-cap 100] [--season 2025-26] [--prev-squad squad_gw{N-1}.json] [--no-open-report]
```
- **Pool:** rows of `player_data_26_27.csv` with `round == N`. GW1 uses round 0.
- **If round N is missing, it falls back to round 0 (pre-season `ep_next`) with only a printed message.** Because the table holds only round 0, every in-season run uses pre-season projections (KI-01). After that it falls back to the legacy vaastav loader (`prepare_data.py`).
- **Off-by-one:** a "round N" snapshot carries `ep_next` for gameweek N+1 (KI-02).
- **GW1:** full squad selection with the `constraints/` set. **GW > 1:** the transfer model from `--prev-squad`.
- Captain: for GW1, and in the fallback, it is the **first starter in row order**, which is arbitrary. The GW > 1 transfer model sets no captain at all.
- It saves `squad_gwN.json` with `bank = 0.0` and `free_transfers = 1`, always. Chaining weeks therefore carries the wrong state.
- The fallback `_simple_squad_selection` marks all 15 players as starters.
- `--ep-column` and `--use-enriched` are parsed but **unused**. The `--season` help mentions the old `data/vaastav_data` (KI-34).
- Writes `optimiser/optimal_team_gwN.txt` and `squad_gwN.json`, and opens the report with macOS `open` unless `--no-open-report` is given.

### `run_dual_optimiser.py` (actually four variants)

`python -m fpl_hq.optimiser.run_dual_optimiser --gameweek N [--prev-squad F] [--budget-cap 100] [--bench-gk-min-ppg …]`

| Variant | Score | Output |
|---|---|---|
| `api` | FPL `ep_next` | `squad_gwN_api.json` |
| `gus` | `gus_ep_next = total_points / 38` (pre-season: last season's points; in season: season-to-date ÷ 38) | `squad_gwN_gus.json` |
| `opp` | `gus` × next-fixture FDR multiplier (FDR 5 → 0.8 … FDR 1 → 1.2) | `squad_gwN_opp.json` |
| `adv_opp` | `gus` × next-5 FDR, weighted 50/25/15/7/3 → 0.8–1.0. A neutral run gives 0.9; the code comment wrongly says 0.8–1.2 (KI-35). | `squad_gwN_adv_opp.json` |

It also writes team reports, a four-way comparison and a fixture reference.
- The loaders are copied from `run_optimiser`, with the same stale-data fallback.
- `opp_adj_ep_next` is computed but never optimised, and `_write_triple_comparison` is dead code.
- The two `requests.get` calls have no timeout (KI-35).

### `run_consensus_optimiser.py`

- Picks 15 players that maximise total consensus, within budget, club and position limits, with no starter/bench split.
- Requires a `Consensus` column, which only the old GW4 CSV has. Its default input is hard-coded to `reports/gw_4/gw_4_consensus.csv`.
- Writes `optimiser/consensus_squad.csv`. Broken for every current report (KI-31).

### `pipelines/run_optimiser_week.py`

`python pipelines/run_optimiser_week.py [N]`
1. With no N, `get_next_gameweek()` returns the **`is_current`** gameweek (deadline passed) before falling back to the next unfinished one. It should use `is_next`.
2. Calls `api_interact` and `fixture_interact` with `force_gw=N`, which saves today's snapshot as round N if gameweek N is finished (KI-02).
3. Runs `python -m fpl_hq.optimiser.run_dual_optimiser --gameweek N --prev-squad optimiser/squad_gw{N-1}_api.json` as a subprocess. It inherits the caller's working directory, so start the pipeline from the repo root ([Ch. 3 §3.3](03_setup_and_environment.md)).
4. It needs a chain of `squad_gw*_api.json` files from earlier weeks. None exist (KI-36).

## 10.5 `SquadState` (`optimiser/squad_state.py`)

A plain class with fields:
- `player_ids` (15: 11 starters then 4 bench);
- `gameweek`, `bank` (£m), `free_transfers`;
- `selling_prices` (`{id: £m}`).

It is saved and loaded as JSON. Built live by `gather/my_team.fetch_my_squad`, or from a saved `squad_gw*.json`. (This import from `gather` into `optimiser` is a layering inversion; KI-38.)

## 10.6 What the optimisers do not model

These are FPL decisions with no support in the code (KI-33; [Ch. 16 §16.4](16_known_issues_and_roadmap.md)):
1. **Captaincy.** Worth double points, but chosen after solving, by row order or top score.
2. **Multiple gameweeks.** No horizon, so no planning of transfers around fixture swings, and no value for banking a transfer.
3. **Chips.** Wildcard, Free Hit, Bench Boost and Triple Captain have no strategy logic.
4. **Bench value and auto-substitution.** The bench is worth 0.
5. **Price changes and team value.**
6. **A points projection that combines minutes, fixtures and form.** The scores are either FPL's `ep_next`, a naive `total_points/38`, or consensus stances.
