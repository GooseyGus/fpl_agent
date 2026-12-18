# 7 · Consensus NLP Pipeline

> **Read this when:** running or changing anything in `fpl_hq/consensus/`, editing a prompt, changing the model, or editing name aliases. **Read §7.3 before any change.**
> **Last verified:** 2026-12-18 · `b30795e`. Last pipeline run: GW7 (2026-10-15).

## 7.1 Purpose

The pipeline turns expert opinion into numbers. Each source (a YouTube video or an article) produces player **stances** on a 1–5 scale, with supporting quotes. The report ([Ch. 9](09_reports.md)) averages these into a consensus per player. Transcripts can also produce **head-to-head comparisons** ("A over B"), which are fitted into a Bradley–Terry ranking.

## 7.2 Pipeline map

```
TRANSCRIPTS  (orchestrated by notebooks/pipeline/transcripts_processor.ipynb, except stage 5)
 gwN/transcripts/<id>.txt
   │ 1_segmentation       sections labelled FPL / NON_FPL → "[SECTION: topic | start-end]" text
   │ 2_name_resolution    spoken names → canonical FPL names     → gw_N_name_corrections.json
   │ 3_selection_filter   drop previous-gameweek review           → gw_N_transcript_selection.json
   │ 4_extraction         stances 1–5 + quotes                    → gw_N_transcript_extractions.json
   └ 5_comparisons (CLI)  "A better/equal B" pairs                → gw_N_transcript_comparisons.json
                            └→ bradley_terry.fit_gameweek (used only by backtest/run_backtest.py)

TEXT  (orchestrated by notebooks/pipeline/text_processor.ipynb)
 gwN/text/*.txt
   │ 1_filter_text        segments grouped into FPL / NON_FPL sections
   │ 2_selection_filter   drop retrospective sections (older policy)
   └ 3_extract_text       stances 1–5 + quotes, names as written  → gw_N_text_extractions.json
```

The transcripts notebook needs `gw_N_aggregated_player_form.json` (the roster) and `data/reference/element_lookup.json`. The text notebook reads neither. Run the statistics notebook first ([Ch. 14 §14.2](14_operating_procedures.md)).

## 7.3 LLM configuration, caching and cost (read first)

- **Client:** OpenAI `chat.completions`. The response format is a strict `json_schema` for both selection filters, both extraction stages and comparisons, and `json_object` for segmentation, name resolution and the text filter.
- **Model:** `fpl_hq/consensus/llm.py`
  - `MODEL = "gpt-6-luna"`.
  - `DETERMINISTIC = {"reasoning_effort": "none", "temperature": 0}`: GPT-6 accepts temperature 0 only with reasoning off.
  - The file notes that the previous model, `gpt-4.1-mini`, shuts down on 2027-01-14.
- **Cache:** every stage has its own copy of `_cache_key` / `_read_cache` / `_write_cache` (KI-22).
  - The key is `sha256("\n".join(parts))[:24]`. Parts are the stage name, prompt version, model and inputs ([Ch. 5 §5.8](05_data_layout.md) lists them per stage).
  - Entries are stored as `<cache_dir>/<key>.json`. A cache hit costs nothing.

**What forces a paid re-run:**

| Change | Effect |
|---|---|
| Bump a `*_PROMPT_VERSION` | That stage re-runs for every source it touches, and so does every later stage wherever its output changes. Each key includes the previous stage's output ([Ch. 5 §5.8](05_data_layout.md)). |
| Change `MODEL` | **Every** stage re-runs |
| Change any input text (new transcript, edited article, different `segment_words`) | That source re-runs through every stage. In the text track, its whole extraction batch of up to 4 sources re-runs. |
| Edit `data/reference/name_aliases.json` | All name-resolution entries miss, for every gameweek you re-run. Transcript extraction then misses too wherever the new corrections differ at all, even in the model's wording of a reason (KI-12). |
| Add or remove one article in the text track | Every extraction batch after it moves, so those batches miss (KI-20) |
| `--refresh` (`1_filter_text` CLI, `select_text_sources(refresh=True)`) | Recomputes even when cached |

> [!WARNING]
> **The cache key does not include the prompt text.** If you edit a prompt and forget to bump its version, the old cached answers are reused silently and your change appears to do nothing. Always bump the version in the same edit.
>
> | Stage | Constant | Current |
> |---|---|---|
> | `transcripts/1_segmentation.py` | `PROMPT_VERSION` | v18 |
> | `transcripts/2_name_resolution.py` | `NAME_CORRECTION_PROMPT_VERSION` / `NAME_CORRECTION_RESOLUTION_VERSION` | v18 / v6 |
> | `transcripts/3_selection_filter.py` | `FILTER_PROMPT_VERSION` | v2 |
> | `transcripts/4_extraction.py` | `EXTRACTION_PROMPT_VERSION` | v4 |
> | `transcripts/5_comparisons.py` | `COMPARISON_PROMPT_VERSION` | v2 |
> | `text/1_filter_text.py` | `PROMPT_VERSION` | v3 |
> | `text/2_selection_filter.py` | `FILTER_PROMPT_VERSION` | v1 |
> | `text/3_extract_text.py` | `EXTRACTION_PROMPT_VERSION` | v4 |

> [!WARNING]
> Never delete cache folders to "force" a re-run. The README suggests it, but that conflicts with `CLAUDE.md` (KI-48). Bump the version instead. Old entries stay on disk (KI-21), which is harmless.

There is **no cost or token logging**. Name resolution is probably the most token-heavy stage, because each 20,000-character chunk sends the full alias map and roster (KI-14).

## 7.4 Transcript stages

Stages 1–4 are functions called by the notebook, which passes in an OpenAI client and the cache folders. Load them with `importlib.import_module("fpl_hq.consensus.transcripts.1_segmentation")` and so on.

**Stage 1: segmentation** (`1_segmentation.py`)
- Splits the transcript into `[mm:ss]` paragraphs. **Transcripts longer than `TRANSCRIPT_CHAR_LIMIT = 80_000` characters are silently truncated** (KI-17).
- The LLM labels index ranges `FPL_CONTENT` or `NON_FPL_CONTENT`, with a topic. Gaps are filled as FPL "Unclassified".
- Sections longer than `MAX_SECTION_PARAGRAPHS = 26` (about 8 minutes) are split.
- `build_analysis_text()` keeps the FPL sections as `[SECTION: topic | start-end]` blocks.
- The notebook runs 2 workers, with a 90 s timeout and 5 retries (`SEGMENTATION_*` constants).

**Stage 2: name resolution** (`2_name_resolution.py`). See §7.5.

**Stage 3: selection filter** (`3_selection_filter.py`, strict schema)
- Keeps forward-looking advice for the target gameweek. Drops reviews of the previous gameweek.
- Sections the model omits are kept by default.
- Writes `gw_N_transcript_selection.json`.

**Stage 4: extraction** (`4_extraction.py`)
- Produces records of `{player_name, stance, sentiment, confidence, supporting_quote, source}`. The prompt asks for one per player per transcript, but the code doesn't enforce it: GW4 has 22 duplicate source/player pairs, GW5 20 and GW7 7. The report averages each source's records into one stance, so duplicates add no votes ([Ch. 9 §9.4](09_reports.md)).
- Rules:
  - stance answers "should a manager bring this player in **now**?" (§7.7);
  - past performance alone gives no record;
  - conditional advice is capped at 4.
- **Recommendations for players that stage 2 didn't resolve are dropped silently** (KI-18).
- Writes `gw_N_transcript_extractions.json`.

**Stage 5: comparisons** (`5_comparisons.py`, a CLI)
- Command: `python -m fpl_hq.consensus.transcripts.5_comparisons --gameweek N [--model M]`.
- Reads the retained text from `gw_N_transcript_selection.json`, or the raw transcripts if that file is missing.
- The roster lines `Name (Team, POS)` come from the aggregated form.
- Output pairs: `relation` better|equal, `certainty` 1|2, `horizon` next_gameweek|longer.
- Validation:
  - the quote must appear in the text;
  - the two players must be different;
  - duplicates are removed;
  - names must match a roster name exactly (ignoring case, accents and punctuation) or an alias key exactly. There is deliberately no fuzzy matching.
- Caches the **raw** response, so normalisation can change at no cost. Runs 6 threads, with OpenAI `max_retries=5`.

## 7.5 Name resolution and aliases

Speech-to-text mangles names ("Sobbo-slay" for Szoboszlai), so stage 2 is a gated hybrid:

1. **Candidate generator (deterministic):** aliases, then exact match, compact tail, first and last name, unique last name, prefix, and `difflib` close matches (cutoffs from 0.72 to 0.88, depending on what is matched and how long the input is). It produces up to `NAME_CORRECTION_CANDIDATE_LIMIT = 5` candidates, with 1–5 confidence.
2. **LLM:** gets the text in chunks of `NAME_RESOLUTION_CHUNK_CHARS = 20_000`, together with the alias map and the player list. It returns mentions with a ranked candidate list.
3. **Gate:** candidates the model ranks join the list with the model's confidence, as long as they are exact roster names. The model's pick is accepted only if it is a deterministic candidate, has confidence ≥ `AUTO_RESOLVE_CONFIDENCE_THRESHOLD = 4`, and leads the next candidate by ≥ `AUTO_RESOLVE_MARGIN_THRESHOLD = 1`. Otherwise, including when the model says unresolved, the top-ranked candidate is resolved if it clears the same two thresholds, even one that only the model suggested. Anything else stays unresolved.
4. **Output:** `name_corrections_by_source`. Stage 4 uses the in-memory copy from the same notebook session. It is also saved as `gw_N_name_corrections.json`, which no code reads back. The review app reads `name_resolution_cache/` instead ([Ch. 12 §12.3](12_frontends.md)).

**Helpers reused downstream** (created by `build_name_resolution_helpers()`, which returns a `SimpleNamespace` of closures):
- `resolve_player_name`: alias → exact → unique last name → fuzzy last name (0.75) → fuzzy full name (0.78).
- `resolve_supported_player_id`: the above, plus alias hits in the quote.
- The report and `backtest/data.py` reach these through `reports/fpl_report_v2.load_name_resolution_helpers` (KI-29).

**`data/reference/name_aliases.json`:** `{ "<squashed lowercase alias>": "<canonical full name>" }`.
- Add entries by hand, or through `streamlit run apps/review_name_resolution.py -- --gameweek N` ([Ch. 12 §12.3](12_frontends.md)).
- The alias-file fingerprint is part of the name-resolution cache key. Every edit invalidates name-resolution caches for all past gameweeks, and usually their transcript-extraction caches too (KI-12). New gameweeks are unaffected because they have no cache yet.
- The roster is **not** in the key. A mid-season signing doesn't invalidate cached resolutions; bump `NAME_CORRECTION_RESOLUTION_VERSION` if needed.

## 7.6 Text stages

**Stage 1: filter** (`1_filter_text.py`, tab-indented)
- Splits the article into deterministic segments of about `segment_words` words. The LLM groups them into FPL / non-FPL sections, and the kept text is rebuilt.
- The notebook uses `segment_words=10`, so effectively one segment per paragraph. The CLI default is `180`. The two produce **different cache keys** (KI-19).
- The CLI (`--gameweek N [--source-dir] [--cache-dir] [--segment-words] [--max-workers 4] [--refresh]`) only prints and warms the cache.

**Stage 2: selection** (`2_selection_filter.py`, tab-indented, no CLI)
- Retrospective filter with the **older v1 policy**: it keeps retrospective results used to justify a decision, and keeps sections when unsure. The transcript filter (v2) is stricter (KI-16).

**Stage 3: extraction** (`3_extract_text.py`)
- Sends batches of `DEFAULT_BATCH_SIZE = 4` sources per call.
- Allows **several records per player per source**, one per distinct passage.
- Does **no name resolution**: `player_name` is kept as written, and the report resolves it with fuzzy matching.
- The docstring shows a CLI, but there is no `main()` (KI-19).
- Writes `gw_N_text_extractions.json`.

## 7.7 Stance scales

| Stance | Transcripts (`4_extraction`, v4) | Text (`3_extract_text`, v4) |
|---|---|---|
| 5 | Must-have or captain-level: bring in now | Emphatic must-buy |
| 4 | Recommended transfer target (conditional advice is capped here) | Positive, "definitely consider" |
| 3 | Neutral or hold | Neutral or hold |
| 2 | Don't buy | Negative |
| 1 | Sell or avoid | Strong avoid |

> [!CAUTION]
> The two scales are worded differently, and text allows several records per source while the transcript prompt asks for one. The report still averages them into one `combined_consensus` (KI-15). Treat the combined column as approximate. Align the prompts before relying on it.

## 7.8 Bradley–Terry ranking (`bradley_terry.py`)

- **Model:** Bradley–Terry with Davidson (1970) ties.
  - P(i beats j) = πᵢ / (πᵢ + πⱼ + ν√(πᵢπⱼ)).
  - P(tie) = ν√(πᵢπⱼ) / (same denominator).
- **Priors:** Gaussian on the log-strengths (`PRIOR_SD = 1`) and on the log of the draw parameter (`d`, where ν = eᵈ; `DRAW_PRIOR_SD = 10`). Fitted by Newton's method with backtracking.
- **Data:**
  - Comparisons are weighted by certainty: `{1: 0.5, 2: 1.0}`.
  - Each player's stance becomes a pseudo-match against a fixed `__neutral__` player: 5 = win (weight 1.0), 4 = win (0.5), 3 = draw (1.0), 2 = loss (0.5), 1 = loss (1.0).
  - Players compared but without a stance get an implicit 3.
- **Entry point:** `fit_gameweek(gw, stances, horizons)` loads `gw_N_transcript_comparisons.json`.
- **Used only** as the `bt` signal in `backtest/run_backtest.py`. Neither the report nor the optimisers use it (KI-23).

## 7.9 Changing the pipeline safely

| Task | Checklist |
|---|---|
| Edit a prompt | 1. Edit the template. 2. **Bump the version in the same commit.** 3. Re-run one gameweek and check the outputs. 4. Update §7.3 and the stage description here. |
| Change model | Edit `llm.py`. Expect every gameweek you re-run to be fully re-paid. Compare outputs on one gameweek first. No evaluation set exists (KI-49). |
| Re-run an old gameweek | Unchanged versions, model, inputs and aliases → free (cache hits). Anything changed → paid for the affected stages. |
| Add aliases | Hand-edit or use the review app. Commit `name_aliases.json`. |
| Add a stage | Number it, copy the cache-helper pattern (or better, extract a shared helper first), add a `*_PROMPT_VERSION`, write `gw_N_<name>.json` in `gw_data_dir(N)`, and document it here and in [Ch. 5](05_data_layout.md). |
| Move LLM code | Never put LLM calls outside `fpl_hq/consensus/` ([Ch. 1 §1.3](01_start_here.md)). |

Known issues in this area: KI-11 to KI-23 and KI-49 ([Ch. 16](16_known_issues_and_roadmap.md)).
