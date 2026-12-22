# Game state and attacking intensity: v2 code and results (Premier League 2015/16)

Data: StatsBomb open data via https://github.com/hudl/open-data (event data only). Credit StatsBomb if you publish.
Full method write-up: the "Game state and attacking intensity: methods report v2" doc.

## Folder layout

```
code/
  game_state_analysis.py      main script, v2 (all fixes); commands: check, cells, models, compare, beforeafter, team
  sensitivity_checks.py       in-play cap 5/10/20 s and goal-window variants      -> results/sensitivity.csv
  timing_details.py           clock, half lengths, goal windows, in-play gaps      -> results/timing_summary.csv, restarts_per_match.csv
  strength_effects.py         opponent-strength coefficients, with vs without control (league), exposure by group
                                                                                   -> results/opponent_strength_effects.csv
  per_team_models.py          same model fitted separately for each of the 20 teams -> results/per_team_Premier_League_table.csv
  strength_team_examples.py   Man City / Stoke / Bournemouth with vs without strength, and the Arsenal 2-1 Man City cells
                                                                                   -> results/strength_team_examples.csv, single_match_example_cells.csv
original/
  game_state_analysis_original.py   the draft (pilot) script, unchanged
  run_original_on_local_cache.py    runs the original on the same cached data (reproduces the pilot numbers exactly)
  pilot_rerun_output.txt            its output
results/                      every CSV and printed output (see below)
CHANGES.diff                  line-by-line diff, original -> v2
```

## How to run

```
pip install pandas numpy statsmodels
cd <a working folder>                # cache/ and results/ are created here
python code/game_state_analysis.py cells   --league "Premier League"     # downloads 380 matches once (~105 MB gz cache)
python code/game_state_analysis.py models  --league "Premier League"                    # strength = league points (primary)
python code/game_state_analysis.py models  --league "Premier League" --strength loo     # leave-one-match-out points
python code/game_state_analysis.py models  --league "Premier League" --strength none    # no strength at all
python code/game_state_analysis.py compare --league "Premier League" [--strength ...]   # pilot vs v2 table
python code/sensitivity_checks.py          # and the other helper scripts, after `cells` has run
```

Options for cells/models/compare: `--gap-before`, `--gap-after` (seconds around goals, default 120), `--rebuild`.

## Results files

| File | What it holds |
|---|---|
| cells_Premier_League_v2.csv | the analysis dataset: 5,726 cells (team x match x band x state) with every count, exposure and strength column |
| league_table_2015_16.csv | final table, points, rank (strength source) |
| models_Premier_League_table.csv | every effect: family (primary/secondary/bridge) x group x metric x state; coef, SE, p, Holm, % effect, CI |
| models_Premier_League_loo.csv / _none.csv | same with leave-one-out points / without strength |
| interaction_Premier_League_table.csv / _loo.csv | state x strength interaction per metric |
| compare_Premier_League_*.md | pilot vs v2 comparison table |
| with_vs_without_strength.md | league effects with and without strength, side by side |
| opponent_strength_effects.csv | effect of +10 opponent points per metric, and state effects with/without control |
| per_team_Premier_League_table.csv | single-team models, all 20 teams |
| strength_team_examples.csv | City / Stoke / Bournemouth with vs without strength |
| single_match_example_cells.csv | Man City's cells in Arsenal 2-1 Man City (21 Dec 2015) |
| sensitivity.csv | cap and goal-window robustness |
| timing_summary.csv, restarts_per_match.csv | clock and in-play time details |
| models_output_*.txt | full printed output incl. group tables, interaction, dose-response |

## Changes from the original (summary; full diff in CHANGES.diff)

| # | Change |
|---|---|
| Data | BASE switched to hudl/open-data; event files cached gzipped, processed one match at a time |
| 1 | Attacking metrics per own possession (and per own in-play minute); fouls and pressing per opponent possession; possession share added |
| 3 | One elapsed clock (period timestamp + first-half length) in every command; no 2,699 s clamp |
| 4 | Entries = completed passes + carries; open play vs set pieces (From Corner / From Free Kick) split |
| 5 | Shots and xG open-play, non-penalty |
| 6 | 1/PPDA (tackles, interceptions, fouls, Dribbled Past at x >= 48 per opponent non-restart pass at their x < 72) and attacking-third pressures per opponent possession |
| 7 | Field tilt (pass attempts from x >= 80, no corner/FK/KO/GK) and mean x of defensive actions (+ tackles) |
| 8 | 120 s before and after each goal dropped; in-play time from event gaps (restart gaps dead, others capped at 10 s) |
| Strength | End-of-season league points; groups by rank 1-6 / 7-14 / 15-20; z across teams; --strength loo and none |
| Output | results CSVs, compare command, bridge metrics (pilot definitions on the v2 clock) |

All definitions above were confirmed by the user on 2026-12-22.
