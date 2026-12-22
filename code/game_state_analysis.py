#!/usr/bin/env python3
"""
game_state_analysis.py  (v2, metric rebuild)
============================================
Game state and attacking intensity in football, using StatsBomb open data
(hosted at github.com/hudl/open-data).

Commands
  check        Data checks: league coverage, event files load, goals derived from
               events match final scores, xG coverage.
  cells        Build team x match x 15-minute-band x game-state "cells" with
               clock exposure, in-play exposure, possessions and metric counts.
  models       Within-team WLS of each metric on game state (team fixed effects,
               match-clustered errors, Holm correction), by strength group, plus a
               state x strength interaction and a one-goal vs two-goal model.
               Writes results/models_<league>_<strength>.csv.
  compare      Before/after table: pilot effects vs the v2 metrics.
  beforeafter  Before/after-a-goal design with a matched placebo baseline.
  team         Single-team season example (e.g. Chelsea).

Install:   pip install pandas numpy statsmodels
Examples:  python game_state_analysis.py cells  --league "Premier League"
           python game_state_analysis.py models --league "Premier League"
           python game_state_analysis.py models --league "Premier League" --strength loo
           python game_state_analysis.py compare --league "Premier League"

Data: StatsBomb open data. If you publish anything, credit StatsBomb as the data
source, as the repository asks. Event data only: there are no 360 freeze frames
for the 2015/16 leagues.

What changed from the pilot (v1)
--------------------------------
Fix 1  Possession normalisation. Attacking metrics per OWN possession (StatsBomb
       possession ids) and, as a secondary version, per own in-play minute.
       Fouls and pressing per OPPONENT possession. Own possession share (of
       in-play time) is a new outcome.
Fix 3  One elapsed clock: t = time within period (from the event timestamp)
       + length of the first half if period 2. First-half stoppage time is no
       longer clamped to 2699 s. Used by every command.
Fix 4  Box and final-third entries: completed passes (no pass outcome) and
       carries only. Open play and set pieces are counted separately via
       play_pattern.
Fix 5  Shots and xG: open play, non-penalty.
Fix 6  Pressing: defensive actions per opponent pass in the opponent's own 60%
       (the inverse of PPDA), and pressures in the attacking third (x >= 80) per
       opponent possession. The x >= 60 share is kept only in the bridge table.
Fix 7  Territory: field tilt (own final-third passes / both teams'), and the mean
       x of defensive actions as a proxy for line height. Mean x of all events is
       dropped.
Fix 8  Cells drop the 2 minutes before and after every goal (the kick-off restart
       and the build-up that produced the goal). In-play time is estimated from
       gaps between events (see inplay_gaps).
Strength  End-of-season league table points (Premier League tie-breaks: points,
       goal difference, goals scored). Groups by table rank: 1-6 Big 6, 7-14
       Middle 8, 15-20 Small 6. --strength loo gives leave-one-match-out points
       as a robustness check.

Conventions
-----------
* StatsBomb pitch is 120 x 80; every team attacks toward x = 120, so a team's own
  x is comparable across teams. The opponent's own 60% (x < 72 in THEIR frame)
  is x >= 48 in ours.
* Only periods 1 and 2 are used.
* Everything is descriptive. Nothing here supports causal claims.
"""

import argparse
import bisect
import collections
import gzip
import json
import pickle
import random
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 0. CONFIGURATION
# ----------------------------------------------------------------------------
BASE = "https://raw.githubusercontent.com/hudl/open-data/master/data/"

# (competition_id, season_id) for the full 2015/16 leagues in the open data.
# The 2015/16 Bundesliga in the repo has only 34 matches, so it is left out.
LEAGUES = {
    "Premier League": (2, 27),
    "La Liga": (11, 27),
    "Serie A": (12, 27),
    "Ligue 1": (7, 27),
}

CACHE = Path("cache")
EVENT_CACHE = CACHE / "events"          # gzipped raw event files (~0.3 MB per match)
RESULTS = Path("results")
for _p in (CACHE, EVENT_CACHE, RESULTS):
    _p.mkdir(exist_ok=True)

# --- Fix 8: seconds dropped around each goal in the cells -------------------
GAP_BEFORE = 120
GAP_AFTER = 120

# --- In-play time (exposure) ------------------------------------------------
# JUDGMENT CALL: a gap between two consecutive on-ball events counts as in play,
# capped at INPLAY_CAP seconds, unless the second event is a restart (then the
# whole gap is dead time: ball out, foul, goal, injury, offside).
INPLAY_CAP = 10.0
RESTART_PASS = {"Throw-in", "Goal Kick", "Corner", "Free Kick", "Kick Off"}
RESTART_SHOT = {"Free Kick", "Penalty", "Corner", "Kick Off"}
NON_PLAY = {"Starting XI", "Half Start", "Half End", "Substitution", "Tactical Shift",
            "Player On", "Player Off", "Bad Behaviour", "Injury Stoppage",
            "Own Goal For", "Own Goal Against", "Camera On", "Camera off"}

# --- Open play vs set pieces (Fix 4, 5) -------------------------------------
# JUDGMENT CALL: play_pattern labels the whole possession. "From Throw In",
# "From Goal Kick", "From Keeper", "From Kick Off" possessions are treated as
# open play (throw-in possessions are ~25% of all events and mostly ordinary
# build-up). Only corner and free-kick possessions are set pieces.
SET_PIECE_PATTERNS = {"From Corner", "From Free Kick"}

# --- Pressing (Fix 6) -------------------------------------------------------
# JUDGMENT CALL: PPDA defensive actions = tackles (Duel/Tackle), interceptions,
# fouls committed and challenges lost (Dribbled Past), in the opponent's own 60%.
# Opponent passes exclude set-piece restarts (corner, free kick, goal kick,
# kick-off, throw-in).
PPDA_ZONE_X = 48            # our x >= 48  <=>  opponent's x < 72 (their own 60%)
PPDA_PASS_EXCLUDE = RESTART_PASS
ATT_THIRD_X = 80

# --- Line height (Fix 7) ----------------------------------------------------
# Pilot set plus tackles.
DEF_TYPES = {"Interception", "Block", "Clearance", "Ball Recovery"}
LINE_TYPES = DEF_TYPES | {"Tackle"}
# JUDGMENT CALL: field-tilt passes = pass attempts starting at x >= 80, excluding
# corner and free-kick deliveries (throw-ins kept).
TILT_EXCLUDE = {"Corner", "Free Kick", "Kick Off", "Goal Kick"}


# ----------------------------------------------------------------------------
# 1. DATA ACCESS
# ----------------------------------------------------------------------------
def get_json(url, retries=3, timeout=120):
    """Download and parse JSON with simple retries."""
    last = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(1)
    raise last


def load_matches(league):
    """Match list for a league's 2015/16 season (cached to disk)."""
    f = CACHE / f"matches_{league.replace(' ', '_')}.json"
    if f.exists():
        return json.load(open(f))
    cid, sid = LEAGUES[league]
    m = get_json(f"{BASE}matches/{cid}/{sid}.json")
    json.dump(m, open(f, "w"))
    return m


def load_events(match_id):
    """Raw events for one match. Cached gzipped on disk; one match in memory at a time."""
    f = EVENT_CACHE / f"{match_id}.json.gz"
    if f.exists():
        with gzip.open(f, "rt") as fh:
            return json.load(fh)
    ev = get_json(f"{BASE}events/{match_id}.json")
    tmp = f.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(ev, fh)
    tmp.rename(f)
    return ev


def stream_map(func, items, workers=4):
    """
    Apply `func` to each item in a thread pool and collect the results.
    `func` must return only a small summary: keeping every raw event file in
    memory at once exhausts memory.
    """
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(func, items):
            out.extend(res)
    return out


# ----------------------------------------------------------------------------
# 2. CLOCK AND GAME-STATE HELPERS
# ----------------------------------------------------------------------------
def ts_seconds(e):
    """Time within the period from the event timestamp 'HH:MM:SS.mmm'."""
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def match_events(match_id):
    """
    Fix 3: one elapsed clock for both halves.
      e['_tp'] = seconds within the period
      e['_t']  = elapsed seconds = _tp + (length of first half if period 2)
    First-half stoppage time therefore runs on past 2700 s and the second half
    starts where the first half ended, with no overlap and no clamping.
    Returns period 1-2 events sorted by elapsed time, and the first-half length.
    """
    ev = [e for e in load_events(match_id) if e["period"] <= 2]
    for e in ev:
        e["_tp"] = ts_seconds(e)
    p1_len = max(e["_tp"] for e in ev if e["period"] == 1)
    for e in ev:
        e["_t"] = e["_tp"] + (p1_len if e["period"] == 2 else 0.0)
    ev.sort(key=lambda e: (e["_t"], e["index"]))
    return ev, p1_len


def is_goal(e):
    """A goal is a Shot with outcome Goal, or an 'Own Goal For' event (credited to
    the team that benefits)."""
    ty = e["type"]["name"]
    return (ty == "Shot" and e["shot"]["outcome"]["name"] == "Goal") or ty == "Own Goal For"


def state_label(diff):
    if diff <= -2:
        return "trail2p"
    if diff == -1:
        return "trail1"
    if diff == 0:
        return "level"
    if diff == 1:
        return "lead1"
    return "lead2p"


def band_of(t, p1_len):
    """
    15-minute band 0..5 on the elapsed clock. Bands 0-2 are the first half
    (band 2 = 30:00 to half-time, incl. stoppage), bands 3-5 the second half
    (band 5 = 75:00 to full time, incl. stoppage).
    """
    if t < p1_len:
        return min(int(t // 900), 2)
    return 3 + min(int((t - p1_len) // 900), 2)


def in_box(x, y):
    return x >= 102 and 18 <= y <= 62


def is_restart(e):
    ty = e["type"]["name"]
    if ty == "Pass":
        return e["pass"].get("type", {}).get("name") in RESTART_PASS
    if ty == "Shot":
        return e["shot"].get("type", {}).get("name") in RESTART_SHOT
    return ty == "Referee Ball-Drop"


def inplay_gaps(ev):
    """
    In-play time from event gaps. For consecutive on-ball events i, i+1 in the
    same period, gap = t(i+1) - t(i):
      * if event i+1 is a restart (throw-in, goal kick, corner, free kick,
        kick-off, penalty, ball drop) the gap is dead time;
      * otherwise min(gap, INPLAY_CAP) seconds are in play.
    The in-play seconds are credited to the possession team of event i, at time
    t(i). Yields (t, possession_team, seconds).
    """
    play = [e for e in ev if e["type"]["name"] not in NON_PLAY]
    for a, b in zip(play[:-1], play[1:]):
        if a["period"] != b["period"] or is_restart(b):
            continue
        g = min(b["_t"] - a["_t"], INPLAY_CAP)
        if g > 0:
            yield a["_t"], a["possession_team"]["name"], g


def entry(x0, y0, x1, y1):
    """(final-third entry, box entry) flags for a move from (x0,y0) to (x1,y1)."""
    return (x0 < 80 <= x1), (in_box(x1, y1) and not in_box(x0, y0))


# ----------------------------------------------------------------------------
# 3. DATA CHECKS
# ----------------------------------------------------------------------------
def cmd_check(args):
    print("== Coverage ==")
    for lg in LEAGUES:
        m = load_matches(lg)
        teams = collections.Counter()
        for x in m:
            teams[x["home_team"]["home_team_name"]] += 1
            teams[x["away_team"]["away_team_name"]] += 1
        v = sorted(teams.values())
        print(f"{lg:15s} matches={len(m):4d} teams={len(teams):2d} "
              f"matches/team min={v[0]} median={v[len(v)//2]} max={v[-1]}")

    print("\n== Event-file checks (random sample) ==")
    rng = random.Random(1)
    for lg in LEAGUES:
        sample = rng.sample(load_matches(lg), args.sample)
        ok = mism = shots = shots_xg = 0
        n_events = []
        for m in sample:
            ev = load_events(m["match_id"])
            ok += 1
            n_events.append(len(ev))
            h = m["home_team"]["home_team_name"]
            hg = ag = 0
            for e in ev:
                if e["period"] > 4:
                    continue
                if is_goal(e):
                    if e["team"]["name"] == h:
                        hg += 1
                    else:
                        ag += 1
                if e["type"]["name"] == "Shot":
                    shots += 1
                    shots_xg += "statsbomb_xg" in e["shot"]
            if (hg, ag) != (m["home_score"], m["away_score"]):
                mism += 1
        print(f"{lg:15s} files ok={ok} goal/score mismatches={mism} "
              f"xG coverage={shots_xg}/{shots} median events={int(np.median(n_events))}")


# ----------------------------------------------------------------------------
# 4. BUILD CELLS (team x match x band x game state)
# ----------------------------------------------------------------------------
def cells_for_match(m, gap_before=GAP_BEFORE, gap_after=GAP_AFTER):
    """
    One row per (team, band, state). Columns (counts unless noted):
      min              clock minutes in the cell (after dropping goal windows)
      ip_own, ip_opp   in-play minutes with own / opponent possession; ip_tot = sum
      poss_own/opp     possessions STARTING in the cell, by possession team
      shots_op, xg_op  open-play non-penalty shots and xG             (Fix 5)
      box_op, f3_op    completed-pass + carry entries, open play      (Fix 4)
      box_sp, f3_sp    the same from corner / free-kick possessions
      fouls            fouls committed
      ppda_da          our defensive actions at x >= 48               (Fix 6)
      ppda_pass        opponent passes in their own 60% (x < 72 their frame)
      press_a3         our pressures at x >= 80                       (Fix 6)
      tilt_own/opp     pass attempts starting at x >= 80; tilt_tot = sum (Fix 7)
      n_def, sum_defx  defensive actions and the sum of their x       (Fix 7)
      pilot-definition counts for the bridge table: shots_all, xg_all,
      box_any, f3_any, press, press_hi, n_loc, sum_x
    State of an event = goals strictly BEFORE it. Exposure uses the state at the
    segment midpoint (no goal falls inside a segment). Every event, possession
    start and in-play gap within [goal - gap_before, goal + gap_after) is dropped.
    """
    ev, p1_len = match_events(m["match_id"])
    end = max(e["_t"] for e in ev)
    teams = [m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]]
    goals = sorted((e["_t"], e["team"]["name"]) for e in ev if is_goal(e))
    windows = [(gt - gap_before, gt + gap_after) for gt, _ in goals]

    def dropped(t):
        return any(lo <= t < hi for lo, hi in windows)

    # possession starts: first on-ball event of each possession id
    poss_start = {}
    for e in ev:
        if e["type"]["name"] in NON_PLAY:
            continue
        pid = e["possession"]
        if pid not in poss_start:
            poss_start[pid] = (e["_t"], e["possession_team"]["name"])
    gaps = list(inplay_gaps(ev))

    rows = []
    for T in teams:
        opp = teams[1] if T == teams[0] else teams[0]
        gl = [(t, who == T) for t, who in goals]

        def diff_at(t, strict):
            f = sum(1 for gt, sc in gl if (gt < t if strict else gt <= t) and sc)
            a = sum(1 for gt, sc in gl if (gt < t if strict else gt <= t) and not sc)
            return f - a

        def key(t):
            return band_of(t, p1_len), state_label(diff_at(t, strict=True))

        cell = collections.defaultdict(collections.Counter)

        # (a) clock exposure
        edges = [900, 1800, p1_len, p1_len + 900, p1_len + 1800]
        cuts = {0.0, end} | {x for x in edges if 0 < x < end}
        for gt, _ in gl:
            cuts |= {x for x in (gt, gt - gap_before, gt + gap_after) if 0 < x < end}
        cuts = sorted(cuts)
        for a, b in zip(cuts[:-1], cuts[1:]):
            mid = (a + b) / 2
            if b > a and not dropped(mid):
                bd = band_of(mid, p1_len)
                cell[(bd, state_label(diff_at(mid, strict=False)))]["min"] += (b - a) / 60

        # (b) in-play exposure and possessions
        for t, pt, g in gaps:
            if not dropped(t):
                cell[key(t)]["ip_own" if pt == T else "ip_opp"] += g / 60
        for t, pt in poss_start.values():
            if not dropped(t):
                cell[key(t)]["poss_own" if pt == T else "poss_opp"] += 1

        # (c) event counts
        for e in ev:
            t = e["_t"]
            if dropped(t):
                continue
            ty = e["type"]["name"]
            own = e["team"]["name"] == T
            c = cell[key(t)]
            loc = e.get("location")
            sp = e["play_pattern"]["name"] in SET_PIECE_PATTERNS

            if not own:
                # opponent passes: PPDA denominator and field-tilt denominator
                if ty == "Pass" and loc:
                    ptype = e["pass"].get("type", {}).get("name")
                    if loc[0] < 120 - PPDA_ZONE_X and ptype not in PPDA_PASS_EXCLUDE:
                        c["ppda_pass"] += 1
                    if loc[0] >= ATT_THIRD_X and ptype not in TILT_EXCLUDE:
                        c["tilt_opp"] += 1
                continue

            if loc:
                c["n_loc"] += 1
                c["sum_x"] += loc[0]

            if ty == "Shot":
                xg = e["shot"].get("statsbomb_xg", 0)
                c["shots_all"] += 1
                c["xg_all"] += xg
                if e["shot"]["type"]["name"] == "Open Play" and not sp:
                    c["shots_op"] += 1
                    c["xg_op"] += xg

            elif ty == "Pass" and "end_location" in e["pass"]:
                (x0, y0), (x1, y1) = loc[:2], e["pass"]["end_location"][:2]
                f3, bx = entry(x0, y0, x1, y1)
                c["f3_any"] += f3
                c["box_any"] += bx
                if "outcome" not in e["pass"]:          # no outcome = completed
                    sfx = "_sp" if sp else "_op"
                    c["f3" + sfx] += f3
                    c["box" + sfx] += bx
                if x0 >= ATT_THIRD_X and e["pass"].get("type", {}).get("name") not in TILT_EXCLUDE:
                    c["tilt_own"] += 1

            elif ty == "Carry" and "end_location" in e.get("carry", {}):
                (x0, y0), (x1, y1) = loc[:2], e["carry"]["end_location"][:2]
                f3, bx = entry(x0, y0, x1, y1)
                c["f3_any"] += f3
                c["box_any"] += bx
                sfx = "_sp" if sp else "_op"
                c["f3" + sfx] += f3
                c["box" + sfx] += bx

            elif ty == "Pressure" and loc:
                c["press"] += 1
                c["press_hi"] += loc[0] >= 60
                c["press_a3"] += loc[0] >= ATT_THIRD_X

            elif ty == "Foul Committed":
                c["fouls"] += 1

            # PPDA defensive actions and line-height actions
            tackle = ty == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Tackle"
            if loc and loc[0] >= PPDA_ZONE_X and (
                    tackle or ty in ("Interception", "Foul Committed", "Dribbled Past")):
                c["ppda_da"] += 1
            if loc and (tackle or ty in DEF_TYPES):
                c["n_def"] += 1
                c["sum_defx"] += loc[0]

        for (bd, s), c in cell.items():
            if c["min"] > 0 or c["ip_own"] + c["ip_opp"] > 0:
                rows.append(dict(match=m["match_id"], team=T, opp=opp,
                                 home=int(T == teams[0]), band=bd, state=s, **dict(c)))
    return rows


def build_cells(league, gap_before=GAP_BEFORE, gap_after=GAP_AFTER, rebuild=False):
    tag = f"{league.replace(' ', '_')}_g{gap_before}-{gap_after}_cap{int(INPLAY_CAP)}"
    f = CACHE / f"cells_v2_{tag}.pkl"
    if f.exists() and not rebuild:
        df = pd.DataFrame(pickle.load(open(f, "rb")))
    else:
        t0 = time.time()
        rows = stream_map(lambda m: cells_for_match(m, gap_before, gap_after), load_matches(league))
        pickle.dump(rows, open(f, "wb"))
        print(f"built {len(rows)} cells for {league} in {time.time()-t0:.0f}s")
        df = pd.DataFrame(rows)
    df = df.fillna(0)
    for col in ("ip_own", "ip_opp", "tilt_own", "tilt_opp"):
        if col not in df:
            df[col] = 0.0
    df["ip_tot"] = df.ip_own + df.ip_opp
    df["tilt_tot"] = df.tilt_own + df.tilt_opp
    return df


def cmd_cells(args):
    df = build_cells(args.league, args.gap_before, args.gap_after, rebuild=args.rebuild)
    tm = df.groupby(["match", "team"])[["min", "ip_own", "ip_tot", "poss_own"]].sum()
    print(f"per team-match (after dropping goal windows): clock min mean={tm['min'].mean():.1f}, "
          f"in-play min mean={tm.ip_tot.mean():.1f}, own possessions mean={tm.poss_own.mean():.1f}")
    print("clock minutes by state:", df.groupby("state")["min"].sum().round(0).to_dict())
    print("in-play minutes by state:", df.groupby("state")["ip_tot"].sum().round(0).to_dict())
    print("(trail1 must equal lead1 and trail2p lead2p: every minute one team leads, the other trails)")
    print("in-play share of clock time by state:",
          (df.groupby("state").ip_tot.sum() / df.groupby("state")["min"].sum()).round(3).to_dict())


# ----------------------------------------------------------------------------
# 5. STATISTICS HELPERS AND STRENGTH
# ----------------------------------------------------------------------------
def holm(pvals):
    """Holm-Bonferroni adjusted p-values. adj_k = max_{j<=k} min(1, (m-j+1) p_(j))."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def match_points(hs, as_):
    return (3 if hs > as_ else 1 if hs == as_ else 0), (3 if as_ > hs else 1 if hs == as_ else 0)


def league_table(matches):
    """End-of-season table from the match file: P, W, D, L, GF, GA, GD, Pts, rank.
    Ranked by points, then goal difference, then goals scored (Premier League rules)."""
    t = collections.defaultdict(lambda: collections.Counter())
    for m in matches:
        h, a = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
        hs, as_ = m["home_score"], m["away_score"]
        ph, pa = match_points(hs, as_)
        for team, gf, ga, p in ((h, hs, as_, ph), (a, as_, hs, pa)):
            r = t[team]
            r["P"] += 1; r["GF"] += gf; r["GA"] += ga; r["Pts"] += p
            r["W"] += p == 3; r["D"] += p == 1; r["L"] += p == 0
    tab = pd.DataFrame(t).T.fillna(0).astype(int)
    tab["GD"] = tab.GF - tab.GA
    tab = tab.sort_values(["Pts", "GD", "GF"], ascending=False)
    tab["rank"] = range(1, len(tab) + 1)
    return tab[["P", "W", "D", "L", "GF", "GA", "GD", "Pts", "rank"]]


def strength_group(rank, n_teams=20):
    """Big 6 = ranks 1-6, Small 6 = bottom six, Middle 8 = the rest."""
    return "Big 6" if rank <= 6 else "Small 6" if rank > n_teams - 6 else "Middle 8"


def loo_points(matches, table):
    """
    Leave-one-match-out points for each (match_id, team): season points minus the
    points from that match, rescaled to a full season (x P / (P - 1)) so the
    numbers stay on the league-points scale.
    """
    out = {}
    for m in matches:
        h, a = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
        ph, pa = match_points(m["home_score"], m["away_score"])
        for team, p in ((h, ph), (a, pa)):
            P = table.loc[team, "P"]
            out[(m["match_id"], team)] = (table.loc[team, "Pts"] - p) * P / (P - 1)
    return out


# ----------------------------------------------------------------------------
# 6. MAIN MODELS
# ----------------------------------------------------------------------------
# (label, numerator, denominator, kind)
#   rate  -> reported as % change vs the level-state rate
#   share -> absolute change (proportion)
#   mean  -> absolute change (pitch units)
PRIMARY = [
    ("possession share (in-play time)", "ip_own", "ip_tot", "share"),
    ("OP np shots / own poss", "shots_op", "poss_own", "rate"),
    ("OP npxG / own poss", "xg_op", "poss_own", "rate"),
    ("OP box entries / own poss", "box_op", "poss_own", "rate"),
    ("OP final-third entries / own poss", "f3_op", "poss_own", "rate"),
    ("fouls / opp poss", "fouls", "poss_opp", "rate"),
    ("def actions / opp pass, own 60% (1/PPDA)", "ppda_da", "ppda_pass", "rate"),
    ("att-third pressures / opp poss", "press_a3", "poss_opp", "rate"),
    ("field tilt", "tilt_own", "tilt_tot", "share"),
    ("mean x of defensive actions", "sum_defx", "n_def", "mean"),
]
SECONDARY = [
    ("OP np shots / own in-play min", "shots_op", "ip_own", "rate"),
    ("OP npxG / own in-play min", "xg_op", "ip_own", "rate"),
    ("OP box entries / own in-play min", "box_op", "ip_own", "rate"),
    ("OP final-third entries / own in-play min", "f3_op", "ip_own", "rate"),
    ("fouls / opp in-play min", "fouls", "ip_opp", "rate"),
    ("set-piece box entries / own poss", "box_sp", "poss_own", "rate"),
    ("set-piece final-third entries / own poss", "f3_sp", "poss_own", "rate"),
    ("in-play share of clock time", "ip_tot", "min", "share"),
]
# Pilot definitions computed on the v2 clock with goal windows dropped. Isolates
# what fixes 3 and 8 alone do, before the definition changes.
BRIDGE = [
    ("shots/min", "shots_all", "min", "rate"),
    ("xG/min", "xg_all", "min", "rate"),
    ("box entries/min", "box_any", "min", "rate"),
    ("final-third entries/min", "f3_any", "min", "rate"),
    ("fouls/min", "fouls", "min", "rate"),
    ("high-press share", "press_hi", "press", "share"),
    ("mean x of own events (territory)", "sum_x", "n_loc", "mean"),
]
FAMILIES = {"primary": PRIMARY, "secondary": SECONDARY, "bridge": BRIDGE}

MODEL = "y ~ C({state}, Treatment('level')) + C(band) + C(team)" + "{strength} + home"
# strength="none" drops opp_str from every model and reports all teams pooled only
USE_STRENGTH = True
GROUPS = ["Big 6", "Middle 8", "Small 6", "ALL"]


def prepare(df, matches, strength="table", verbose=True):
    """
    Attach strength and the 3-state label.
      strength="table": end-of-season league points (primary, user's choice).
      strength="loo":   leave-one-match-out points (robustness; removes the
                        analysed match from the strength measure).
      strength="none":  no strength anywhere: no opponent control, no groups, no
                        interaction (team, band and home only).
    Groups always come from the final table rank.
    """
    tab = league_table(matches)
    pts = tab.Pts.to_dict()
    group = {t: strength_group(r, len(tab)) for t, r in tab["rank"].items()}
    df = df.copy()
    if strength == "loo":
        loo = loo_points(matches, tab)
        df["str"] = [loo[(m, t)] for m, t in zip(df.match, df.team)]
        df["opp_str"] = [loo[(m, t)] for m, t in zip(df.match, df.opp)]
    else:
        df["str"] = df.team.map(pts)
        df["opp_str"] = df.opp.map(pts)
    # strength z-score across the TEAMS (not across cells)
    mu, sd = tab.Pts.mean(), tab.Pts.std()
    df["strz"] = (df["str"] - mu) / sd
    df["group"] = df.team.map(group)
    df["state3"] = df.state.map({"trail1": "trail", "trail2p": "trail", "level": "level",
                                 "lead1": "lead", "lead2p": "lead"})
    if verbose:
        print("Strength NOT used in the models (table shown for reference)" if strength == "none"
              else f"Strength = end-of-season league points ({strength})")
        print(tab.assign(group=tab["rank"].map(lambda r: strength_group(r, len(tab)))).to_string())
    return df


def fit_wls(d, num, den, state_col="state3", extra=""):
    """
    WLS for one metric: y = num/den per cell, weight = den, team and band fixed
    effects, opponent strength and home as covariates, errors clustered by match.
    """
    d = d[d[den] > 0].copy()
    d["y"] = d[num] / d[den]
    formula = MODEL.format(state=state_col, strength=" + opp_str" if USE_STRENGTH else "") + extra
    r = smf.wls(formula, data=d, weights=d[den]).fit(cov_type="cluster",
                                                     cov_kwds={"groups": d["match"]})
    return r, d


def level_base(d, num, den, col="state3"):
    lv = d[d[col] == "level"]
    return lv[num].sum() / lv[den].sum()


def run_models(df, families=("primary", "secondary", "bridge")):
    out = []
    groups = GROUPS if USE_STRENGTH else ["ALL"]
    for fam in families:
        for g in groups:
            d = df if g == "ALL" else df[df.group == g]
            for name, num, den, kind in FAMILIES[fam]:
                r, dd = fit_wls(d, num, den)
                base = level_base(dd, num, den)
                for s in ("trail", "lead"):
                    k = f"C(state3, Treatment('level'))[T.{s}]"
                    b, se, p = r.params[k], r.bse[k], r.pvalues[k]
                    out.append(dict(family=fam, group=g, metric=name, state=s, base=base,
                                    coef=b, se=se, p=p, kind=kind, n_cells=len(dd)))
    res = pd.DataFrame(out)
    res["holm"] = np.nan
    for _, sub in res.groupby(["family", "group", "state"]):
        res.loc[sub.index, "holm"] = holm(sub.p.values)
    sc = np.where(res.kind == "rate", 100 / res.base, 1.0)
    res["effect"] = res.coef * sc
    res["lo"] = (res.coef - 1.96 * res.se) * sc
    res["hi"] = (res.coef + 1.96 * res.se) * sc
    return res


def fmt_effect(r):
    if r.kind == "rate":
        return f"{r.effect:+6.1f}% [{r.lo:+6.1f},{r.hi:+6.1f}]"
    if r.kind == "share":
        return f"{100*r.effect:+6.2f}pp [{100*r.lo:+6.2f},{100*r.hi:+6.2f}]"
    return f"{r.effect:+6.2f}  [{r.lo:+6.2f},{r.hi:+6.2f}]"


def cmd_models(args):
    global USE_STRENGTH
    USE_STRENGTH = args.strength != "none"
    matches = load_matches(args.league)
    df = prepare(build_cells(args.league, args.gap_before, args.gap_after), matches, args.strength)
    res = run_models(df)
    tag = f"{args.league.replace(' ', '_')}_{args.strength}"
    res.to_csv(RESULTS / f"models_{tag}.csv", index=False)

    for fam in FAMILIES:
        for s in ("trail", "lead"):
            ctrl = "opponent strength, home" if USE_STRENGTH else "home; NO strength"
            print(f"\n##### [{fam}] {s.upper()} vs LEVEL  (team FE, band FE, {ctrl})")
            for g in (GROUPS if USE_STRENGTH else ["ALL"]):
                print(f"-- {g}")
                for _, r in res[(res.family == fam) & (res.group == g) & (res.state == s)].iterrows():
                    print(f"   {r.metric:42s} {fmt_effect(r)}  p={r.p:.3f} holm={r.holm:.3f}")

    # PPDA on its usual scale, for readability (level baseline and implied values)
    for _, r in res[(res.family == "primary") & (res.group == "ALL")
                    & res.metric.str.contains("PPDA")].iterrows():
        print(f"\nPPDA at level = {1/r.base:.2f}; implied PPDA when {r.state} = {1/(r.base + r.coef):.2f}")

    # ---- State x strength interaction (per +1 SD of league points) ----
    if not USE_STRENGTH:
        print("\n(strength=none: interaction model skipped)")
    else:
        print("\n#### State x strength interaction (change in state effect per +1 SD of league points)")
    inter = []
    for name, num, den, kind in (PRIMARY if USE_STRENGTH else []):
        d = df[df[den] > 0].copy()
        d["y"] = d[num] / d[den]
        f = "y ~ C(state3, Treatment('level'))*strz + C(band) + C(team) + opp_str + home"
        r = smf.wls(f, data=d, weights=d[den]).fit(cov_type="cluster", cov_kwds={"groups": d["match"]})
        base = level_base(d, num, den)
        line = f"{name:42s}"
        for s in ("trail", "lead"):
            k = f"C(state3, Treatment('level'))[T.{s}]:strz"
            sc = 100 / base if kind == "rate" else (100 if kind == "share" else 1)
            unit = "%" if kind == "rate" else "pp" if kind == "share" else ""
            line += f" | {s}: {r.params[k]*sc:+7.2f}{unit} (p={r.pvalues[k]:.3f})"
            inter.append(dict(metric=name, state=s, effect=r.params[k] * sc, p=r.pvalues[k]))
        print(line)
    if inter:
        pd.DataFrame(inter).to_csv(RESULTS / f"interaction_{tag}.csv", index=False)

    # ---- Dose-response: down one vs down two-plus ----
    print("\n#### Dose-response: trail1 vs trail2p (vs level), all teams")
    for name, num, den, kind in PRIMARY:
        r, dd = fit_wls(df, num, den, state_col="state")
        base = level_base(dd, num, den, col="state")
        line = f"{name:42s}"
        for s in ("trail1", "trail2p"):
            k = f"C(state, Treatment('level'))[T.{s}]"
            sc = 100 / base if kind == "rate" else (100 if kind == "share" else 1)
            unit = "%" if kind == "rate" else "pp" if kind == "share" else ""
            line += f" | {s}: {r.params[k]*sc:+7.2f}{unit} (p={r.pvalues[k]:.3f})"
        print(line)


# ----------------------------------------------------------------------------
# 6b. BEFORE/AFTER COMPARISON TABLE (pilot vs v2)
# ----------------------------------------------------------------------------
# Pilot effects, all 20 Premier League teams (project notes, section 6).
PILOT = {
    ("shots/min", "trail"): "+7.0%", ("shots/min", "lead"): "-20.0%",
    ("xG/min", "trail"): "+10.6%", ("xG/min", "lead"): "-3.1%",
    ("box entries/min", "trail"): "+16.6%", ("box entries/min", "lead"): "-30.3%",
    ("final-third entries/min", "trail"): "+6.7%", ("final-third entries/min", "lead"): "-12.8%",
    ("fouls/min", "trail"): "-8.0%", ("fouls/min", "lead"): "+1.6%",
    ("high-press share", "trail"): "+4.3pp", ("high-press share", "lead"): "-2.1pp",
    ("mean x of own events (territory)", "trail"): "+1.6", ("mean x of own events (territory)", "lead"): "-2.5",
}
# pilot metric -> v2 replacement(s)
PAIRS = [
    ("shots/min", ["OP np shots / own poss", "OP np shots / own in-play min"]),
    ("xG/min", ["OP npxG / own poss", "OP npxG / own in-play min"]),
    ("box entries/min", ["OP box entries / own poss", "OP box entries / own in-play min"]),
    ("final-third entries/min", ["OP final-third entries / own poss", "OP final-third entries / own in-play min"]),
    ("fouls/min", ["fouls / opp poss", "fouls / opp in-play min"]),
    ("high-press share", ["def actions / opp pass, own 60% (1/PPDA)", "att-third pressures / opp poss"]),
    ("mean x of own events (territory)", ["field tilt", "mean x of defensive actions"]),
    (None, ["possession share (in-play time)"]),
]


def short(r):
    stars = "**" if r.holm < 0.05 else ""
    if r.kind == "rate":
        v = f"{r.effect:+.1f}%"
    elif r.kind == "share":
        v = f"{100*r.effect:+.1f}pp"
    else:
        v = f"{r.effect:+.2f}"
    return f"{stars}{v}{stars} (Holm {r.holm:.3f})"


def cmd_compare(args):
    res = pd.read_csv(RESULTS / f"models_{args.league.replace(' ', '_')}_{args.strength}.csv")
    res = res[res.group == "ALL"]
    get = lambda fam, met, s: res[(res.family == fam) & (res.metric == met) & (res.state == s)].iloc[0]
    lines = ["| Pilot metric | State | Pilot | Pilot def., v2 clock + goal windows dropped "
             "| v2 metric | v2 effect |", "|---|---|---|---|---|---|"]
    for old, news in PAIRS:
        for s in ("trail", "lead"):
            for i, new in enumerate(news):
                fam = "primary" if any(new == p[0] for p in PRIMARY) else "secondary"
                r = get(fam, new, s)
                if old and i == 0:
                    lines.append(f"| {old} | {s} | {PILOT[(old, s)]} | {short(get('bridge', old, s))} "
                                 f"| {new} | {short(r)} |")
                else:
                    lines.append(f"| {'' if old else '(new)'} | {s} | | | {new} | {short(r)} |")
    txt = "\n".join(lines)
    print(txt)
    (RESULTS / f"compare_{args.league.replace(' ', '_')}_{args.strength}.md").write_text(txt + "\n")


# ----------------------------------------------------------------------------
# 7. BEFORE / AFTER A GOAL, WITH A MATCHED PLACEBO BASELINE
# ----------------------------------------------------------------------------
def entries_for_match(m):
    """
    Compact per team-match record for window analysis:
      goals (time, scored-by-this-team), passes (t, length, high, fwd, possession),
      pressures (t), defensive actions (t, x), opponent passes (t).
    Uses the elapsed clock of match_events (Fix 3).
    """
    ev, _ = match_events(m["match_id"])
    tm = lambda e: e["_t"]          # Fix 3: same elapsed clock as the cells
    end = int(max(tm(e) for e in ev))
    teams = [m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]]
    allgoals = sorted((tm(e), e["team"]["name"]) for e in ev if is_goal(e))
    out = []
    for T in teams:
        d = dict(team=T, end=end, match=m["match_id"])
        d["goals"] = [(t, who == T) for t, who in allgoals]
        d["p"] = sorted(
            (tm(e), e["pass"]["length"],
             1 if e["pass"].get("height", {}).get("name") == "High Pass" else 0,
             e["pass"]["end_location"][0] - e["location"][0],      # forward progress
             e["possession"])
            for e in ev if e["type"]["name"] == "Pass" and e["team"]["name"] == T
            and "end_location" in e["pass"])
        d["pr"] = sorted(tm(e) for e in ev
                         if e["type"]["name"] == "Pressure" and e["team"]["name"] == T)
        d["de"] = sorted((tm(e), e["location"][0]) for e in ev
                         if e["team"]["name"] == T and e["type"]["name"] in DEF_TYPES and "location" in e)
        d["op"] = sorted(tm(e) for e in ev
                         if e["type"]["name"] == "Pass" and e["team"]["name"] != T)
        d["pt"] = [x[0] for x in d["p"]]    # sorted time arrays for fast bisect lookups
        d["det"] = [x[0] for x in d["de"]]
        out.append(d)
    return out


def build_entries(league):
    f = CACHE / f"entries_v2_{league.replace(' ', '_')}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    M = stream_map(lambda m: entries_for_match(m), load_matches(league))
    pickle.dump(M, open(f, "wb"))
    return M


def window_sums(d, lo, hi):
    """Sums over the half-open time window [lo, hi) for one team-match."""
    a, b = bisect.bisect_left(d["pt"], lo), bisect.bisect_left(d["pt"], hi)
    ps = d["p"][a:b]
    a2, b2 = bisect.bisect_left(d["pr"], lo), bisect.bisect_left(d["pr"], hi)
    a3, b3 = bisect.bisect_left(d["det"], lo), bisect.bisect_left(d["det"], hi)
    de = d["de"][a3:b3]
    a4, b4 = bisect.bisect_left(d["op"], lo), bisect.bisect_left(d["op"], hi)
    return (len(ps), sum(x[1] for x in ps), sum(x[2] for x in ps), sum(x[3] for x in ps),
            len({x[4] for x in ps}), b2 - a2, b4 - a4, len(de), sum(x[1] for x in de))


def add_sums(ws):
    r = [0] * 9
    for w in ws:
        for j in range(9):
            r[j] += w[j]
    return r


BA_FEATURES = ["mean_pass_len", "passes_per_poss", "pressures_per_opp_pass",
               "def_action_x", "fwd_prog_per_pass", "high_pass_share"]


def ba_features(r):
    """
    Features from POOLED sums (ratio of sums, not mean of ratios):
      mean pass length, passes per possession, pressures per opponent pass
      (denominator = opponent passes, so it doesn't fall just because we have the ball),
      mean x of defensive actions, forward progress per pass, high-pass share.
    """
    n, plen, high, fwd, poss, pr, opp, nd, dx = r
    if n == 0 or poss == 0 or nd == 0 or opp == 0:
        return None
    return dict(mean_pass_len=plen / n, passes_per_poss=n / poss,
                pressures_per_opp_pass=pr / opp, def_action_x=dx / nd,
                fwd_prog_per_pass=fwd / n, high_pass_share=high / n)


def make_anchors(M, W):
    """
    Real anchors: goals with a full W-second window either side and NO other goal
    within +/- W seconds ("clean windows").
    Placebo pool: every 30 s in the same team's matches, also with no goal within +/- W.
    """
    anchors = {"conc": [], "scored": []}
    for i, d in enumerate(M):
        for t, sc in d["goals"]:
            if t < W or t + W > d["end"]:
                continue
            if any(abs(t2 - t) <= W for t2, _ in d["goals"] if t2 != t):
                continue
            anchors["scored" if sc else "conc"].append((i, t))
    pool = collections.defaultdict(list)
    for i, d in enumerate(M):
        for t in range(W, d["end"] - W, 30):
            if not any(abs(t2 - t) <= W for t2, _ in d["goals"]):
                pool[d["team"]].append((i, t))
    return anchors, pool


def cmd_beforeafter(args):
    """
    For each kind of goal (conceded / scored):
      observed change = feature(post window) - feature(pre window), pooled over goals.
      placebo change  = the same, computed at randomly drawn no-goal moments from the
                        SAME team and within +/- 5 minutes of the same match minute,
                        repeated n_perm times. This removes ordinary drift with match time.
      p-value         = (1 + #placebo |change| >= observed |change|) / (1 + n_perm),
                        Holm-adjusted across the 6 features.
    --gap skips that many seconds either side of the goal (120 removes the kick-off
    restart and the lead-in pressure, which created false shifts in the naive version).
    """
    W, gap, N = 600, args.gap, args.n_perm
    M = build_entries(args.league)
    rng = random.Random(11)
    anchors, pool = make_anchors(M, W)
    print("clean anchors:", {k: len(v) for k, v in anchors.items()},
          "| placebo pool:", sum(len(v) for v in pool.values()))

    def pre_post(anc):
        pre = ba_features(add_sums(window_sums(M[i], t - W, t - gap) for i, t in anc))
        post = ba_features(add_sums(window_sums(M[i], t + gap, t + W) for i, t in anc))
        return pre, post

    bins = [(-600 + 120 * j, -600 + 120 * (j + 1)) for j in range(10)]   # 2-minute bins

    for kind in ("conc", "scored"):
        anc = anchors[kind]
        # candidate placebo anchors for every real anchor (same team, similar match minute)
        cand = [[p for p in pool[M[i]["team"]] if abs(p[1] - t) <= 300] for i, t in anc]
        keep = [j for j, c in enumerate(cand) if c]
        anc = [anc[j] for j in keep]
        cand = [cand[j] for j in keep]

        pre, post = pre_post(anc)
        obs = {k: post[k] - pre[k] for k in BA_FEATURES}
        plac_chg = {k: [] for k in BA_FEATURES}
        plac_pre = {k: [] for k in BA_FEATURES}
        plac_post = {k: [] for k in BA_FEATURES}
        prof_sum = [collections.Counter() for _ in bins]
        NP = min(N, 200)
        for it in range(N):
            pa = [rng.choice(c) for c in cand]
            a, b = pre_post(pa)
            for k in BA_FEATURES:
                plac_chg[k].append(b[k] - a[k])
                plac_pre[k].append(a[k])
                plac_post[k].append(b[k])
            if kind == "conc" and it < NP:       # average placebo profile for plotting
                for j, (lo, hi) in enumerate(bins):
                    f = ba_features(add_sums(window_sums(M[i], t + lo, t + hi) for i, t in pa))
                    for k in BA_FEATURES:
                        prof_sum[j][k] += f[k] / NP

        pvals = [(1 + sum(abs(x) >= abs(obs[k]) for x in plac_chg[k])) / (N + 1) for k in BA_FEATURES]
        adj = holm(pvals)
        print(f"\n=== {kind.upper()}  n={len(anc)} goals  (gap={gap}s, placebo draws={N})")
        print(f"{'feature':24s} {'before':>8s} {'after':>8s} {'change':>8s} {'placebo 95%':>18s} {'p':>7s} {'Holm':>6s}")
        for k, p, ah in zip(BA_FEATURES, pvals, adj):
            lo, hi = np.percentile(plac_chg[k], [2.5, 97.5])
            print(f"{k:24s} {pre[k]:8.3f} {post[k]:8.3f} {obs[k]:8.3f} [{lo:7.3f},{hi:7.3f}] {p:7.3f} {ah:6.3f}")

        # Level check: is the window itself unusual relative to normal play?
        print("  level vs matched baseline (pre / post):")
        for k in BA_FEATURES:
            bp, bq = np.mean(plac_pre[k]), np.mean(plac_post[k])
            pp = (1 + sum(abs(x - bp) >= abs(pre[k] - bp) for x in plac_pre[k])) / (N + 1)
            pq = (1 + sum(abs(x - bq) >= abs(post[k] - bq) for x in plac_post[k])) / (N + 1)
            print(f"    {k:24s} pre {pre[k]-bp:+7.3f} (p={pp:.3f})   post {post[k]-bq:+7.3f} (p={pq:.3f})")

        if kind == "conc" and args.profile:
            print("  2-minute profile around conceded goals vs placebo (mean pass length):")
            prof = [ba_features(add_sums(window_sums(M[i], t + lo, t + hi) for i, t in anc)) for lo, hi in bins]
            print("   goals  :", [round(f["mean_pass_len"], 2) for f in prof])
            print("   placebo:", [round(p["mean_pass_len"], 2) for p in prof_sum])


# ----------------------------------------------------------------------------
# 8. SINGLE-TEAM SEASON EXAMPLE (e.g. Chelsea): blocks, bootstrap, permutation
# ----------------------------------------------------------------------------
def team_blocks(m, T, B=300):
    """
    Split a match into 5-minute blocks. Each block is labelled with the team's
    game state at the block midpoint (trail1 / level / lead1; other states dropped).
    Per block we store sums so features can be pooled as ratios of sums.
    """
    ev, _ = match_events(m["match_id"])
    tm = lambda e: e["_t"]          # Fix 3: same elapsed clock as the cells
    goals = sorted((tm(e), e["team"]["name"]) for e in ev if is_goal(e))
    end = int(max(tm(e) for e in ev))

    def st(t):
        d = sum(1 for g in goals if g[0] <= t and g[1] == T) - sum(1 for g in goals if g[0] <= t and g[1] != T)
        return "trail1" if d == -1 else "level" if d == 0 else "lead1" if d == 1 else "other"

    blocks = []
    for i in range(int(end // B) + 1):
        s, e_ = i * B, min((i + 1) * B, end)
        if e_ - s < 120:            # drop very short end-of-match blocks
            continue
        stt = st((s + e_) // 2)
        if stt == "other":
            continue
        be = [e for e in ev if s <= tm(e) < e_ and e["team"]["name"] == T]
        ps = [e for e in be if e["type"]["name"] == "Pass" and "end_location" in e["pass"]]
        de = [e for e in be if e["type"]["name"] in DEF_TYPES and "location" in e]
        blocks.append(dict(
            state=stt, min=(e_ - s) / 60, n_ev=len(be), n_p=len(ps),
            plen=sum(p["pass"]["length"] for p in ps),
            high=sum(1 for p in ps if p["pass"].get("height", {}).get("name") == "High Pass"),
            fwd=sum(p["pass"]["end_location"][0] - p["location"][0] for p in ps),
            poss=len({p["possession"] for p in ps}),
            n_pr=sum(1 for e in be if e["type"]["name"] == "Pressure"),
            n_de=len(de), de_x=sum(e["location"][0] for e in de)))
    return [blocks]


def team_agg(blocks):
    S = lambda k: sum(b[k] for b in blocks)
    if not blocks or S("n_p") == 0 or S("n_de") == 0 or S("poss") == 0:
        return None
    return dict(mean_pass_len=S("plen") / S("n_p"), high_pass_share=S("high") / S("n_p"),
                fwd_prog_per_pass=S("fwd") / S("n_p"), passes_per_poss=S("n_p") / S("poss"),
                events_per_min=S("n_ev") / S("min"), pressures_per_min=S("n_pr") / S("min"),
                def_action_x=S("de_x") / S("n_de"))


def cmd_team(args):
    """
    Descriptive state comparison for one team plus uncertainty:
      * bootstrap over MATCHES (resample matches with replacement) -> 95% CI
      * within-match permutation: shuffle state labels among a match's eligible
        blocks (keeps each match's mix of states and times), recompute the
        difference -> two-sided p-value.
    """
    T = args.team
    ms = [m for m in load_matches(args.league)
          if T in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])]
    matches = stream_map(lambda m: team_blocks(m, T), ms)       # list of per-match block lists
    rng = random.Random(5)
    keys = list(team_agg([b for bl in matches for b in bl if b["state"] == "level"]).keys())

    def diff(mlist, s):
        bl = [b for m in mlist for b in m]
        a = team_agg([b for b in bl if b["state"] == s])
        l = team_agg([b for b in bl if b["state"] == "level"])
        return None if a is None or l is None else {k: a[k] - l[k] for k in keys}

    allb = [b for bl in matches for b in bl]
    F = {s: team_agg([b for b in allb if b["state"] == s]) for s in ("level", "trail1", "lead1")}
    obs = {s: diff(matches, s) for s in ("trail1", "lead1")}

    boot = {s: collections.defaultdict(list) for s in obs}
    for _ in range(args.n_boot):
        samp = [rng.choice(matches) for _ in matches]
        for s in obs:
            d = diff(samp, s)
            if d:
                for k in keys:
                    boot[s][k].append(d[k])

    cnt = {s: {k: 0 for k in keys} for s in obs}
    for _ in range(args.n_perm):
        pm = []
        for bl in matches:
            labs = [b["state"] for b in bl]
            rng.shuffle(labs)
            pm.append([dict(b, state=l) for b, l in zip(bl, labs)])
        for s in obs:
            d = diff(pm, s)
            for k in keys:
                if abs(d[k]) >= abs(obs[s][k]):
                    cnt[s][k] += 1

    print(f"{T}: {len(matches)} matches, blocks per state:",
          {s: sum(1 for b in allb if b['state'] == s) for s in ('level', 'trail1', 'lead1')})
    for s in ("trail1", "lead1"):
        print(f"\n{s.upper()} vs LEVEL")
        for k in keys:
            lo, hi = np.percentile(boot[s][k], [2.5, 97.5])
            p = (cnt[s][k] + 1) / (args.n_perm + 1)
            print(f"  {k:20s} level={F['level'][k]:7.2f} state={F[s][k]:7.2f} "
                  f"diff={obs[s][k]:+7.2f} CI=[{lo:+7.2f},{hi:+7.2f}] perm p={p:.3f}")


# ----------------------------------------------------------------------------
# 9. COMMAND LINE
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check"); p.add_argument("--sample", type=int, default=10)
    p.set_defaults(fn=cmd_check)

    for name, fn in (("cells", cmd_cells), ("models", cmd_models), ("compare", cmd_compare)):
        p = sub.add_parser(name); p.add_argument("--league", default="Premier League", choices=LEAGUES)
        p.add_argument("--gap-before", type=int, default=GAP_BEFORE,
                       help="seconds dropped before each goal (Fix 8)")
        p.add_argument("--gap-after", type=int, default=GAP_AFTER,
                       help="seconds dropped after each goal (Fix 8)")
        p.add_argument("--strength", default="table", choices=["table", "loo", "none"],
                       help="table = end-of-season points (primary); loo = leave-one-match-out; "
                            "none = no strength control, all teams pooled")
        p.add_argument("--rebuild", action="store_true", help="rebuild cached cells")
        p.set_defaults(fn=fn)

    p = sub.add_parser("beforeafter"); p.add_argument("--league", default="Premier League", choices=LEAGUES)
    p.add_argument("--gap", type=int, default=0, help="seconds to skip either side of the goal (use 120)")
    p.add_argument("--n-perm", type=int, default=1000); p.add_argument("--profile", action="store_true")
    p.set_defaults(fn=cmd_beforeafter)

    p = sub.add_parser("team"); p.add_argument("--team", default="Chelsea")
    p.add_argument("--league", default="Premier League", choices=LEAGUES)
    p.add_argument("--n-boot", type=int, default=1000); p.add_argument("--n-perm", type=int, default=1000)
    p.set_defaults(fn=cmd_team)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
