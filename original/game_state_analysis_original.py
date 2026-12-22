#!/usr/bin/env python3
"""
game_state_analysis.py
======================
Game state and attacking intensity in football, using StatsBomb open data.

This single script reproduces every analysis we ran in the project:

  check        Data checks: league coverage, event files load, goals derived from
               events match final scores, xG coverage.
  cells        Build team x match x 15-minute-band x game-state "cells" with
               exposure in minutes and counts for each aggression metric.
  models       Within-team regressions of each metric on game state (weighted
               least squares, team fixed effects, clustered errors, Holm
               correction), split by team strength, plus a state x strength
               interaction and a one-goal vs two-goal dose-response model.
  beforeafter  Before/after-a-goal design with a matched "no goal" placebo
               baseline (permutation-style), pooled across all teams.
  team         Single-team season example (e.g. Chelsea): 5-minute blocks
               labelled by game state, bootstrap CIs over matches and
               within-match permutation tests.

Install:   pip install pandas numpy statsmodels
Examples:  python game_state_analysis.py check
           python game_state_analysis.py cells  --league "Premier League"
           python game_state_analysis.py models --league "Premier League"
           python game_state_analysis.py beforeafter --league "Premier League" --gap 120
           python game_state_analysis.py team --team Chelsea

Data: StatsBomb open data (https://github.com/statsbomb/open-data). If you publish
anything, credit StatsBomb as the data source as the repository asks.

Notes on conventions
--------------------
* StatsBomb pitch is 120 x 80 units; x = 0 is the team's own goal line and every
  team attacks toward x = 120 (so "x" is comparable across teams).
* Only periods 1 and 2 are used (no extra time, no shootouts).
* Everything is descriptive. Nothing here supports causal claims.
"""

import argparse
import bisect
import collections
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
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"

# (competition_id, season_id) for the full 2015/16 leagues in the open data.
# NOTE: the 2015/16 Bundesliga in the repo contains only 34 matches (Leverkusen's
# season), so it is deliberately NOT included here.
LEAGUES = {
    "Premier League": (2, 27),
    "La Liga": (11, 27),
    "Serie A": (12, 27),
    "Ligue 1": (7, 27),
}

CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)

# 15-minute bands. Band index = number of edges <= t, minus 1 (capped at 5).
# Band 3 starts at 45:00 = the second half.
BANDS = [0, 900, 1800, 2700, 3600, 4500]

# Defensive-action event types used for the "height of defensive actions" feature.
DEF_TYPES = {"Interception", "Block", "Clearance", "Ball Recovery"}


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
        except Exception as e:  # network hiccup: wait and retry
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


def stream_map(func, items, workers=4):
    """
    Apply `func` to each item in a thread pool and collect the results.
    IMPORTANT: `func` must return only a small summary. Keeping every raw event
    file in memory at once exhausts memory (this happened in testing).
    """
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(func, items):
            out.extend(res)
    return out


# ----------------------------------------------------------------------------
# 2. GAME-STATE HELPERS
# ----------------------------------------------------------------------------
def clock(e, clamp_first_half=True):
    """
    Match clock in seconds: minute*60 + second.
    First-half stoppage time (minute >= 45 in period 1) overlaps with the second
    half on this clock, so for the cell analysis we clamp first-half events to
    2699 s. The before/after analysis (as run) leaves it unclamped.
    """
    t = e["minute"] * 60 + e["second"]
    return min(t, 2699) if (clamp_first_half and e["period"] == 1) else t


def is_goal(e):
    """A goal is a Shot with outcome Goal, or an 'Own Goal For' event.
    'Own Goal For' is recorded for the team that BENEFITS from the own goal."""
    ty = e["type"]["name"]
    return (ty == "Shot" and e["shot"]["outcome"]["name"] == "Goal") or ty == "Own Goal For"


def state_label(diff):
    """Five game states from the team's goal difference."""
    if diff <= -2:
        return "trail2p"
    if diff == -1:
        return "trail1"
    if diff == 0:
        return "level"
    if diff == 1:
        return "lead1"
    return "lead2p"


def band_of(t):
    """15-minute band index 0..5 (band 5 = 75:00 to the end, incl. stoppage)."""
    return min(bisect.bisect_right(BANDS, t) - 1, 5)


def in_box(x, y):
    """Penalty box in StatsBomb coordinates."""
    return x >= 102 and 18 <= y <= 62


# ----------------------------------------------------------------------------
# 3. DATA CHECKS
# ----------------------------------------------------------------------------
def cmd_check(args):
    """
    Check 1: coverage (matches and teams per league).
    Check 2: for a random sample of matches, events load, goals derived from
             events equal the final score, and every shot has xG.
    """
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
            ev = get_json(f"{BASE}events/{m['match_id']}.json")
            ok += 1
            n_events.append(len(ev))
            h = m["home_team"]["home_team_name"]
            hg = ag = 0
            for e in ev:
                if e["period"] > 4:   # ignore shootouts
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
def cells_for_match(m):
    """
    Return one row per (team, band, state) with:
      min      exposure in minutes spent in that band and state
      shots, xg, f3 (final-third entries), box (box entries), fouls
      press, press_hi (pressures in opponent half, x >= 60)
      n_loc, sum_x (events with a location, and sum of their x)  -> territory
    Events are assigned to the state at the moment of the event (goals strictly
    BEFORE the event); exposure uses the state at the start of each segment.
    """
    ev = [e for e in get_json(f"{BASE}events/{m['match_id']}.json") if e["period"] <= 2]
    p2 = [clock(e) for e in ev if e["period"] == 2]
    if not p2:
        return []
    end2 = max(p2)
    teams = [m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]]
    goals = sorted((clock(e), e["team"]["name"]) for e in ev if is_goal(e))
    rows = []
    for T in teams:
        opp = teams[1] if T == teams[0] else teams[0]
        gl = [(t, who == T) for t, who in goals]  # (time, scored by this team)

        def diff_at(t, strict):
            f = sum(1 for gt, sc in gl if (gt < t if strict else gt <= t) and sc)
            a = sum(1 for gt, sc in gl if (gt < t if strict else gt <= t) and not sc)
            return f - a

        # Segment boundaries: half-time, band edges, and every goal time.
        cuts = sorted(set([0, 2700, end2]
                          + [b for b in BANDS if 0 < b < end2]
                          + [gt for gt, _ in gl if 0 < gt < end2]))
        cell = collections.defaultdict(collections.Counter)

        # (a) exposure: minutes in each (band, state)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b <= a:
                continue
            cell[(band_of(a), state_label(diff_at(a, strict=False)))]["min"] += (b - a) / 60

        # (b) counts: each of the team's events goes to its (band, state)
        for e in ev:
            if e["team"]["name"] != T:
                continue
            t = clock(e)
            c = cell[(band_of(t), state_label(diff_at(t, strict=True)))]
            ty = e["type"]["name"]
            if "location" in e:
                c["n_loc"] += 1
                c["sum_x"] += e["location"][0]
            if ty == "Shot":
                c["shots"] += 1
                c["xg"] += e["shot"].get("statsbomb_xg", 0)
            elif ty == "Pass" and "end_location" in e["pass"]:
                (x0, y0), (x1, y1) = e["location"], e["pass"]["end_location"]
                if x1 >= 80 and x0 < 80:
                    c["f3"] += 1
                if in_box(x1, y1) and not in_box(x0, y0):
                    c["box"] += 1
            elif ty == "Carry" and "end_location" in e.get("carry", {}):
                (x0, y0), (x1, y1) = e["location"], e["carry"]["end_location"]
                if x1 >= 80 and x0 < 80:
                    c["f3"] += 1
                if in_box(x1, y1) and not in_box(x0, y0):
                    c["box"] += 1
            elif ty == "Pressure" and "location" in e:
                c["press"] += 1
                if e["location"][0] >= 60:     # pressing in the opponent's half
                    c["press_hi"] += 1
            elif ty == "Foul Committed":
                c["fouls"] += 1

        for (bd, s), c in cell.items():
            if c["min"] > 0:
                rows.append(dict(match=m["match_id"], team=T, opp=opp,
                                 home=int(T == teams[0]), band=bd, state=s, **dict(c)))
    return rows


def build_cells(league):
    f = CACHE / f"cells_{league.replace(' ', '_')}.pkl"
    if f.exists():
        return pd.DataFrame(pickle.load(open(f, "rb"))).fillna(0)
    t0 = time.time()
    rows = stream_map(lambda m: cells_for_match(m), load_matches(league))
    pickle.dump(rows, open(f, "wb"))
    print(f"built {len(rows)} cells for {league} in {time.time()-t0:.0f}s")
    return pd.DataFrame(rows).fillna(0)


def cmd_cells(args):
    df = build_cells(args.league)
    tot = df.groupby(["match", "team"])["min"].sum()
    print(f"minutes per team-match: mean={tot.mean():.1f} min={tot.min():.1f} max={tot.max():.1f}")
    print("minutes by state:", df.groupby("state")["min"].sum().round(0).to_dict())
    print("(trail1 minutes must equal lead1 minutes: every minute one team leads, the other trails)")


# ----------------------------------------------------------------------------
# 5. STATISTICS HELPERS
# ----------------------------------------------------------------------------
def holm(pvals):
    """
    Holm-Bonferroni adjusted p-values (controls family-wise error).
    Sort p ascending; adj_k = max_{j<=k} min(1, (m - j + 1) * p_(j)).
    """
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def points_per_game(matches):
    """Team strength proxy: PPG = (3*wins + draws) / matches played."""
    pts, gp = collections.Counter(), collections.Counter()
    for m in matches:
        h, a = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
        hs, as_ = m["home_score"], m["away_score"]
        pts[h] += 3 if hs > as_ else 1 if hs == as_ else 0
        pts[a] += 3 if as_ > hs else 1 if hs == as_ else 0
        gp[h] += 1
        gp[a] += 1
    return {t: pts[t] / gp[t] for t in gp}


# ----------------------------------------------------------------------------
# 6. MAIN MODELS: aggression metrics by game state
# ----------------------------------------------------------------------------
# (label, numerator column, denominator column, kind)
#   rate  -> numerator / minutes             (reported as % change vs level)
#   share -> numerator / another count       (reported as absolute change)
#   mean  -> sum_x / located events          (reported as absolute change, pitch units)
METRICS = [
    ("shots/min", "shots", "min", "rate"),
    ("xG/min", "xg", "min", "rate"),
    ("box entries/min", "box", "min", "rate"),
    ("final-third entries/min", "f3", "min", "rate"),
    ("fouls/min", "fouls", "min", "rate"),
    ("high-press share", "press_hi", "press", "share"),
    ("mean x of own events (territory)", "sum_x", "n_loc", "mean"),
]

MODEL = "y ~ C({state}, Treatment('level')) + C(band) + C(team) + opp_ppg + home"


def prepare(df, matches):
    """Attach strength (PPG, opponent PPG, groups) and the 3-state label."""
    ppg = points_per_game(matches)
    rank = sorted(ppg, key=lambda t: -ppg[t])
    group = {t: "Big 6" if t in rank[:6] else "Small 6" if t in rank[-6:] else "Middle 8" for t in rank}
    df = df.copy()
    df["ppg"] = df.team.map(ppg)
    df["opp_ppg"] = df.opp.map(ppg)
    df["group"] = df.team.map(group)
    df["state3"] = df.state.map({"trail1": "trail", "trail2p": "trail", "level": "level",
                                 "lead1": "lead", "lead2p": "lead"})
    print("Strength = points per game")
    print("  Top 6:", [(t, round(ppg[t], 2)) for t in rank[:6]])
    print("  Bottom 6:", [(t, round(ppg[t], 2)) for t in rank[-6:]])
    return df


def fit_wls(d, num, den, state_col="state3", extra=""):
    """
    Weighted least squares for one metric.
      y      = numerator / denominator for each cell
      weight = denominator (so a cell with more minutes counts for more)
      fixed effects: team (compare each team with itself), 15-minute band
      covariates: opponent strength (opp_ppg), home
      errors clustered by match (the two teams in a match are not independent)
    """
    d = d[d[den] > 0].copy()
    d["y"] = d[num] / d[den]
    formula = MODEL.format(state=state_col) + extra
    r = smf.wls(formula, data=d, weights=d[den]).fit(cov_type="cluster",
                                                     cov_kwds={"groups": d["match"]})
    return r, d


def cmd_models(args):
    df = prepare(build_cells(args.league), load_matches(args.league))

    # ---- (A) State effect, by strength group. trail / lead vs level ----
    out = []
    for g in ["Big 6", "Middle 8", "Small 6", "ALL"]:
        d = df if g == "ALL" else df[df.group == g]
        for name, num, den, kind in METRICS:
            r, dd = fit_wls(d, num, den)
            lv = dd[dd.state3 == "level"]
            base = lv[num].sum() / lv[den].sum()          # level-state average (weighted)
            for s in ("trail", "lead"):
                k = f"C(state3, Treatment('level'))[T.{s}]"
                b, se, p = r.params[k], r.bse[k], r.pvalues[k]
                out.append(dict(group=g, metric=name, state=s, base=base, coef=b,
                                lo=b - 1.96 * se, hi=b + 1.96 * se, p=p, kind=kind))
    res = pd.DataFrame(out)
    res["holm"] = np.nan
    # Holm correction across the 7 metrics, separately for each group and state
    for (g, s), sub in res.groupby(["group", "state"]):
        res.loc[sub.index, "holm"] = holm(sub.p.values)

    for s in ("trail", "lead"):
        print(f"\n##### {s.upper()} vs LEVEL (within team, band, opponent strength, home controlled)")
        for g in ["Big 6", "Middle 8", "Small 6", "ALL"]:
            print(f"-- {g}")
            for _, r in res[(res.group == g) & (res.state == s)].iterrows():
                if r.kind == "rate":   # express as % change relative to the level-state rate
                    val = f"{100*r.coef/r.base:+6.1f}% [{100*r.lo/r.base:+6.1f},{100*r.hi/r.base:+6.1f}]"
                else:
                    val = f"{r.coef:+7.3f} [{r.lo:+7.3f},{r.hi:+7.3f}]"
                print(f"   {r.metric:34s} {val}  p={r.p:.3f} holm={r.holm:.3f}")

    # ---- (B) Does the state effect depend on team strength? ----
    # state x strength interaction. Strength is z-scored across cells (as run in the
    # project; z-scoring across teams instead would change numbers only slightly).
    df["ppgz"] = (df.ppg - df.ppg.mean()) / df.ppg.std()
    print("\n#### State x strength interaction (change in state effect per +1 SD of team strength)")
    for name, num, den, kind in METRICS:
        d = df[df[den] > 0].copy()
        d["y"] = d[num] / d[den]
        f = "y ~ C(state3, Treatment('level'))*ppgz + C(band) + C(team) + opp_ppg + home"
        r = smf.wls(f, data=d, weights=d[den]).fit(cov_type="cluster", cov_kwds={"groups": d["match"]})
        lv = d[d.state3 == "level"]
        base = lv[num].sum() / lv[den].sum()
        line = f"{name:34s}"
        for s in ("trail", "lead"):
            k = f"C(state3, Treatment('level'))[T.{s}]:ppgz"
            sc = 100 / base if kind == "rate" else 1
            line += f" | {s}: {r.params[k]*sc:+7.2f}{'%' if kind=='rate' else ''} (p={r.pvalues[k]:.3f})"
        print(line)

    # ---- (C) Dose-response: down one vs down two-plus ----
    print("\n#### Dose-response: trail1 vs trail2p (vs level), all teams")
    for name, num, den, kind in METRICS:
        r, dd = fit_wls(df, num, den, state_col="state")
        lv = dd[dd.state == "level"]
        base = lv[num].sum() / lv[den].sum()
        line = f"{name:34s}"
        for s in ("trail1", "trail2p"):
            k = f"C(state, Treatment('level'))[T.{s}]"
            sc = 100 / base if kind == "rate" else 1
            line += f" | {s}: {r.params[k]*sc:+7.2f}{'%' if kind=='rate' else ''} (p={r.pvalues[k]:.3f})"
        print(line)


# ----------------------------------------------------------------------------
# 7. BEFORE / AFTER A GOAL, WITH A MATCHED PLACEBO BASELINE
# ----------------------------------------------------------------------------
def entries_for_match(m):
    """
    Compact per team-match record for window analysis:
      goals (time, scored-by-this-team), passes (t, length, high, fwd, possession),
      pressures (t), defensive actions (t, x), opponent passes (t).
    Clock is UNclamped here (as in the runs we reported).
    """
    ev = [e for e in get_json(f"{BASE}events/{m['match_id']}.json") if e["period"] <= 2]
    tm = lambda e: e["minute"] * 60 + e["second"]
    end = max(tm(e) for e in ev)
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
    f = CACHE / f"entries_{league.replace(' ', '_')}.pkl"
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
    ev = [e for e in get_json(f"{BASE}events/{m['match_id']}.json") if e["period"] <= 2]
    tm = lambda e: e["minute"] * 60 + e["second"]
    goals = sorted((tm(e), e["team"]["name"]) for e in ev if is_goal(e))
    end = max(tm(e) for e in ev)

    def st(t):
        d = sum(1 for g in goals if g[0] <= t and g[1] == T) - sum(1 for g in goals if g[0] <= t and g[1] != T)
        return "trail1" if d == -1 else "level" if d == 0 else "lead1" if d == 1 else "other"

    blocks = []
    for i in range(end // B + 1):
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

    for name, fn in (("cells", cmd_cells), ("models", cmd_models)):
        p = sub.add_parser(name); p.add_argument("--league", default="Premier League", choices=LEAGUES)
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
