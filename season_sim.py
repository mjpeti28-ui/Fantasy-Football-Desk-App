"""Season simulator: rest-of-season points, playoff seeding, and title odds.

Why: seeding is by head-to-head record (total points only break ties) and the
title is three single-week knockout games, where week-to-week noise (~23 pts SD per
team) dwarfs the gap between teams' averages (~8 pts SD). Expected points alone
can't tell you how much a move changes your *championship* odds; this can.

Model:
- Each player-week: plays with his availability (valuation.player_table); if he
  plays, points = forecast ppg x a ratio drawn from the empirical distribution of
  actual/forecast for his position *and forecast level* (quintiles, fit on past seasons;
  see bucketize: pooling all levels doubled starters' spread). Boom/bust is barely a
  repeatable player trait (CV repeat corr ~0.1-0.3 within position), so one
  distribution per position.
- Each team starts its best lineup *by expectation* among players available that
  week (managers can't see the outcome), plus a waiver streamer at every position.
- Seeds: top ``playoff_teams`` by regular-season wins (actual so far + simulated
  matchups from the league schedule, ties count half), then total points (ESPN's
  tiebreaker setting). Checked against 2021-25 final seeds. No byes, no reseeding.
  Bracket: 1v8, 4v5, 2v7, 3v6 in week 15, winners meet in 16, final 17.

League size is read from the data (12 teams 2021-2025, 10 in 2026; 8 playoff teams).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import valuation as v

POS_ORDER = v.POSITIONS


def reg_matchups(s: v.Season, week: int) -> List[tuple]:
    """(week, team_a, team_b) for regular-season games from ``week`` on. Empty if the
    season has no saved schedule (seeding then falls back to points alone)."""
    m = s.matchups
    if m is None:
        return []
    m = m[(m["week"] >= week) & (m["week"] <= s.reg_weeks)]
    return [(int(w), int(a), int(b)) for w, a, b in zip(m["week"], m["home_id"], m["away_id"])]


def wins_so_far(s: v.Season, week: int, teams) -> Dict[int, float]:
    """Actual regular-season wins before ``week`` (ties = 0.5), from the schedule + team scores."""
    out = {int(t): 0.0 for t in teams}
    if s.matchups is None:
        return out
    pts = {(int(w), int(t)): float(p) for w, t, p in zip(s.team_weekly["week"], s.team_weekly["team_id"], s.team_weekly["points"])}
    m = s.matchups[(s.matchups["week"] < week) & (s.matchups["week"] <= s.reg_weeks)]
    for w, a, b in zip(m["week"], m["home_id"], m["away_id"]):
        pa, pb = pts.get((int(w), int(a))), pts.get((int(w), int(b)))
        if pa is None or pb is None or (pa == 0 and pb == 0):  # unplayed weeks are stored as 0
            continue
        for t, d in ((int(a), pa - pb), (int(b), pb - pa)):
            if t in out:
                out[t] += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    return out


def seed_order(teams, wins: Dict[int, float], points: Dict[int, float]) -> List[int]:
    """League standings: wins, then total points for."""
    return sorted(teams, key=lambda t: (-wins.get(t, 0.0), -points[t]))


BUCKET_QS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def bucketize(pairs: Dict[str, list]) -> Dict[str, dict]:
    """{pos: [(forecast, ratio), ...]} -> {pos: {"edges": forecast cut points, "buckets": sorted ratios per
    forecast quintile}}. The spread of actual/forecast shrinks as the forecast grows (2021-25: ratio SD ~.9 for
    the bottom fifth of WRs, ~.55 for the top fifth), so one pooled spread per position gave starters a
    backup's volatility and team weekly SDs of ~40 points against ~23 in reality."""
    out = {}
    for p, xs in pairs.items():
        if not xs:
            continue
        e = np.array([a for a, _ in xs], float)
        r = np.array([b for _, b in xs], float)
        edges = np.unique(np.quantile(e, BUCKET_QS))
        k = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, max(len(edges) - 2, 0))
        out[p] = {"edges": [round(float(x), 3) for x in edges],
                  "buckets": [np.sort(r[k == j]) for j in range(max(len(edges) - 1, 1))]}
    return out


def load_ratios(raw: dict) -> Dict[str, dict]:
    """Normalize a ratio file: the old format (one flat list per position) becomes a single bucket."""
    out = {}
    for p, x in raw.items():
        if isinstance(x, dict):
            out[p] = {"edges": list(x["edges"]), "buckets": [np.sort(np.asarray(b, float)) for b in x["buckets"]]}
        elif x is not None and len(x):
            out[p] = {"edges": [-np.inf, np.inf], "buckets": [np.sort(np.asarray(x, float))]}
    return out


def ratio_pool(ratios: Dict[str, dict], pos: str, forecast: float) -> Optional[np.ndarray]:
    """Sorted actual/forecast ratios for players forecast near ``forecast`` at ``pos`` (None if unknown)."""
    r = ratios.get(pos)
    if r is None:
        return None
    if not isinstance(r, dict):  # a bare array (old callers, tests)
        return np.asarray(r, float)
    b = r["buckets"]
    j = int(np.clip(np.searchsorted(r["edges"], forecast, side="right") - 1, 0, len(b) - 1))
    return b[j]


def dump_ratios(ratios: Dict[str, dict]) -> dict:
    return {p: {"edges": r["edges"], "buckets": [[round(float(x), 4) for x in b] for b in r["buckets"]]} for p, r in ratios.items()}


def fit_ratio_dist(seasons: List[int], params_for, weeks=range(3, 15)) -> Dict[str, dict]:
    """actual / forecast ppg for players who played, by position and forecast level (forecast made that week)."""
    pairs: Dict[str, list] = {p: [] for p in POS_ORDER}
    for yr in seasons:
        s = v.load_season(yr)
        p = params_for(yr)
        wk = s.weekly[s.weekly["played"]]
        for W in weeks:
            t = v.player_table(s, W, p)
            a = wk[wk["week"] == W].set_index("espn_id")["points"]
            j = t.join(a.rename("actual"), how="inner")
            j = j[j["est_ppg"] > 2]
            for pos, g in j.groupby("position"):
                pairs[pos].extend(zip(g["est_ppg"], (g["actual"] / g["est_ppg"]).clip(lower=0, upper=6)))
    return bucketize(pairs)


def _lineup(avail_ids: List[int], pos: Dict[int, str], exp: Dict[int, float], slots) -> List[int]:
    from backtest.start_sit import choose

    return choose([(i, pos[i], exp[i]) for i in avail_ids], slots)


def simulate(
    s: v.Season, week: int, params: v.ForecastParams, ratios: Dict[str, np.ndarray], *,
    rosters: Optional[Dict[int, List[int]]] = None, n_sims: int = 1000, seed: int = 0,
    tbl: Optional[pd.DataFrame] = None, replacement: Optional[Dict[str, float]] = None,
    levels: bool = False,
) -> pd.DataFrame:
    """``levels``: also draw each player's persistent rest-of-season level once per simulated
    season (lognormal, mean 1, sd from tbl['level_sd']) and shrink the weekly ratio noise so
    the per-game variance is unchanged -- weeks for the same player become correlated."""
    rng = np.random.default_rng(seed)
    tbl = tbl if tbl is not None else v.player_table(s, week, params)
    if tbl.empty or float(tbl["est_ppg"].fillna(0).sum()) == 0.0:
        # e.g. 2023 week 1: ESPN's season and week-1 projections are both corrupt, and no
        # games have been played yet -- there is nothing to simulate from
        raise ValueError(f"no usable forecasts for {s.season} week {week}")
    if rosters is None:
        r = s.roster_at(week)
        rosters = {int(t): [int(i) for i in g["espn_id"] if int(i) in tbl.index] for t, g in r.groupby("team_id")}
    repl = replacement if replacement is not None else v.waiver_replacement(
        tbl, [i for ids in rosters.values() for i in ids], scale=params.waiver_scale)
    teams = sorted(rosters)
    reg_end = s.reg_weeks
    n_playoff = int(s.settings.get("playoff_teams", 8))
    tw = s.team_weekly
    so_far = {t: float(tw[(tw["team_id"] == t) & (tw["week"] < week) & (tw["week"] <= reg_end)]["points"].sum()) for t in teams}
    played = {(int(r.team_id), int(r.week)): float(r.points) for r in tw[tw["week"] < week].itertuples()}
    w0, games = wins_so_far(s, week, teams), reg_matchups(s, week)

    pos = {i: tbl.at[i, "position"] for ids in rosters.values() for i in ids}
    est = {i: float(tbl.at[i, "est_ppg"]) for ids in rosters.values() for i in ids}
    # streamers: one per position per team, always available, deterministic points
    streamer = {p: -(k + 1) for k, p in enumerate(POS_ORDER)}
    for p, sid in streamer.items():
        pos[sid], est[sid] = p, repl.get(p, 0.0)
    avail_by_week = {w: dict(zip(tbl.index, v._avail_for_week(tbl, w))) for w in range(week, v.FANTASY_LAST_WEEK + 1)}

    ids_all = [i for ids in rosters.values() for i in ids]
    lsd = {i: float(tbl.at[i, "level_sd"]) if levels and "level_sd" in tbl.columns and pd.notna(tbl.at[i, "level_sd"]) else 0.0
           for i in ids_all}
    ratios = {p: (r if isinstance(r, dict) else load_ratios({p: r})[p]) for p, r in ratios.items() if r is not None and len(r)}
    pool = {i: ratio_pool(ratios, pos[i], est[i]) for i in ids_all}
    rvar = {i: float(np.var(pool[i])) if pool[i] is not None and len(pool[i]) else 0.0 for i in ids_all}
    rmean = {i: float(np.mean(pool[i])) if pool[i] is not None and len(pool[i]) else 1.0 for i in ids_all}
    shrink = {i: (np.sqrt(max(0.0, 1 - lsd[i] ** 2 / rvar[i])) if rvar[i] > 0 else 1.0) for i in ids_all}
    level = {i: 1.0 for i in ids_all}

    def draw_levels():
        for i in ids_all:
            sd = min(lsd[i], np.sqrt(rvar[i]))
            if sd > 0:
                s2 = np.log1p(sd ** 2)
                level[i] = float(np.exp(-s2 / 2 + np.sqrt(s2) * rng.standard_normal()))

    def week_score(t: int, w: int) -> float:
        ids = [i for i in rosters[t] if rng.random() < avail_by_week[w].get(i, 0.0)] + list(streamer.values())
        picks = _lineup(ids, pos, est, s.slots)
        tot = 0.0
        for i in picks:
            if i < 0:
                tot += est[i]
            else:
                rs = pool[i]
                r = rs[rng.integers(len(rs))] if rs is not None and len(rs) else 1.0
                if levels:
                    m = rmean[i]
                    r = level[i] * (m + (r - m) * shrink[i])
                tot += est[i] * r
        return tot

    counts = {t: {"seed1": 0, "top2": 0, "playoffs": 0, "title": 0, "final": 0, "reg_pts": 0.0, "reg_wins": 0.0} for t in teams}
    for _ in range(n_sims):
        if levels:
            draw_levels()
        sc = {(t, w): week_score(t, w) for t in teams for w in range(week, reg_end + 1)}
        total = {t: so_far[t] + sum(sc[(t, w)] for w in range(week, reg_end + 1)) for t in teams}
        wins = dict(w0)
        for w, a, b in games:
            if a in wins and b in wins:
                d = sc[(a, w)] - sc[(b, w)]
                wins[a] += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
                wins[b] += 1.0 if d < 0 else 0.5 if d == 0 else 0.0
        order = seed_order(teams, wins, total)
        seeds = order[:n_playoff]
        for rank, t in enumerate(order):
            counts[t]["reg_pts"] += total[t]
            counts[t]["reg_wins"] += wins[t]
            if rank == 0:
                counts[t]["seed1"] += 1
            if rank < 2:
                counts[t]["top2"] += 1
        for t in seeds:
            counts[t]["playoffs"] += 1
        # bracket (seed index 0-based): (0,7),(3,4) | (1,6),(2,5)
        pw = reg_end + 1
        def game(a, b, w):
            if w < week:  # playoff round already played: the real result
                return a if played[(a, w)] >= played[(b, w)] else b
            return a if week_score(a, w) >= week_score(b, w) else b
        if len(seeds) >= 8:
            a = game(game(seeds[0], seeds[7], pw), game(seeds[3], seeds[4], pw), pw + 1)
            b = game(game(seeds[1], seeds[6], pw), game(seeds[2], seeds[5], pw), pw + 1)
        else:
            a, b = seeds[0], seeds[1]
        counts[a]["final"] += 1
        counts[b]["final"] += 1
        counts[game(a, b, pw + 2)]["title"] += 1
    out = pd.DataFrame(counts).T
    for c in ("seed1", "top2", "playoffs", "final", "title"):
        out[c] = out[c] / n_sims
    out["reg_pts"] = out["reg_pts"] / n_sims
    out["reg_wins"] = out["reg_wins"] / n_sims
    return out.sort_values("title", ascending=False)
