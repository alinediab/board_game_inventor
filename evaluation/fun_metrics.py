"""
Fun Metrics: measurable *proxies* for interesting gameplay, computed in Python
from simulated matches. They are NOT a validated measurement of human
enjoyment. The design follows the spirit of Browne's Ludi system (2008), which
scored machine-generated games with measured criteria such as uncertainty,
drama and lead changes, and of Lantz et al. (2017) on skill depth.

Inputs (all produced by game_engine.simulator.run_simulation_suite):
  * mcts_selfplay traces: after every action the acting MCTS player's search
    estimate of its winning chance, converted to Player 1's point of view, and
    the value gap between its best and its median alternative action;
  * mcts_ladder  : MCTS with 4x search budget vs 1x budget (same algorithm);
  * greedy_vs_random.

The MCTS estimate is a search statistic, not a calibrated probability. To
avoid rewarding search noise we (1) smooth each trace with a centred moving
average, (2) use hysteresis bands for leader changes, and (3) count a
comeback only for clearly bad positions.

Normalisation (each metric -> [0, 1])
-------------------------------------
uncertainty   mean over decisive games of t*/(T-1), where t* is the first ply
              after which the eventual winner's smoothed estimate stays >= 0.80.
              1.0 = the outcome only became clear at the very end.
lead_changes  per game, number of switches between "P1 clearly ahead"
              (estimate > 0.60) and "P2 clearly ahead" (< 0.40), mapped by a
              peaked function: 0->0, 1->0.6, 2-3->1.0, 4->0.75, 5->0.5, 6->0.25,
              >=7->0 (constant see-sawing is noise/chaos, not drama).
comebacks     share of decisive games in which the winner's smoothed estimate
              fell to <= 0.35 at some point; divided by a target rate of 0.30
              and capped at 1.
meaningful    share of decisions whose gap (best - median alternative value)
              is >= 0.10 AND larger than 2 standard errors of the gap
              (estimated from visit counts), so search noise is not counted;
              forced moves count as not meaningful; divided by a target of
              0.30 and capped at 1 (target calibrated on the reference games:
              under a 150-iteration search, Connect Four and Breakthrough show
              ~15% significant decisions, tic-tac-toe ~35%).
skill_depth   0.6 * d(ladder score) + 0.4 * d(greedy-vs-random score) with
              d(s) = clip((s - 0.5) / 0.35, 0, 1): 0 if the stronger agent is
              no better than chance, 1 if it scores >= 85%. A component only
              counts if the advantage is statistically significant
              (one-sided z >= 1.645 against s = 0.5); otherwise it is 0.
length        1 inside the target range of turns; linear decay to 0 at half
              the minimum or at twice the maximum.

Safeguards
----------
* Agency guard: uncertainty, lead changes and comebacks only count to the
  extent that skill matters: they are multiplied by
  agency = clip(skill_depth / 0.25, 0, 1). A coin flip is maximally
  "uncertain", but that uncertainty is luck, not drama.
* Reliability: a metric computed from too few samples (fewer than
  `min_decisive_games` decisive traces, games shorter than `min_plies`, too
  few decisions or ladder games) is marked unreliable and contributes 0
  (conservative: an unmeasured quality earns no credit).
"""
from __future__ import annotations

import statistics
from typing import Optional

from pydantic import BaseModel, Field

from game_engine.simulator import GameTrace, SimulationResults


class FunConfig(BaseModel):
    weights: dict[str, float] = Field(default_factory=lambda: {
        "uncertainty": 0.25, "lead_changes": 0.15, "comebacks": 0.15,
        "meaningful_choices": 0.20, "skill_depth": 0.15, "length": 0.10,
    })
    decisive_threshold: float = 0.80
    lead_band: float = 0.10
    comeback_threshold: float = 0.35
    comeback_target_rate: float = 0.30
    meaningful_gap: float = 0.10
    meaningful_target_rate: float = 0.30
    skill_full_score: float = 0.85
    skill_significance_z: float = 1.645
    gap_significance_z: float = 2.0
    agency_full_depth: float = 0.25
    target_turns: tuple[int, int] = (12, 60)
    smoothing_window: int = 3
    min_decisive_games: int = 3
    min_plies: int = 6
    min_decisions: int = 20
    min_ladder_games: int = 6


class MetricValue(BaseModel):
    name: str
    raw: Optional[float] = None          # value before normalisation (units differ per metric)
    normalized: float = 0.0              # in [0, 1], after the agency guard where applicable
    reliable: bool = True
    samples: int = 0
    note: str = ""


class FunMetrics(BaseModel):
    metrics: dict[str, MetricValue]
    weights: dict[str, float]
    fun_score: float
    weakest_aspect: str
    agency_factor: float
    unreliable_metrics: list[str] = Field(default_factory=list)
    limitations: str = (
        "Proxies computed from simulated agents (MCTS search estimates are not calibrated probabilities). "
        "They indicate characteristics associated with interesting play, not measured human enjoyment."
    )


# ----------------------------------------------------------------- helpers
def smooth(trace: list[Optional[float]], window: int) -> list[float]:
    """Forward-fill missing estimates, then centred moving average."""
    filled, last = [], 0.5
    for v in trace:
        if v is not None:
            last = v
        filled.append(last)
    if window <= 1 or len(filled) < 3:
        return filled
    h = window // 2
    out = []
    for i in range(len(filled)):
        seg = filled[max(0, i - h): i + h + 1]
        out.append(sum(seg) / len(seg))
    out[-1] = filled[-1]  # keep the final (decisive) estimate exact
    return out


def decided_point(series_for_winner: list[float], threshold: float) -> int:
    """First index after which the winner's estimate never drops below threshold."""
    t = len(series_for_winner) - 1
    while t > 0 and series_for_winner[t - 1] >= threshold:
        t -= 1
    return t


def count_lead_changes(p0: list[float], band: float) -> int:
    leader, changes = None, 0
    for v in p0:
        now = 0 if v > 0.5 + band else (1 if v < 0.5 - band else None)
        if now is None:
            continue
        if leader is not None and now != leader:
            changes += 1
        leader = now
    return changes


LEAD_CHANGE_SCORE = {0: 0.0, 1: 0.6, 2: 1.0, 3: 1.0, 4: 0.75, 5: 0.5, 6: 0.25}


def length_score(turns: float, lo: int, hi: int) -> float:
    if lo <= turns <= hi:
        return 1.0
    if turns < lo:
        return max(0.0, (turns - lo / 2) / (lo / 2))
    return max(0.0, 1.0 - (turns - hi) / hi)


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


# -------------------------------------------------------------- main entry
def compute_fun_metrics(sim: SimulationResults, cfg: Optional[FunConfig] = None) -> FunMetrics:
    cfg = cfg or FunConfig()
    traces: list[GameTrace] = sim.matchups["mcts_selfplay"].traces if "mcts_selfplay" in sim.matchups else []
    usable = [t for t in traces if t.plies >= cfg.min_plies]
    decisive = [t for t in usable if t.winner is not None]
    m: dict[str, MetricValue] = {}

    # --- skill depth first (needed by the agency guard)
    def score(label):
        mr = sim.matchups.get(label)
        if not mr or not mr.games:
            return None, 0
        return (mr.a_wins + 0.5 * mr.draws) / mr.games, mr.games

    def significant(s, n):
        se = max(0.5 * (1 / n) ** 0.5, 1e-9)       # standard error under the null s = 0.5
        return (s - 0.5) / se >= cfg.skill_significance_z

    lad, n_lad = score("mcts_ladder")
    gvr, n_gvr = score("greedy_vs_random")
    d = lambda s: _clip01((s - 0.5) / (cfg.skill_full_score - 0.5))  # noqa: E731
    if lad is not None and n_lad >= cfg.min_ladder_games and gvr is not None:
        d_lad = d(lad) if significant(lad, n_lad) else 0.0
        d_gvr = d(gvr) if significant(gvr, n_gvr) else 0.0
        sd = 0.6 * d_lad + 0.4 * d_gvr
        flags = [name for name, s_, n_, dd in (("ladder", lad, n_lad, d_lad), ("greedy-vs-random", gvr, n_gvr, d_gvr))
                 if dd == 0.0 and s_ > 0.5]
        note = f"4x-budget MCTS scores {lad:.0%} vs 1x MCTS ({n_lad} games); greedy scores {gvr:.0%} vs random ({n_gvr} games)"
        if flags:
            note += "; not significant: " + ", ".join(flags)
        m["skill_depth"] = MetricValue(name="skill_depth", raw=sd, normalized=sd, samples=n_lad + n_gvr, note=note)
    else:
        m["skill_depth"] = MetricValue(name="skill_depth", reliable=False, samples=n_lad + n_gvr,
                                       note="not enough ladder / greedy-vs-random games")
    skill = m["skill_depth"].normalized
    agency = _clip01(skill / cfg.agency_full_depth) if m["skill_depth"].reliable else 0.0

    # --- uncertainty
    if len(decisive) >= cfg.min_decisive_games:
        vals = []
        for t in decisive:
            p0 = smooth(t.p0_estimates, cfg.smoothing_window)
            w = p0 if t.winner == 0 else [1 - v for v in p0]
            vals.append(decided_point(w, cfg.decisive_threshold) / max(1, len(w) - 1))
        raw = statistics.mean(vals)
        m["uncertainty"] = MetricValue(name="uncertainty", raw=raw, normalized=raw * agency, samples=len(vals),
                                       note=f"outcome becomes clear after {raw:.0%} of the game on average")
    else:
        m["uncertainty"] = MetricValue(name="uncertainty", reliable=False, samples=len(decisive),
                                       note=f"only {len(decisive)} decisive strong-play games of length >= {cfg.min_plies}")

    # --- lead changes (all usable games, draws included)
    if len(usable) >= cfg.min_decisive_games:
        counts = [count_lead_changes(smooth(t.p0_estimates, cfg.smoothing_window), cfg.lead_band) for t in usable]
        per_game = [LEAD_CHANGE_SCORE.get(c, 0.0) for c in counts]
        raw = statistics.mean(counts)
        m["lead_changes"] = MetricValue(name="lead_changes", raw=raw, normalized=statistics.mean(per_game) * agency,
                                        samples=len(counts), note=f"{raw:.2f} clear lead changes per game")
    else:
        m["lead_changes"] = MetricValue(name="lead_changes", reliable=False, samples=len(usable),
                                        note="too few strong-play games long enough to analyse")

    # --- comebacks
    if len(decisive) >= cfg.min_decisive_games:
        cb = 0
        for t in decisive:
            p0 = smooth(t.p0_estimates, cfg.smoothing_window)
            w = p0 if t.winner == 0 else [1 - v for v in p0]
            if min(w[1:]) <= cfg.comeback_threshold:  # skip the very first (noisiest) estimate
                cb += 1
        rate = cb / len(decisive)
        m["comebacks"] = MetricValue(name="comebacks", raw=rate,
                                     normalized=_clip01(rate / cfg.comeback_target_rate) * agency,
                                     samples=len(decisive), note=f"{cb}/{len(decisive)} winners recovered from a clearly losing position")
    else:
        m["comebacks"] = MetricValue(name="comebacks", reliable=False, samples=len(decisive),
                                     note="too few decisive strong-play games")

    # --- meaningful choices
    gaps = []
    for t in traces:
        ses = t.gap_se or [None] * len(t.gaps)
        gaps.extend((g, se or 0.0) for g, se in zip(t.gaps, ses) if g is not None)
    if len(gaps) >= cfg.min_decisions:
        rate = sum(1 for g, se in gaps if g >= cfg.meaningful_gap and g > cfg.gap_significance_z * se) / len(gaps)
        m["meaningful_choices"] = MetricValue(
            name="meaningful_choices", raw=rate, normalized=_clip01(rate / cfg.meaningful_target_rate), samples=len(gaps),
            note=f"{rate:.0%} of decisions had a significant value gap >= {cfg.meaningful_gap:.2f} between best and typical action")
    else:
        m["meaningful_choices"] = MetricValue(name="meaningful_choices", reliable=False, samples=len(gaps),
                                              note="too few recorded decisions")

    # --- length (strong play if available, else weak play)
    ref = sim.matchups.get("mcts_selfplay") or sim.matchups.get("greedy_selfplay")
    if ref and ref.games:
        turns = ref.avg_turns
        lo, hi = cfg.target_turns
        m["length"] = MetricValue(name="length", raw=turns, normalized=length_score(turns, lo, hi), samples=ref.games,
                                  note=f"{turns:.1f} turns on average (target {lo}-{hi})")
    else:
        m["length"] = MetricValue(name="length", reliable=False, note="no games")

    for v in m.values():
        if not v.reliable:
            v.normalized = 0.0
    total_w = sum(cfg.weights.values()) or 1.0
    weights = {k: w / total_w for k, w in cfg.weights.items()}
    fun = 100.0 * sum(weights[k] * m[k].normalized for k in weights)
    weakest = max(weights, key=lambda k: weights[k] * (1.0 - m[k].normalized))
    return FunMetrics(metrics={k: m[k] for k in weights}, weights=weights, fun_score=round(fun, 2),
                      weakest_aspect=weakest, agency_factor=round(agency, 3),
                      unreliable_metrics=[k for k in weights if not m[k].reliable])
