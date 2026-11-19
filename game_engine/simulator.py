"""
Game simulator: plays complete games between strategies and returns
structured, reproducible results. No LLM calls happen here.

Reproducibility: game ``i`` of a matchup uses seed ``base_seed * 100_003 + i``;
each player gets a seed derived from that game seed and its seat, so the same
configuration always produces exactly the same games.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from typing import Optional

from pydantic import BaseModel, Field

from .engine import RuleSetGame
from .players import make_player
from .ruleset import RuleSet


# --------------------------------------------------------------------------
# Structured results
# --------------------------------------------------------------------------
class GameTrace(BaseModel):
    """Per-game record used by the Fun Metrics (only for search-based games)."""

    winner: Optional[int] = None            # 0 / 1 / None (draw)
    plies: int = 0
    turns: int = 0
    movers: list[int] = Field(default_factory=list)            # seat that acted at each ply
    p0_estimates: list[Optional[float]] = Field(default_factory=list)  # Player 1 win estimate after each ply
    gaps: list[Optional[float]] = Field(default_factory=list)  # decision gap at each ply (None if unknown)
    gap_se: list[Optional[float]] = Field(default_factory=list)  # standard error of each gap
    n_legal: list[int] = Field(default_factory=list)


class GameResult(BaseModel):
    seat_strategies: tuple[str, str]
    winner: Optional[int]
    plies: int
    turns: int
    end_reason: str
    trace: Optional[GameTrace] = None


class MatchupResult(BaseModel):
    label: str
    strategy_a: str
    strategy_b: str
    games: int
    seat0_wins: int = 0
    seat1_wins: int = 0
    draws: int = 0
    a_wins: int = 0
    b_wins: int = 0
    a_as_seat0: int = 0                     # games where strategy A moved first
    a_wins_as_seat0: int = 0
    a_wins_as_seat1: int = 0
    avg_turns: float = 0.0
    std_turns: float = 0.0
    avg_plies: float = 0.0
    end_reasons: dict[str, int] = Field(default_factory=dict)
    seconds: float = 0.0
    traces: list[GameTrace] = Field(default_factory=list)


class SimulationConfig(BaseModel):
    """How many games of each matchup to play. See config.SIMULATION_PROFILES."""

    random_games: int = 1000
    greedy_games: int = 300
    greedy_vs_random_games: int = 100
    mcts_vs_greedy_games: int = 16
    mcts_ladder_games: int = 12           # MCTS (strong_multiplier x budget) vs MCTS (1x budget)
    mcts_selfplay_games: int = 12
    mcts_iterations: int = 150
    strong_multiplier: int = 4
    rollout_limit: int = 4
    greedy_epsilon: float = 0.1
    seed: int = 7
    workers: int = 1                      # >1 = play games in parallel processes (same results)


class SimulationResults(BaseModel):
    ruleset_fingerprint: str
    config: SimulationConfig
    matchups: dict[str, MatchupResult]
    total_games: int
    seconds: float


# --------------------------------------------------------------------------
# Playing games
# --------------------------------------------------------------------------
def _reason_category(text: str) -> str:
    text = re.sub(r"Player [12]", "Player X", text)
    return re.sub(r"score [\d.]+:[\d.]+", "score", text)


def play_game(game, players, record: bool = False, max_plies: Optional[int] = None) -> GameResult:
    """Play one game. `players[0]` moves first."""
    s = game.initial_state()
    trace = GameTrace() if record else None
    limit = max_plies or getattr(game, "max_plies", 10_000)
    while not game.is_terminal(s):
        if s.plies > limit:  # defensive: the engine already guarantees termination
            raise RuntimeError("simulation exceeded its ply limit - engine invariant violated")
        seat = game.current_player(s)
        p = players[seat]
        mv = p.choose(game, s)
        s = game.apply(s, mv)
        if trace is not None:
            info = p.last_info
            trace.movers.append(seat)
            if info.value is None:
                trace.p0_estimates.append(None)
            else:
                trace.p0_estimates.append(info.value if seat == 0 else 1.0 - info.value)
            trace.gaps.append(info.gap)
            trace.gap_se.append(info.gap_se)
            trace.n_legal.append(info.n_legal)
    winner = s.winner  # read once (chance benchmarks may resolve the outcome lazily)
    if trace is not None:
        trace.winner, trace.plies, trace.turns = winner, s.plies, s.turn
    return GameResult(
        seat_strategies=(players[0].name, players[1].name),
        winner=winner, plies=s.plies, turns=s.turn, end_reason=s.end_reason or f"winner {winner}", trace=trace,
    )


def _play_specs(game, specs, record, mcts_iterations, rollout_limit, greedy_epsilon, strong_multiplier):
    """Play a list of (kinds, game_seed) specs. Top-level so it can run in worker processes."""
    out = []
    for kinds, gseed in specs:
        players = [make_player(k, seed=gseed * 2 + seat, mcts_iterations=mcts_iterations,
                               rollout_limit=rollout_limit, epsilon=greedy_epsilon,
                               strong_multiplier=strong_multiplier)
                   for seat, k in enumerate(kinds)]
        out.append(play_game(game, players, record=record))
    return out


def _execute(game, specs, record, workers, **params):
    if workers <= 1 or len(specs) < 4:
        return _play_specs(game, specs, record, **params)
    from concurrent.futures import ProcessPoolExecutor

    chunks = [specs[i::workers] for i in range(workers)]
    order = [list(range(len(specs)))[i::workers] for i in range(workers)]
    results = [None] * len(specs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_play_specs, game, ch, record, **params) for ch in chunks if ch]
        for fut, idxs in zip(futures, [o for o in order if o]):
            for i, r in zip(idxs, fut.result()):
                results[i] = r
    return results


def run_matchup(game_or_rules, strategy_a: str, strategy_b: str, n_games: int, seed: int = 7,
                label: Optional[str] = None, record_traces: bool = False, mcts_iterations: int = 150,
                rollout_limit: int = 4, greedy_epsilon: float = 0.1, strong_multiplier: int = 4,
                workers: int = 1) -> MatchupResult:
    """Play `n_games`, alternating which strategy moves first (A first on even games).

    Results are identical for any number of `workers` (every game has its own seed).
    """
    game = RuleSetGame(game_or_rules) if isinstance(game_or_rules, RuleSet) else game_or_rules
    t0 = time.perf_counter()
    res = MatchupResult(label=label or f"{strategy_a}_vs_{strategy_b}", strategy_a=strategy_a,
                        strategy_b=strategy_b, games=n_games)
    specs = []
    for i in range(n_games):
        a_first = (i % 2 == 0)
        specs.append(((strategy_a, strategy_b) if a_first else (strategy_b, strategy_a), seed * 100_003 + i))
    games = _execute(game, specs, record_traces, workers, mcts_iterations=mcts_iterations,
                     rollout_limit=rollout_limit, greedy_epsilon=greedy_epsilon,
                     strong_multiplier=strong_multiplier)
    turns, plies, reasons = [], [], Counter()
    for i, g in enumerate(games):
        a_first = (i % 2 == 0)
        turns.append(g.turns)
        plies.append(g.plies)
        reasons[_reason_category(g.end_reason)] += 1
        if a_first:
            res.a_as_seat0 += 1
        if g.winner is None:
            res.draws += 1
        else:
            if g.winner == 0:
                res.seat0_wins += 1
            else:
                res.seat1_wins += 1
            if (g.winner == 0) == a_first:
                res.a_wins += 1
                if a_first:
                    res.a_wins_as_seat0 += 1
                else:
                    res.a_wins_as_seat1 += 1
            else:
                res.b_wins += 1
        if record_traces and g.trace is not None:
            res.traces.append(g.trace)
    n = max(1, n_games)
    res.avg_turns = sum(turns) / n
    res.avg_plies = sum(plies) / n
    mean = res.avg_turns
    res.std_turns = (sum((t - mean) ** 2 for t in turns) / n) ** 0.5
    res.end_reasons = dict(reasons.most_common())
    res.seconds = round(time.perf_counter() - t0, 3)
    return res


def run_simulation_suite(rules_or_game, config: SimulationConfig, progress=None) -> SimulationResults:
    """Run every matchup needed by the Balance Analyst and Fun Critic.

    matchups:
      random_selfplay   - first-move advantage under no-skill play (many games)
      greedy_selfplay   - first-move advantage under weak strategic play (primary balance signal)
      greedy_vs_random  - does a little skill beat no skill?
      mcts_vs_greedy    - does search beat a hand-written heuristic?
      mcts_ladder       - MCTS with 4x budget vs 1x budget, same algorithm (skill depth)
      mcts_selfplay     - strong play with recorded win estimates (fun metrics)
    """
    game = RuleSetGame(rules_or_game) if isinstance(rules_or_game, RuleSet) else rules_or_game
    fp = rules_or_game.fingerprint() if isinstance(rules_or_game, RuleSet) else getattr(game, "name", "custom")
    c = config
    plan = [
        ("random_selfplay", "random", "random", c.random_games, False),
        ("greedy_selfplay", "greedy", "greedy", c.greedy_games, False),
        ("greedy_vs_random", "greedy", "random", c.greedy_vs_random_games, False),
        ("mcts_vs_greedy", "mcts", "greedy", c.mcts_vs_greedy_games, False),
        ("mcts_ladder", "mcts_strong", "mcts", c.mcts_ladder_games, False),
        ("mcts_selfplay", "mcts", "mcts", c.mcts_selfplay_games, True),
    ]
    t0 = time.perf_counter()
    out: dict[str, MatchupResult] = {}
    for k, (label, a, b, n, rec) in enumerate(plan):
        if progress:
            progress(f"simulating {label} ({n} games)")
        out[label] = run_matchup(game, a, b, n, seed=c.seed + 13 * k, label=label, record_traces=rec,
                                 mcts_iterations=c.mcts_iterations, rollout_limit=c.rollout_limit,
                                 greedy_epsilon=c.greedy_epsilon, strong_multiplier=c.strong_multiplier,
                                 workers=c.workers)
    return SimulationResults(
        ruleset_fingerprint=fp, config=c, matchups=out,
        total_games=sum(m.games for m in out.values()), seconds=round(time.perf_counter() - t0, 2),
    )
