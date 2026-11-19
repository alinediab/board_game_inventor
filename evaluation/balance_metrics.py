"""
Balance statistics computed from real simulation results (no LLM involved).

Primary fairness signal
-----------------------
``greedy_selfplay``: both seats use the same weak-strategic player, many games,
so any systematic difference between the seats is a property of the *rules*.
We report the raw first-player win rate and, more importantly, the
**first-player share of decisive games** = P1 wins / (P1 wins + P2 wins),
which is not distorted by draws.

Thresholds (configurable in config.py) and their limitations
------------------------------------------------------------
* balanced iff 0.45 <= P1 decisive share <= 0.55 (and raw P1 win rate <= 0.55)
* draw rate <= 0.50 under the primary matchup
A 50% rate does NOT prove balance: it only says that *these* simulated players
win equally often from either seat. Strong human (or stronger AI) play can
reveal first-move advantages that weak players miss (tic-tac-toe is a draw
under perfect play, yet random play gives Player 1 ~58.5% of the games).
We therefore also report MCTS self-play (strong but few games, wide
confidence intervals) as a secondary signal.
"""
from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel, Field

from game_engine.simulator import MatchupResult, SimulationResults


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


class SeatStats(BaseModel):
    matchup: str
    games: int
    first_player_win_rate: float
    second_player_win_rate: float
    draw_rate: float
    first_player_decisive_share: Optional[float]
    decisive_share_ci95: tuple[float, float]
    avg_turns: float


class StrengthStats(BaseModel):
    matchup: str
    stronger: str
    weaker: str
    games: int
    stronger_score: float               # (wins + 0.5 * draws) / games
    stronger_win_rate: float
    stronger_win_rate_moving_first: Optional[float]
    stronger_win_rate_moving_second: Optional[float]
    draw_rate: float


class BalanceThresholds(BaseModel):
    max_first_player_share: float = 0.55
    min_first_player_share: float = 0.45
    max_draw_rate: float = 0.50
    primary_matchup: str = "greedy_selfplay"


class BalanceStatistics(BaseModel):
    primary: SeatStats
    seat_stats: dict[str, SeatStats]
    strength: dict[str, StrengthStats]
    is_balanced: bool
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    imbalance_direction: str = "none"   # "first_player" | "second_player" | "drawish" | "none"
    thresholds: BalanceThresholds
    total_games: int
    limitations: str = (
        "Win rates come from simulated agents (random, 1-ply greedy, limited-budget MCTS), "
        "not from human players; a 50% split is necessary but not sufficient evidence of fairness."
    )


def seat_stats(m: MatchupResult) -> SeatStats:
    n = max(1, m.games)
    decisive = m.seat0_wins + m.seat1_wins
    share = m.seat0_wins / decisive if decisive else None
    return SeatStats(
        matchup=m.label, games=m.games,
        first_player_win_rate=m.seat0_wins / n, second_player_win_rate=m.seat1_wins / n,
        draw_rate=m.draws / n, first_player_decisive_share=share,
        decisive_share_ci95=wilson_interval(m.seat0_wins, decisive), avg_turns=m.avg_turns,
    )


def strength_stats(m: MatchupResult) -> StrengthStats:
    n = max(1, m.games)
    a_first = m.a_as_seat0
    a_second = m.games - a_first
    return StrengthStats(
        matchup=m.label, stronger=m.strategy_a, weaker=m.strategy_b, games=m.games,
        stronger_score=(m.a_wins + 0.5 * m.draws) / n, stronger_win_rate=m.a_wins / n,
        stronger_win_rate_moving_first=(m.a_wins_as_seat0 / a_first) if a_first else None,
        stronger_win_rate_moving_second=(m.a_wins_as_seat1 / a_second) if a_second else None,
        draw_rate=m.draws / n,
    )


SELFPLAY = ("random_selfplay", "greedy_selfplay", "mcts_selfplay")
ASYMMETRIC = ("greedy_vs_random", "mcts_vs_greedy", "mcts_ladder")


def compute_balance_statistics(sim: SimulationResults,
                               thresholds: Optional[BalanceThresholds] = None) -> BalanceStatistics:
    th = thresholds or BalanceThresholds()
    seats = {k: seat_stats(sim.matchups[k]) for k in SELFPLAY if k in sim.matchups and sim.matchups[k].games}
    strength = {k: strength_stats(sim.matchups[k]) for k in ASYMMETRIC if k in sim.matchups and sim.matchups[k].games}
    primary = seats.get(th.primary_matchup) or next(iter(seats.values()))
    violations, warnings = [], []
    direction = "none"
    share = primary.first_player_decisive_share
    if share is None:
        violations.append(f"No decisive games in {primary.matchup}: every game was a draw.")
        direction = "drawish"
    else:
        if share > th.max_first_player_share or primary.first_player_win_rate > th.max_first_player_share:
            violations.append(
                f"First-player advantage: Player 1 wins {share:.1%} of decisive {primary.matchup} games "
                f"(raw {primary.first_player_win_rate:.1%}, 95% CI {primary.decisive_share_ci95[0]:.1%}-"
                f"{primary.decisive_share_ci95[1]:.1%}); threshold {th.max_first_player_share:.0%}.")
            direction = "first_player"
        elif share < th.min_first_player_share:
            violations.append(
                f"Second-player advantage: Player 1 wins only {share:.1%} of decisive {primary.matchup} games "
                f"(threshold {th.min_first_player_share:.0%}).")
            direction = "second_player"
    if primary.draw_rate > th.max_draw_rate:
        violations.append(f"Too drawish: {primary.draw_rate:.1%} of {primary.matchup} games are draws "
                          f"(threshold {th.max_draw_rate:.0%}).")
        if direction == "none":
            direction = "drawish"
    strong = seats.get("mcts_selfplay")
    if strong and strong.first_player_decisive_share is not None and strong.games >= 8:
        lo, hi = strong.decisive_share_ci95
        if lo > 0.5 or hi < 0.5:
            warnings.append(
                f"Under strong MCTS self-play Player 1 wins {strong.first_player_decisive_share:.0%} of decisive games "
                f"(95% CI {lo:.0%}-{hi:.0%}); the seat imbalance may be larger for skilled players.")
    rnd = seats.get("random_selfplay")
    if rnd and rnd.first_player_decisive_share is not None and abs(rnd.first_player_decisive_share - 0.5) > 0.1:
        warnings.append(f"Under random play Player 1 wins {rnd.first_player_decisive_share:.0%} of decisive games.")
    if primary.games < 100:
        warnings.append(f"Only {primary.games} games in the primary matchup; estimates are noisy.")
    return BalanceStatistics(
        primary=primary, seat_stats=seats, strength=strength, is_balanced=not violations,
        violations=violations, warnings=warnings, imbalance_direction=direction, thresholds=th,
        total_games=sim.total_games,
    )
