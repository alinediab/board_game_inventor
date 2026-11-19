"""
Overall evaluation used to rank versions and pick the best RuleSet.

    composite = fun_score * balance_factor
    balance_factor = clip(1 - excess / 0.25, 0, 1),
        excess = max(0, |P1 decisive share - 0.5| - tolerance)   (tolerance = 0.05)

A version "meets all criteria" when it is valid, balanced (see
balance_metrics) and its Fun Score >= the configured minimum (70 by default).
Ranking key: (meets_all_criteria, composite). Invalid versions are never
selected.
"""
from __future__ import annotations

from typing import Optional

from .balance_metrics import BalanceStatistics
from .fun_metrics import FunMetrics


def balance_factor(stats: BalanceStatistics, tolerance: float = 0.05) -> float:
    share = stats.primary.first_player_decisive_share
    if share is None:
        return 0.0
    excess = max(0.0, abs(share - 0.5) - tolerance)
    factor = max(0.0, min(1.0, 1.0 - excess / 0.25))
    if stats.primary.draw_rate > stats.thresholds.max_draw_rate:
        factor *= 0.5
    return factor


def composite_score(stats: Optional[BalanceStatistics], fun: Optional[FunMetrics]) -> float:
    if stats is None or fun is None:
        return 0.0
    return round(fun.fun_score * balance_factor(stats), 2)


def meets_all_criteria(valid: bool, stats: Optional[BalanceStatistics], fun: Optional[FunMetrics],
                       min_fun: float) -> bool:
    return bool(valid and stats is not None and stats.is_balanced and fun is not None and fun.fun_score >= min_fun)
