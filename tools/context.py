"""Shared, per-iteration data that the tools read and write.

Tools are created by factory functions that close over an `EvalContext`, so the
LLM only passes small, meaningful arguments (a query, a matchup) instead of
copying a whole RuleSet into every tool call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from evaluation.balance_metrics import BalanceStatistics, BalanceThresholds
from evaluation.fun_metrics import FunConfig, FunMetrics
from game_engine.ruleset import RuleSet
from game_engine.simulator import SimulationConfig, SimulationResults
from game_engine.validator import ValidationResult


@dataclass
class EvalContext:
    ruleset: Optional[RuleSet] = None
    sim_config: Optional[SimulationConfig] = None
    sim: Optional[SimulationResults] = None
    validation: Optional[ValidationResult] = None
    balance: Optional[BalanceStatistics] = None
    fun: Optional[FunMetrics] = None
    thresholds: BalanceThresholds = field(default_factory=BalanceThresholds)
    fun_config: FunConfig = field(default_factory=FunConfig)
    extra_matchups: list = field(default_factory=list)
    example_game: Optional[str] = None
