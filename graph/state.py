"""
LangGraph state: a Pydantic BaseModel shared by every node.

Nodes return *partial updates* (dicts with only the fields they change).
Fields annotated with a reducer are merged instead of overwritten:
  * operator.add  -> lists that grow over the run (history, feedback, logs)
  * add_messages  -> LangChain conversation messages of all agents
The whole state is checkpointed by MemorySaver after every node, keyed by the
thread_id passed in the run config.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from agents.schemas import BalanceReport, FunReport, RulesValidationReport
from evaluation.balance_metrics import BalanceStatistics
from evaluation.fun_metrics import FunMetrics
from game_engine.ruleset import RuleSet
from game_engine.simulator import SimulationResults
from game_engine.validator import ValidationResult
from .playtest import PlaytestReport

Status = Literal["running", "designing", "validating", "simulating", "analysing_balance", "analysing_fun",
                 "finalising", "writing_rulebook", "completed", "completed_max_iterations",
                 "completed_fallback", "failed"]


class IterationRecord(BaseModel):
    """One evaluated version of the game (kept for comparison and plots)."""

    iteration: int
    name: str
    fingerprint: str
    ruleset: RuleSet
    valid: bool
    outcome: Literal["rejected_by_rules_lawyer", "simulation_failed", "rejected_balance", "rejected_fun",
                     "rejected_playtest", "accepted"]
    validation_errors: list[str] = Field(default_factory=list)
    first_player_share: Optional[float] = None
    first_player_win_rate: Optional[float] = None
    draw_rate: Optional[float] = None
    avg_turns: Optional[float] = None
    balanced: Optional[bool] = None
    fun_score: Optional[float] = None
    fun_metrics: dict[str, float] = Field(default_factory=dict)
    weakest_aspect: Optional[str] = None
    composite: float = 0.0
    meets_criteria: bool = False
    games_simulated: int = 0
    simulation_seconds: float = 0.0
    simulation_reused_from: Optional[int] = None
    changes_summary: list[str] = Field(default_factory=list)
    playtest_regression: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return self.valid and self.meets_criteria and not self.playtest_regression


class AgentFeedback(BaseModel):
    agent: str
    iteration: int
    summary: str
    suggestions: list[str] = Field(default_factory=list)


class CachedSimulation(BaseModel):
    iteration: int
    results: SimulationResults


class GameDesignState(BaseModel):
    # ---------------------------------------------------------- run inputs
    design_brief: str = "Invent an original, easy-to-learn two-player abstract strategy game."
    user_feedback: Optional[str] = None           # follow-up request on the same thread (checkpoint continuity)
    follow_up_from_iteration: int = 0             # versions after this iteration answer the latest follow-up
    playtest: Optional[PlaytestReport] = None
    playtest_baseline: dict = Field(default_factory=dict)
    playtest_probe: Optional[dict] = None
    playtest_incumbent: Optional[IterationRecord] = None
    playtest_retained: Optional[str] = None
    max_iterations: int = 5
    min_fun_score: float = 70.0
    sim_profile: str = "standard"
    seed: int = 7
    verbose: bool = True

    # ------------------------------------------------------ current version
    iteration: int = 0
    current_ruleset: Optional[RuleSet] = None
    designer_changes: list[str] = Field(default_factory=list)
    validation: Optional[ValidationResult] = None          # deterministic tool result
    validation_report: Optional[RulesValidationReport] = None  # Rules Lawyer (structured output)
    simulation: Optional[SimulationResults] = None         # full results incl. MCTS traces (deterministic)
    simulation_summary: Optional[dict] = None              # compact per-matchup results
    simulation_ok: bool = False
    simulation_reused_from: Optional[int] = None
    simulation_cache: dict[str, CachedSimulation] = Field(default_factory=dict)
    balance_stats: Optional[BalanceStatistics] = None      # deterministic tool result
    balance_report: Optional[BalanceReport] = None         # Balance Analyst (structured output)
    fun_metrics: Optional[FunMetrics] = None               # deterministic tool result
    fun_report: Optional[FunReport] = None                 # Fun Critic (structured output)

    # ----------------------------------------------------------- history
    history: Annotated[list[IterationRecord], operator.add] = Field(default_factory=list)
    feedback: Annotated[list[AgentFeedback], operator.add] = Field(default_factory=list)
    best_ruleset: Optional[RuleSet] = None
    best_score: float = -1.0
    best_meets_criteria: bool = False
    best_iteration: Optional[int] = None

    # ------------------------------------------------------- conversation
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    message_log: Annotated[list[dict], operator.add] = Field(default_factory=list)

    # ------------------------------------------------------------ output
    final_ruleset: Optional[RuleSet] = None
    final_rulebook: Optional[str] = None

    # ---------------------------------------------------- control / errors
    status: Status = "running"
    route_log: Annotated[list[str], operator.add] = Field(default_factory=list)
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)
    consecutive_failures: int = 0
    llm_calls: int = 0
    total_games_simulated: int = 0
