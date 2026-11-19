"""
Pydantic schemas used with LangChain Structured Output Mode.

These are the shapes the LLM agents must return. Numerical fields that
also exist in the deterministic tool results (validity, win rates, fun
metrics) are *overwritten* by the graph nodes with the computed values, so an
LLM can explain the numbers but never change them.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from game_engine.ruleset import RuleSet


class DesignerOutput(BaseModel):
    """Game Designer: a complete executable RuleSet plus a change log."""

    ruleset: RuleSet = Field(description="The complete game definition. Only use supported mechanics.")
    changes_summary: list[str] = Field(
        default_factory=list, description="What changed compared to the previous version and why (empty for a new game).")
    preserved_mechanics: list[str] = Field(
        default_factory=list, description="Mechanics deliberately kept because the evaluation showed they work.")
    addressed_feedback: list[str] = Field(
        default_factory=list, description="Which pieces of agent feedback this version addresses.")


class RulesValidationReport(BaseModel):
    """Rules Lawyer verdict."""

    is_valid: bool = Field(description="True only if the validation tool reported no errors.")
    errors: list[str] = Field(default_factory=list, description="Critical problems that make the game unplayable or contradictory.")
    ambiguities: list[str] = Field(default_factory=list, description="Unclear or risky rules, including mismatches between the description and the executable rules.")
    suggested_corrections: list[str] = Field(default_factory=list, description="Concrete RuleSet field changes that fix the problems.")
    description_matches_rules: bool = Field(default=True, description="Does the prose description match the executable rules?")
    summary: str = Field(default="", description="Two-sentence verdict.")


class BalanceReport(BaseModel):
    """Balance Analyst interpretation of the simulation statistics."""

    fairness_assessment: Literal["balanced", "first_player_advantage", "second_player_advantage", "drawish", "inconclusive"]
    identified_imbalance: str = Field(description="What is unfair, in one or two sentences ('none' if balanced).")
    supporting_statistics: list[str] = Field(description="Exact numbers from the tool output that support the assessment.")
    likely_cause: str = Field(description="Which rule or mechanic most plausibly causes the imbalance.")
    suggested_modifications: list[str] = Field(description="Concrete, supported RuleSet changes for the Designer, most promising first.")
    confidence: Literal["low", "medium", "high"] = Field(description="Confidence given sample sizes and agreement between agent types.")


class MetricReading(BaseModel):
    name: str
    normalized: float
    note: str = ""


class FunReport(BaseModel):
    """Fun Critic analysis of the measured gameplay proxies."""

    metrics: list[MetricReading] = Field(description="The six normalized metrics exactly as reported by the tool.")
    fun_score: float = Field(description="Overall Fun Score exactly as reported by the tool.")
    weakest_aspect: str = Field(description="Name of the weakest metric (as reported by the tool unless you justify otherwise).")
    diagnosis: str = Field(description="Which rule or mechanic most likely causes the weakness, and why.")
    supporting_evidence: list[str] = Field(description="Numbers from the tool and principles from the knowledge base.")
    suggested_modification: str = Field(description="One concrete, supported RuleSet change for the Designer.")
    design_principles_used: list[str] = Field(default_factory=list, description="Titles of retrieved knowledge-base documents used.")


class Rulebook(BaseModel):
    """Player-facing rulebook. Must describe only the rules in the Rules Reference."""

    title: str
    overview: str = Field(description="One paragraph: what the game is about.")
    objective: str
    components: str
    board_setup: str
    initial_positions: str
    player_setup: str = Field(description="Who plays which side and who moves first.")
    turn_sequence: str
    legal_movements: str = Field(description="Placement and movement rules for every piece type.")
    capture_rules: str
    special_mechanics: str = Field(description="Promotion, pie rule, forced capture, first-turn rules... or 'None'.")
    winning_conditions: str
    draw_conditions: str = Field(description="Draws, turn limit, no-legal-move rule and scoring.")
    gameplay_example: str = Field(description="Narrate the provided real example game in plain language.")
    strategy_tips: str = Field(default="", description="Two or three tips grounded in the evaluation results.")
