"""Helpers shared by the agent nodes: dependencies, context building, records."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

import config
from evaluation.scoring import composite_score, meets_all_criteria
from game_engine.ruleset import MECHANICS_CATALOGUE
from tools.context import EvalContext


@dataclass
class Deps:
    """Injected dependencies (real LLMs in production, scripted models in tests)."""

    model_factory: Callable[[str], object]          # agent name -> chat model
    rag_store: object = None                         # None = default persisted Chroma store
    max_retries: int = config.LLM_MAX_RETRIES
    progress: Optional[Callable[[str], None]] = None
    sim_workers: Optional[int] = None
    extra: dict = field(default_factory=dict)


def default_model_factory(agent: str):
    from utils.llm import get_chat_model

    # the Designer benefits from some creativity; analysts should be deterministic
    temperature = config.LLM_TEMPERATURE if agent == "designer" else 0.0
    return get_chat_model(temperature=temperature)


def make_context(state, deps: Deps) -> EvalContext:
    ctx = EvalContext(ruleset=state.current_ruleset,
                      sim_config=config.simulation_config(state.sim_profile, seed=state.seed, workers=deps.sim_workers),
                      thresholds=config.BALANCE_THRESHOLDS, fun_config=config.FUN_CONFIG)
    ctx.validation = state.validation
    ctx.sim = getattr(state, "simulation", None)
    ctx.balance = state.balance_stats
    ctx.fun = state.fun_metrics
    return ctx


def compact_json(model, exclude=None) -> str:
    return json.dumps(model.model_dump(mode="json", exclude=exclude or set()), separators=(",", ":"))


def history_table(history) -> str:
    if not history:
        return "(no previous versions)"
    rows = ["iter | name | outcome | P1 share decisive | draw rate | avg turns | fun score | weakest | composite"]
    for r in history:
        f = lambda v, p=".2f": "-" if v is None else format(v, p)  # noqa: E731
        rows.append(f"{r.iteration} | {r.name} | {r.outcome} | {f(r.first_player_share)} | {f(r.draw_rate)} | "
                    f"{f(r.avg_turns, '.1f')} | {f(r.fun_score, '.1f')} | {r.weakest_aspect or '-'} | {r.composite:.1f}")
        turn, end = r.ruleset.turn, r.ruleset.end
        rows.append(f"  first_turn_actions={turn.first_turn_actions}, actions_per_turn={turn.actions_per_turn}, "
                    f"pie_rule={turn.pie_rule}, komi={end.komi:g}, max_turns={end.max_turns}")
        if r.changes_summary:
            rows.append("  Changes: " + "; ".join(r.changes_summary)[:360])
        if r.validation_errors:
            rows.append("  Validation errors: " + "; ".join(r.validation_errors)[:450])
        if r.simulation_reused_from is not None:
            rows.append(f"  Mechanically equivalent; reused simulation from iteration {r.simulation_reused_from}.")
    return "\n".join(rows)


def balance_constraints(rules=None) -> str:
    knobs = MECHANICS_CATALOGUE["balance_knobs"]
    lines = [f"{field}: {knobs[field]}" for field in ("turn.pie_rule", "end.komi")]
    if rules is not None:
        if not rules.supports_pie_rule:
            lines.append("For this ruleset, keep turn.pie_rule=false. Its current mechanics do not support a pie rule.")
        if not rules.end.has_score_outcome:
            lines.append("For this ruleset, keep end.komi=0. Neither end outcome uses score.")
    return "\n".join(lines)


def best_update(state, record) -> dict:
    """Return state updates if `record` beats the best version so far (valid versions only)."""
    if not record.valid or state.playtest is not None:
        return {}
    key = (record.meets_criteria, record.composite)
    best_key = (state.best_meets_criteria, state.best_score)
    if state.best_ruleset is None or key > best_key:
        return {"best_ruleset": record.ruleset, "best_score": record.composite,
                "best_meets_criteria": record.meets_criteria, "best_iteration": record.iteration}
    return {}


def evaluation_fields(state) -> dict:
    """Numbers for an IterationRecord from the deterministic results in the state."""
    b, f = state.balance_stats, state.fun_metrics
    out = {}
    if b is not None:
        out.update(first_player_share=b.primary.first_player_decisive_share,
                   first_player_win_rate=b.primary.first_player_win_rate,
                   draw_rate=b.primary.draw_rate, balanced=b.is_balanced)
    if f is not None:
        out.update(fun_score=f.fun_score, weakest_aspect=f.weakest_aspect,
                   fun_metrics={k: round(v.normalized, 3) for k, v in f.metrics.items()})
        sim = getattr(state, "simulation", None)
        if sim is not None:
            ref = sim.matchups.get("mcts_selfplay") or sim.matchups.get("greedy_selfplay")
            out["avg_turns"] = ref.avg_turns
            out["simulation_reused_from"] = state.simulation_reused_from
            out["games_simulated"] = sim.total_games if state.simulation_reused_from is None else 0
            out["simulation_seconds"] = sim.seconds if state.simulation_reused_from is None else 0
    out["composite"] = composite_score(b, f)
    out["meets_criteria"] = meets_all_criteria(True, b, f, state.min_fun_score)
    return out


def agent_updates(run, extra_errors=None) -> dict:
    """Common partial-state updates after an agent run."""
    return {
        "messages": run.messages,
        "message_log": run.records,
        "errors": [f"[{run.agent}] {n}" for n in run.notes] + list(extra_errors or []),
    }
