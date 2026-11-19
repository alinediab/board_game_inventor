"""Helpers shared by the agent nodes: dependencies, context building, records."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

import config
from evaluation.scoring import composite_score, meets_all_criteria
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
    return "\n".join(rows)


def best_update(state, record) -> dict:
    """Return state updates if `record` beats the best version so far (valid versions only)."""
    if not record.valid:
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
            out["games_simulated"] = sim.total_games
            out["simulation_seconds"] = sim.seconds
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
