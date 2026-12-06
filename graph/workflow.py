"""
The LangGraph workflow that coordinates the agents.

    START -> designer -> rules_lawyer -[valid]-> simulator -> balance_analyst -[balanced]-> fun_critic
                ^             |                     |              |                          |
                |          [invalid]             [error]      [unbalanced]             [fun < minimum]
                +-------------+---------------------+--------------+--------------------------+
    (every "back to designer" edge becomes "finalize" once the iteration budget is used up)
    fun_critic -[fun >= minimum]-> finalize -> rulebook_writer -> END

The compiled graph uses MemorySaver; every run is identified by a thread_id so
it can be inspected (get_state / get_state_history) and continued with a
follow-up request on the same thread.
"""
from __future__ import annotations

import uuid
from typing import Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.balance_analyst import balance_analyst_node
from agents.common import Deps, default_model_factory
from agents.designer import designer_node
from agents.fun_critic import fun_critic_node
from agents.rulebook_writer import rulebook_writer_node
from agents.rules_lawyer import rules_lawyer_node
from agents.simulator_node import simulator_node
from game_engine.examples import seed_design
from game_engine.validator import validate_ruleset

from .playtest import revision_regression
from .routing import (route_after_balance, route_after_designer, route_after_finalize, route_after_fun,
                      route_after_rules, route_after_simulation)
from .state import GameDesignState


def finalize_node(state: GameDesignState) -> dict:
    """Select the best *valid* version (deterministic) and set the final status."""
    candidates = [r for r in state.history if r.valid and r.outcome != "simulation_failed" and not r.playtest_regression]
    recent = [r for r in candidates if r.iteration > state.follow_up_from_iteration]
    pool = recent or candidates
    if state.playtest:
        pool = [r for r in recent if not revision_regression(state, r)]
        if not pool:
            verdict = next((r.playtest_regression for r in reversed(state.history)
                            if r.iteration > state.follow_up_from_iteration and r.playtest_regression),
                           "No revision passed validation and acceptance.")
            status = "completed" if state.best_meets_criteria else "completed_max_iterations"
            return {"status": status, "playtest_retained": verdict,
                    "route_log": [f"finalize (kept the previous game). {verdict}"]}
    if pool:
        best = max(pool, key=lambda r: (r.meets_criteria, r.composite, -r.iteration))
        status = "completed" if best.meets_criteria else "completed_max_iterations"
        updates = {"final_ruleset": best.ruleset, "best_ruleset": best.ruleset, "best_iteration": best.iteration,
                "best_score": best.composite, "best_meets_criteria": best.meets_criteria, "status": status,
                "route_log": [f"finalize (selected iteration {best.iteration}, {status})"]}
        if state.playtest:
            updates["final_rulebook"] = None
        return updates
    # No valid version was produced: fall back to the validated built-in design, clearly labelled.
    seed = seed_design()
    if validate_ruleset(seed, smoke_games=5).is_valid:
        return {"final_ruleset": seed, "status": "completed_fallback",
                "route_log": ["finalize (no valid design - built-in fallback)"],
                "errors": ["[finalize] no valid RuleSet was produced; the built-in reference design is returned instead"]}
    return {"status": "failed", "route_log": ["finalize (failed)"], "errors": ["[finalize] no valid RuleSet"]}


def build_graph(deps: Optional[Deps] = None, checkpointer=None):
    deps = deps or Deps(model_factory=default_model_factory)
    g = StateGraph(GameDesignState)
    g.add_node("designer", lambda s: designer_node(s, deps))
    g.add_node("rules_lawyer", lambda s: rules_lawyer_node(s, deps))
    g.add_node("simulator", lambda s: simulator_node(s, deps))
    g.add_node("balance_analyst", lambda s: balance_analyst_node(s, deps))
    g.add_node("fun_critic", lambda s: fun_critic_node(s, deps))
    g.add_node("finalize", finalize_node)
    g.add_node("rulebook_writer", lambda s: rulebook_writer_node(s, deps))

    g.add_edge(START, "designer")
    g.add_conditional_edges("designer", route_after_designer, {"rules_lawyer": "rules_lawyer", "finalize": "finalize"})
    g.add_conditional_edges("rules_lawyer", route_after_rules,
                            {"simulator": "simulator", "designer": "designer", "finalize": "finalize"})
    g.add_conditional_edges("simulator", route_after_simulation,
                            {"balance_analyst": "balance_analyst", "designer": "designer", "finalize": "finalize"})
    g.add_conditional_edges("balance_analyst", route_after_balance,
                            {"fun_critic": "fun_critic", "designer": "designer", "finalize": "finalize"})
    g.add_conditional_edges("fun_critic", route_after_fun, {"designer": "designer", "finalize": "finalize"})
    g.add_conditional_edges("finalize", route_after_finalize, {"rulebook_writer": "rulebook_writer", "end": END})
    g.add_edge("rulebook_writer", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def run_config(thread_id: str, max_iterations: int) -> dict:
    # each iteration visits at most 5 nodes; + finalize + rulebook + slack
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 6 * max_iterations + 10}


def new_thread_id(prefix: str = "game") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def start_input(brief: str, max_iterations: int, min_fun_score: float, sim_profile: str, seed: int = 7,
                verbose: bool = True) -> dict:
    if max_iterations < 1:
        raise ValueError("Maximum iterations must be at least 1.")
    return {"design_brief": brief, "max_iterations": max_iterations, "min_fun_score": min_fun_score,
            "sim_profile": sim_profile, "seed": seed, "verbose": verbose, "status": "running"}


def follow_up_input(graph, thread_id: str, feedback: str, extra_iterations: int = 2) -> dict:
    """Input for continuing a finished thread: the checkpointed state is loaded and extended."""
    if extra_iterations < 1:
        raise ValueError("A follow-up requires at least 1 extra iteration.")
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snap.values or snap.next:
        raise ValueError("A follow-up requires a finished thread.")
    st = GameDesignState.model_validate(snap.values) if isinstance(snap.values, dict) else snap.values
    return {"user_feedback": feedback, "current_ruleset": st.final_ruleset or st.best_ruleset,
            "max_iterations": st.iteration + extra_iterations, "consecutive_failures": 0,
            "follow_up_from_iteration": st.iteration, "final_rulebook": None, "status": "running",
            "playtest": None, "playtest_incumbent": None, "playtest_retained": None, "playtest_baseline": {},
            "playtest_probe": None}


def get_state(graph, thread_id: str) -> GameDesignState:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    return GameDesignState.model_validate(snap.values) if isinstance(snap.values, dict) else snap.values


def checkpoint_summary(graph, thread_id: str) -> list[dict]:
    """One row per checkpoint saved by MemorySaver for this thread (newest first)."""
    rows = []
    for snap in graph.get_state_history({"configurable": {"thread_id": thread_id}}):
        v = snap.values or {}
        get = (lambda k, d=None: v.get(k, d)) if isinstance(v, dict) else (lambda k, d=None: getattr(v, k, d))
        rows.append({
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id", "")[-8:],
            "step": snap.metadata.get("step"), "source": snap.metadata.get("source"),
            "writes": list((snap.metadata.get("writes") or {}).keys()),
            "next": list(snap.next), "iteration": get("iteration", 0), "status": get("status"),
            "versions_evaluated": len(get("history", []) or []), "best_score": get("best_score"),
            "messages": len(get("messages", []) or []),
        })
    return rows
