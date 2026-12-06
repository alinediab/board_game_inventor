"""Game Simulator node (deterministic, no LLM). Invokes the custom simulation tool."""
from __future__ import annotations

import json
import traceback

from evaluation.balance_metrics import compute_balance_statistics
from evaluation.fun_metrics import compute_fun_metrics
from graph.playtest import probe_position
from graph.state import AgentFeedback, CachedSimulation, IterationRecord
from tools.simulation_tool import make_simulation_tool, summarize_simulation

from .common import Deps, make_context


def simulator_node(state, deps: Deps) -> dict:
    ctx = make_context(state, deps)
    fingerprint = ctx.ruleset.fingerprint()
    cache_key = f"{fingerprint}:{ctx.sim_config.model_dump_json()}"
    cached = state.simulation_cache.get(cache_key)
    updates = {"status": "simulating", "simulation_ok": True}
    if cached:
        ctx.sim = cached.results
        summary = summarize_simulation(ctx.sim)
        summary["reused_from_iteration"] = cached.iteration
        message = f"Mechanically equivalent to iteration {cached.iteration} with the same simulation configuration and seed."
        updates.update(route_log=[f"simulator (reused iteration {cached.iteration})"],
                       feedback=[AgentFeedback(agent="Game Simulator", iteration=state.iteration, summary=message,
                                               suggestions=["Try a change to the executable rules."])])
        if deps.progress:
            deps.progress(message)
    else:
        tool = make_simulation_tool(ctx, progress=deps.progress)
        if state.verbose:
            c = ctx.sim_config
            print(f"\n[Game Simulator | iter {state.iteration}] invoking tool run_game_simulation "
                  f"(profile={state.sim_profile}, seed={c.seed}, workers={c.workers}, MCTS iterations={c.mcts_iterations})")
        try:
            summary = json.loads(tool.invoke({}))
        except Exception as exc:  # noqa: BLE001 - an engine error must not crash the workflow
            err = f"[Game Simulator] simulation failed: {type(exc).__name__}: {exc}"
            rec = IterationRecord(iteration=state.iteration, name=ctx.ruleset.name, fingerprint=fingerprint,
                                  ruleset=ctx.ruleset, valid=True, outcome="simulation_failed",
                                  validation_errors=[str(exc)], changes_summary=state.designer_changes)
            return {"status": "simulating", "simulation_ok": False, "route_log": ["simulator (FAILED)"],
                    "errors": [err, traceback.format_exc(limit=3)], "history": [rec],
                    "feedback": [AgentFeedback(agent="Game Simulator", iteration=state.iteration,
                                               summary=f"The engine raised an error while playing this RuleSet: {exc}",
                                               suggestions=["Simplify the mechanics that interact in unusual ways."])]}
        updates.update(route_log=["simulator"], total_games_simulated=state.total_games_simulated + ctx.sim.total_games,
                       simulation_cache={**state.simulation_cache,
                                         cache_key: CachedSimulation(iteration=state.iteration, results=ctx.sim)})
    sim = ctx.sim
    balance = compute_balance_statistics(sim, ctx.thresholds)
    fun = compute_fun_metrics(sim, ctx.fun_config)
    if state.verbose:
        print(f"[Game Simulator | iter {state.iteration}] tool result: {sim.total_games} games in {sim.seconds:.1f}s; "
              + ", ".join(f"{k}: {m['seat0_wins']}-{m['seat1_wins']}-{m['draws']}" for k, m in summary["matchups"].items()))
    probe = probe_position(state.playtest, ctx) if state.playtest else None
    return {**updates, "simulation": sim, "simulation_summary": summary,
            "balance_stats": balance, "fun_metrics": fun, "playtest_probe": probe,
            "simulation_reused_from": cached.iteration if cached else None}
