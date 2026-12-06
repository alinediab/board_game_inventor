"""Custom Game Simulation tools."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from game_engine.simulator import run_matchup, run_simulation_suite

from .context import EvalContext

MATCHUP_CAPS = {"random": 2000, "greedy": 400, "mcts": 12, "mcts_strong": 6}
STRATEGIES = tuple(MATCHUP_CAPS)


def summarize_simulation(sim) -> dict:
    return {
        "total_games": sim.total_games, "seconds": sim.seconds,
        "config": sim.config.model_dump(exclude={"workers"}),
        "matchups": {k: m.model_dump(exclude={"traces", "seconds"}) for k, m in sim.matchups.items()},
    }


def make_simulation_tool(ctx: EvalContext, progress=None) -> StructuredTool:
    def run_game_simulation() -> str:
        """Play the full simulation suite (random, greedy and MCTS matchups, both seat assignments, fixed seeds)
        for the current RuleSet in the Python game engine and return per-matchup results as JSON."""
        ctx.sim = run_simulation_suite(ctx.ruleset, ctx.sim_config, progress=progress)
        return json.dumps(summarize_simulation(ctx.sim))

    return StructuredTool.from_function(func=run_game_simulation, name="run_game_simulation",
                                        description=run_game_simulation.__doc__)


def make_matchup_tool(ctx: EvalContext, *, game=None) -> StructuredTool:
    def run_custom_matchup(strategy_a: str, strategy_b: str, n_games: int = 100) -> str:
        """Play an extra controlled experiment between two strategies on the current RuleSet, alternating who
        moves first. strategy_a/strategy_b must be one of: random, greedy, mcts, mcts_strong. n_games is capped
        (random 2000, greedy 400, mcts 12, mcts_strong 6). Use this to test a specific hypothesis."""
        a, b = strategy_a.strip().lower(), strategy_b.strip().lower()
        if a not in STRATEGIES or b not in STRATEGIES:
            return f"error: strategies must be in {STRATEGIES}"
        cap = min(MATCHUP_CAPS[a], MATCHUP_CAPS[b])
        n = max(2, min(int(n_games), cap))
        cfg = ctx.sim_config
        m = run_matchup(ctx.ruleset if game is None else game, a, b, n, seed=cfg.seed + 991 + len(ctx.extra_matchups),
                        mcts_iterations=cfg.mcts_iterations, rollout_limit=cfg.rollout_limit,
                        strong_multiplier=cfg.strong_multiplier, workers=cfg.workers)
        ctx.extra_matchups.append(m)
        d = m.model_dump(exclude={"traces"})
        assignment = "moved first" if game is None else "was assigned to Player 1"
        d["note"] = f"{n} games (requested {n_games}, cap {cap}); A {assignment} in {m.a_as_seat0} games"
        return json.dumps(d)

    return StructuredTool.from_function(func=run_custom_matchup, name="run_custom_matchup",
                                        description=run_custom_matchup.__doc__)
