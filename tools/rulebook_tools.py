"""Rulebook Writer tools: authoritative rules text and a real simulated example game."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from game_engine.describe import describe_rules
from game_engine.engine import RuleSetGame
from game_engine.players import MCTSPlayer

from .context import EvalContext


def example_game_transcript(ruleset, seed: int = 11, max_actions: int = 14, iterations: int = 100) -> str:
    """Play a real game between two MCTS players and narrate the first actions with board diagrams."""
    g = RuleSetGame(ruleset)
    players = [MCTSPlayer(seed, iterations=iterations), MCTSPlayer(seed + 1, iterations=iterations)]
    s = g.initial_state()
    lines = ["Initial position:", g.render(s)]
    shown = 0
    while not s.done:
        seat = s.to_move
        mv = players[seat].choose(g, s)
        s = g.apply(s, mv)
        shown += 1
        if shown <= max_actions:
            lines.append(f"Action {shown}: Player {seat + 1} plays {g.describe_move(mv)}")
            if shown % 4 == 0 or s.done:
                lines.append(g.render(s))
    if shown > max_actions:
        lines.append(f"... ({shown - max_actions} more actions)")
        lines.append("Final position:")
        lines.append(g.render(s))
    lines.append(f"Result after {s.turn} turns: {s.end_reason}")
    return "\n".join(lines)


def make_rules_reference_tool(ctx: EvalContext) -> StructuredTool:
    def get_rules_reference() -> str:
        """Return the authoritative plain-language rules generated directly from the final RuleSet that the
        simulator executes, plus the RuleSet JSON. The rulebook must not contain any rule that is not here."""
        return json.dumps({"rules_reference": describe_rules(ctx.ruleset),
                           "ruleset": ctx.ruleset.model_dump(mode="json")})

    return StructuredTool.from_function(func=get_rules_reference, name="get_rules_reference",
                                        description=get_rules_reference.__doc__)


def make_example_game_tool(ctx: EvalContext) -> StructuredTool:
    def get_example_game() -> str:
        """Play one real game of the final RuleSet between two MCTS players in the simulator and return the
        move-by-move transcript with ASCII board diagrams (Player 1 = upper-case, Player 2 = lower-case)."""
        if ctx.example_game is None:
            ctx.example_game = example_game_transcript(ctx.ruleset)
        return ctx.example_game

    return StructuredTool.from_function(func=get_example_game, name="get_example_game",
                                        description=get_example_game.__doc__)
