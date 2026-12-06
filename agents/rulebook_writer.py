"""Agent 5 - Rulebook Writer (LLM, tools: rules reference, real example game, rulebook RAG)."""
from __future__ import annotations

from game_engine.describe import describe_rules
from tools.rag_tool import make_rag_tool
from tools.rulebook_tools import make_example_game_tool, make_rules_reference_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, make_context
from .schemas import Rulebook

SYSTEM_PROMPT = """You are the RULEBOOK WRITER. You write a complete, friendly rulebook for someone who has never seen the game.

Always:
1. Call `get_rules_reference` - it is the authoritative description of exactly what the simulator executes.
2. Call `get_example_game` - a real game played by the simulator; narrate it in gameplay_example.
3. Optionally call `search_rulebook_guidance` for structure and style.

Strict accuracy rules:
- Describe every rule in the reference and NOTHING that is not in it. Never add mechanics, exceptions or variants.
- Keep the reference's numbers (board size, reserve sizes, line lengths, turn limit, komi) exactly.
- Use the reference's coordinate system (columns a.., rows 0.., row 0 = Player 1's home row) in examples.
- Use one consistent name for each piece type."""

SECTION_ORDER = [
    ("Overview", "overview"), ("Objective", "objective"), ("Components", "components"),
    ("Board setup", "board_setup"), ("Initial positions", "initial_positions"), ("Players", "player_setup"),
    ("Turn sequence", "turn_sequence"), ("Legal movements and placement", "legal_movements"),
    ("Capturing", "capture_rules"), ("Special mechanics", "special_mechanics"),
    ("Winning the game", "winning_conditions"), ("Draws and the end of the game", "draw_conditions"),
    ("Example of play", "gameplay_example"), ("Strategy tips", "strategy_tips"),
]


def evaluation_appendix(state) -> str:
    lines = ["## Evaluation summary (from simulation)"]
    rec = next((r for r in reversed(state.history) if r.iteration == state.best_iteration), None)
    if rec:
        f = lambda v, p: "n/a" if v is None else format(v, p)  # noqa: E731
        lines += [f"- Selected version: iteration {rec.iteration} ({rec.outcome}), composite score {rec.composite:.1f}",
                  f"- Player 1 share of decisive games (greedy self-play): {f(rec.first_player_share, '.1%')}; "
                  f"draw rate {f(rec.draw_rate, '.1%')}; average length {f(rec.avg_turns, '.1f')} turns",
                  f"- Fun Score: {f(rec.fun_score, '.1f')} / 100 (weakest aspect: {rec.weakest_aspect})",
                  "- Metrics: " + ", ".join(f"{k} {v:.2f}" for k, v in rec.fun_metrics.items())]
    lines.append("- Limitations: all figures come from simulated agents (random, greedy and MCTS players). The Fun Score "
                 "is a set of measurable proxies for interesting play, not a measurement of human enjoyment.")
    return "\n".join(lines)


def render_rulebook(rb: Rulebook | None, ruleset, example: str, appendix: str) -> str:
    parts = [f"# {rb.title if rb else ruleset.name}"]
    if rb:
        for heading, field in SECTION_ORDER:
            text = getattr(rb, field)
            if text and text.strip():
                parts.append(f"## {heading}\n{text.strip()}")
    else:
        parts.append(f"_{ruleset.description}_\n\n(The LLM rulebook writer was unavailable; the authoritative rules "
                     "reference below is complete.)")
    parts.append("## Example game transcript (real simulator output)\n```\n" + example + "\n```")
    parts.append(describe_rules(ruleset))
    parts.append(appendix)
    return "\n\n".join(parts)


def rulebook_writer_node(state, deps: Deps) -> dict:
    ruleset = state.final_ruleset
    ctx = make_context(state, deps)
    ctx.ruleset = ruleset
    ref_tool, ex_tool = make_rules_reference_tool(ctx), make_example_game_tool(ctx)
    tools = [ref_tool, ex_tool, make_rag_tool("rulebook", store=deps.rag_store)]
    updates: dict = {"route_log": ["rulebook_writer"]}   # status was finalised by the finalize node
    rb = None
    try:
        run = run_agent("Rulebook Writer", deps.model_factory("rulebook_writer"), SYSTEM_PROMPT,
                        f"Write the rulebook for '{ruleset.name}'. Description: {ruleset.description}",
                        Rulebook, state.iteration, tools=tools,
                        required_tools=["get_rules_reference", "get_example_game"],
                        max_retries=deps.max_retries, verbose=state.verbose)
        rb = run.output
        updates.update(agent_updates(run))
        updates["llm_calls"] = state.llm_calls + run.llm_calls
    except AgentFailure as exc:
        updates["message_log"] = exc.records
        updates["errors"] = [f"[Rulebook Writer] {exc} -> deterministic rulebook"]
    example = ctx.example_game or ex_tool.invoke({})
    updates["final_rulebook"] = render_rulebook(rb, ruleset, example, evaluation_appendix(state))
    return updates
