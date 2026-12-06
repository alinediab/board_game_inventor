"""Agent 1 - Game Designer (LLM, tools: design RAG + supported-mechanics catalogue)."""
from __future__ import annotations

import json

from game_engine.examples import seed_design
from game_engine.ruleset import SUPPORTED_LIMITS
from graph.playtest import investigation_prompt
from tools.design_tools import make_mechanics_tool
from tools.rag_tool import make_rag_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, balance_constraints, compact_json, history_table
from .schemas import DesignerOutput

SYSTEM_PROMPT = f"""You are the GAME DESIGNER in a team of AI agents that invents two-player abstract board games and improves them through simulation.

Your output is a structured RuleSet that a Python game engine executes directly. The engine supports ONLY the mechanics returned by the tool `list_supported_mechanics`; anything else is impossible. Supported limits: {json.dumps(SUPPORTED_LIMITS)}.

How you work:
1. On a new design, call `list_supported_mechanics` once to see the building blocks.
2. Call `search_design_knowledge` with one or two focused queries about the specific problem you are solving (e.g. "reduce first-player advantage in k-in-a-row games", "create comeback potential in race games"). Ground your decisions in what you retrieve.
3. Produce the RuleSet.

Design rules:
- Create an ORIGINAL game: combine mechanics in a new way. Do not submit an unmodified copy of tic-tac-toe, Connect Four, Gomoku, checkers or Breakthrough.
- Keep it elegant: 1-3 piece types, at most 3 win conditions, rules explainable in one page.
- Every game must be able to end: set end.max_turns (6-300) and sensible outcomes.
- Symbols must be single distinct letters. For symmetric starts use mirror_setup=true and list player 0 entries only.
- 'forward' means towards the opponent; row 0 is Player 1's home row.
- For a far-row race, test the opening for an instant win. Placing a qualifying piece directly on the far row
  wins, and adjacency placement allows the first piece anywhere on an empty board. Home-row-only placement
  is unsupported. Use mirrored setup near the home rows with placement disabled, or choose another win condition.

When revising after feedback:
- Fix blocking validation errors while carrying forward the original improvement objective and the latest measured imbalance.
- When one change is invalid, remove or replace that change and preserve independent fixes that address the evidence. Do not restore a measured failure just to make the rules valid.
- Use the revision history to avoid repeating rejected mechanics or proposing cosmetic edits as a different solution.
- Change one to three things at a time and PRESERVE mechanics that the evaluation shows are working, so improvements can be attributed.
- If a measured result regressed, use the best version as a starting point for a new executable change.
- Keep the game's name unless the game changes fundamentally; explain every change in changes_summary.
"""


def build_task(state) -> str:
    parts = [f"DESIGN BRIEF: {state.design_brief}", f"This is design iteration {state.iteration + 1} "
             f"of at most {state.max_iterations}. Target: balanced (Player 1 wins 45-55% of decisive games) and "
             f"Fun Score >= {state.min_fun_score:.0f}/100.", balance_constraints(state.current_ruleset)]
    if state.user_feedback:
        parts.append(f"FOLLOW-UP REQUEST FROM THE USER (highest priority): {state.user_feedback}")
    if state.playtest:
        parts.append(investigation_prompt(state.playtest, state.playtest_baseline, state.playtest_probe))
    if state.current_ruleset is None:
        parts.append("There is no previous version: invent a new game.")
        return "\n\n".join(parts)
    parts.append("LATEST VERSION (RuleSet JSON):\n" + compact_json(state.current_ruleset))
    if state.best_ruleset is not None and state.best_ruleset != state.current_ruleset:
        parts.append(f"BEST VERSION SO FAR (iteration {state.best_iteration}, composite {state.best_score:.1f}):\n"
                     + compact_json(state.best_ruleset))
    parts.append("EVALUATION HISTORY:\n" + history_table(state.history))
    latest_by_agent = {f.agent: f for f in state.feedback}
    if latest_by_agent:
        lines = [f"- Iteration {f.iteration}, {f.agent}: {f.summary} "
                 + " ".join(f.suggestions[:3]) for f in latest_by_agent.values()]
        parts.append("LATEST FEEDBACK FROM EACH AGENT (keep measured objectives when fixing invalid revisions):\n"
                     + "\n".join(lines))
    parts.append("Produce the improved version now.")
    return "\n\n".join(parts)


def designer_node(state, deps: Deps) -> dict:
    iteration = state.iteration + 1
    tools = [make_rag_tool("designer", store=deps.rag_store)]
    if state.current_ruleset is None or iteration == 1:
        tools.insert(0, make_mechanics_tool())
    model = deps.model_factory("designer")
    base = {"iteration": iteration, "status": "designing", "route_log": [f"designer (iteration {iteration})"],
            "validation": None, "validation_report": None, "simulation": None, "simulation_summary": None,
            "simulation_ok": False, "simulation_reused_from": None, "balance_stats": None, "balance_report": None, "fun_metrics": None,
            "fun_report": None, "playtest_probe": None}
    try:
        run = run_agent("Game Designer", model, SYSTEM_PROMPT, build_task(state), DesignerOutput, iteration,
                        tools=tools, max_retries=deps.max_retries, verbose=state.verbose)
    except AgentFailure as exc:
        # Recovery: keep a usable game instead of crashing the graph.
        fallback = state.best_ruleset or state.current_ruleset or seed_design()
        label = "best/previous version" if (state.best_ruleset or state.current_ruleset) else "built-in seed design"
        return {**base, "current_ruleset": fallback, "designer_changes": [f"LLM failure - reusing {label}"],
                "message_log": exc.records,
                "consecutive_failures": state.consecutive_failures + 1,
                "errors": [f"[Game Designer] {exc} -> reusing {label}"]}
    out: DesignerOutput = run.output
    return {**base, **agent_updates(run), "current_ruleset": out.ruleset,
            "designer_changes": out.changes_summary or ["new design"], "consecutive_failures": 0,
            "llm_calls": state.llm_calls + run.llm_calls}
