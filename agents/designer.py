"""Agent 1 - Game Designer (LLM, tools: design RAG + supported-mechanics catalogue)."""
from __future__ import annotations

import json

from game_engine.examples import seed_design
from game_engine.ruleset import SUPPORTED_LIMITS
from tools.design_tools import make_mechanics_tool
from tools.rag_tool import make_rag_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, compact_json, history_table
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

When revising after feedback:
- Fix the specific problems reported by the Rules Lawyer, the Balance Analyst and the Fun Critic. Prioritise blocking errors, then fairness, then the weakest fun metric.
- Change one to three things at a time and PRESERVE mechanics that the evaluation shows are working, so improvements can be attributed.
- If the latest version scored worse than the best version, start again from the best version.
- Keep the game's name unless the game changes fundamentally; explain every change in changes_summary.
"""


def build_task(state) -> str:
    parts = [f"DESIGN BRIEF: {state.design_brief}", f"This is design iteration {state.iteration + 1} "
             f"of at most {state.max_iterations}. Target: balanced (Player 1 wins 45-55% of decisive games) and "
             f"Fun Score >= {state.min_fun_score:.0f}/100."]
    if state.user_feedback:
        parts.append(f"FOLLOW-UP REQUEST FROM THE USER (highest priority): {state.user_feedback}")
    if state.current_ruleset is None:
        parts.append("There is no previous version: invent a new game.")
        return "\n\n".join(parts)
    parts.append("LATEST VERSION (RuleSet JSON):\n" + compact_json(state.current_ruleset))
    if state.best_ruleset is not None and state.best_ruleset != state.current_ruleset:
        parts.append(f"BEST VERSION SO FAR (iteration {state.best_iteration}, composite {state.best_score:.1f}):\n"
                     + compact_json(state.best_ruleset))
    parts.append("EVALUATION HISTORY:\n" + history_table(state.history))
    last_iter = state.history[-1].iteration if state.history else state.iteration
    fb = [f for f in state.feedback if f.iteration == last_iter]
    if fb:
        lines = []
        for f in fb:
            lines.append(f"- {f.agent}: {f.summary}")
            lines.extend(f"    * {s}" for s in f.suggestions)
        parts.append("FEEDBACK ON THE LATEST VERSION:\n" + "\n".join(lines))
    parts.append("Produce the improved version now.")
    return "\n\n".join(parts)


def designer_node(state, deps: Deps) -> dict:
    iteration = state.iteration + 1
    tools = [make_rag_tool("designer", store=deps.rag_store)]
    if state.current_ruleset is None or iteration == 1:
        tools.insert(0, make_mechanics_tool())
    model = deps.model_factory("designer")
    base = {"iteration": iteration, "status": "designing", "route_log": [f"designer (iteration {iteration})"],
            "user_feedback": None, "validation": None, "validation_report": None, "simulation": None,
            "simulation_ok": False, "balance_stats": None, "balance_report": None, "fun_metrics": None,
            "fun_report": None}
    try:
        run = run_agent("Game Designer", model, SYSTEM_PROMPT, build_task(state), DesignerOutput, iteration,
                        tools=tools, max_retries=deps.max_retries, verbose=state.verbose)
    except AgentFailure as exc:
        # Recovery: keep a usable game instead of crashing the graph.
        fallback = state.best_ruleset or state.current_ruleset or seed_design()
        label = "best/previous version" if (state.best_ruleset or state.current_ruleset) else "built-in seed design"
        return {**base, "current_ruleset": fallback, "designer_changes": [f"LLM failure - reusing {label}"],
                "consecutive_failures": state.consecutive_failures + 1,
                "errors": [f"[Game Designer] {exc} -> reusing {label}"]}
    out: DesignerOutput = run.output
    return {**base, **agent_updates(run), "current_ruleset": out.ruleset,
            "designer_changes": out.changes_summary or ["new design"], "consecutive_failures": 0,
            "llm_calls": state.llm_calls + run.llm_calls}
