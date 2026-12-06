"""Agent 3 - Balance Analyst (LLM, tools: balance statistics, custom matchups, balance RAG)."""
from __future__ import annotations

import re

from graph.playtest import investigation_prompt
from graph.state import AgentFeedback, IterationRecord
from tools.balance_tool import make_balance_tool
from tools.rag_tool import make_rag_tool
from tools.simulation_tool import make_matchup_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, balance_constraints, best_update, compact_json, evaluation_fields, make_context
from .schemas import BalanceReport

SYSTEM_PROMPT = """You are the BALANCE ANALYST. You judge whether a two-player game is fair, using ONLY real simulation statistics.

Always:
1. Call `get_balance_statistics` and read the verdict, the violations, the primary matchup (greedy self-play) and the 95% confidence intervals.
2. Call `search_balance_knowledge` once to ground your diagnosis in balance principles (e.g. compensation mechanisms).
3. Optionally call `run_custom_matchup` ONCE if a specific hypothesis needs more evidence (keep n_games small for MCTS).

Then write the report:
- Quote exact numbers from the tool output in supporting_statistics (win rates, draw rate, share of decisive games, CI, sample sizes).
- Explain the most likely cause in terms of the actual rules (tempo, line length vs board size, race length, compensation...).
- Suggest concrete modifications compatible with the current RuleSet and the listed engine restrictions. Use one recommendation per list item. A first-turn restriction can overcorrect, so use the measured direction of the advantage.
- Be honest about limitations: a 50% split between simulated agents is evidence, not proof, of fairness. Lower your confidence when samples are small or agent types disagree."""


def build_task(state) -> str:
    r = state.current_ruleset
    task = (f"Analyse the fairness of iteration {state.iteration}: '{r.name}'.\nRuleSet: {compact_json(r)}\n"
            f"Designer's change log: {state.designer_changes}\n{balance_constraints(r)}")
    if state.simulation_reused_from is not None:
        task += f"\nThe mechanics and deterministic evaluation match iteration {state.simulation_reused_from}."
    if state.playtest:
        task += "\n\n" + investigation_prompt(state.playtest, state.playtest_baseline, state.playtest_probe)
    return task


DIRECTION_TO_ASSESSMENT = {"none": "balanced", "first_player": "first_player_advantage",
                           "second_player": "second_player_advantage", "drawish": "drawish"}


def tempo_suggestions(rules, direction: str) -> list[str]:
    turn = rules.turn
    if direction == "second_player" and turn.first_turn_actions < turn.actions_per_turn:
        return [f"Test increasing turn.first_turn_actions to {turn.actions_per_turn} to restore Player 1's tempo."]
    if direction == "first_player" and turn.first_turn_actions > 1:
        return [f"Test reducing turn.first_turn_actions to {turn.first_turn_actions - 1}."]
    return []


def supported_suggestions(rules, suggestions: list[str]) -> list[str]:
    return [text for text in suggestions
            if (rules.supports_pie_rule or not re.search(r"\bpie[\s_-]*rule\b|\bswap\s+sides\b", text, re.I))
            and (rules.end.has_score_outcome or not re.search(r"\bkomi\b", text, re.I))]


def fallback_report(stats, rules) -> BalanceReport:
    p = stats.primary
    return BalanceReport(
        fairness_assessment=DIRECTION_TO_ASSESSMENT[stats.imbalance_direction],
        identified_imbalance="; ".join(stats.violations) or "none",
        supporting_statistics=[f"{p.matchup}: P1 {p.first_player_win_rate:.1%}, P2 {p.second_player_win_rate:.1%}, "
                               f"draws {p.draw_rate:.1%} over {p.games} games"],
        likely_cause="(deterministic fallback - no LLM diagnosis available)",
        suggested_modifications=tempo_suggestions(rules, stats.imbalance_direction),
        confidence="low")


def balance_analyst_node(state, deps: Deps) -> dict:
    ctx = make_context(state, deps)
    stats = state.balance_stats
    tools = [make_balance_tool(ctx), make_rag_tool("balance", store=deps.rag_store)]
    if state.simulation_reused_from is None:
        tools.append(make_matchup_tool(ctx))
    updates: dict = {"status": "analysing_balance", "route_log": ["balance_analyst"]}
    try:
        run = run_agent("Balance Analyst", deps.model_factory("balance_analyst"), SYSTEM_PROMPT, build_task(state),
                        BalanceReport, state.iteration, tools=tools, required_tools=["get_balance_statistics"],
                        max_retries=deps.max_retries, verbose=state.verbose)
        report: BalanceReport = run.output
        updates.update(agent_updates(run))
        updates["llm_calls"] = state.llm_calls + run.llm_calls
    except AgentFailure as exc:
        updates["message_log"] = exc.records
        report = fallback_report(stats, ctx.ruleset)
        updates["errors"] = [f"[Balance Analyst] {exc} -> deterministic fallback report"]
    # The routing decision is made from the statistics, not from the LLM's wording.
    verdict = DIRECTION_TO_ASSESSMENT[stats.imbalance_direction]
    if report.fairness_assessment != verdict:
        updates.setdefault("errors", [])
        updates["errors"] = updates["errors"] + [
            f"[Balance Analyst] LLM assessment '{report.fairness_assessment}' differs from the threshold verdict "
            f"'{verdict}'; the verdict is used for routing"]
        report.fairness_assessment = verdict
    report.suggested_modifications = (supported_suggestions(ctx.ruleset, report.suggested_modifications)
                                      or tempo_suggestions(ctx.ruleset, stats.imbalance_direction))
    updates["balance_report"] = report
    if not stats.is_balanced:
        record = IterationRecord(iteration=state.iteration, name=state.current_ruleset.name,
                                 fingerprint=state.current_ruleset.fingerprint(), ruleset=state.current_ruleset,
                                 valid=True, outcome="rejected_balance", changes_summary=state.designer_changes,
                                 **evaluation_fields(state))
        updates["history"] = [record]
        updates.update(best_update(state, record))
        share = stats.primary.first_player_decisive_share
        evidence = f"P1 won {share:.1%} of decisive greedy self-play games. " if share is not None else ""
        updates["feedback"] = [AgentFeedback(agent="Balance Analyst", iteration=state.iteration,
                                             summary=f"UNBALANCED ({verdict}). {evidence}{report.identified_imbalance} "
                                                     f"Likely cause: {report.likely_cause}",
                                             suggestions=report.suggested_modifications)]
    else:
        updates["feedback"] = [AgentFeedback(agent="Balance Analyst", iteration=state.iteration,
                                             summary=f"Balanced. {report.identified_imbalance}",
                                             suggestions=report.suggested_modifications[:2])]
    return updates
