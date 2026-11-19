"""Agent 3 - Balance Analyst (LLM, tools: balance statistics, custom matchups, balance RAG)."""
from __future__ import annotations

from graph.state import AgentFeedback, IterationRecord
from tools.balance_tool import make_balance_tool
from tools.rag_tool import make_rag_tool
from tools.simulation_tool import make_matchup_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, best_update, compact_json, evaluation_fields, make_context
from .schemas import BalanceReport

SYSTEM_PROMPT = """You are the BALANCE ANALYST. You judge whether a two-player game is fair, using ONLY real simulation statistics.

Always:
1. Call `get_balance_statistics` and read the verdict, the violations, the primary matchup (greedy self-play) and the 95% confidence intervals.
2. Call `search_balance_knowledge` once to ground your diagnosis in balance principles (e.g. compensation mechanisms).
3. Optionally call `run_custom_matchup` ONCE if a specific hypothesis needs more evidence (keep n_games small for MCTS).

Then write the report:
- Quote exact numbers from the tool output in supporting_statistics (win rates, draw rate, share of decisive games, CI, sample sizes).
- Explain the most likely cause in terms of the actual rules (tempo, line length vs board size, race length, compensation...).
- Suggest concrete modifications using ONLY supported RuleSet fields (e.g. turn.first_turn_actions, turn.pie_rule, end.komi with a score outcome, placement.second_player_extra_reserve, board size, win-condition length).
- Be honest about limitations: a 50% split between simulated agents is evidence, not proof, of fairness. Lower your confidence when samples are small or agent types disagree."""


def build_task(state) -> str:
    r = state.current_ruleset
    return (f"Analyse the fairness of iteration {state.iteration}: '{r.name}'.\nRuleSet: {compact_json(r)}\n"
            f"Designer's change log: {state.designer_changes}")


DIRECTION_TO_ASSESSMENT = {"none": "balanced", "first_player": "first_player_advantage",
                           "second_player": "second_player_advantage", "drawish": "drawish"}


def fallback_report(stats) -> BalanceReport:
    p = stats.primary
    return BalanceReport(
        fairness_assessment=DIRECTION_TO_ASSESSMENT[stats.imbalance_direction],
        identified_imbalance="; ".join(stats.violations) or "none",
        supporting_statistics=[f"{p.matchup}: P1 {p.first_player_win_rate:.1%}, P2 {p.second_player_win_rate:.1%}, "
                               f"draws {p.draw_rate:.1%} over {p.games} games"],
        likely_cause="(deterministic fallback - no LLM diagnosis available)",
        suggested_modifications=["Consider turn.first_turn_actions < actions_per_turn, the pie rule or komi."]
        if stats.imbalance_direction == "first_player" else [],
        confidence="low")


def balance_analyst_node(state, deps: Deps) -> dict:
    ctx = make_context(state, deps)
    stats = state.balance_stats
    tools = [make_balance_tool(ctx), make_matchup_tool(ctx), make_rag_tool("balance", store=deps.rag_store)]
    updates: dict = {"status": "analysing_balance", "route_log": ["balance_analyst"]}
    try:
        run = run_agent("Balance Analyst", deps.model_factory("balance_analyst"), SYSTEM_PROMPT, build_task(state),
                        BalanceReport, state.iteration, tools=tools, required_tools=["get_balance_statistics"],
                        max_retries=deps.max_retries, verbose=state.verbose)
        report: BalanceReport = run.output
        updates.update(agent_updates(run))
        updates["llm_calls"] = state.llm_calls + run.llm_calls
    except AgentFailure as exc:
        report = fallback_report(stats)
        updates["errors"] = [f"[Balance Analyst] {exc} -> deterministic fallback report"]
    # The routing decision is made from the statistics, not from the LLM's wording.
    verdict = DIRECTION_TO_ASSESSMENT[stats.imbalance_direction]
    if report.fairness_assessment != verdict:
        updates.setdefault("errors", [])
        updates["errors"] = updates["errors"] + [
            f"[Balance Analyst] LLM assessment '{report.fairness_assessment}' differs from the threshold verdict "
            f"'{verdict}'; the verdict is used for routing"]
        report.fairness_assessment = verdict
    updates["balance_report"] = report
    if not stats.is_balanced:
        record = IterationRecord(iteration=state.iteration, name=state.current_ruleset.name,
                                 fingerprint=state.current_ruleset.fingerprint(), ruleset=state.current_ruleset,
                                 valid=True, outcome="rejected_balance", changes_summary=state.designer_changes,
                                 **evaluation_fields(state))
        updates["history"] = [record]
        updates.update(best_update(state, record))
        updates["feedback"] = [AgentFeedback(agent="Balance Analyst", iteration=state.iteration,
                                             summary=f"UNBALANCED ({verdict}): {report.identified_imbalance} "
                                                     f"Likely cause: {report.likely_cause}",
                                             suggestions=report.suggested_modifications)]
    else:
        updates["feedback"] = [AgentFeedback(agent="Balance Analyst", iteration=state.iteration,
                                             summary=f"Balanced. {report.identified_imbalance}",
                                             suggestions=report.suggested_modifications[:2])]
    return updates
