"""Agent 4 - Fun Critic (LLM, tools: fun metrics + engagement RAG)."""
from __future__ import annotations

from graph.playtest import revision_regression
from graph.state import AgentFeedback, IterationRecord
from tools.fun_metrics_tool import make_fun_metrics_tool
from tools.rag_tool import make_rag_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, best_update, compact_json, evaluation_fields, make_context
from .schemas import FunReport, MetricReading

SYSTEM_PROMPT = """You are the FUN CRITIC. You evaluate whether a game has measurable characteristics associated with interesting play. You never invent scores: every number comes from the `compute_fun_metrics` tool, which computes them in Python from simulated games.

Always:
1. Call `compute_fun_metrics`. Read each normalized metric, its note, reliability flags, the agency factor and the Fun Score.
2. Call `search_engagement_knowledge` with a query about the weakest aspect (e.g. "how to create comeback potential", "games decided too early").

Then:
- Report the metrics and Fun Score exactly as computed.
- Identify the weakest gameplay characteristic (normally the tool's weakest_aspect; you may pick another if you justify it with the numbers).
- Diagnose which specific rule or mechanic in the RuleSet most likely causes it.
- Suggest ONE concrete modification using supported RuleSet fields that should improve the weakest aspect without breaking balance.
- Remember: these are proxies, not proof of human enjoyment. Unreliable metrics mean "not enough evidence", not "bad"."""


def build_task(state) -> str:
    r = state.current_ruleset
    return (f"Critique iteration {state.iteration}: '{r.name}'. Minimum Fun Score to accept: {state.min_fun_score:.0f}.\n"
            f"RuleSet: {compact_json(r)}\nBalance verdict: {state.balance_report.identified_imbalance if state.balance_report else 'n/a'}")


def fallback_report(fun) -> FunReport:
    w = fun.metrics[fun.weakest_aspect]
    return FunReport(metrics=[], fun_score=fun.fun_score, weakest_aspect=fun.weakest_aspect,
                     diagnosis="(deterministic fallback - no LLM diagnosis available)",
                     supporting_evidence=[f"{w.name}: {w.normalized:.2f} ({w.note})"],
                     suggested_modification=f"Improve {fun.weakest_aspect}.")


def fun_critic_node(state, deps: Deps) -> dict:
    ctx = make_context(state, deps)
    fun = state.fun_metrics
    tools = [make_fun_metrics_tool(ctx), make_rag_tool("fun", store=deps.rag_store)]
    updates: dict = {"status": "analysing_fun", "route_log": ["fun_critic"]}
    errors = []
    try:
        run = run_agent("Fun Critic", deps.model_factory("fun_critic"), SYSTEM_PROMPT, build_task(state), FunReport,
                        state.iteration, tools=tools, required_tools=["compute_fun_metrics"],
                        max_retries=deps.max_retries, verbose=state.verbose)
        report: FunReport = run.output
        updates.update(agent_updates(run))
        errors = updates.pop("errors", [])
        updates["llm_calls"] = state.llm_calls + run.llm_calls
    except AgentFailure as exc:
        updates["message_log"] = exc.records
        report = fallback_report(fun)
        errors.append(f"[Fun Critic] {exc} -> deterministic fallback report")
    # Numbers always come from the Python computation.
    if abs(report.fun_score - fun.fun_score) > 0.05:
        errors.append(f"[Fun Critic] LLM reported Fun Score {report.fun_score} but the tool computed "
                      f"{fun.fun_score}; the computed value is used")
    report.fun_score = fun.fun_score
    report.metrics = [MetricReading(name=k, normalized=round(v.normalized, 3), note=v.note) for k, v in fun.metrics.items()]
    if report.weakest_aspect not in fun.metrics:
        report.weakest_aspect = fun.weakest_aspect
    updates["fun_report"] = report
    updates["errors"] = errors
    passed = fun.fun_score >= state.min_fun_score
    fields = evaluation_fields(state)
    fields["weakest_aspect"] = report.weakest_aspect
    record = IterationRecord(iteration=state.iteration, name=state.current_ruleset.name,
                             fingerprint=state.current_ruleset.fingerprint(), ruleset=state.current_ruleset,
                             valid=True, outcome="accepted" if passed else "rejected_fun",
                             changes_summary=state.designer_changes, **fields)
    if state.playtest and passed:
        record.playtest_regression = revision_regression(state, record)
        if record.playtest_regression:
            record.outcome = "rejected_playtest"
    updates["history"] = [record]
    updates.update(best_update(state, record))
    updates["feedback"] = [AgentFeedback(
        agent="Fun Critic", iteration=state.iteration,
        summary=(f"Fun Score {fun.fun_score:.1f} ({'meets' if passed else 'below'} the minimum "
                 f"{state.min_fun_score:.0f}). Weakest: {report.weakest_aspect}. Diagnosis: {report.diagnosis}"),
        suggestions=[report.suggested_modification] + ([record.playtest_regression] if record.playtest_regression else []))]
    return updates
