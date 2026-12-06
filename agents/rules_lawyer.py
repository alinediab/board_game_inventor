"""Agent 2 - Rules Lawyer (LLM, tools: rule validation + executable-rules summary)."""
from __future__ import annotations

from game_engine.validator import validate_ruleset
from graph.state import AgentFeedback, IterationRecord
from tools.validation_tool import make_description_check_tool, make_validation_tool

from .base import AgentFailure, run_agent
from .common import Deps, agent_updates, make_context
from .schemas import RulesValidationReport

SYSTEM_PROMPT = """You are the RULES LAWYER. You audit a board-game RuleSet before any simulation is allowed.

Always:
1. Call `validate_current_ruleset` (deterministic semantic checks + smoke test in the real engine).
2. Call `get_executable_rules_summary` and compare the designer's prose description with the rules the engine will actually execute.

Then report:
- errors: every blocking error reported by the tool (copy them faithfully) plus any outright contradiction you find;
- ambiguities: tool warnings, risky configurations (infinite stalling, unreachable wins, trivial wins), and any statement in the description that does not match the executable rules;
- suggested_corrections: concrete changes to specific RuleSet fields.
The game is valid only if the validation tool reports no errors. You cannot declare an invalid game valid. Be precise and brief."""


def build_task(state) -> str:
    r = state.current_ruleset
    return (f"Audit iteration {state.iteration}: '{r.name}'.\nDesigner's description: {r.description}\n"
            f"Designer's change log: {state.designer_changes}")


def rules_lawyer_node(state, deps: Deps) -> dict:
    ctx = make_context(state, deps)
    ctx.validation = validate_ruleset(ctx.ruleset)       # authoritative deterministic result (cached for the tool)
    v = ctx.validation
    tools = [make_validation_tool(ctx), make_description_check_tool(ctx)]
    updates: dict = {"status": "validating", "route_log": ["rules_lawyer"], "validation": v}
    try:
        run = run_agent("Rules Lawyer", deps.model_factory("rules_lawyer"), SYSTEM_PROMPT, build_task(state),
                        RulesValidationReport, state.iteration, tools=tools,
                        required_tools=["validate_current_ruleset"], max_retries=deps.max_retries,
                        verbose=state.verbose)
        report: RulesValidationReport = run.output
        updates.update(agent_updates(run))
        updates["llm_calls"] = state.llm_calls + run.llm_calls
    except AgentFailure as exc:
        updates["message_log"] = exc.records
        report = RulesValidationReport(is_valid=v.is_valid, errors=[], summary="(deterministic fallback report)")
        updates["errors"] = [f"[Rules Lawyer] {exc} -> deterministic fallback report"]
    # Deterministic results override the LLM: it cannot validate a game the tool rejected.
    tool_errors = [f"{e.code}: {e.message}" for e in v.errors]
    llm_only = [e for e in report.errors if not any(e2.code in e or e2.message in e for e2 in v.errors)]
    if v.is_valid:
        # issues the LLM calls "errors" cannot block a game the validator accepts -> report them as ambiguities
        report.ambiguities = llm_only + report.ambiguities
        report.errors = []
    else:
        report.errors = tool_errors + llm_only
    report.is_valid = v.is_valid
    for w in v.warnings:
        txt = f"{w.code}: {w.message}"
        if not any(w.code in a for a in report.ambiguities):
            report.ambiguities.append(txt)
    if not report.suggested_corrections:
        report.suggested_corrections = [e.suggestion for e in v.errors if e.suggestion]
    updates["validation_report"] = report
    if not v.is_valid:
        record = IterationRecord(iteration=state.iteration, name=state.current_ruleset.name,
                                 fingerprint=state.current_ruleset.fingerprint(), ruleset=state.current_ruleset,
                                 valid=False, outcome="rejected_by_rules_lawyer", validation_errors=tool_errors,
                                 changes_summary=state.designer_changes)
        updates["history"] = [record]
        updates["feedback"] = [AgentFeedback(agent="Rules Lawyer", iteration=state.iteration,
                                             summary=f"INVALID: {'; '.join(tool_errors)}",
                                             suggestions=report.suggested_corrections + report.ambiguities[:3])]
    elif report.ambiguities:
        updates["feedback"] = [AgentFeedback(agent="Rules Lawyer", iteration=state.iteration,
                                             summary="Valid, with ambiguities/risks",
                                             suggestions=report.ambiguities[:4])]
    return updates
