"""Custom Rule Validation tool (Rules Lawyer)."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from game_engine.validator import validate_ruleset

from .context import EvalContext


def make_validation_tool(ctx: EvalContext) -> StructuredTool:
    def validate_current_ruleset(smoke_test_games: int = 30) -> str:
        """Run the deterministic semantic validator on the current RuleSet, including a smoke test that plays
        random and greedy games in the real simulator. Returns errors (blocking), warnings (ambiguities/risks)
        and smoke-test statistics as JSON."""
        n = max(0, min(int(smoke_test_games), 100))
        if ctx.validation is None or (ctx.validation.smoke_test and ctx.validation.smoke_test.games < n):
            ctx.validation = validate_ruleset(ctx.ruleset, smoke_games=n)
        return ctx.validation.model_dump_json(indent=1)

    return StructuredTool.from_function(func=validate_current_ruleset, name="validate_current_ruleset",
                                        description=validate_current_ruleset.__doc__)


def make_description_check_tool(ctx: EvalContext) -> StructuredTool:
    def get_executable_rules_summary() -> str:
        """Return the deterministic plain-language summary of the rules the simulator will execute, so the
        prose description of the game can be compared against it."""
        from game_engine.describe import describe_rules

        return json.dumps({"designer_description": ctx.ruleset.description,
                           "executable_rules": describe_rules(ctx.ruleset)})

    return StructuredTool.from_function(func=get_executable_rules_summary, name="get_executable_rules_summary",
                                        description=get_executable_rules_summary.__doc__)
