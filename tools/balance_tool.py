"""Custom Balance Statistics tool (Balance Analyst)."""
from __future__ import annotations

from langchain_core.tools import StructuredTool

from evaluation.balance_metrics import compute_balance_statistics

from .context import EvalContext


def make_balance_tool(ctx: EvalContext) -> StructuredTool:
    def get_balance_statistics() -> str:
        """Compute fairness statistics from the real simulation results of the current RuleSet: first/second
        player win rates, draw rate, first-player share of decisive games with 95% Wilson intervals for every
        self-play matchup, stronger-vs-weaker results split by who moved first, average game length, and the
        threshold verdict with its violations."""
        if ctx.balance is None:
            ctx.balance = compute_balance_statistics(ctx.sim, ctx.thresholds)
        return ctx.balance.model_dump_json(indent=1)

    return StructuredTool.from_function(func=get_balance_statistics, name="get_balance_statistics",
                                        description=get_balance_statistics.__doc__)
