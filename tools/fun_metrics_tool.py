"""Custom Fun Metrics tool (Fun Critic)."""
from __future__ import annotations

from langchain_core.tools import StructuredTool

from evaluation.fun_metrics import compute_fun_metrics

from .context import EvalContext


def make_fun_metrics_tool(ctx: EvalContext) -> StructuredTool:
    def compute_fun_metrics_for_current_game() -> str:
        """Compute the six gameplay metrics (uncertainty, lead changes, comebacks, meaningful choices, skill depth,
        length) from recorded MCTS self-play traces and ladder matchups, normalised to [0, 1], plus the weighted
        Fun Score (0-100), the weakest aspect, reliability flags and the agency factor. All values are computed by
        Python from simulations; they are proxies, not measurements of human enjoyment."""
        if ctx.fun is None:
            ctx.fun = compute_fun_metrics(ctx.sim, ctx.fun_config)
        return ctx.fun.model_dump_json(indent=1)

    return StructuredTool.from_function(func=compute_fun_metrics_for_current_game, name="compute_fun_metrics",
                                        description=compute_fun_metrics_for_current_game.__doc__)
