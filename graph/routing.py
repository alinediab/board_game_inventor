"""
Conditional-edge routing functions (pure: they read the state, never modify it).

    designer        -> rules_lawyer | finalize (designer keeps failing)
    rules_lawyer    -> simulator (valid) | designer (invalid, budget left) | finalize
    simulator       -> balance_analyst (ok) | designer | finalize
    balance_analyst -> fun_critic (balanced) | designer (unbalanced, budget left) | finalize
    fun_critic      -> finalize (Fun Score >= minimum) | designer (budget left) | finalize
    finalize        -> rulebook_writer (a valid game exists) | END
"""
from __future__ import annotations

import config


def can_iterate(state) -> bool:
    return state.iteration < state.max_iterations and state.consecutive_failures < config.MAX_CONSECUTIVE_FAILURES


def _retry_or_finalize(state) -> str:
    return "designer" if can_iterate(state) else "finalize"


def route_after_designer(state) -> str:
    if state.current_ruleset is None or state.consecutive_failures >= config.MAX_CONSECUTIVE_FAILURES:
        return "finalize"
    return "rules_lawyer"


def route_after_rules(state) -> str:
    if state.validation is not None and state.validation.is_valid:
        return "simulator"
    return _retry_or_finalize(state)


def route_after_simulation(state) -> str:
    return "balance_analyst" if state.simulation_ok else _retry_or_finalize(state)


def route_after_balance(state) -> str:
    if state.balance_stats is not None and state.balance_stats.is_balanced:
        return "fun_critic"
    return _retry_or_finalize(state)


def route_after_fun(state) -> str:
    if state.fun_metrics is not None and state.fun_metrics.fun_score >= state.min_fun_score:
        if state.playtest and state.history[-1].playtest_regression:
            return _retry_or_finalize(state)
        return "finalize"
    return _retry_or_finalize(state)


def route_after_finalize(state) -> str:
    return "rulebook_writer" if state.final_ruleset is not None and not state.playtest_retained else "end"
