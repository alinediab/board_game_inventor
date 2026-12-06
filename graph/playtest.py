"""Evidence and acceptance checks for gameplay-driven follow-ups."""
from __future__ import annotations

import json
from dataclasses import asdict

from pydantic import BaseModel

from game_engine.engine import RuleSetGame
from game_engine.ruleset import RuleSet
from tools.context import EvalContext
from tools.simulation_tool import MATCHUP_CAPS, make_matchup_tool

ISSUES = ("Dominant strategy", "Unfair advantage", "Repetitive gameplay", "Boring mechanics",
          "Lack of comeback opportunities", "Unexpected rule interaction")


class PlaytestReport(BaseModel):
    iteration: int
    ruleset: RuleSet
    issue: str
    observation: str
    position_ply: int
    position: dict
    actions: list[tuple[int, tuple]]
    opponent: str
    human: int
    outcome: str
    enjoyment: int | None = None


def position_snapshot(state) -> dict:
    return asdict(state.copy()) | {"last_move": list(state.last_move) if state.last_move is not None else None}


class _ContinuationGame(RuleSetGame):
    """Run the normal matchup from an engine-replayed position."""

    def initial_state(self):
        return self.start.copy()


def probe_position(report: PlaytestReport, context: EvalContext) -> dict:
    """Replay the recorded prefix under these rules and simulate from that position."""
    game = RuleSetGame(context.ruleset)
    state = game.initial_state()
    def translate(index):
        row, col = divmod(index, report.ruleset.board_cols)
        return game.geom.idx(row, col) if game.geom.on_board(row, col) else -2

    for seat, move in report.actions[:report.position_ply]:
        if move[0] == "place":
            move = ("place", translate(move[1]))
        elif move[0] == "move":
            move = ("move", *(translate(i) if i >= 0 else i for i in move[1:]))
        if game.current_player(state) != seat or move not in game.legal_moves(state):
            return {"position": report.position_ply, "note": f"The recorded line is illegal at action {state.plies + 1}."}
        state = game.apply(state, move)
    if game.is_terminal(state):
        return {"position": report.position_ply, "note": "The recorded position is already terminal under these rules."}
    continuation = _ContinuationGame(context.ruleset)
    continuation.start = state
    context = EvalContext(ruleset=context.ruleset, sim_config=context.sim_config, thresholds=context.thresholds,
                          fun_config=context.fun_config)
    strategy = report.opponent
    n = min(24, MATCHUP_CAPS[strategy])
    result = make_matchup_tool(context, game=continuation).invoke(
        {"strategy_a": strategy, "strategy_b": "greedy", "n_games": n}
    )
    result = json.loads(result)
    result.pop("seconds", None)
    return {"position": state.plies, "next_player": game.current_player(state) + 1,
            "position_state": position_snapshot(state), "result": result}


def investigation_prompt(report: PlaytestReport, baseline: dict, revision: dict | None = None) -> str:
    context = report.model_dump(mode="json", exclude={"ruleset", "actions"})
    context["recent_actions_before_position"] = report.actions[max(0, report.position_ply - 16):report.position_ply]
    return (
        "Investigate this playtest observation as a hypothesis. Use the game record and simulations to distinguish "
        "reproducible behavior from an isolated match. Position probes replay the prefix under each ruleset, then "
        "play seeded continuations with both strategy seat assignments. Small samples are exploratory. A changed or "
        "illegal position limits comparisons. If evidence is inconclusive, say so and avoid speculative rule changes.\n"
        f"Playtest context: {json.dumps(context)}\nOriginal position probe: {json.dumps(baseline)}"
        + (f"\nRevision position probe: {json.dumps(revision)}" if revision is not None else "")
    )


def regression_reason(candidate, baseline, incumbent, issue: str) -> str | None:
    if not candidate.valid or not candidate.meets_criteria:
        return "The revision did not pass validation and acceptance criteria."
    if candidate.fingerprint == baseline.fingerprint:
        return "The revision kept the same executable rules."
    for reference in (baseline, incumbent):
        if candidate.composite < reference.composite or (
            reference.fun_score is not None and
            (candidate.fun_score is None or candidate.fun_score < reference.fun_score)
        ):
            return f"Composite or Fun Score regressed versus iteration {reference.iteration}."
    if issue == "Lack of comeback opportunities" and (
        candidate.fun_metrics.get("comebacks", 0) < baseline.fun_metrics.get("comebacks", 0)
    ):
        return "The simulated comeback metric regressed."
    return None


def revision_regression(state, candidate) -> str | None:
    report = state.playtest
    baseline = next(r for r in state.history if r.iteration == report.iteration)
    return regression_reason(candidate, baseline, state.playtest_incumbent or baseline, report.issue)
