"""
Deterministic natural-language description of a RuleSet.

This text is generated from exactly the fields the simulator executes, so it
cannot contain a rule the engine does not implement. It is used as
(1) the authoritative "Rules Reference" appended to every rulebook,
(2) the factual input for the Rulebook Writer agent, and
(3) the fallback rulebook if the LLM is unavailable.
"""
from __future__ import annotations

from .board import vectors_for
from .engine import RuleSetGame
from .ruleset import CaptureMode, Direction, Outcome, PlacementConstraint, RuleSet, WinType

DIR_TEXT = {
    Direction.ORTHOGONAL: "orthogonally (up, down, left or right)",
    Direction.DIAGONAL: "diagonally (any of the four diagonals)",
    Direction.ALL: "in any of the 8 directions",
    Direction.FORWARD: "straight forward (towards the opponent)",
    Direction.FORWARD_DIAGONAL: "diagonally forward",
    Direction.FORWARD_ANY: "straight or diagonally forward",
    Direction.SIDEWAYS: "sideways (left or right)",
    Direction.KNIGHT: "in an L-shape like a chess knight (2 cells in one direction and 1 to the side), jumping over any pieces",
}

OUTCOME_TEXT = {
    Outcome.LOSE: "that player loses",
    Outcome.DRAW: "the game is a draw",
    Outcome.SCORE: "the game is decided by score",
}


def _movement_text(m) -> str:
    if m.directions == Direction.KNIGHT:
        base = f"leaps {DIR_TEXT[m.directions]}"
    elif m.max_distance == 1:
        base = f"steps one cell {DIR_TEXT[m.directions]}"
    else:
        base = f"slides up to {m.max_distance} empty cells {DIR_TEXT[m.directions]} (it cannot pass through pieces)"
    if not m.can_move_without_capture:
        base = base.replace("steps", "may step").replace("slides", "may slide").replace("leaps", "may leap")
    parts = []
    if m.can_move_without_capture:
        parts.append(base + " onto an empty cell")
    if m.capture == CaptureMode.DISPLACE:
        verb = "captures by moving" if m.can_move_without_capture else "only to capture, moving"
        parts.append(f"{verb} the same way onto a cell occupied by an enemy piece, removing it"
                     if m.can_move_without_capture else f"{base} {verb} onto an enemy piece and removing it")
    elif m.capture == CaptureMode.JUMP:
        dirs = DIR_TEXT[m.directions]
        parts.append(f"captures by jumping {dirs} over an adjacent enemy piece onto the empty cell directly beyond it, "
                     "removing the jumped piece (one jump per action)")
    return "; ".join(parts)


def describe_rules(rules: RuleSet) -> str:
    g = RuleSetGame(rules)
    R, C = rules.board_rows, rules.board_cols
    out: list[str] = []
    out.append(f"## Rules Reference: {rules.name}")
    out.append("_Generated automatically from the RuleSet executed by the simulator._\n")

    out.append("### Components")
    out.append(f"- A board of {R} rows x {C} columns. Columns are labelled a-{chr(ord('a') + C - 1)}, rows 0-{R - 1}. "
               "Row 0 is Player 1's home row (drawn at the bottom); Player 2's home row is the top row.")
    for p in rules.pieces:
        out.append(f"- Piece type **{p.name}** (symbol {p.symbol.upper()} for Player 1, {p.symbol.lower()} for Player 2).")
    if rules.placement.enabled:
        pr = rules.placement
        extra = f" (Player 2 receives {pr.second_player_extra_reserve} extra)" if pr.second_player_extra_reserve else ""
        out.append(f"- Each player has a reserve of {pr.reserve_per_player} {pr.piece} pieces{extra}.")

    out.append("\n### Setup")
    s0 = g.initial_state()
    if rules.setup:
        counts = [sum(1 for x in s0.board if x > 0), sum(1 for x in s0.board if x < 0)]
        out.append(f"Player 1 starts with {counts[0]} pieces and Player 2 with {counts[1]} pieces, placed as shown:")
    else:
        out.append("The board starts empty.")
    out.append("```\n" + g.render(s0) + "\n```")
    out.append("Player 1 moves first.")

    out.append("\n### Turn sequence")
    t = rules.turn
    if t.actions_per_turn == 1 and t.first_turn_actions == 1:
        out.append("Players alternate turns. On each turn a player performs exactly one action.")
    else:
        out.append(f"Players alternate turns. Each turn consists of {t.actions_per_turn} action(s); "
                   f"exception: Player 1's very first turn has {t.first_turn_actions} action(s). "
                   "If a player has no legal action left during a turn, the turn ends early.")
    actions = []
    if rules.placement.enabled:
        actions.append("place a piece from your reserve")
    if any(p.movements for p in rules.pieces):
        actions.append("move one of your pieces on the board")
    out.append("An action is: " + " OR ".join(actions) + ".")

    if rules.placement.enabled:
        out.append("\n### Placement")
        cons = rules.placement.constraint
        txt = {
            PlacementConstraint.ANYWHERE: "on any empty cell",
            PlacementConstraint.GRAVITY: "by choosing a column: the piece falls to the lowest empty cell of that column (towards row 0)",
            PlacementConstraint.ADJACENT_TO_OWN: "on an empty cell touching (including diagonally) one of your own pieces; if you have no piece on the board you may place anywhere",
            PlacementConstraint.ADJACENT_TO_ANY: "on an empty cell touching (including diagonally) any piece; on an empty board you may place anywhere",
        }[cons]
        out.append(f"A {rules.placement.piece} is placed {txt}. A player with an empty reserve cannot place.")

    moving = [p for p in rules.pieces if p.movements]
    if moving:
        out.append("\n### Movement and capture")
        out.append("'Forward' means towards the opponent's home row (up for Player 1, down for Player 2).")
        for p in moving:
            out.append(f"- **{p.name}**:")
            for m in p.movements:
                out.append(f"  - {_movement_text(m)}.")
            if p.promotes_to:
                out.append(f"  - When a {p.name} ends a move on the opponent's home row it becomes a **{p.promotes_to}**.")
        static = [p.name for p in rules.pieces if not p.movements]
        if static:
            out.append(f"- {', '.join(static)} pieces never move.")
        if t.forced_capture:
            out.append("- **Forced capture**: if any capturing move is available, you must make a capturing move.")

    if t.pie_rule:
        out.append("\n### Swap (pie) rule")
        out.append("On Player 2's first turn, instead of acting, Player 2 may swap sides: all pieces on the board change "
                   "owner and Player 1 continues with the other colour. This consumes Player 2's whole turn.")

    out.append("\n### Winning")
    for w in rules.win_conditions:
        if w.type == WinType.N_IN_A_ROW:
            which = f"{w.piece} pieces" if w.piece else "pieces"
            out.append(f"- You win immediately when you have {w.length} of your {which} in an unbroken line "
                       "horizontally, vertically or diagonally.")
        elif w.type == WinType.REACH_FAR_ROW:
            which = f"a {w.piece}" if w.piece else "any of your pieces"
            out.append(f"- You win immediately when {which} reaches the opponent's home row.")
        elif w.type == WinType.ELIMINATE_ALL:
            res = " and none left in their reserve" if rules.placement.enabled else ""
            out.append(f"- You win immediately when your opponent has no pieces left on the board{res}.")
        elif w.type == WinType.CAPTURE_COUNT:
            out.append(f"- You win immediately when you have captured {w.count} enemy pieces in total.")
    out.append("Win conditions are checked after each of your actions.")

    out.append("\n### End of the game, draws and scoring")
    e = rules.end
    out.append(f"- If a player has no legal action at the start of their turn, {OUTCOME_TEXT[e.no_moves_outcome]}.")
    out.append(f"- The game ends after {e.max_turns} turns in total (both players' turns counted); "
               f"then {OUTCOME_TEXT[e.turn_limit_outcome]}.")
    if Outcome.SCORE in (e.no_moves_outcome, e.turn_limit_outcome):
        komi = f", and Player 2 adds {e.komi:g} bonus points" if e.komi else ""
        out.append(f"- Score: each player counts their pieces on the board{komi}. The higher score wins; equal scores are a draw.")
    return "\n".join(out)


def forward_capable(rules: RuleSet) -> bool:
    return any(dr > 0 for p in rules.pieces for m in p.movements for dr, _ in vectors_for(m.directions, 0))
