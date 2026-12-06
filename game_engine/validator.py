"""
Deterministic semantic validation of a RuleSet (the core of the Rules Lawyer's
custom tool). Errors block simulation; warnings are reported as ambiguities or
risks that the Designer should consider.
"""
from __future__ import annotations

import traceback
from collections import Counter
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .board import vectors_for
from .ruleset import (SUPPORTED_LIMITS, CaptureMode, Direction, Outcome, RuleSet,
                      WinType)


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    suggestion: str = ""


class SmokeTest(BaseModel):
    games: int = 0
    decisive_games: int = 0
    avg_turns: float = 0.0
    max_turns_seen: int = 0
    exceptions: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    is_valid: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    smoke_test: Optional[SmokeTest] = None

    def summary(self) -> str:
        head = "VALID" if self.is_valid else f"INVALID ({len(self.errors)} errors)"
        return f"{head}, {len(self.warnings)} warnings"


def _forward_capable(direction: Direction) -> bool:
    return any(dr > 0 for dr, _ in vectors_for(direction, 0))


def validate_ruleset(rules: RuleSet, smoke_games: int = 30, seed: int = 0) -> ValidationResult:
    errs: list[ValidationIssue] = []
    warns: list[ValidationIssue] = []

    def E(code, msg, fix=""):
        errs.append(ValidationIssue(severity="error", code=code, message=msg, suggestion=fix))

    def W(code, msg, fix=""):
        warns.append(ValidationIssue(severity="warning", code=code, message=msg, suggestion=fix))

    R, C = rules.board_rows, rules.board_cols
    lo, hi = SUPPORTED_LIMITS["board_rows"]
    if not (lo <= R <= hi) or not (lo <= C <= hi):
        E("board_size", f"Board {R}x{C} is outside the supported range {lo}-{hi}.", "Use 3-10 rows and columns.")

    # ---------------------------------------------------------------- pieces
    names = [p.name for p in rules.pieces]
    if len(rules.pieces) > SUPPORTED_LIMITS["pieces"][1]:
        E("too_many_pieces", f"{len(rules.pieces)} piece types; at most 4 are supported.")
    dup = [n for n, k in Counter(names).items() if k > 1]
    if dup:
        E("duplicate_piece", f"Duplicate piece names: {dup}.", "Give every piece type a unique name.")
    syms = [p.symbol for p in rules.pieces]
    for p in rules.pieces:
        if len(p.symbol) != 1 or not p.symbol.isalpha():
            E("bad_symbol", f"Piece '{p.name}' symbol '{p.symbol}' must be a single letter.")
    if len({s.lower() for s in syms}) != len(syms):
        E("duplicate_symbol", f"Piece symbols must be unique (case-insensitive): {syms}.")
    name_set = set(names)
    has_capture = False
    for p in rules.pieces:
        if len(p.movements) > SUPPORTED_LIMITS["movements_per_piece"][1]:
            E("too_many_movements", f"Piece '{p.name}' has {len(p.movements)} movement rules (max 4).")
        for m in p.movements:
            if m.capture != CaptureMode.NONE:
                has_capture = True
            if m.directions == Direction.KNIGHT and m.capture == CaptureMode.JUMP:
                E("knight_jump", f"Piece '{p.name}': knight leaps cannot use 'jump' capture.", "Use 'displace' or 'none'.")
            if not m.can_move_without_capture and m.capture == CaptureMode.NONE:
                E("dead_movement", f"Piece '{p.name}' has a movement rule that can neither move nor capture.",
                  "Set can_move_without_capture=true or give it a capture mode.")
            if m.max_distance > max(R, C):
                W("long_slide", f"Piece '{p.name}' max_distance {m.max_distance} exceeds the board size.")
        if p.promotes_to is not None:
            if p.promotes_to not in name_set:
                E("bad_promotion", f"Piece '{p.name}' promotes to unknown piece '{p.promotes_to}'.")
            elif p.promotes_to == p.name:
                W("self_promotion", f"Piece '{p.name}' promotes to itself (no effect).")

    # ----------------------------------------------------------------- setup
    occupied: dict[tuple[int, int], int] = {}
    counts = [0, 0]
    on_board_pieces: set[str] = set()
    setup_ok = True
    for e in rules.setup:
        if e.piece not in name_set:
            E("setup_unknown_piece", f"Setup uses unknown piece '{e.piece}'.")
            setup_ok = False
            continue
        if rules.mirror_setup and e.player == 1:
            E("mirror_conflict", "mirror_setup=true but a setup entry is given for player 1.",
              "List player 0 entries only, or set mirror_setup=false.")
        if not (0 <= e.row < R):
            E("setup_row", f"Setup row {e.row} is off the board (rows 0-{R - 1}).")
            setup_ok = False
            continue
        cols = list(range(C)) if e.cols is None else e.cols
        for c in cols:
            if not (0 <= c < C):
                E("setup_col", f"Setup column {c} is off the board (cols 0-{C - 1}).")
                setup_ok = False
                continue
            cells = [(e.player, e.row, c)]
            if rules.mirror_setup and e.player == 0:
                cells.append((1, R - 1 - e.row, c))
            for pl, r, cc in cells:
                if (r, cc) in occupied:
                    E("setup_overlap", f"Two pieces start on the same cell (row {r}, col {cc}).",
                      "Mirrored rows must not overlap; avoid the middle row on odd-height boards.")
                    setup_ok = False
                occupied[(r, cc)] = pl
                counts[pl] += 1
                on_board_pieces.add(e.piece)
    if not rules.mirror_setup and counts[0] != counts[1]:
        W("asymmetric_setup", f"Players start with different piece counts {counts[0]} vs {counts[1]}.")

    # ------------------------------------------------------------- placement
    pl = rules.placement
    if pl.enabled:
        if pl.piece is None or pl.piece not in name_set:
            E("placement_piece", f"Placement is enabled but piece '{pl.piece}' is not defined.")
        if pl.reserve_per_player <= 0:
            E("placement_reserve", "Placement is enabled but reserve_per_player is 0.")
        if pl.reserve_per_player * 2 + pl.second_player_extra_reserve > R * C * 4:
            W("huge_reserve", "Reserves are much larger than the board; the reserve will never run out.")
    elif pl.second_player_extra_reserve:
        W("unused_reserve_bonus", "second_player_extra_reserve is set but placement is disabled (no effect).")
    movable_on_board = any(rules.pieces[rules.piece_index(n)].movements for n in on_board_pieces) if setup_ok else False
    if not pl.enabled and not movable_on_board:
        E("no_actions", "Players have no possible action: no placement and no movable piece on the board.",
          "Enable placement or give the setup pieces movement rules.")
    for n in on_board_pieces:
        if not rules.pieces[rules.piece_index(n)].movements:
            W("static_piece", f"Setup piece '{n}' has no movement rules and can never move.")

    # ------------------------------------------------------------------ turn
    t = rules.turn
    if t.actions_per_turn > SUPPORTED_LIMITS["actions_per_turn"][1]:
        E("actions_per_turn", f"actions_per_turn={t.actions_per_turn} exceeds the supported maximum of 3.")
    if t.first_turn_actions > t.actions_per_turn:
        W("first_turn_bonus", "Player 1's first turn has MORE actions than later turns; this usually increases the first-move advantage.")
    if t.pie_rule and not rules.supports_pie_rule:
        E("pie_rule_unsupported", "The pie rule is only supported for placement-only games with an empty initial board.",
          "Disable pie_rule or remove setup/movement.")
    if t.forced_capture and not has_capture:
        W("forced_capture_unused", "forced_capture is enabled but no movement can capture.")

    # ------------------------------------------------------- win conditions
    if len(rules.win_conditions) > SUPPORTED_LIMITS["win_conditions"][1]:
        E("too_many_wins", "At most 3 win conditions are supported.")
    total_pieces = [counts[0] + (pl.reserve_per_player if pl.enabled else 0),
                    counts[1] + (pl.reserve_per_player + pl.second_player_extra_reserve if pl.enabled else 0)]
    for w in rules.win_conditions:
        if w.piece is not None and w.piece not in name_set:
            E("win_unknown_piece", f"Win condition {w.type.value} refers to unknown piece '{w.piece}'.")
        if w.type == WinType.N_IN_A_ROW:
            if w.length is None:
                E("win_missing_length", "n_in_a_row requires 'length'.")
            elif w.length > max(R, C):
                E("win_impossible_line", f"A line of {w.length} cannot fit on a {R}x{C} board.")
            elif w.length < 3:
                W("win_trivial_line", f"A line of {w.length} is very easy to make; games may be trivial.")
            if w.length and max(total_pieces) < w.length:
                E("win_not_enough_pieces", f"Players never have {w.length} pieces to form a line.")
        elif w.type == WinType.REACH_FAR_ROW:
            capable = any(_forward_capable(m.directions) for n in on_board_pieces | ({pl.piece} if pl.enabled and pl.piece else set())
                          if n in name_set for m in rules.pieces[rules.piece_index(n)].movements)
            if not capable:
                E("win_unreachable_row", "reach_far_row is used but no piece can move towards the opponent.")
            for (r, _c), owner in occupied.items():
                if (owner == 0 and r == R - 1) or (owner == 1 and r == 0):
                    E("win_at_start", "A piece already starts on its far row.")
                    break
        elif w.type == WinType.ELIMINATE_ALL:
            if not has_capture:
                E("win_no_capture", "eliminate_all is used but no movement rule can capture.",
                  "Add a capture mode ('displace' or 'jump').")
        elif w.type == WinType.CAPTURE_COUNT:
            if w.count is None or w.count < 1:
                E("win_missing_count", "capture_count requires count >= 1.")
            elif not has_capture:
                E("win_no_capture", "capture_count is used but no movement rule can capture.")
            elif w.count > min(total_pieces):
                E("win_capture_impossible", f"capture_count={w.count} exceeds the opponent's total pieces {min(total_pieces)}.")

    # ------------------------------------------------------------------- end
    e = rules.end
    lo, hi = SUPPORTED_LIMITS["max_turns"]
    if not (lo <= e.max_turns <= hi):
        E("max_turns", f"max_turns={e.max_turns} outside the supported range {lo}-{hi}.")
    if e.turn_limit_outcome == Outcome.LOSE:
        E("turn_limit_lose", "turn_limit_outcome cannot be 'lose' (nobody is stuck); use 'draw' or 'score'.")
    if e.komi and not e.has_score_outcome:
        W("komi_unused", "komi is set but no outcome is decided by score, so it has no effect.")

    if not errs and any(w.type == WinType.REACH_FAR_ROW for w in rules.win_conditions):
        if opening_win := _opening_far_row_win(rules):
            E("opening_far_row_win", f"Player 1 can win on the first action with '{opening_win}'.",
              "Start racing pieces near their own home rows with mirrored setup and disable placement, "
              "or use a different win condition. On an empty board, adjacency placement allows the first "
              "piece anywhere. The engine has no home-row-only placement constraint.")

    # ---------------------------------------------------------- smoke test
    smoke = None
    if not errs:
        smoke = _smoke_test(rules, smoke_games, seed)
        if smoke.exceptions:
            E("engine_exception", f"The simulator raised an exception: {smoke.exceptions[0]}")
        elif smoke.games and smoke.decisive_games == 0:
            W("never_decisive", f"None of {smoke.games} smoke-test games (random and greedy play) produced a winner; "
                                "win conditions may be practically unreachable.",
              "Make win conditions easier to reach or increase max_turns.")
        elif smoke.games and smoke.avg_turns < 4:
            W("very_short", f"Smoke-test games last only {smoke.avg_turns:.1f} turns on average.")
    return ValidationResult(is_valid=not errs, errors=errs, warnings=warns, smoke_test=smoke)


def _opening_far_row_win(rules: RuleSet) -> str | None:
    from .engine import RuleSetGame
    from .move_generator import describe_move

    game = RuleSetGame(rules)
    state = game.initial_state()
    for action in game.legal_moves(state):
        result = game.apply(state, action)
        if result.end_reason == "Player 1 reached the far row":
            return describe_move(action, game.geom)
    return None


def _smoke_test(rules: RuleSet, n: int, seed: int) -> SmokeTest:
    from .engine import RuleSetGame
    from .players import GreedyPlayer, RandomPlayer
    from .simulator import play_game

    st = SmokeTest()
    try:
        game = RuleSetGame(rules)
        s0 = game.initial_state()
        if s0.done:
            st.exceptions.append("the game is over before the first move: " + s0.end_reason)
            return st
    except Exception as exc:  # noqa: BLE001
        st.exceptions.append(f"{type(exc).__name__}: {exc}")
        return st
    turns = []
    for i in range(n):
        try:
            if i % 3 == 2:
                players = [GreedyPlayer(seed + i), GreedyPlayer(seed + i + 10_000)]
            else:
                players = [RandomPlayer(seed + i), RandomPlayer(seed + i + 10_000)]
            g = play_game(game, players)
            st.games += 1
            st.decisive_games += g.winner is not None
            turns.append(g.turns)
        except Exception as exc:  # noqa: BLE001
            st.exceptions.append(f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=2)[-300:]}")
            break
    if turns:
        st.avg_turns = sum(turns) / len(turns)
        st.max_turns_seen = max(turns)
    return st
