"""
Reference RuleSets. They show that the *same* engine executes structurally
different games, and they serve as benchmarks for the evaluation metrics and
as the seed design when the Designer has nothing to start from.
"""
from __future__ import annotations

from .ruleset import (CaptureMode, Direction, EndRules, MovementRule, Outcome,
                      PieceType, PlacementConstraint, PlacementRules, RuleSet,
                      SetupEntry, TurnRules, WinCondition, WinType)


def tic_tac_toe() -> RuleSet:
    return RuleSet(
        name="Tic-Tac-Toe", description="Classic 3x3 noughts and crosses.",
        board_rows=3, board_cols=3,
        pieces=[PieceType(name="stone", symbol="X")],
        placement=PlacementRules(enabled=True, piece="stone", reserve_per_player=5),
        win_conditions=[WinCondition(type=WinType.N_IN_A_ROW, length=3)],
        end=EndRules(max_turns=9, no_moves_outcome=Outcome.DRAW, turn_limit_outcome=Outcome.DRAW),
    )


def connect_four(rows: int = 6, cols: int = 7) -> RuleSet:
    return RuleSet(
        name="Connect Four", description="Drop discs into columns; first to connect four wins.",
        board_rows=rows, board_cols=cols,
        pieces=[PieceType(name="disc", symbol="O")],
        placement=PlacementRules(enabled=True, piece="disc", reserve_per_player=rows * cols // 2,
                                 constraint=PlacementConstraint.GRAVITY),
        win_conditions=[WinCondition(type=WinType.N_IN_A_ROW, length=4)],
        end=EndRules(max_turns=rows * cols, no_moves_outcome=Outcome.DRAW),
    )


def breakthrough_mini(rows: int = 6, cols: int = 6) -> RuleSet:
    """Breakthrough (D. Troyka, 2000) on a small board."""
    return RuleSet(
        name="Breakthrough Mini",
        description="Pawns step forward or diagonally forward, capture diagonally forward; reach the far row to win.",
        board_rows=rows, board_cols=cols,
        pieces=[PieceType(name="pawn", symbol="P", movements=[
            MovementRule(directions=Direction.FORWARD_ANY, capture=CaptureMode.NONE),
            MovementRule(directions=Direction.FORWARD_DIAGONAL, capture=CaptureMode.DISPLACE,
                         can_move_without_capture=False),
        ])],
        setup=[SetupEntry(player=0, piece="pawn", row=0), SetupEntry(player=0, piece="pawn", row=1)],
        win_conditions=[WinCondition(type=WinType.REACH_FAR_ROW), WinCondition(type=WinType.ELIMINATE_ALL)],
        end=EndRules(max_turns=120, no_moves_outcome=Outcome.LOSE),
    )


def checkers_lite() -> RuleSet:
    """Checkers-like: diagonal steps, single jump captures, promotion to kings."""
    return RuleSet(
        name="Checkers Lite",
        description="Men move diagonally forward and capture by jumping; men reaching the far row become kings.",
        board_rows=6, board_cols=6,
        pieces=[
            PieceType(name="man", symbol="M", promotes_to="king", movements=[
                MovementRule(directions=Direction.FORWARD_DIAGONAL, capture=CaptureMode.JUMP)]),
            PieceType(name="king", symbol="K", movements=[
                MovementRule(directions=Direction.DIAGONAL, capture=CaptureMode.JUMP)]),
        ],
        setup=[SetupEntry(player=0, piece="man", row=0, cols=[0, 2, 4]),
               SetupEntry(player=0, piece="man", row=1, cols=[1, 3, 5]),
               SetupEntry(player=1, piece="man", row=5, cols=[1, 3, 5]),
               SetupEntry(player=1, piece="man", row=4, cols=[0, 2, 4])],
        mirror_setup=False,
        win_conditions=[WinCondition(type=WinType.ELIMINATE_ALL)],
        turn=TurnRules(forced_capture=True),
        end=EndRules(max_turns=100, no_moves_outcome=Outcome.LOSE, turn_limit_outcome=Outcome.SCORE),
    )


def seed_design() -> RuleSet:
    """A deliberately plain starting point (strong first-move advantage)."""
    return RuleSet(
        name="Five Stones", description="Place stones anywhere; first to make four in a row wins.",
        board_rows=6, board_cols=6,
        pieces=[PieceType(name="stone", symbol="S")],
        placement=PlacementRules(enabled=True, piece="stone", reserve_per_player=18),
        win_conditions=[WinCondition(type=WinType.N_IN_A_ROW, length=4)],
        end=EndRules(max_turns=36, no_moves_outcome=Outcome.DRAW),
    )


EXAMPLES = {
    "tic_tac_toe": tic_tac_toe,
    "connect_four": connect_four,
    "breakthrough_mini": breakthrough_mini,
    "checkers_lite": checkers_lite,
    "five_stones": seed_design,
}
