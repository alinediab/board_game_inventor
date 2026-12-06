"""
Structured RuleSet schema and the library of supported mechanics.

The Game Designer agent must produce a ``RuleSet``. Every field maps directly
onto a mechanic that the simulator in this package can execute; there is no
free-form rule text that the engine would have to "interpret". This is the
contract between the LLM side and the Python side of the project.

Design choices
--------------
* Pydantic enforces *shape and types* (so the LLM's structured output can be
  parsed), while ``game_engine.validator`` enforces *semantic* constraints
  (supported board sizes, reachable win conditions, ...). Keeping the semantic
  checks out of Pydantic means a bad design yields an actionable validation
  report for the Rules Lawyer instead of an opaque parsing error.
* Two players only. Seat 0 ("Player 1") always moves first.
* Board coordinates: ``row 0`` is Player 1's home row (drawn at the bottom);
  Player 1 moves "forward" towards higher rows, Player 2 towards lower rows.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Mechanic building blocks
# --------------------------------------------------------------------------
class Direction(str, Enum):
    """Movement direction sets. 'forward' is relative to the moving player."""

    ORTHOGONAL = "orthogonal"          # up, down, left, right
    DIAGONAL = "diagonal"              # the four diagonals
    ALL = "all"                        # orthogonal + diagonal (8 directions)
    FORWARD = "forward"                # straight ahead only
    FORWARD_DIAGONAL = "forward_diagonal"  # the two forward diagonals
    FORWARD_ANY = "forward_any"        # straight ahead + both forward diagonals
    SIDEWAYS = "sideways"              # left / right only
    KNIGHT = "knight"                  # chess-knight L-shaped leap (ignores blockers)


class CaptureMode(str, Enum):
    NONE = "none"          # this movement never captures
    DISPLACE = "displace"  # move onto an enemy piece to capture it (chess-style)
    JUMP = "jump"          # jump over an adjacent enemy onto the empty cell beyond (checkers-style, single jump)


class PlacementConstraint(str, Enum):
    ANYWHERE = "anywhere"              # any empty cell
    GRAVITY = "gravity"                # choose a column; piece drops to the lowest empty row (Connect-Four style)
    ADJACENT_TO_OWN = "adjacent_to_own"  # must touch (8-neighbourhood) one of your pieces, if you have any on the board
    ADJACENT_TO_ANY = "adjacent_to_any"  # must touch any piece, if the board is not empty


class WinType(str, Enum):
    N_IN_A_ROW = "n_in_a_row"          # `length` of your pieces in a horizontal/vertical/diagonal line
    REACH_FAR_ROW = "reach_far_row"    # move a piece (optionally of type `piece`) onto the opponent's home row
    ELIMINATE_ALL = "eliminate_all"    # opponent has no pieces on the board and none left in reserve
    CAPTURE_COUNT = "capture_count"    # capture `count` enemy pieces in total


class Outcome(str, Enum):
    LOSE = "lose"    # the player who cannot move loses
    DRAW = "draw"
    SCORE = "score"  # compare pieces on board (Player 2 receives `komi` bonus points)


# --------------------------------------------------------------------------
# RuleSet components
# --------------------------------------------------------------------------
class MovementRule(BaseModel):
    """One way a piece may move. A piece can have several movement rules."""

    directions: Direction = Field(description="Direction set used by this movement rule.")
    max_distance: int = Field(
        default=1, ge=1, le=20,
        description="1 = single step; >1 = slide up to this many empty cells (blocked by any piece). Ignored for knight leaps and jump captures.",
    )
    capture: CaptureMode = Field(default=CaptureMode.NONE, description="How this movement captures enemy pieces.")
    can_move_without_capture: bool = Field(
        default=True,
        description="If false, this rule may only be used to capture (e.g. a pawn's diagonal capture).",
    )


class PieceType(BaseModel):
    name: str = Field(description="Unique identifier, lowercase, e.g. 'runner'.")
    symbol: str = Field(description="Single printable character used on board diagrams, e.g. 'R'.")
    movements: list[MovementRule] = Field(
        default_factory=list,
        description="Movement rules. May be empty only for pieces that are placed and never move.",
    )
    promotes_to: Optional[str] = Field(
        default=None, description="Name of the piece type this piece becomes when it reaches the far row."
    )


class SetupEntry(BaseModel):
    """Initial pieces: place `piece` for `player` on `row` at the listed columns (all columns if `cols` is null)."""

    player: int = Field(default=0, ge=0, le=1, description="0 = Player 1 (moves first), 1 = Player 2.")
    piece: str
    row: int = Field(description="Row index, 0 = Player 1's home row.")
    cols: Optional[list[int]] = Field(default=None, description="Column indices; null means every column.")


class PlacementRules(BaseModel):
    enabled: bool = Field(default=False, description="May players place new pieces from a reserve as an action?")
    piece: Optional[str] = Field(default=None, description="Piece type that is placed.")
    reserve_per_player: int = Field(default=0, ge=0, le=400, description="Pieces each player may place in total.")
    second_player_extra_reserve: int = Field(
        default=0, ge=0, le=50, description="Extra reserve pieces for Player 2 (a balance compensation knob)."
    )
    constraint: PlacementConstraint = Field(default=PlacementConstraint.ANYWHERE)


class TurnRules(BaseModel):
    actions_per_turn: int = Field(default=1, ge=1, le=5, description="Actions (placements/moves) per turn.")
    first_turn_actions: int = Field(
        default=1, ge=1, le=5,
        description="Actions Player 1 gets on the very first turn of the game (Connect6-style compensation when lower than actions_per_turn).",
    )
    forced_capture: bool = Field(default=False, description="If any capturing move exists, a capturing move must be made.")
    pie_rule: bool = Field(
        default=False,
        description="After Player 1's first turn, Player 2 may swap sides instead of moving (placement-only games without an initial setup).",
    )


class WinCondition(BaseModel):
    type: WinType
    length: Optional[int] = Field(default=None, description="Required for n_in_a_row: line length.")
    count: Optional[int] = Field(default=None, description="Required for capture_count: captures needed.")
    piece: Optional[str] = Field(
        default=None, description="Optional for n_in_a_row / reach_far_row: only pieces of this type count."
    )


class EndRules(BaseModel):
    max_turns: int = Field(default=60, ge=1, le=1000, description="Hard limit on the total number of player turns.")
    turn_limit_outcome: Outcome = Field(default=Outcome.DRAW, description="'draw' or 'score' when the turn limit is reached.")
    no_moves_outcome: Outcome = Field(
        default=Outcome.DRAW, description="What happens when the player to move has no legal action."
    )
    komi: float = Field(default=0.0, ge=0.0, le=50.0, description="Bonus points for Player 2 when the outcome is decided by 'score'.")

    @property
    def has_score_outcome(self) -> bool:
        return Outcome.SCORE in (self.turn_limit_outcome, self.no_moves_outcome)


class RuleSet(BaseModel):
    """A complete, machine-executable board game definition."""

    name: str = Field(description="Short, original game name.")
    description: str = Field(description="One-paragraph player-facing summary of the game.")
    design_rationale: str = Field(
        default="", description="Why these mechanics were chosen / what changed relative to the previous version."
    )
    board_rows: int = Field(ge=1, le=30)
    board_cols: int = Field(ge=1, le=30)
    pieces: list[PieceType] = Field(min_length=1)
    setup: list[SetupEntry] = Field(default_factory=list, description="Initial board configuration.")
    mirror_setup: bool = Field(
        default=True,
        description="If true, list setup entries for player 0 only; they are mirrored (row -> rows-1-row) for player 1.",
    )
    placement: PlacementRules = Field(default_factory=PlacementRules)
    turn: TurnRules = Field(default_factory=TurnRules)
    win_conditions: list[WinCondition] = Field(min_length=1)
    end: EndRules = Field(default_factory=EndRules)

    # ----------------------------------------------------------------- helpers
    def piece_index(self, name: str) -> int:
        for i, p in enumerate(self.pieces):
            if p.name == name:
                return i
        raise KeyError(name)

    def expanded_setup(self) -> list[tuple[int, int, int, int]]:
        """Return (player, piece_index, row, col) tuples, applying mirroring.

        Raises KeyError/IndexError style errors for unknown pieces; callers should
        validate first (see game_engine.validator).
        """
        out: list[tuple[int, int, int, int]] = []
        for e in self.setup:
            cols = list(range(self.board_cols)) if e.cols is None else list(e.cols)
            pidx = self.piece_index(e.piece)
            for c in cols:
                out.append((e.player, pidx, e.row, c))
                if self.mirror_setup and e.player == 0:
                    out.append((1, pidx, self.board_rows - 1 - e.row, c))
        return out

    def fingerprint(self) -> str:
        """Stable hash of the executable part of the rules (ignores prose)."""
        import hashlib

        data = self.model_dump(exclude={"name": True, "description": True, "design_rationale": True,
                                        "pieces": {"__all__": {"symbol"}}}, mode="json")
        if not self.end.has_score_outcome:
            data["end"]["komi"] = 0.0
        return hashlib.sha256(repr(sorted(_flatten(data))).encode()).hexdigest()[:12]

    @property
    def supports_pie_rule(self) -> bool:
        return self.placement.enabled and not self.setup and not any(
            piece.name == self.placement.piece and piece.movements for piece in self.pieces
        )


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield (prefix, repr(obj))


# --------------------------------------------------------------------------
# Human/LLM readable catalogue of the supported mechanics
# --------------------------------------------------------------------------
SUPPORTED_LIMITS = {
    "board_rows": (3, 10),
    "board_cols": (3, 10),
    "pieces": (1, 4),
    "movements_per_piece": (0, 4),
    "win_conditions": (1, 3),
    "max_turns": (6, 300),
    "actions_per_turn": (1, 3),
}

MECHANICS_CATALOGUE = {
    "board": "Rectangular grid, 3-10 rows x 3-10 columns, exactly 2 players. Row 0 is Player 1's home row.",
    "directions": {d.value: doc for d, doc in [
        (Direction.ORTHOGONAL, "up/down/left/right"),
        (Direction.DIAGONAL, "four diagonals"),
        (Direction.ALL, "all 8 directions"),
        (Direction.FORWARD, "straight towards the opponent"),
        (Direction.FORWARD_DIAGONAL, "the two diagonals towards the opponent"),
        (Direction.FORWARD_ANY, "forward + both forward diagonals"),
        (Direction.SIDEWAYS, "left/right"),
        (Direction.KNIGHT, "chess knight leap; cannot use 'jump' capture"),
    ]},
    "capture_modes": {
        "none": "movement never captures",
        "displace": "move onto an enemy piece to remove it",
        "jump": "leap over an adjacent enemy to the empty cell directly beyond, removing it (single jump, no chains)",
    },
    "placement_constraints": {
        "anywhere": "any empty cell",
        "gravity": "pick a column; piece falls to the lowest empty row",
        "adjacent_to_own": "next to one of your pieces (free if you have none)",
        "adjacent_to_any": "next to any piece (free on an empty board)",
    },
    "win_conditions": {
        "n_in_a_row": "line of `length` own pieces (orthogonal or diagonal)",
        "reach_far_row": "a piece reaches the opponent's home row",
        "eliminate_all": "opponent has no pieces left on board or in reserve",
        "capture_count": "capture `count` enemy pieces",
    },
    "balance_knobs": {
        "turn.first_turn_actions < turn.actions_per_turn": "Player 1 gets fewer actions on the first turn (Connect6 idea)",
        "turn.pie_rule": "Player 2 may swap sides after the first turn. Requires enabled placement, an empty initial board, and an immobile placed piece.",
        "end.komi": "Player 2 receives bonus points only when end.turn_limit_outcome or end.no_moves_outcome is 'score'.",
        "placement.second_player_extra_reserve": "Player 2 receives extra reserve pieces",
    },
    "other": {
        "turn.forced_capture": "a capture must be made when available",
        "piece.promotes_to": "piece changes type on reaching the far row",
        "end.no_moves_outcome": "lose | draw | score when a player has no legal action",
        "end.turn_limit_outcome": "draw | score at the turn limit",
    },
    "limits": SUPPORTED_LIMITS,
}
