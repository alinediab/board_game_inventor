"""
Board geometry and game-state representation.

The board is a flat ``list[int]`` of length rows*cols for fast copying inside
search algorithms:

* ``0``            empty cell
* ``+(k+1)``       piece of type ``k`` owned by seat 0 (Player 1)
* ``-(k+1)``       piece of type ``k`` owned by seat 1 (Player 2)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .ruleset import Direction

# Direction vectors from seat 0's point of view ("forward" = +1 row).
DIRECTION_VECTORS: dict[Direction, list[tuple[int, int]]] = {
    Direction.ORTHOGONAL: [(1, 0), (-1, 0), (0, 1), (0, -1)],
    Direction.DIAGONAL: [(1, 1), (1, -1), (-1, 1), (-1, -1)],
    Direction.ALL: [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)],
    Direction.FORWARD: [(1, 0)],
    Direction.FORWARD_DIAGONAL: [(1, 1), (1, -1)],
    Direction.FORWARD_ANY: [(1, 0), (1, 1), (1, -1)],
    Direction.SIDEWAYS: [(0, 1), (0, -1)],
    Direction.KNIGHT: [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)],
}

LINE_AXES = [(0, 1), (1, 0), (1, 1), (1, -1)]
NEIGHBOURS_8 = DIRECTION_VECTORS[Direction.ALL]


def vectors_for(direction: Direction, seat: int) -> list[tuple[int, int]]:
    """Direction vectors for the given seat (seat 1 has 'forward' = -1 row)."""
    vecs = DIRECTION_VECTORS[direction]
    if seat == 0:
        return list(vecs)
    return [(-dr, dc) for dr, dc in vecs]


def owner(value: int) -> int:
    """Seat owning a non-empty cell value."""
    return 0 if value > 0 else 1


def piece_of(value: int) -> int:
    """Piece-type index of a non-empty cell value."""
    return abs(value) - 1


def encode(seat: int, piece_idx: int) -> int:
    return (piece_idx + 1) if seat == 0 else -(piece_idx + 1)


class BoardGeometry:
    """Index helpers for a rows x cols board."""

    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.size = rows * cols

    def idx(self, r: int, c: int) -> int:
        return r * self.cols + c

    def rc(self, i: int) -> tuple[int, int]:
        return divmod(i, self.cols)

    def on_board(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def windows(self, length: int) -> list[tuple[int, ...]]:
        """All straight-line windows of `length` cells (used by heuristics)."""
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                for dr, dc in LINE_AXES:
                    er, ec = r + dr * (length - 1), c + dc * (length - 1)
                    if self.on_board(er, ec):
                        out.append(tuple(self.idx(r + dr * k, c + dc * k) for k in range(length)))
        return out

    def line_length_through(self, board: list[int], i: int, match) -> int:
        """Longest line through cell i whose cells satisfy `match(value)`."""
        r0, c0 = self.rc(i)
        best = 0
        for dr, dc in LINE_AXES:
            n = 1
            for sgn in (1, -1):
                r, c = r0 + sgn * dr, c0 + sgn * dc
                while self.on_board(r, c) and match(board[r * self.cols + c]):
                    n += 1
                    r += sgn * dr
                    c += sgn * dc
            best = max(best, n)
        return best


@dataclass(slots=True)
class GameState:
    board: list[int]
    to_move: int = 0
    reserves: list[int] = field(default_factory=lambda: [0, 0])
    captures: list[int] = field(default_factory=lambda: [0, 0])
    turn: int = 0              # completed player-turns
    plies: int = 0             # completed actions (a turn may contain several actions)
    actions_left: int = 1      # actions remaining in the current turn
    pie_available: bool = False
    swapped: bool = False
    done: bool = False
    winner: Optional[int] = None  # 0, 1, or None (draw / unfinished)
    end_reason: str = ""
    last_move: Optional[tuple] = None
    cached_moves: Optional[list] = None  # legal moves of `to_move`, filled lazily

    def copy(self) -> "GameState":
        return GameState(
            board=self.board.copy(),
            to_move=self.to_move,
            reserves=self.reserves.copy(),
            captures=self.captures.copy(),
            turn=self.turn,
            plies=self.plies,
            actions_left=self.actions_left,
            pie_available=self.pie_available,
            swapped=self.swapped,
            done=self.done,
            winner=self.winner,
            end_reason=self.end_reason,
            last_move=self.last_move,
            cached_moves=None,
        )


def render_board(board: list[int], geom: BoardGeometry, symbols: list[str]) -> str:
    """ASCII diagram. Row 0 (Player 1's home) is printed at the bottom.

    Player 1 pieces use upper-case symbols, Player 2 pieces lower-case.
    """
    lines = []
    for r in range(geom.rows - 1, -1, -1):
        cells = []
        for c in range(geom.cols):
            v = board[geom.idx(r, c)]
            if v == 0:
                cells.append(".")
            else:
                s = symbols[piece_of(v)]
                cells.append(s.upper() if owner(v) == 0 else s.lower())
        lines.append(f"{r:>2} | " + " ".join(cells))
    lines.append("     " + "-" * (2 * geom.cols - 1))
    lines.append("     " + " ".join(chr(ord("a") + c) for c in range(geom.cols)))
    return "\n".join(lines)
