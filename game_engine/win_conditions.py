"""Win / draw detection for RuleSet-defined games."""
from __future__ import annotations

from typing import Optional

from .board import BoardGeometry, GameState
from .ruleset import Outcome, RuleSet, WinType


class WinChecker:
    def __init__(self, rules: RuleSet, geom: BoardGeometry):
        self.rules = rules
        self.geom = geom
        self.conditions = []
        for w in rules.win_conditions:
            piece = rules.piece_index(w.piece) if w.piece else None
            self.conditions.append((w.type, w.length, w.count, piece))
        self.uses_reserve = rules.placement.enabled

    def mover_wins(self, s: GameState, seat: int, touched: Optional[int]) -> Optional[str]:
        """Return the name of the win condition achieved by `seat`, or None.

        `touched` is the cell that just received a piece (placement target or
        move destination); line and far-row checks only need to look there.
        """
        b, g = s.board, self.geom
        for wtype, length, count, piece in self.conditions:
            if wtype == WinType.N_IN_A_ROW and touched is not None and b[touched] != 0:
                v = b[touched]
                if (v > 0) != (seat == 0):
                    continue
                if piece is not None and abs(v) - 1 != piece:
                    continue
                if piece is None:
                    match = (lambda x: x > 0) if seat == 0 else (lambda x: x < 0)
                else:
                    target = v
                    match = lambda x, t=target: x == t  # noqa: E731
                if g.line_length_through(b, touched, match) >= length:
                    return f"{length} in a row"
            elif wtype == WinType.REACH_FAR_ROW and touched is not None and b[touched] != 0:
                v = b[touched]
                if (v > 0) != (seat == 0):
                    continue
                far = g.rows - 1 if seat == 0 else 0
                # win conditions are checked *before* promotion is applied
                if touched // g.cols == far and (piece is None or abs(v) - 1 == piece):
                    return "reached the far row"
            elif wtype == WinType.ELIMINATE_ALL:
                opp = 1 - seat
                has_piece = any((x < 0) if opp == 1 else (x > 0) for x in b if x != 0)
                if not has_piece and (not self.uses_reserve or s.reserves[opp] == 0):
                    return "eliminated all enemy pieces"
            elif wtype == WinType.CAPTURE_COUNT:
                if s.captures[seat] >= count:
                    return f"captured {count} pieces"
        return None

    def score(self, s: GameState) -> tuple[float, float]:
        p0 = sum(1 for x in s.board if x > 0)
        p1 = sum(1 for x in s.board if x < 0) + self.rules.end.komi
        return float(p0), float(p1)

    def resolve(self, s: GameState, outcome: Outcome, stuck_seat: Optional[int], reason: str) -> None:
        """Finish the game according to an Outcome rule."""
        s.done = True
        if outcome == Outcome.LOSE and stuck_seat is not None:
            s.winner = 1 - stuck_seat
            s.end_reason = reason + f" -> Player {stuck_seat + 1} loses"
        elif outcome == Outcome.SCORE:
            a, b = self.score(s)
            s.winner = 0 if a > b else (1 if b > a else None)
            s.end_reason = reason + f" -> score {a:g}:{b:g}"
        else:
            s.winner = None
            s.end_reason = reason + " -> draw"
