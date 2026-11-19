"""
Legal-move generation for RuleSet-defined games.

Move encoding (plain tuples, cheap to create and hash):

* ``("place", idx)``            place a reserve piece on cell ``idx``
* ``("move", frm, to, cap)``    move a piece; ``cap`` is the captured cell or -1
* ``("swap",)``                 pie rule: Player 2 takes over Player 1's position
"""
from __future__ import annotations

from .board import NEIGHBOURS_8, BoardGeometry, GameState, owner, piece_of, vectors_for
from .ruleset import CaptureMode, Direction, PlacementConstraint, RuleSet

SWAP = ("swap",)


class MoveGenerator:
    def __init__(self, rules: RuleSet, geom: BoardGeometry):
        self.rules = rules
        self.geom = geom
        self.placement_on = rules.placement.enabled and rules.placement.piece is not None
        self.place_piece = rules.piece_index(rules.placement.piece) if self.placement_on else -1
        # Pre-compiled movement table: table[seat][piece] -> list of compiled rules
        self.table: list[list[list[tuple]]] = []
        for seat in (0, 1):
            per_piece = []
            for p in rules.pieces:
                compiled = []
                for m in p.movements:
                    compiled.append((
                        vectors_for(m.directions, seat),
                        m.max_distance,
                        m.capture,
                        m.can_move_without_capture,
                        m.directions == Direction.KNIGHT,
                    ))
                per_piece.append(compiled)
            self.table.append(per_piece)
        self.movement_on = any(p.movements for p in rules.pieces)

    # ------------------------------------------------------------------ public
    def legal_moves(self, s: GameState) -> list[tuple]:
        if s.done:
            return []
        seat = s.to_move
        moves: list[tuple] = []
        captures: list[tuple] = []
        if s.pie_available and seat == 1:
            moves.append(SWAP)
        if self.placement_on and s.reserves[seat] > 0:
            moves.extend(self._placements(s, seat))
        if self.movement_on:
            self._piece_moves(s, seat, moves, captures)
        if self.rules.turn.forced_capture and captures:
            return captures
        return moves + captures

    # ----------------------------------------------------------------- helpers
    def _placements(self, s: GameState, seat: int) -> list[tuple]:
        g, b = self.geom, s.board
        cons = self.rules.placement.constraint
        if cons == PlacementConstraint.GRAVITY:
            out = []
            for c in range(g.cols):
                for r in range(g.rows):
                    i = r * g.cols + c
                    if b[i] == 0:
                        out.append(("place", i))
                        break
            return out
        empties = [i for i, v in enumerate(b) if v == 0]
        if cons == PlacementConstraint.ANYWHERE:
            return [("place", i) for i in empties]
        if cons == PlacementConstraint.ADJACENT_TO_OWN:
            anchor = [i for i, v in enumerate(b) if v != 0 and owner(v) == seat]
        else:  # ADJACENT_TO_ANY
            anchor = [i for i, v in enumerate(b) if v != 0]
        if not anchor:
            return [("place", i) for i in empties]
        ok = set()
        for i in anchor:
            r, c = divmod(i, g.cols)
            for dr, dc in NEIGHBOURS_8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < g.rows and 0 <= cc < g.cols and b[rr * g.cols + cc] == 0:
                    ok.add(rr * g.cols + cc)
        return [("place", i) for i in sorted(ok)]

    def _piece_moves(self, s: GameState, seat: int, moves: list, captures: list) -> None:
        g, b = self.geom, s.board
        rows, cols = g.rows, g.cols
        table = self.table[seat]
        for i, v in enumerate(b):
            if v == 0 or (v > 0) != (seat == 0):
                continue
            r, c = divmod(i, cols)
            for vecs, max_d, cap_mode, can_move, is_knight in table[abs(v) - 1]:
                for dr, dc in vecs:
                    if is_knight:
                        rr, cc = r + dr, c + dc
                        if not (0 <= rr < rows and 0 <= cc < cols):
                            continue
                        t = rr * cols + cc
                        tv = b[t]
                        if tv == 0:
                            if can_move:
                                moves.append(("move", i, t, -1))
                        elif (tv > 0) != (seat == 0) and cap_mode == CaptureMode.DISPLACE:
                            captures.append(("move", i, t, t))
                        continue
                    if cap_mode == CaptureMode.JUMP:
                        # jump over an adjacent enemy to the empty cell beyond
                        r1, c1, r2, c2 = r + dr, c + dc, r + 2 * dr, c + 2 * dc
                        if 0 <= r2 < rows and 0 <= c2 < cols:
                            mid, land = r1 * cols + c1, r2 * cols + c2
                            mv = b[mid]
                            if mv != 0 and (mv > 0) != (seat == 0) and b[land] == 0:
                                captures.append(("move", i, land, mid))
                    # sliding / stepping
                    for step in range(1, max_d + 1):
                        rr, cc = r + dr * step, c + dc * step
                        if not (0 <= rr < rows and 0 <= cc < cols):
                            break
                        t = rr * cols + cc
                        tv = b[t]
                        if tv == 0:
                            if can_move:
                                moves.append(("move", i, t, -1))
                            continue
                        if (tv > 0) != (seat == 0) and cap_mode == CaptureMode.DISPLACE:
                            captures.append(("move", i, t, t))
                        break


def describe_move(move: tuple, geom: BoardGeometry) -> str:
    """Human-readable move text, e.g. 'place c3' or 'b2 x c3'."""

    def sq(i: int) -> str:
        r, c = geom.rc(i)
        return f"{chr(ord('a') + c)}{r}"

    if move[0] == "place":
        return f"place {sq(move[1])}"
    if move[0] == "swap":
        return "swap sides (pie rule)"
    _, frm, to, cap = move
    if cap < 0:
        return f"{sq(frm)}-{sq(to)}"
    if cap == to:
        return f"{sq(frm)}x{sq(to)}"
    return f"{sq(frm)}x{sq(cap)}->{sq(to)}"
