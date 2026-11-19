"""
RuleSetGame: a deterministic, LLM-free game engine driven by a RuleSet.

Every player strategy (random, greedy, MCTS) and every simulation in the
project talks to games only through this small interface:

    initial_state() -> GameState
    legal_moves(state) -> list[move]
    apply(state, move) -> GameState      (returns a *new* state)
    evaluate(state, seat) -> float       (heuristic in [-1, 1])

Turn sequence for one action:
  1. apply the placement / move / swap
  2. check the mover's win conditions (before promotion)
  3. apply promotion
  4. if the mover still has actions this turn and a legal action, they continue;
     otherwise the turn passes, the turn counter increases, the turn limit is
     checked and "no legal action" is resolved by `end.no_moves_outcome`.
Because `end.max_turns` is a hard cap and a turn contains at most
`turn.actions_per_turn` actions, every game is guaranteed to terminate.
"""
from __future__ import annotations

from .board import BoardGeometry, GameState, encode, render_board
from .move_generator import MoveGenerator, describe_move
from .ruleset import RuleSet, WinType
from .win_conditions import WinChecker


class RuleSetGame:
    def __init__(self, rules: RuleSet):
        self.rules = rules
        self.geom = BoardGeometry(rules.board_rows, rules.board_cols)
        self.movegen = MoveGenerator(rules, self.geom)
        self.win = WinChecker(rules, self.geom)
        self.symbols = [p.symbol for p in rules.pieces]
        self.promotion = [
            (rules.piece_index(p.promotes_to) if p.promotes_to else None) for p in rules.pieces
        ]
        # heuristic configuration
        lengths = [w.length for w in rules.win_conditions if w.type == WinType.N_IN_A_ROW and w.length]
        self.line_len = min(lengths) if lengths else None
        self.windows = self.geom.windows(self.line_len) if self.line_len else []
        self.uses_far_row = any(w.type == WinType.REACH_FAR_ROW for w in rules.win_conditions)
        caps = [w.count for w in rules.win_conditions if w.type == WinType.CAPTURE_COUNT and w.count]
        self.capture_target = min(caps) if caps else None
        self.has_capture = any(m.capture.value != "none" for p in rules.pieces for m in p.movements)
        # upper bound on actions in one game (used by search / rollouts)
        self.max_plies = rules.end.max_turns * max(rules.turn.actions_per_turn, rules.turn.first_turn_actions) + 1
        self.name = rules.name

    # ----------------------------------------------------------- interface
    def initial_state(self) -> GameState:
        r = self.rules
        board = [0] * self.geom.size
        for seat, pidx, row, col in r.expanded_setup():
            board[self.geom.idx(row, col)] = encode(seat, pidx)
        reserves = [0, 0]
        if r.placement.enabled:
            reserves = [r.placement.reserve_per_player,
                        r.placement.reserve_per_player + r.placement.second_player_extra_reserve]
        s = GameState(board=board, to_move=0, reserves=reserves, actions_left=r.turn.first_turn_actions)
        if not self.legal_moves(s):
            self.win.resolve(s, r.end.no_moves_outcome, 0, "Player 1 has no legal action at the start")
        return s

    def legal_moves(self, s: GameState) -> list[tuple]:
        if s.cached_moves is None:
            s.cached_moves = self.movegen.legal_moves(s)
        return s.cached_moves

    def current_player(self, s: GameState) -> int:
        return s.to_move

    def is_terminal(self, s: GameState) -> bool:
        return s.done

    def apply(self, s: GameState, move: tuple) -> GameState:
        ns = s.copy()
        seat = ns.to_move
        ns.plies += 1
        ns.last_move = move
        if move[0] == "swap":
            ns.board = [-x for x in ns.board]
            ns.reserves.reverse()
            ns.captures.reverse()
            ns.swapped = True
            ns.pie_available = False
            self._end_turn(ns)  # swapping consumes the whole turn
            return ns
        ns.pie_available = False
        if move[0] == "place":
            touched = move[1]
            ns.board[touched] = encode(seat, self.movegen.place_piece)
            ns.reserves[seat] -= 1
        else:
            _, frm, to, cap = move
            v = ns.board[frm]
            ns.board[frm] = 0
            if cap >= 0:
                ns.board[cap] = 0
                ns.captures[seat] += 1
            ns.board[to] = v
            touched = to
        won = self.win.mover_wins(ns, seat, touched)
        if move[0] == "move":
            self._promote(ns, seat, touched)
        if won:
            ns.done, ns.winner, ns.end_reason = True, seat, f"Player {seat + 1} {won}"
            return ns
        ns.actions_left -= 1
        if ns.actions_left > 0 and self.legal_moves(ns):
            return ns
        ns.cached_moves = None
        self._end_turn(ns)
        return ns

    # ------------------------------------------------------------- helpers
    def _promote(self, s: GameState, seat: int, i: int) -> None:
        v = s.board[i]
        target = self.promotion[abs(v) - 1]
        if target is None:
            return
        far = self.geom.rows - 1 if seat == 0 else 0
        if i // self.geom.cols == far:
            s.board[i] = encode(seat, target)

    def _end_turn(self, s: GameState) -> None:
        r = self.rules
        s.turn += 1
        s.to_move = 1 - s.to_move
        s.actions_left = r.turn.actions_per_turn
        s.cached_moves = None
        s.pie_available = r.turn.pie_rule and s.turn == 1 and not s.swapped
        if s.turn >= r.end.max_turns:
            self.win.resolve(s, r.end.turn_limit_outcome, None, f"turn limit ({r.end.max_turns}) reached")
            return
        if not self.legal_moves(s):
            self.win.resolve(s, r.end.no_moves_outcome, s.to_move, f"Player {s.to_move + 1} has no legal action")

    # ------------------------------------------------------------ heuristic
    def evaluate(self, s: GameState, seat: int) -> float:
        """Cheap, generic positional heuristic in [-1, 1] from `seat`'s view.

        Combines material, line potential (n-in-a-row games), advancement
        (reach-far-row games), capture progress and capture threats of the
        side to move. It is intentionally simple;
        it drives the *weak* strategic player and caps MCTS rollouts.
        """
        if s.done:
            if s.winner is None:
                return 0.0
            return 1.0 if s.winner == seat else -1.0
        b = s.board
        sign = 1 if seat == 0 else -1
        own = sum(1 for x in b if x * sign > 0) + s.reserves[seat]
        opp = sum(1 for x in b if x * sign < 0) + s.reserves[1 - seat]
        terms = [((own - opp) / max(1, own + opp), 1.0)]
        if self.windows:
            L = self.line_len
            pot_own = pot_opp = 0.0
            for w in self.windows:
                a = n = 0
                for i in w:
                    x = b[i] * sign
                    if x > 0:
                        a += 1
                    elif x < 0:
                        n += 1
                if a and not n:
                    pot_own += 4.0 ** (a - L)
                elif n and not a:
                    pot_opp += 4.0 ** (n - L)
            terms.append(((pot_own - pot_opp) / (pot_own + pot_opp + 1e-3 * len(self.windows)), 2.0))
        if self.uses_far_row:
            rows = self.geom.rows - 1 or 1

            def progress(who: int) -> float:
                ps = []
                for i, x in enumerate(b):
                    if x != 0 and (x > 0) == (who == 0):
                        r = i // self.geom.cols
                        ps.append(r / rows if who == 0 else (rows - r) / rows)
                if not ps:
                    return 0.0
                return 0.6 * max(ps) ** 2 + 0.4 * sum(ps) / len(ps)

            terms.append((progress(seat) - progress(1 - seat), 2.0))
        if self.capture_target:
            terms.append(((s.captures[seat] - s.captures[1 - seat]) / self.capture_target, 1.5))
        if self.has_capture:
            # capture threats of the side to move (a 1.5-ply look at exposure)
            caps = sum(1 for m in self.legal_moves(s) if m[0] == "move" and m[3] >= 0)
            threat = min(1.0, caps / 2.0)
            terms.append((threat if s.to_move == seat else -threat, 1.0))
        total_w = sum(w for _, w in terms)
        val = sum(t * w for t, w in terms) / total_w
        return max(-0.99, min(0.99, val))

    # ------------------------------------------------------------- display
    def describe_move(self, move: tuple) -> str:
        return describe_move(move, self.geom)

    def render(self, s: GameState) -> str:
        return render_board(s.board, self.geom, self.symbols)
