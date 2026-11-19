"""
Monte Carlo Tree Search (UCT) for any game implementing the engine interface.

Reference: Kocsis & Szepesvari (2006) "Bandit based Monte-Carlo Planning";
Browne et al. (2012) "A Survey of Monte Carlo Tree Search Methods".

Rewards are 1 / 0.5 / 0 (win / draw / loss) from the perspective of the
player who made the move leading into a node.

Selection uses UCT with *implicit minimax backups* (Lanctot, Winands, Pepels &
Sturtevant, IEEE CIG 2014): every node also stores a heuristic value that is
backed up minimax-style, and the selection score blends
``(1 - alpha) * mean_rollout_reward + alpha * minimax_heuristic``. This
makes the search markedly stronger in tactical games such as Breakthrough,
where plain random rollouts are known to be weak. alpha = 0 recovers plain UCT. Rollouts are uniformly random
and are cut off after `rollout_limit` actions, in which case the engine's
heuristic is mapped to [0, 1] and used as the rollout value.

IMPORTANT: The value returned by `search()` is a *search estimate* of the
mover's winning chances under this particular (limited) search. It is not a
calibrated probability; with few iterations it is noisy and biased towards
the behaviour of random rollouts. The Fun Metrics treat it accordingly
(smoothing + hysteresis, see evaluation/fun_metrics.py).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional


class _Node:
    __slots__ = ("state", "parent", "move", "children", "untried", "visits", "value", "mover", "mm")

    def __init__(self, state, parent, move, mover, legal):
        self.state = state
        self.parent = parent
        self.move = move
        self.mover = mover          # seat that played `move` (None at the root)
        self.children: list[_Node] = []
        self.untried = list(legal)
        self.visits = 0
        self.value = 0.0            # accumulated reward for `mover`
        self.mm = 0.5               # implicit-minimax heuristic value for `mover` (Lanctot et al. 2014)


@dataclass
class SearchResult:
    move: tuple
    value: float                    # estimated win chance (draw = 0.5) for the player to move
    child_stats: list[tuple[tuple, int, float]] = field(default_factory=list)  # (move, visits, mean value)
    iterations: int = 0


def tactical_filter(game, state) -> tuple[Optional[tuple], list]:
    """Decisive / anti-decisive move filter (Teytaud & Teytaud, IEEE CIG 2010).

    Returns (winning_move, safe_moves):
      * winning_move: an action that wins immediately, if any;
      * safe_moves: actions after which the opponent (if it is their turn) has
        no immediately winning reply. Falls back to all actions if none is safe.
    """
    seat = game.current_player(state)
    moves = game.legal_moves(state)
    safe = []
    for mv in moves:
        nxt = game.apply(state, mv)
        if nxt.done:
            if nxt.winner == seat:
                return mv, [mv]
            if nxt.winner is None:
                safe.append(mv)
            continue
        if game.current_player(nxt) != seat:
            opp_wins = False
            for reply in game.legal_moves(nxt):
                r = game.apply(nxt, reply)
                if r.done and r.winner == 1 - seat:
                    opp_wins = True
                    break
            if opp_wins:
                continue
        safe.append(mv)
    return None, (safe or list(moves))


class MCTS:
    def __init__(self, game, iterations: int = 150, exploration: float = 0.7,
                 rollout_limit: int = 4, rng: Optional[random.Random] = None, minimax_weight: float = 0.4):
        self.game = game
        self.alpha = minimax_weight
        self.iterations = iterations
        self.c = exploration
        self.rollout_limit = rollout_limit
        self.rng = rng or random.Random()

    def search(self, root_state, iterations: Optional[int] = None,
               root_moves: Optional[list] = None) -> SearchResult:
        game, rng = self.game, self.rng
        legal = root_moves if root_moves else game.legal_moves(root_state)
        root = _Node(root_state, None, None, None, legal)
        root_seat = game.current_player(root_state)
        n_iter = iterations or self.iterations
        if len(root.untried) == 1 and n_iter > 8:
            n_iter = max(8, n_iter // 4)   # forced move: a short search is enough for the estimate
        for _ in range(n_iter):
            node = root
            # 1. selection
            a = self.alpha
            while not node.untried and node.children:
                log_n = math.log(node.visits)
                node = max(
                    node.children,
                    key=lambda ch: (1 - a) * ch.value / ch.visits + a * ch.mm
                    + self.c * math.sqrt(log_n / ch.visits),
                )
            # 2. expansion
            if node.untried and not game.is_terminal(node.state):
                mv = node.untried.pop(rng.randrange(len(node.untried)))
                mover = game.current_player(node.state)
                st = game.apply(node.state, mv)
                child = _Node(st, node, mv, mover, game.legal_moves(st))
                if a > 0:
                    child.mm = (game.evaluate(st, mover) + 1.0) / 2.0
                node.children.append(child)
                node = child
            # 3. simulation
            rewards = self._rollout(node.state)
            # 4. backpropagation
            while node is not None:
                node.visits += 1
                if node.mover is not None:
                    node.value += rewards[node.mover]
                if a > 0 and node.children:
                    best = max(ch.mm for ch in node.children)
                    chooser = node.children[0].mover
                    node.mm = best if chooser == node.mover else 1.0 - best
                node = node.parent
        if not root.children:  # terminal root (should not be searched) – defensive
            return SearchResult(move=None, value=0.5, iterations=n_iter)
        best = max(root.children, key=lambda ch: (ch.visits, ch.value))
        stats = [(ch.move, ch.visits, ch.value / ch.visits) for ch in root.children]
        assert all(ch.mover == root_seat for ch in root.children)
        return SearchResult(move=best.move, value=best.value / best.visits, child_stats=stats, iterations=n_iter)

    def _rollout(self, state) -> tuple[float, float]:
        game, rng = self.game, self.rng
        s = state
        steps = 0
        while not game.is_terminal(s) and steps < self.rollout_limit:
            moves = game.legal_moves(s)
            s = game.apply(s, moves[rng.randrange(len(moves))])
            steps += 1
        if game.is_terminal(s):
            w = s.winner  # read once
            if w is None:
                return (0.5, 0.5)
            return (1.0, 0.0) if w == 0 else (0.0, 1.0)
        v0 = (game.evaluate(s, 0) + 1.0) / 2.0
        return (v0, 1.0 - v0)
