"""
Player strategies. None of them calls an LLM.

* RandomPlayer          - uniform over legal actions (baseline / "no skill").
* GreedyPlayer          - weak strategic player: takes an immediate win if one
                          exists, otherwise maximises the engine heuristic after
                          one action (1-ply), with a small exploration rate.
* MCTSPlayer            - strong strategic player: UCT search with decisive /
                          anti-decisive root filtering and implicit minimax
                          backups (see mcts.py). 'mcts_strong' = 4x budget.
                          Records its search estimate and the value gap between
                          the best and a typical alternative action, which the
                          Fun Metrics use.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Optional

from .mcts import MCTS, SearchResult, tactical_filter


@dataclass
class DecisionInfo:
    """What a search-based player observed when choosing an action."""

    value: Optional[float] = None       # estimated win chance for the mover
    gap: Optional[float] = None         # best-action value minus median alternative value
    gap_se: Optional[float] = None      # standard error of that gap (from visit counts)
    n_legal: int = 0


@dataclass(frozen=True)
class SearchDecision:
    move: tuple
    immediate_win: bool = False
    result: SearchResult | None = None
    filtered: tuple[tuple, ...] = ()


class Player:
    name = "player"
    records_estimates = False

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.last_info = DecisionInfo()

    def choose(self, game, state):  # pragma: no cover - interface
        raise NotImplementedError


class RandomPlayer(Player):
    name = "random"

    def choose(self, game, state):
        moves = game.legal_moves(state)
        self.last_info = DecisionInfo(n_legal=len(moves))
        return moves[self.rng.randrange(len(moves))]


class GreedyPlayer(Player):
    name = "greedy"

    def __init__(self, seed: Optional[int] = None, epsilon: float = 0.1):
        super().__init__(seed)
        self.epsilon = epsilon

    def choose(self, game, state):
        moves = game.legal_moves(state)
        seat = game.current_player(state)
        self.last_info = DecisionInfo(n_legal=len(moves))
        if len(moves) == 1:
            return moves[0]
        best, best_val = None, -9.0
        for mv in moves:
            nxt = game.apply(state, mv)
            if nxt.done and nxt.winner == seat:
                return mv
            val = game.evaluate(nxt, seat) + self.rng.random() * 1e-3  # random tie-break
            if val > best_val:
                best, best_val = mv, val
        if self.rng.random() < self.epsilon:
            return moves[self.rng.randrange(len(moves))]
        return best


class MCTSPlayer(Player):
    name = "mcts"
    records_estimates = True

    def __init__(self, seed: Optional[int] = None, iterations: int = 150, rollout_limit: int = 4,
                 min_visits_for_gap: int = 3, tactical: bool = True, minimax_weight: float = 0.4,
                 exploration: float = 0.7):
        super().__init__(seed)
        self.tactical = tactical
        self.minimax_weight = minimax_weight
        self.exploration = exploration
        self.iterations = iterations
        self.rollout_limit = rollout_limit
        self.min_visits = min_visits_for_gap
        self.last_search: SearchDecision | None = None

    def choose(self, game, state, *, telemetry: bool = False):
        self.last_search = None
        search = MCTS(game, iterations=self.iterations, rollout_limit=self.rollout_limit, rng=self.rng, exploration=self.exploration,
                      minimax_weight=self.minimax_weight)
        root_moves = None
        if self.tactical and not getattr(game, "stochastic", False):  # the filter assumes determinism
            win, safe = tactical_filter(game, state)
            if win is not None:
                n = len(game.legal_moves(state))
                # immediate win: the estimate is certain; the gap is left unknown (excluded)
                self.last_info = DecisionInfo(value=1.0, gap=None, n_legal=n)
                if telemetry:
                    self.last_search = SearchDecision(win, immediate_win=True)
                return win
            root_moves = safe
        res = search.search(state, root_moves=root_moves)
        n_legal = len(game.legal_moves(state))
        n_pruned = n_legal - len(res.child_stats)          # actions that lose immediately (value 0, exact)
        stats = [(v, n) for _, n, v in res.child_stats if n >= self.min_visits] + [(0.0, 10**9)] * n_pruned
        gap = se = None
        if n_legal == 1:
            gap, se = 0.0, 0.0  # forced action: no choice at all
        elif len(stats) >= 2:
            stats.sort()
            best_v, best_n = stats[-1]
            med_v, med_n = stats[(len(stats) - 1) // 2]
            gap = best_v - statistics.median(v for v, _ in stats)
            var = lambda q, n: max(q * (1 - q), 0.05) / n  # noqa: E731  (floor avoids se=0 at q in {0,1})
            se = (var(best_v, best_n) + var(med_v, med_n)) ** 0.5
        self.last_info = DecisionInfo(value=res.value, gap=gap, gap_se=se, n_legal=n_legal)
        if telemetry:
            legal = game.legal_moves(state)
            allowed = set(root_moves if root_moves is not None else legal)
            self.last_search = SearchDecision(res.move, result=res, filtered=tuple(m for m in legal if m not in allowed))
        return res.move


def make_player(kind: str, seed: Optional[int] = None, mcts_iterations: int = 150,
                rollout_limit: int = 4, epsilon: float = 0.1, strong_multiplier: int = 4) -> Player:
    """Factory. 'mcts_strong' is MCTS with `strong_multiplier` times the search budget."""
    kind = kind.lower()
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "greedy":
        return GreedyPlayer(seed, epsilon=epsilon)
    if kind == "mcts":
        return MCTSPlayer(seed, iterations=mcts_iterations, rollout_limit=rollout_limit)
    if kind == "mcts_strong":
        p = MCTSPlayer(seed, iterations=mcts_iterations * strong_multiplier, rollout_limit=rollout_limit)
        p.name = "mcts_strong"
        return p
    raise ValueError(f"unknown player kind: {kind}")
