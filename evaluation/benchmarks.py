"""
Benchmark games for validating the evaluation pipeline.

* Tic-tac-toe and Connect Four are expressed as ordinary RuleSets and executed
  by the general engine (see game_engine/examples.py).
* A coin-flip game cannot be expressed as a RuleSet (the engine is
  deterministic by design), so it is a *controlled benchmark configuration*:
  a tiny class that implements the same engine interface. Players make 10
  meaningless choices; the winner is drawn at random when the game ends.
  It reproduces the relevant characteristic -- outcome independent of skill.

  The coin is re-sampled every time a finished state's `winner` is read, so
  search algorithms that store states cannot "memorise" a lucky outcome
  (each MCTS rollout through a terminal node sees a fresh coin flip). The
  simulator reads the winner of the real game exactly once.
"""
from __future__ import annotations

import random


class CoinState:
    """Minimal state with a lazily sampled outcome."""

    def __init__(self, rng, turn=0, to_move=0, done=False):
        self._rng, self.turn, self.plies, self.to_move, self.done = rng, turn, turn, to_move, done
        self.board, self.reserves, self.captures, self.actions_left = [0, 0], [0, 0], [0, 0], 1
        self.end_reason = "coin flip" if done else ""
        self.last_move = None

    @property
    def winner(self):
        if not self.done:
            return None
        return 0 if self._rng.random() < 0.5 else 1

    def copy(self):
        return CoinState(self._rng, self.turn, self.to_move, self.done)


class CoinFlipGame:
    name = "Coin Flip (benchmark)"
    stochastic = True

    def __init__(self, turns: int = 10, seed: int = 0):
        self.turns = turns
        self.rng = random.Random(seed)
        self.max_plies = turns + 1

    def initial_state(self) -> CoinState:
        return CoinState(self.rng)

    def legal_moves(self, s: GameState):
        return [] if s.done else [("place", 0), ("place", 1)]

    def current_player(self, s: GameState) -> int:
        return s.to_move

    def is_terminal(self, s: GameState) -> bool:
        return s.done

    def apply(self, s: CoinState, move) -> CoinState:
        return CoinState(self.rng, s.turn + 1, 1 - s.to_move, s.turn + 1 >= self.turns)

    def evaluate(self, s, seat: int) -> float:
        return 0.0  # no position is better than any other

    def describe_move(self, move) -> str:
        return "heads" if move[1] == 0 else "tails"

    def render(self, s) -> str:
        return f"(coin flip benchmark, turn {s.turn}/{self.turns})"


def benchmark_games():
    from game_engine.engine import RuleSetGame
    from game_engine.examples import connect_four, tic_tac_toe

    return {
        "coin_flip": CoinFlipGame(),
        "tic_tac_toe": RuleSetGame(tic_tac_toe()),
        "connect_four": RuleSetGame(connect_four()),
    }
