"""A human-versus-AI match and its replay, backed by the rules engine."""
from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from .engine import RuleSetGame
from .players import MCTSPlayer, SearchDecision, make_player
from .ruleset import RuleSet
from .simulator import SimulationConfig

OPPONENTS = {
    "random": "The Rookie · Random",
    "greedy": "The Tactician · Greedy",
    "mcts": "The Strategist · MCTS",
    "mcts_strong": "The Master · Strong MCTS",
}


@dataclass(frozen=True)
class PlayedAction:
    seat: int
    move: tuple
    turn: int
    search: SearchDecision | None = None


class Match:
    def __init__(self, rules: RuleSet, iteration: int, opponent: str, human: int,
                 config: SimulationConfig):
        self.id = uuid4().hex
        self.game = RuleSetGame(rules.model_copy(deep=True))
        self.iteration = iteration
        self.opponent = opponent
        self.human = human
        self.config = config.model_copy()
        self.player = self.make_player(opponent)
        self.positions = [self.game.initial_state()]
        self.actions: list[PlayedAction] = []
        self.enjoyment: int | None = None
        self.hint: tuple[int, SearchDecision] | None = None

    @property
    def state(self):
        return self.positions[-1]

    @property
    def human_to_move(self) -> bool:
        return not self.game.is_terminal(self.state) and self.game.current_player(self.state) == self.human

    def make_player(self, kind: str):
        cfg = self.config
        return make_player(kind, seed=cfg.seed, mcts_iterations=cfg.mcts_iterations,
                           rollout_limit=cfg.rollout_limit, epsilon=cfg.greedy_epsilon,
                           strong_multiplier=cfg.strong_multiplier)

    def _apply(self, move: tuple, search: SearchDecision | None = None) -> None:
        before = self.state
        after = self.game.apply(before, move)
        self.actions.append(PlayedAction(self.game.current_player(before), move, before.turn, search))
        self.positions.append(after)
        self.hint = None

    def play_human(self, move: tuple, expected_ply: int) -> bool:
        if (not self.human_to_move or expected_ply != self.state.plies
                or move not in self.game.legal_moves(self.state)):
            return False
        self._apply(move)
        return True

    def play_opponent(self) -> int:
        played = 0
        while not self.game.is_terminal(self.state) and not self.human_to_move:
            if isinstance(self.player, MCTSPlayer):
                move = self.player.choose(self.game, self.state, telemetry=True)
                self._apply(move, self.player.last_search)
            else:
                self._apply(self.player.choose(self.game, self.state))
            played += 1
        return played

    def get_hint(self) -> None:
        if self.human_to_move and self.hint is None:
            player = self.make_player("mcts")
            player.choose(self.game, self.state, telemetry=True)
            self.hint = (self.state.plies, player.last_search)
