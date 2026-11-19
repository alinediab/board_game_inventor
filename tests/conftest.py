import random

import pytest

from game_engine.ruleset import (CaptureMode, Direction, EndRules, MovementRule, Outcome, PieceType,
                                 PlacementConstraint, PlacementRules, RuleSet, SetupEntry, TurnRules,
                                 WinCondition, WinType)


def random_ruleset(rng: random.Random) -> RuleSet:
    """Random (possibly invalid) RuleSet used for fuzz-testing the engine."""
    rows, cols = rng.randint(3, 8), rng.randint(3, 8)
    n_pieces = rng.randint(1, 3)
    pieces = []
    for k in range(n_pieces):
        moves = []
        for _ in range(rng.randint(0, 2)):
            moves.append(MovementRule(
                directions=rng.choice(list(Direction)),
                max_distance=rng.randint(1, 3),
                capture=rng.choice(list(CaptureMode)),
                can_move_without_capture=rng.random() < 0.8,
            ))
        pieces.append(PieceType(name=f"p{k}", symbol="ABCD"[k], movements=moves,
                                promotes_to=rng.choice([None, None, f"p{rng.randrange(n_pieces)}"])))
    placement = PlacementRules(enabled=rng.random() < 0.5, piece="p0", reserve_per_player=rng.randint(1, rows * cols // 2),
                               constraint=rng.choice(list(PlacementConstraint)))
    setup = []
    if rng.random() < 0.6:
        setup.append(SetupEntry(player=0, piece=f"p{rng.randrange(n_pieces)}", row=0))
        if rows >= 5 and rng.random() < 0.5:
            setup.append(SetupEntry(player=0, piece=f"p{rng.randrange(n_pieces)}", row=1))
    wins = []
    for _ in range(rng.randint(1, 2)):
        t = rng.choice(list(WinType))
        wins.append(WinCondition(type=t, length=rng.randint(3, 5) if t == WinType.N_IN_A_ROW else None,
                                 count=rng.randint(1, 4) if t == WinType.CAPTURE_COUNT else None))
    return RuleSet(
        name="fuzz", description="fuzz", board_rows=rows, board_cols=cols, pieces=pieces, setup=setup,
        placement=placement, win_conditions=wins,
        turn=TurnRules(actions_per_turn=rng.randint(1, 2), first_turn_actions=1,
                       forced_capture=rng.random() < 0.3),
        end=EndRules(max_turns=rng.randint(10, 80), no_moves_outcome=rng.choice(list(Outcome)),
                     turn_limit_outcome=rng.choice([Outcome.DRAW, Outcome.SCORE]), komi=rng.choice([0, 0, 0.5])),
    )


@pytest.fixture
def rng():
    return random.Random(1234)
