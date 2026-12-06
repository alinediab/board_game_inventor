from game_engine.examples import checkers_lite, tic_tac_toe
from game_engine.engine import RuleSetGame
from game_engine.players import make_player
from game_engine.playground import Match
from game_engine.ruleset import TurnRules
from game_engine.simulator import SimulationConfig


def test_human_actions_validate_turn_and_ply_including_multi_action_turns():
    rules = tic_tac_toe()
    rules.turn = TurnRules(actions_per_turn=2, first_turn_actions=2, pie_rule=True)
    match = Match(rules, 2, "random", 0, SimulationConfig())
    assert not match.play_human(("place", 100), 0)
    assert match.play_human(("place", 0), 0)
    assert match.human_to_move
    assert not match.play_human(("place", 1), 0)
    assert not match.play_human(("place", 0), 1)
    assert match.play_human(("place", 1), 1)
    assert not match.human_to_move
    assert match.play_opponent() in (1, 2)
    assert match.play_opponent() == 0
    assert match.human_to_move or match.state.done
    assert [m.seat for m in match.actions][:3] == [0, 0, 1]
    assert match.positions[0].board == [0] * 9
    rules.name = "Changed"
    assert match.game.name != rules.name


def test_human_can_swap_sides_and_capture_with_engine_actions():
    rules = tic_tac_toe()
    rules.turn.pie_rule = True
    match = Match(rules, 1, "random", 1, SimulationConfig())
    assert match.play_opponent() == 1
    before = match.state.board
    assert match.play_human(("swap",), 1)
    assert match.state.board == [-v for v in before]

    match = Match(checkers_lite(), 1, "random", 0, SimulationConfig())
    match.state.board = [0] * 36
    match.state.board[7], match.state.board[14] = 1, -1
    match.state.cached_moves = None
    assert match.play_human(("move", 7, 21, 14), 0)
    assert match.state.board[21] == 1 and match.state.board[14] == 0
    assert match.state.captures == [1, 0]
    assert match.state.done and match.state.winner == 0


def test_mcts_telemetry_is_opt_in_and_preserves_seeded_moves_and_estimates():
    game = RuleSetGame(tic_tac_toe())
    plain = make_player("mcts", seed=23, mcts_iterations=5)
    observed = make_player("mcts", seed=23, mcts_iterations=5)
    state = game.initial_state()
    while not game.is_terminal(state):
        move = plain.choose(game, state)
        assert observed.choose(game, state, telemetry=True) == move
        assert observed.last_info == plain.last_info
        assert observed.rng.getstate() == plain.rng.getstate()
        decision = observed.last_search
        assert decision.move == move and plain.last_search is None
        if decision.immediate_win:
            assert decision.result is None
            assert game.apply(state, move).winner == game.current_player(state)
        else:
            assert sum(n for _, n, _ in decision.result.child_stats) == decision.result.iterations
            assert set(decision.filtered).isdisjoint(m for m, _, _ in decision.result.child_stats)
        state = game.apply(state, move)


def test_hint_does_not_touch_opponent_rng_or_replay():
    match = Match(tic_tac_toe(), 1, "mcts", 0, SimulationConfig(mcts_iterations=10))
    rng = match.player.rng.getstate()
    match.get_hint()
    assert match.hint[1].move in match.game.legal_moves(match.state)
    assert match.player.rng.getstate() == rng and not match.actions
    assert match.play_human(match.hint[1].move, 0)
    assert match.hint is None
    match.play_opponent()
    assert match.actions[1].search.move == match.actions[1].move
