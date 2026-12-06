"""Independent tests of the game engine (no LLM involved anywhere)."""
import random

import pytest
from pydantic import ValidationError

from game_engine.board import encode
from game_engine.engine import RuleSetGame
from game_engine.examples import EXAMPLES, breakthrough_mini, checkers_lite, connect_four, tic_tac_toe
from game_engine.players import GreedyPlayer, MCTSPlayer, RandomPlayer
from game_engine.ruleset import (CaptureMode, Direction, EndRules, MovementRule, Outcome, PieceType,
                                 PlacementConstraint, PlacementRules, RuleSet, SetupEntry, TurnRules,
                                 WinCondition, WinType)
from game_engine.simulator import play_game, run_matchup
from game_engine.validator import validate_ruleset
from tests.conftest import random_ruleset


def place(game, s, r, c):
    return game.apply(s, ("place", game.geom.idx(r, c)))


def empty_movement_game(pieces, win=None, **kw) -> RuleSet:
    """A tiny movement game where tests put pieces on the board by hand."""
    return RuleSet(name="t", description="t", board_rows=kw.get("rows", 6), board_cols=kw.get("cols", 6),
                   pieces=pieces, setup=[SetupEntry(player=0, piece=pieces[0].name, row=0, cols=[0])],
                   win_conditions=win or [WinCondition(type=WinType.ELIMINATE_ALL)],
                   turn=kw.get("turn", TurnRules()), end=EndRules(max_turns=50, no_moves_outcome=Outcome.LOSE))


def state_with(game, pieces):
    """pieces: list of (seat, piece_idx, row, col)."""
    s = game.initial_state()
    s.board = [0] * game.geom.size
    for seat, p, r, c in pieces:
        s.board[game.geom.idx(r, c)] = encode(seat, p)
    s.cached_moves = None
    s.done = False
    return s


# ---------------------------------------------------------------- RuleSet ---
class TestRuleSet:
    def test_parse_from_json_like_dict(self):
        data = tic_tac_toe().model_dump(mode="json")
        again = RuleSet.model_validate(data)
        assert again == tic_tac_toe()

    def test_bad_types_rejected_by_pydantic(self):
        data = tic_tac_toe().model_dump(mode="json")
        data["win_conditions"][0]["type"] = "be_the_coolest"
        with pytest.raises(ValidationError):
            RuleSet.model_validate(data)

    def test_fingerprint_ignores_prose_only(self):
        a, b = tic_tac_toe(), tic_tac_toe()
        b.name, b.description = "Other", "Other text"
        assert a.fingerprint() == b.fingerprint()
        b.board_rows = 4
        assert a.fingerprint() != b.fingerprint()

    def test_mirrored_setup(self):
        r = breakthrough_mini()
        cells = r.expanded_setup()
        assert len(cells) == 24
        assert (1, 0, 5, 0) in cells and (1, 0, 4, 3) in cells


# -------------------------------------------------------------- validator ---
class TestValidator:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_examples_are_valid(self, name):
        res = validate_ruleset(EXAMPLES[name]())
        assert res.is_valid, res.errors

    def _codes(self, rules):
        return {e.code for e in validate_ruleset(rules).errors}

    def test_board_too_large(self):
        r = tic_tac_toe(); r.board_rows = 15
        assert "board_size" in self._codes(r)

    def test_impossible_line(self):
        r = tic_tac_toe(); r.win_conditions[0].length = 5
        assert "win_impossible_line" in self._codes(r)

    def test_unknown_piece_in_setup(self):
        r = breakthrough_mini(); r.setup[0].piece = "ghost"
        assert "setup_unknown_piece" in self._codes(r)

    def test_overlapping_mirrored_setup(self):
        r = breakthrough_mini(); r.board_rows = 3; r.setup = [SetupEntry(player=0, piece="pawn", row=1)]
        assert "setup_overlap" in self._codes(r)

    def test_elimination_without_capture(self):
        r = breakthrough_mini()
        r.pieces[0].movements = [MovementRule(directions=Direction.FORWARD)]
        r.win_conditions = [WinCondition(type=WinType.ELIMINATE_ALL)]
        assert "win_no_capture" in self._codes(r)

    def test_capture_count_impossible(self):
        r = breakthrough_mini(); r.win_conditions = [WinCondition(type=WinType.CAPTURE_COUNT, count=99)]
        assert "win_capture_impossible" in self._codes(r)

    def test_no_actions(self):
        r = tic_tac_toe(); r.placement.enabled = False
        assert "no_actions" in self._codes(r)

    def test_pie_rule_only_for_placement_games(self):
        r = breakthrough_mini(); r.turn.pie_rule = True
        assert "pie_rule_unsupported" in self._codes(r)
        t = tic_tac_toe(); t.turn.pie_rule = True
        assert validate_ruleset(t).is_valid

    @pytest.mark.parametrize("constraint", [
        PlacementConstraint.ANYWHERE, PlacementConstraint.ADJACENT_TO_OWN, PlacementConstraint.ADJACENT_TO_ANY,
    ])
    def test_far_row_race_rejects_winning_opening_placement(self, constraint):
        rules = breakthrough_mini(rows=10, cols=10)
        rules.setup = []
        rules.placement = PlacementRules(enabled=True, piece="pawn", reserve_per_player=12, constraint=constraint)
        game = RuleSetGame(rules)
        state = game.initial_state()
        action = ("place", game.geom.idx(9, 0))
        assert action in game.legal_moves(state)
        assert game.apply(state, action).winner == 0
        verdict = validate_ruleset(rules, smoke_games=0)
        assert not verdict.is_valid
        assert any(e.code == "opening_far_row_win" and "place a9" in e.message for e in verdict.errors)

    def test_far_row_race_rejects_winning_opening_slide(self):
        rules = breakthrough_mini()
        rules.setup = [SetupEntry(piece="pawn", row=0, cols=[0])]
        rules.pieces[0].movements = [MovementRule(directions=Direction.FORWARD_DIAGONAL, max_distance=5),
                                     MovementRule(directions=Direction.FORWARD, max_distance=5,
                                                  capture=CaptureMode.DISPLACE)]
        verdict = validate_ruleset(rules, smoke_games=0)
        assert not verdict.is_valid
        assert any(e.code == "opening_far_row_win" and "a0-f5" in e.message for e in verdict.errors)

    def test_knight_jump_and_dead_movement(self):
        r = breakthrough_mini()
        r.pieces[0].movements.append(MovementRule(directions=Direction.KNIGHT, capture=CaptureMode.JUMP))
        r.pieces[0].movements.append(MovementRule(directions=Direction.ALL, can_move_without_capture=False))
        codes = self._codes(r)
        assert {"knight_jump", "dead_movement"} <= codes

    def test_unbounded_turn_limit_rejected(self):
        r = tic_tac_toe(); r.end.max_turns = 999
        assert "max_turns" in self._codes(r)

    def test_mirror_conflict(self):
        r = breakthrough_mini(); r.setup.append(SetupEntry(player=1, piece="pawn", row=3))
        assert "mirror_conflict" in self._codes(r)

    def test_never_decisive_warning(self):
        r = connect_four(); r.win_conditions[0].length = 6   # practically never happens under random play
        res = validate_ruleset(r, smoke_games=12)
        assert res.is_valid
        assert any(w.code == "never_decisive" for w in res.warnings) or res.smoke_test.decisive_games > 0


# -------------------------------------------------------- move generation ---
class TestMoveGeneration:
    def test_tic_tac_toe_initial_moves(self):
        g = RuleSetGame(tic_tac_toe())
        assert len(g.legal_moves(g.initial_state())) == 9

    def test_gravity(self):
        g = RuleSetGame(connect_four())
        s = g.initial_state()
        moves = g.legal_moves(s)
        assert len(moves) == 7 and all(g.geom.rc(m[1])[0] == 0 for m in moves)
        s = g.apply(s, ("place", g.geom.idx(0, 3)))
        assert ("place", g.geom.idx(1, 3)) in g.legal_moves(s)
        assert ("place", g.geom.idx(0, 3)) not in g.legal_moves(s)

    def test_full_column_removed(self):
        g = RuleSetGame(connect_four(rows=4, cols=4))
        s = g.initial_state()
        for _ in range(4):
            s = g.apply(s, g.legal_moves(s)[0])   # always column 0 while it has space
        assert all(g.geom.rc(m[1])[1] != 0 for m in g.legal_moves(s))

    def test_adjacent_to_own_constraint(self):
        r = tic_tac_toe(); r.board_rows = r.board_cols = 5; r.win_conditions[0].length = 4
        r.placement.constraint = PlacementConstraint.ADJACENT_TO_OWN; r.placement.reserve_per_player = 12
        g = RuleSetGame(r)
        s = place(g, g.initial_state(), 0, 0)      # P1 at a0
        s = place(g, s, 4, 4)                      # P2 anywhere (has no pieces)
        targets = {g.geom.rc(m[1]) for m in g.legal_moves(s)}
        assert targets == {(0, 1), (1, 0), (1, 1)}

    def test_breakthrough_pawn_moves(self):
        g = RuleSetGame(breakthrough_mini())
        s = state_with(g, [(0, 0, 2, 2), (1, 0, 3, 3), (1, 0, 3, 2)])
        moves = set(g.legal_moves(s))
        idx = g.geom.idx
        assert ("move", idx(2, 2), idx(3, 1), -1) in moves          # diagonal step to empty
        assert ("move", idx(2, 2), idx(3, 3), idx(3, 3)) in moves   # diagonal capture
        assert ("move", idx(2, 2), idx(3, 2), -1) not in moves      # forward is blocked
        assert ("move", idx(2, 2), idx(3, 2), idx(3, 2)) not in moves  # no straight capture

    def test_second_player_moves_downwards(self):
        g = RuleSetGame(breakthrough_mini())
        s = state_with(g, [(1, 0, 3, 3), (0, 0, 0, 0)])
        s.to_move = 1
        dests = {g.geom.rc(m[2]) for m in g.legal_moves(s)}
        assert dests == {(2, 2), (2, 3), (2, 4)}

    def test_slide_blocked_and_displace_capture(self):
        rook = PieceType(name="rook", symbol="R", movements=[
            MovementRule(directions=Direction.ORTHOGONAL, max_distance=8, capture=CaptureMode.DISPLACE)])
        g = RuleSetGame(empty_movement_game([rook]))
        s = state_with(g, [(0, 0, 0, 0), (1, 0, 0, 3), (0, 0, 2, 0)])
        dests = {(g.geom.rc(m[2]), m[3] >= 0) for m in g.legal_moves(s) if m[1] == g.geom.idx(0, 0)}
        assert dests == {((0, 1), False), ((0, 2), False), ((0, 3), True), ((1, 0), False)}

    def test_jump_capture_needs_empty_landing(self):
        man = PieceType(name="man", symbol="M", movements=[
            MovementRule(directions=Direction.FORWARD_DIAGONAL, capture=CaptureMode.JUMP)])
        g = RuleSetGame(empty_movement_game([man]))
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2), (1, 0, 2, 0), (1, 0, 3, 3)])
        moves = set(g.legal_moves(s))
        assert ("move", idx(1, 1), idx(3, 3), idx(2, 2)) not in moves   # landing occupied
        s2 = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2)])
        assert ("move", idx(1, 1), idx(3, 3), idx(2, 2)) in set(g.legal_moves(s2))

    def test_knight_leaps_over_pieces(self):
        knight = PieceType(name="knight", symbol="N", movements=[
            MovementRule(directions=Direction.KNIGHT, capture=CaptureMode.DISPLACE)])
        g = RuleSetGame(empty_movement_game([knight]))
        s = state_with(g, [(0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 2, 1)])
        from_a0 = {g.geom.rc(m[2]) for m in g.legal_moves(s) if m[1] == 0}
        assert from_a0 == {(1, 2), (2, 1)}

    def test_forced_capture(self):
        g = RuleSetGame(checkers_lite())
        s = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2), (0, 0, 0, 4)])
        moves = g.legal_moves(s)
        assert moves and all(m[3] >= 0 for m in moves)


# --------------------------------------------------------- move execution ---
class TestExecution:
    def test_placement_updates_board_reserve_and_turn(self):
        g = RuleSetGame(tic_tac_toe())
        s0 = g.initial_state()
        s1 = place(g, s0, 1, 1)
        assert s1.board[g.geom.idx(1, 1)] > 0 and s1.reserves == [4, 5]
        assert s1.to_move == 1 and s1.turn == 1
        assert s0.board[g.geom.idx(1, 1)] == 0, "apply must not mutate the input state"

    def test_capture_removes_piece(self):
        g = RuleSetGame(checkers_lite())
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2), (1, 0, 5, 5)])
        s = g.apply(s, ("move", idx(1, 1), idx(3, 3), idx(2, 2)))
        assert s.board[idx(2, 2)] == 0 and s.board[idx(3, 3)] > 0 and s.captures == [1, 0]

    def test_promotion(self):
        g = RuleSetGame(checkers_lite())
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 4, 1), (1, 0, 0, 5)])
        s = g.apply(s, ("move", idx(4, 1), idx(5, 2), -1))
        assert s.board[idx(5, 2)] == encode(0, 1)   # became a king

    def test_pie_rule_swap(self):
        r = tic_tac_toe(); r.turn.pie_rule = True
        g = RuleSetGame(r)
        s = place(g, g.initial_state(), 1, 1)
        assert ("swap",) in g.legal_moves(s)
        s = g.apply(s, ("swap",))
        assert s.board[g.geom.idx(1, 1)] < 0 and s.to_move == 0 and s.reserves == [5, 4]
        s = place(g, s, 0, 0)
        assert ("swap",) not in g.legal_moves(s)

    def test_multi_action_turns(self):
        r = tic_tac_toe(); r.board_rows = r.board_cols = 6; r.win_conditions[0].length = 6
        r.placement.reserve_per_player = 18; r.end.max_turns = 30
        r.turn = TurnRules(actions_per_turn=2, first_turn_actions=1)
        g = RuleSetGame(r)
        s = place(g, g.initial_state(), 0, 0)
        assert s.to_move == 1 and s.actions_left == 2
        s = place(g, s, 5, 5)
        assert s.to_move == 1 and s.actions_left == 1
        s = place(g, s, 5, 4)
        assert s.to_move == 0 and s.turn == 2


# ------------------------------------------------------ win/draw detection ---
class TestWinAndDraw:
    @pytest.mark.parametrize("cells", [
        [(0, 0), (0, 1), (0, 2)], [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 1), (2, 2)], [(0, 2), (1, 1), (2, 0)]])
    def test_three_in_a_row_all_orientations(self, cells):
        g = RuleSetGame(tic_tac_toe())
        others = [(r, c) for r in range(3) for c in range(3) if (r, c) not in cells]
        s = g.initial_state()
        filler = others[:2]
        for k in range(3):
            s = place(g, s, *cells[k])
            if k < 2:
                assert not s.done
                s = place(g, s, *filler[k])
        assert s.done and s.winner == 0 and "3 in a row" in s.end_reason

    def test_opponent_pieces_do_not_count(self):
        g = RuleSetGame(tic_tac_toe())
        s = g.initial_state()
        for r, c in [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)]:  # P1: a0, b1, c2 diagonal ... alternate
            s = place(g, s, r, c)
        assert s.done and s.winner == 0  # P1 owns (0,0),(1,1),(2,2)

    def test_tic_tac_toe_full_board_draw(self):
        g = RuleSetGame(tic_tac_toe())
        s = g.initial_state()
        # X O X / X O O / O X X  -> no line for anybody
        seq = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 0), (1, 2), (2, 1), (2, 0), (2, 2)]
        for r, c in seq:
            assert not s.done
            s = place(g, s, r, c)
        assert s.done and s.winner is None

    def test_reach_far_row_for_both_seats(self):
        g = RuleSetGame(breakthrough_mini())
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 4, 0), (1, 0, 1, 5)])
        s1 = g.apply(s, ("move", idx(4, 0), idx(5, 0), -1))
        assert s1.done and s1.winner == 0
        s.to_move = 1; s.cached_moves = None
        s2 = g.apply(s, ("move", idx(1, 5), idx(0, 5), -1))
        assert s2.done and s2.winner == 1

    def test_eliminate_all(self):
        g = RuleSetGame(checkers_lite())
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2)])
        s = g.apply(s, ("move", idx(1, 1), idx(3, 3), idx(2, 2)))
        assert s.done and s.winner == 0 and "eliminated" in s.end_reason

    def test_capture_count(self):
        r = checkers_lite(); r.win_conditions = [WinCondition(type=WinType.CAPTURE_COUNT, count=1)]
        g = RuleSetGame(r)
        idx = g.geom.idx
        s = state_with(g, [(0, 0, 1, 1), (1, 0, 2, 2), (1, 0, 5, 5)])
        s = g.apply(s, ("move", idx(1, 1), idx(3, 3), idx(2, 2)))
        assert s.done and s.winner == 0

    def test_turn_limit_draw_and_score_with_komi(self):
        r = tic_tac_toe(); r.board_rows = r.board_cols = 5; r.win_conditions[0].length = 5
        r.placement.reserve_per_player = 12; r.end.max_turns = 4
        g = RuleSetGame(r)
        s = g.initial_state()
        for r_, c in [(0, 0), (4, 4), (0, 2), (4, 2)]:
            s = place(g, s, r_, c)
        assert s.done and s.winner is None and "turn limit" in s.end_reason
        r.end.turn_limit_outcome = Outcome.SCORE; r.end.max_turns = 3; r.end.komi = 0.5
        g = RuleSetGame(r)
        s = g.initial_state()
        for r_, c in [(0, 0), (4, 4), (0, 2)]:   # P1 has 2 stones, P2 has 1 + 0.5 komi
            s = place(g, s, r_, c)
        assert s.done and s.winner == 0
        r.end.komi = 1.5
        g = RuleSetGame(r)
        s = g.initial_state()
        for r_, c in [(0, 0), (4, 4), (0, 2)]:
            s = place(g, s, r_, c)
        assert s.done and s.winner == 1

    def test_no_moves_lose(self):
        pawn = PieceType(name="pawn", symbol="P", movements=[MovementRule(directions=Direction.FORWARD)])
        g = RuleSetGame(empty_movement_game([pawn], win=[WinCondition(type=WinType.REACH_FAR_ROW)]))
        idx = g.geom.idx
        # P2's only pawn is blocked head-on by a P1 pawn and cannot capture
        s = state_with(g, [(1, 0, 3, 0), (0, 0, 2, 0), (0, 0, 0, 5)])
        s = g.apply(s, ("move", idx(0, 5), idx(1, 5), -1))
        assert s.done and s.winner == 0 and "no legal action" in s.end_reason


# -------------------------------------------- termination & simulation ---
class TestSimulation:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_random_games_terminate(self, name):
        g = RuleSetGame(EXAMPLES[name]())
        for i in range(30):
            res = play_game(g, [RandomPlayer(i), RandomPlayer(i + 99)])
            assert res.turns <= g.rules.end.max_turns
            assert res.plies <= g.max_plies

    def test_fuzzed_valid_rulesets_never_crash_or_hang(self, rng):
        checked = 0
        for _ in range(250):
            r = random_ruleset(rng)
            if not validate_ruleset(r, smoke_games=0).is_valid:
                continue
            checked += 1
            g = RuleSetGame(r)
            for i in range(5):
                res = play_game(g, [RandomPlayer(i), GreedyPlayer(i + 1)])
                assert res.turns <= r.end.max_turns
        assert checked >= 20, "fuzzer produced too few valid rulesets to be meaningful"

    def test_reproducible_with_seed(self):
        a = run_matchup(connect_four(), "greedy", "random", 30, seed=5)
        b = run_matchup(connect_four(), "greedy", "random", 30, seed=5)
        c = run_matchup(connect_four(), "greedy", "random", 30, seed=6)
        strip = lambda m: m.model_dump(exclude={"seconds"})  # noqa: E731
        assert strip(a) == strip(b)
        assert strip(a) != strip(c) or a.avg_turns != c.avg_turns

    def test_seat_alternation(self):
        m = run_matchup(tic_tac_toe(), "random", "greedy", 21)
        assert m.a_as_seat0 == 11
        assert m.seat0_wins + m.seat1_wins + m.draws == 21
        assert m.a_wins + m.b_wins + m.draws == 21

    def test_random_tic_tac_toe_matches_known_statistics(self):
        # Exact values under uniformly random play: P1 58.5%, P2 28.8%, draw 12.7%
        m = run_matchup(tic_tac_toe(), "random", "random", 6000, seed=3)
        assert abs(m.seat0_wins / 6000 - 0.585) < 0.025
        assert abs(m.seat1_wins / 6000 - 0.288) < 0.025
        assert abs(m.draws / 6000 - 0.127) < 0.02


# ------------------------------------------------------------- players ---
class TestPlayers:
    def test_mcts_takes_immediate_win(self):
        g = RuleSetGame(tic_tac_toe())
        s = g.initial_state()
        for r, c in [(0, 0), (2, 2), (0, 1), (2, 0)]:
            s = place(g, s, r, c)
        mv = MCTSPlayer(seed=1, iterations=50).choose(g, s)
        assert mv == ("place", g.geom.idx(0, 2))

    def test_mcts_blocks_immediate_loss(self):
        g = RuleSetGame(tic_tac_toe())
        s = g.initial_state()
        for r, c in [(0, 0), (1, 1), (0, 1)]:   # P1 threatens (0,2); P2 to move
            s = place(g, s, r, c)
        mv = MCTSPlayer(seed=1, iterations=50).choose(g, s)
        assert mv == ("place", g.geom.idx(0, 2))

    def test_greedy_takes_immediate_win(self):
        g = RuleSetGame(connect_four())
        s = g.initial_state()
        for c in [0, 6, 1, 6, 2, 5]:
            s = g.apply(s, [m for m in g.legal_moves(s) if g.geom.rc(m[1])[1] == c][0])
        mv = GreedyPlayer(seed=0, epsilon=0).choose(g, s)
        assert g.geom.rc(mv[1]) == (0, 3)

    def test_mcts_never_loses_tic_tac_toe_to_random(self):
        m = run_matchup(tic_tac_toe(), "mcts", "random", 12, mcts_iterations=200)
        assert m.b_wins == 0

    def test_strength_ordering_on_checkers(self):
        m = run_matchup(checkers_lite(), "mcts", "greedy", 6, mcts_iterations=150)
        g = run_matchup(checkers_lite(), "greedy", "random", 40)
        assert m.a_wins >= 5 and g.a_wins > g.b_wins

    def test_mcts_records_estimates(self):
        m = run_matchup(connect_four(rows=5, cols=5), "mcts", "mcts", 2, mcts_iterations=60, record_traces=True)
        tr = m.traces[0]
        assert len(tr.p0_estimates) == tr.plies
        assert all(v is None or 0.0 <= v <= 1.0 for v in tr.p0_estimates)
