"""Smoke test of the Streamlit interface (dry-run mode, no API key)."""
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from game_engine.examples import seed_design, tic_tac_toe
from game_engine.playground import Match
from game_engine.ruleset import Direction, MovementRule, SetupEntry, TurnRules
from game_engine.simulator import SimulationConfig
from graph.state import GameDesignState, IterationRecord


def test_app_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BGI_OUTPUT_DIR", str(tmp_path))
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app, default_timeout=600)
    at.run()
    assert not at.exception
    at.sidebar.toggle[0].set_value(True).run()
    at.sidebar.slider[0].set_value(1).run()
    at.sidebar.selectbox[0].set_value("quick").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Status", "Iterations", "Games simulated"} <= labels
    assert len(at.tabs) == 9
    assert any(m.name == "Designer" for m in at.chat_message)
    assert any(m.name == "Rules Lawyer" for m in at.chat_message)
    inspector = at.tabs[7]
    assert inspector.subheader[0].value == "Message Inspector"
    assert any("AI (tool request)" in item.label for item in inspector.expander)
    assert any("ToolMessage" in item.label for item in inspector.expander)
    printed = capsys.readouterr().out
    assert "[SCRIPTED" in printed and "<SystemMessage>" in printed and "<ToolMessage>" in printed


def test_playground_clicks_replay_heatmaps_rating_and_rematch(monkeypatch):
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app, default_timeout=30).run()
    rules = tic_tac_toe()
    accepted = IterationRecord(iteration=1, name=rules.name, fingerprint=rules.fingerprint(), ruleset=rules,
                               valid=True, outcome="accepted", meets_criteria=True)
    design = GameDesignState(history=[accepted], best_iteration=1, final_ruleset=rules, sim_profile="quick")
    reports = []

    def capture_report(_thread, report):
        reports.append(report)
        return iter(())

    monkeypatch.setattr("graph.runner.save_outputs", lambda *_: None)
    at.session_state["session_real"] = SimpleNamespace(state=lambda _: design, hack=capture_report,
                                                       deps=SimpleNamespace(progress=None))
    at.session_state["thread-session_real"] = "playground-test"
    at.session_state["studio-view"] = "The Playground"
    at.run()
    assert not at.exception
    next(b for b in at.button if b.label == "Start match").click().run()
    assert not at.exception
    match = at.session_state["match-playground-test"]
    assert not match.actions

    while not match.state.done:
        move = match.game.legal_moves(match.state)[0]
        at.button(key=f"play-board-{match.id}-{match.state.plies}-cell-{move[1]}").click().run()
        assert not at.exception
        plies = match.state.plies
        at.run()
        assert match.state.plies == plies
    at.radio(key=f"enjoyment-{match.id}").set_value(4).run()
    assert match.enjoyment == 4
    next(b for b in at.button if b.label == "Review the match").click().run()
    assert not at.exception
    at.selectbox(key=f"jump-{match.id}").set_value(2).run()
    assert not at.exception
    assert at.select_slider(key=f"replay-{match.id}").value == 2
    assert any("Search effort" in m.value for m in at.markdown)
    next(a for a in at.text_area if a.label == "Describe what happened").input("The opening feels forced.")
    next(b for b in at.button if b.label == "Investigate report").click().run()
    assert not at.exception and not at.error and len(reports) == 1, [e.value for e in at.error]
    report = reports[0]
    assert report.position_ply == 2 and report.position["board"] == match.positions[2].board
    assert report.ruleset == rules and report.iteration == 1 and report.enjoyment == 4
    assert report.actions == [(a.seat, a.move) for a in match.actions]
    next(b for b in at.button if b.label == "Rematch").click().run()
    assert not at.exception
    new_match = at.session_state["match-playground-test"]
    assert new_match.id != match.id and not new_match.actions


def test_overlapping_movement_rules_allow_one_click_per_action():
    rules = seed_design()
    rules.board_rows = rules.board_cols = 5
    rules.mirror_setup = False
    rules.setup = [SetupEntry(piece="stone", row=2, cols=[0]),
                   SetupEntry(player=1, piece="stone", row=4, cols=[4])]
    rules.turn = TurnRules(actions_per_turn=2, first_turn_actions=2)
    rules.pieces[0].movements = [MovementRule(directions=d) for d in (Direction.ORTHOGONAL, Direction.FORWARD)]
    match = Match(rules, 1, "random", 0, SimulationConfig())
    accepted = IterationRecord(iteration=1, name=rules.name, fingerprint=rules.fingerprint(), ruleset=rules,
                               valid=True, outcome="accepted", meets_criteria=True)
    design = GameDesignState(history=[accepted], best_iteration=1, final_ruleset=rules)
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app, default_timeout=30)
    at.session_state["session_real"] = SimpleNamespace(state=lambda _: design)
    at.session_state["thread-session_real"] = "overlapping-moves"
    at.session_state["match-overlapping-moves"] = match
    at.session_state["studio-view"] = "The Playground"
    at.run()

    def click_cell(index):
        at.button(key=f"play-board-{match.id}-{match.state.plies}-cell-{index}").click().run()
        assert not at.exception, [error.message for error in at.exception]

    click_cell(0)
    assert match.human_to_move and match.state.plies == 1
    move = ("move", 10, 15, -1)
    assert match.game.legal_moves(match.state).count(move) == 2
    click_cell(10)
    assert match.state.plies == 1
    click_cell(15)

    assert [item.seat for item in match.actions] == [0, 0, 1, 1]
    assert match.actions[1].move == move
    assert match.human_to_move and match.state.plies == 4
    at.run()
    assert not at.exception and match.state.plies == 4


def test_playground_starts_valid_rejected_versions_as_experimental():
    rules = tic_tac_toe()
    base = IterationRecord(iteration=1, name=rules.name, fingerprint=rules.fingerprint(), ruleset=rules,
                           valid=True, outcome="rejected_balance")
    design = GameDesignState(history=[
        base, base.model_copy(update={"iteration": 2, "outcome": "rejected_fun"}),
        base.model_copy(update={"iteration": 3, "valid": False, "outcome": "rejected_by_rules_lawyer"}),
    ], best_iteration=1)
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app)
    at.session_state["session_real"] = SimpleNamespace(state=lambda _: design)
    at.session_state["thread-session_real"] = "experimental"
    at.session_state["studio-view"] = "The Playground"
    at.run()
    versions = next(s for s in at.selectbox if s.label == "Game version")
    assert len(versions.options) == 2 and all("Experimental" in name for name in versions.options)
    versions.set_value(2)
    next(b for b in at.button if b.label == "Start match").click().run()
    assert not at.exception
    assert at.session_state["match-experimental"].iteration == 2
    assert any("Experimental game" in element.value for element in at.info)


def test_playground_identifies_and_opens_follow_up_selection():
    rules = tic_tac_toe()
    revised = rules.model_copy(update={"name": "Revised game"})
    original = IterationRecord(iteration=1, name=rules.name, fingerprint=rules.fingerprint(), ruleset=rules,
                               valid=True, outcome="rejected_balance")
    new = original.model_copy(update={"iteration": 2, "name": revised.name, "ruleset": revised})
    design = GameDesignState(history=[original, new], best_iteration=2, iteration=2, final_ruleset=revised,
                             follow_up_from_iteration=1)
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app)
    at.session_state["session_real"] = SimpleNamespace(state=lambda _: design)
    at.session_state["thread-session_real"] = "follow-up"
    at.session_state["match-follow-up"] = Match(rules, 1, "random", 0, SimulationConfig())
    at.session_state["studio-view"] = "The Playground"
    at.run()
    assert any("This match uses iteration 1" in item.value for item in at.info)
    next(b for b in at.button if b.label == "Play the selected version").click().run()
    assert not at.exception
    assert at.session_state["match-follow-up"].game.rules == revised
    assert at.session_state["match-follow-up"].iteration == 2
