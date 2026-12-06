"""
Tests of the agents + LangGraph workflow, using the ScriptedChatModel (no API
key). Every tool call in these tests is real: validation, simulation, balance
statistics, fun metrics and Chroma retrieval all execute.
"""
import pathlib

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from agents.base import AgentFailure, run_agent
from agents.common import Deps, make_context
from agents.schemas import BalanceReport, DesignerOutput, FunReport, RulesValidationReport
from game_engine.examples import breakthrough_mini, seed_design, tic_tac_toe
from game_engine.playground import Match
from game_engine.simulator import MatchupResult, SimulationResults
from graph import routing
from graph.playtest import PlaytestReport, position_snapshot, probe_position, regression_reason
from graph.runner import Session
from graph.state import GameDesignState
from graph.workflow import (build_graph, checkpoint_summary, follow_up_input, get_state, run_config,
                            start_input)
from rag.ingest import build_vector_store, load_documents
from rag.retriever import retrieve
from tools.context import EvalContext
from tools.validation_tool import make_validation_tool
from utils.message_inspector import inspect_messages
from utils.scripted_model import ScriptedChatModel


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    s, _ = build_vector_store(DeterministicFakeEmbedding(size=64), persist_dir=tmp_path_factory.mktemp("vdb") / "db")
    return s


def invalid_design():
    r = seed_design()
    r.win_conditions[0].length = 9          # cannot fit on a 6x6 board
    return r


def make_graph(store, designs, **model_kw):
    model = ScriptedChatModel(designs=designs)
    model.shared.update(model_kw)
    deps = Deps(model_factory=lambda agent: model, rag_store=store, sim_workers=1, max_retries=1)
    return build_graph(deps), model


def run(graph, thread, max_iter=3, min_fun=70.0):
    graph.invoke(start_input("test brief", max_iter, min_fun, "quick", verbose=False), run_config(thread, max_iter))
    return get_state(graph, thread)


# ------------------------------------------------------------------ RAG ---
class TestRAG:
    def test_documents_have_attribution(self):
        docs = load_documents()
        assert len({d.metadata["source_file"] for d in docs}) >= 10
        assert all(d.metadata["sources"] for d in docs)

    @pytest.mark.parametrize("role", ["designer", "balance", "fun", "rulebook"])
    def test_role_filter(self, store, role):
        res = retrieve("first player advantage", role=role, k=4, store=store)
        assert res and all(doc.metadata[f"for_{role}"] for doc, _ in res)


# --------------------------------------------------------------- routing ---
class TestRouting:
    def st(self, **kw):
        return GameDesignState(**kw)

    def test_rules_routing(self):
        from game_engine.validator import ValidationResult
        valid = ValidationResult(is_valid=True)
        invalid = ValidationResult(is_valid=False)
        assert routing.route_after_rules(self.st(validation=valid, iteration=1)) == "simulator"
        assert routing.route_after_rules(self.st(validation=invalid, iteration=1, max_iterations=3)) == "designer"
        assert routing.route_after_rules(self.st(validation=invalid, iteration=3, max_iterations=3)) == "finalize"

    def test_failure_safeguard(self):
        s = self.st(iteration=1, max_iterations=5, consecutive_failures=2, current_ruleset=seed_design())
        assert routing.route_after_designer(s) == "finalize"
        assert not routing.can_iterate(s)

    def test_finalize_routing(self):
        assert routing.route_after_finalize(self.st()) == "end"
        assert routing.route_after_finalize(self.st(final_ruleset=seed_design())) == "rulebook_writer"


# ------------------------------------------------------------ agent base ---
class TestAgentRun:
    def tools(self):
        ctx = EvalContext(ruleset=tic_tac_toe())
        return [make_validation_tool(ctx)]

    def test_messages_and_structured_output(self, capsys):
        model = ScriptedChatModel()
        run_ = run_agent("Rules Lawyer", model, "system", "audit", RulesValidationReport, 1, tools=self.tools(),
                         verbose=True)
        assert isinstance(run_.output, RulesValidationReport) and run_.output.is_valid
        types = [type(m) for m in run_.messages]
        assert types[:2] == [SystemMessage, HumanMessage] and ToolMessage in types
        kinds = [r["kind"] for r in run_.records]
        assert {"SYSTEM", "HUMAN", "AI (tool request)", "TOOL (result)", "AI (response)", "AI (structured)"} <= set(kinds)
        call = next(r for r in run_.records if r["kind"] == "AI (tool request)")
        assert call["tool_calls"][0]["name"] == "validate_current_ruleset"
        res = next(r for r in run_.records if r["kind"] == "TOOL (result)")
        assert res["tool_name"] == "validate_current_ruleset" and '"is_valid"' in res["content"]
        assert call["tool_calls"][0]["id"] == res["tool_call_id"]
        assert call["tool_calls"][0]["result_sequence"] == res["sequence"]
        assert res["request_sequence"] == call["sequence"] < res["sequence"]
        final = run_.records[-1]
        assert final["kind"] == "AI (structured)" and type(run_.messages[-1]) is AIMessage
        assert final["structured_output"]["parsed"] == run_.output.model_dump(mode="json")
        assert "result_sequence" not in final["tool_calls"][0]
        printed = capsys.readouterr().out
        assert "[SCRIPTED | Rules Lawyer" in printed and "parsed RulesValidationReport" in printed
        assert f"tool_call_id={res['tool_call_id']}" in printed

    def test_retry_after_invalid_structured_output(self):
        model = ScriptedChatModel()
        model.shared["invalid_next"] = 1
        run_ = run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                         max_retries=2, verbose=False)
        assert run_.attempts == 2 and run_.output is not None
        assert any("invalid" in n for n in run_.notes)
        rejected, retry, accepted = run_.records[-3:]
        assert rejected["kind"] == accepted["kind"] == "AI (structured)"
        assert rejected["structured_output"]["error"] and accepted["structured_output"]["parsed"]
        assert retry["class"] == "HumanMessage" and "was rejected" in retry["content"]
        assert rejected["sequence"] < retry["sequence"] < accepted["sequence"]

    def test_waits_and_retries_on_rate_limit(self, monkeypatch):
        import config
        monkeypatch.setattr(config, "LLM_RATE_LIMIT_WAIT_S", 0.0)
        model = ScriptedChatModel()
        model.shared["rate_limit_next"] = 2     # two "429 quota" errors, then success
        run_ = run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                         max_retries=0, verbose=False)
        assert run_.output is not None and run_.attempts == 3
        assert sum("429" in n for n in run_.notes) == 2

    def test_provider_retry_delay_is_respected(self):
        from agents.base import backoff, suggested_delay
        gemini = RuntimeError("429 ... Quota exceeded ... limit: 15 ... Please retry in 55.628455108s. "
                              "[{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '55s'}]")
        assert suggested_delay(gemini) == pytest.approx(55.628, abs=0.01)
        assert backoff(gemini, 0) == pytest.approx(57.6, abs=0.1)
        assert suggested_delay(RuntimeError("429 Please retry in 661.27ms.")) == pytest.approx(0.661, abs=0.001)
        assert backoff(RuntimeError("bad schema"), 0) == 0.5

    def test_shared_rate_limiter_for_gemini(self, monkeypatch):
        import config
        from utils import llm
        monkeypatch.setattr(config, "LLM_PROVIDER", "google")
        monkeypatch.setattr(config, "LLM_REQUESTS_PER_MINUTE", 12.0)
        monkeypatch.setattr(llm, "_RATE_LIMITER", None)
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        a, b = llm.get_chat_model(), llm.get_chat_model(temperature=0.0)
        assert a.rate_limiter is not None and a.rate_limiter is b.rate_limiter
        assert a.rate_limiter.requests_per_second == pytest.approx(0.2)

    def test_failure_after_retries(self):
        model = ScriptedChatModel()
        model.shared["fail_next"] = 5
        with pytest.raises(AgentFailure) as caught:
            run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                      max_retries=1, verbose=False)
        assert caught.value.records[-1]["class"] == "HumanMessage"
        assert any(r["class"] == "ToolMessage" for r in caught.value.records)

    def test_required_tool_fallback_appears_as_actual_human_input(self, monkeypatch):
        monkeypatch.setattr("utils.scripted_model.SKIP_TOOLS", {"validate_current_ruleset"})
        run_ = run_agent("Rules Lawyer", ScriptedChatModel(), "s", "t", RulesValidationReport, 1,
                         tools=self.tools(), required_tools=["validate_current_ruleset"], verbose=False)
        record = next(r for r in run_.records if "Executed by the workflow" in r["content"])
        assert record["class"] == "HumanMessage" and '"is_valid"' in record["content"]
        assert all(r["class"] != "ToolMessage" for r in run_.records)

    def test_parallel_calls_link_by_id_and_private_fields_are_excluded(self, monkeypatch):
        secret = "credential-for-test-only"
        monkeypatch.setenv("OPENAI_API_KEY", secret)
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content=f"audit {secret}"),
            AIMessage(content=[{"type": "reasoning", "text": "hidden reasoning"},
                               {"type": "text", "text": "Visible answer"}],
                      additional_kwargs={"__gemini_thought_signatures": ["opaque-private-signature"]}),
            AIMessage(content="", tool_calls=[
                {"name": "check", "args": {"value": 1}, "id": "call-a"},
                {"name": "check", "args": {"api_key": "other-secret"}, "id": "call-b"},
            ]),
            ToolMessage(content="result b", tool_call_id="call-b", name="check"),
            ToolMessage(content="result a", tool_call_id="call-a", name="check"),
        ]
        records = inspect_messages(messages, "Auditor", 2)
        assert [r["class"] for r in records] == [type(m).__name__ for m in messages]
        assert [r["sequence"] for r in records] == list(range(1, 7))
        assert records[2]["content"] == "Visible answer"
        assert [tc["result_sequence"] for tc in records[3]["tool_calls"]] == [6, 5]
        assert records[4]["tool_arguments"] == {"api_key": "[redacted]"}
        assert records[5]["tool_arguments"] == {"value": 1}
        assert all(text not in repr(records) for text in (secret, "other-secret", "hidden reasoning", "opaque-private-signature"))

    def test_required_tool_executed_by_node_when_skipped(self):
        model = ScriptedChatModel()
        run_ = run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                         required_tools=["validate_current_ruleset"], verbose=False)
        assert run_.tools_called == ["validate_current_ruleset"] and not run_.notes

    def test_structured_schema_validation(self):
        with pytest.raises(ValidationError):
            DesignerOutput.model_validate({"ruleset": {"name": "x"}})
        with pytest.raises(ValidationError):
            FunReport.model_validate({"fun_score": "high"})


# ------------------------------------------------------------- workflow ---
class TestWorkflow:
    def test_invalid_then_valid_paths_and_best_selection(self, store):
        g, _ = make_graph(store, [invalid_design(), seed_design(), breakthrough_mini()])
        s = run(g, "t-paths", max_iter=3)
        outcomes = [h.outcome for h in s.history]
        assert outcomes[0] == "rejected_by_rules_lawyer"
        assert len(outcomes) == 3 and s.route_log[0].startswith("designer")
        assert "simulator" in s.route_log and "rulebook_writer" in s.route_log
        valid = [h for h in s.history if h.valid]
        best = max(valid, key=lambda h: (h.meets_criteria, h.composite))
        assert s.final_ruleset == best.ruleset and s.best_iteration == best.iteration
        assert s.final_rulebook and "Rules Reference" in s.final_rulebook
        assert s.status in ("completed", "completed_max_iterations")
        assert s.total_games_simulated > 1000

    def test_max_iteration_safeguard(self, store):
        g, _ = make_graph(store, [invalid_design()])     # the designer never produces a valid game
        s = run(g, "t-max", max_iter=2)
        assert s.iteration == 2
        assert [h.outcome for h in s.history] == ["rejected_by_rules_lawyer"] * 2
        assert s.status == "completed_fallback"           # never returns an invalid game
        assert s.final_ruleset is not None and s.final_rulebook

    def test_accepts_when_threshold_met(self, store):
        g, _ = make_graph(store, [seed_design(), breakthrough_mini()])
        s = run(g, "t-accept", max_iter=4, min_fun=0.0)  # any balanced game passes
        assert s.history[-1].outcome == "accepted" and s.status == "completed"
        assert s.iteration == len(s.history) <= 2

    def test_designer_llm_failure_recovery(self, store):
        g, model = make_graph(store, [seed_design()], fail_next=100)
        s = run(g, "t-fail", max_iter=3)
        assert any("Game Designer" in e for e in s.errors)
        assert s.status in ("completed", "completed_max_iterations", "completed_fallback")
        assert s.final_ruleset is not None

    def test_checkpointing_and_continuity(self, store):
        g, _ = make_graph(store, [seed_design(), breakthrough_mini(), tic_tac_toe()])
        s1 = run(g, "t-ckpt", max_iter=1)
        rows = checkpoint_summary(g, "t-ckpt")
        assert len(rows) >= 6
        assert rows[-1]["step"] == -1 and rows[0]["status"] == s1.status
        steps = [r["step"] for r in rows]
        assert steps == sorted(steps, reverse=True)
        iters = {r["iteration"] for r in rows}
        assert iters == {0, 1}
        # continue the SAME thread: state (history, best version) is restored from the checkpointer
        inp = follow_up_input(g, "t-ckpt", "make it longer", extra_iterations=1)
        g.invoke(inp, run_config("t-ckpt", 2))
        s2 = get_state(g, "t-ckpt")
        assert s2.iteration == 2 and len(s2.history) == 2
        assert s2.history[0] == s1.history[0]
        assert len(checkpoint_summary(g, "t-ckpt")) > len(rows)
        # a different thread is independent
        assert get_state(g, "t-other").iteration == 0

    def test_failed_revision_history_reuses_simulation_and_keeps_follow_up(self, store, monkeypatch):
        original = breakthrough_mini()
        original.turn.actions_per_turn = 2
        invalid = original.model_copy(deep=True)
        invalid.turn.first_turn_actions = 2
        invalid.turn.pie_rule = True
        renamed = original.model_copy(deep=True)
        renamed.name, renamed.description, renamed.design_rationale = "New name", "New prose", "New rationale"
        renamed.pieces[0].symbol = "Q"
        renamed.end.komi = 0.5
        invalid_again = invalid.model_copy(deep=True)
        invalid_again.end.komi = 0.5
        shorter = original.model_copy(deep=True)
        shorter.end.max_turns -= 20
        calls = []

        def simulate(rules, cfg, progress=None):
            calls.append((rules.fingerprint(), cfg.seed, cfg.mcts_iterations))
            result = MatchupResult(label="greedy_selfplay", strategy_a="greedy", strategy_b="greedy",
                                   games=100, seat0_wins=16, seat1_wins=84, avg_turns=12)
            return SimulationResults(ruleset_fingerprint=rules.fingerprint(), config=cfg,
                                     matchups={"greedy_selfplay": result}, total_games=100, seconds=1)

        class RepeatingAnalyst(ScriptedChatModel):
            def _build(self, schema, messages):
                output = super()._build(schema, messages)
                if schema is BalanceReport:
                    output.suggested_modifications = ["turn.pie_rule: true", "Add Komi 0.5",
                                                      "Raise turn.first_turn_actions to 2"]
                return output

        monkeypatch.setattr("tools.simulation_tool.run_simulation_suite", simulate)
        model = RepeatingAnalyst(designs=[original, invalid, renamed, invalid_again, shorter])
        graph = build_graph(Deps(model_factory=lambda _: model, rag_store=store, sim_workers=1))
        thread = "revision-loop"
        initial = run(graph, thread, max_iter=3)
        assert initial.iteration == 3 and initial.total_games_simulated == 100
        assert initial.history[0].fingerprint == initial.history[2].fingerprint
        assert initial.history[2].simulation_reused_from == 1 and initial.history[2].games_simulated == 0
        assert initial.history[0].first_player_share == initial.history[2].first_player_share == .16
        assert initial.balance_report.suggested_modifications == ["Raise turn.first_turn_actions to 2"]

        request = "Keep the tempo fix and shorten games."
        follow_up = follow_up_input(graph, thread, request, extra_iterations=2)
        graph.invoke(follow_up, run_config(thread, 5))
        final = get_state(graph, thread)
        assert final.iteration == final.max_iterations == 5
        assert [r.iteration for r in final.history] == [1, 2, 3, 4, 5]
        assert [r.outcome for r in final.history] == [
            "rejected_balance", "rejected_by_rules_lawyer", "rejected_balance",
            "rejected_by_rules_lawyer", "rejected_balance",
        ]
        assert sum(entry.startswith("finalize") for entry in final.route_log) == 2
        assert len(calls) == 2 and calls[0][0] != calls[1][0]
        assert final.total_games_simulated == 200
        tasks = {r["iteration"]: r["content"] for r in reversed(final.message_log)
                 if r["agent"] == "Game Designer" and r["kind"] == "HUMAN"}
        for i in (3, 5):
            assert "pie_rule_unsupported" in tasks[i] and "P1 won 16.0%" in tasks[i]
            assert "first_turn_actions=1, actions_per_turn=2" in tasks[i]
            assert "Raise turn.first_turn_actions to 2" in tasks[i]
        assert "reused simulation from iteration 1" in tasks[5]
        assert request in tasks[4] and request in tasks[5]

        for changes in ({"seed": 8}, {"seed": 8, "sim_profile": "standard"}):
            follow_up = follow_up_input(graph, thread, request, extra_iterations=1)
            graph.invoke(follow_up | changes, run_config(thread, follow_up["max_iterations"]))
        assert len(calls) == 4 and calls[-2][1] == calls[-1][1] == 8 and calls[-2][2] != calls[-1][2]

    def test_iteration_budgets_require_positive_limits_and_a_finished_thread(self):
        graph = build_graph()
        with pytest.raises(ValueError, match="Maximum iterations"):
            start_input("test", 0, 0, "quick")
        with pytest.raises(ValueError, match="extra iteration"):
            follow_up_input(graph, "missing", "test", 0)
        with pytest.raises(ValueError, match="finished thread"):
            follow_up_input(graph, "missing", "test")

    def test_playtest_checkpoint_retains_game_and_rulebook_after_regression(self, store, monkeypatch):
        session = Session(workers=1)
        revision = seed_design()
        revision.name = "Five Stones Revised"
        revision.end.max_turns += 1
        model = ScriptedChatModel(designs=[seed_design(), seed_design(), invalid_design(), revision])
        session.deps.model_factory = lambda _: model
        session.deps.rag_store = store
        thread, stream = session.start("playtest", max_iterations=1, min_fun=0, profile="quick", verbose=False)
        list(stream)
        before = session.state(thread)
        assert before.status == "completed"
        match = Match(before.final_ruleset, before.best_iteration, "random", 0,
                      before.simulation.config)
        assert match.play_human(("place", 0), 0)
        report = PlaytestReport(
            iteration=match.iteration, ruleset=match.game.rules, issue="Unfair advantage",
            observation="The opening might give Player 1 too much control.", position_ply=1,
            position=position_snapshot(match.state), actions=[(0, ("place", 0))], opponent="random",
            human=0, outcome="In progress",
        )
        context = make_context(before, session.deps)
        evidence = probe_position(report, context)
        assert evidence == probe_position(report, context)
        assert evidence["next_player"] == 2 and evidence["position_state"] == report.position

        updates = list(session.hack(thread, report))
        after = session.state(thread)
        assert after.final_ruleset == before.final_ruleset and after.final_rulebook == before.final_rulebook
        assert after.best_iteration == before.best_iteration and after.playtest == report
        assert after.history[1].outcome == "rejected_playtest" and after.history[1].playtest_regression
        assert after.history[-1].outcome == "rejected_by_rules_lawyer"
        assert after.playtest_retained and after.playtest_baseline == evidence
        assert [node for node, _ in updates].count("simulator") == 2
        assert all(node != "rulebook_writer" for node, _ in updates)
        assert any("Original position probe" in r["content"] for r in after.message_log if r["agent"] == "Balance Analyst")

        baseline = before.history[0]
        better = baseline.model_copy(update={"fingerprint": "changed", "composite": baseline.composite + 1})
        assert regression_reason(better, baseline, baseline, report.issue) is None
        assert regression_reason(better.model_copy(update={"meets_criteria": False}), baseline, baseline, report.issue)
        assert regression_reason(better.model_copy(update={"fun_score": 0}), baseline, baseline, report.issue)

        original_stream = session.stream

        def interrupt(inputs, key, maximum):
            yield next(original_stream(inputs, key, maximum))
            raise RuntimeError("Interrupted")

        monkeypatch.setattr(session, "stream", interrupt)
        with pytest.raises(RuntimeError, match="Interrupted"):
            list(session.hack(thread, report))
        assert session.state(thread).model_dump(exclude={"messages"}) == after.model_dump(exclude={"messages"})

        monkeypatch.setattr(session, "stream", original_stream)
        updates = list(session.hack(thread, report, extra_iterations=1))
        promoted = session.state(thread)
        assert promoted.final_ruleset == revision and not promoted.playtest_retained
        assert promoted.best_iteration == promoted.iteration > before.best_iteration
        assert promoted.final_rulebook and "Five Stones Revised" in promoted.final_rulebook
        assert updates[-1][0] == "rulebook_writer"

    def test_message_log_contains_all_types(self, store):
        g, _ = make_graph(store, [seed_design()])
        s = run(g, "t-msg", max_iter=1)
        kinds = {r["kind"] for r in s.message_log}
        assert {"SYSTEM", "HUMAN", "AI (tool request)", "TOOL (result)", "AI (structured)"} <= kinds
        agents = {r["agent"] for r in s.message_log}
        assert {"Game Designer", "Rules Lawyer", "Balance Analyst", "Fun Critic", "Rulebook Writer"} <= agents
        tools_by_agent = {}
        for r in s.message_log:
            if r["kind"] == "TOOL (result)":
                tools_by_agent.setdefault(r["agent"], set()).add(r["tool_name"])
        assert tools_by_agent["Game Designer"] != tools_by_agent["Fun Critic"]
        assert "compute_fun_metrics" in tools_by_agent["Fun Critic"]
        assert "get_balance_statistics" in tools_by_agent["Balance Analyst"]

    def test_llm_cannot_override_numbers(self, store):
        g, _ = make_graph(store, [seed_design()])
        s = run(g, "t-num", max_iter=1)
        assert s.fun_report.fun_score == s.fun_metrics.fun_score
        assert s.validation_report.is_valid == s.validation.is_valid
