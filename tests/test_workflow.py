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
from agents.common import Deps
from agents.schemas import DesignerOutput, FunReport, RulesValidationReport
from game_engine.examples import breakthrough_mini, seed_design, tic_tac_toe
from graph import routing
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

    def test_messages_and_structured_output(self):
        model = ScriptedChatModel()
        run_ = run_agent("Rules Lawyer", model, "system", "audit", RulesValidationReport, 1, tools=self.tools(),
                         verbose=False)
        assert isinstance(run_.output, RulesValidationReport) and run_.output.is_valid
        types = [type(m) for m in run_.messages]
        assert types[:2] == [SystemMessage, HumanMessage] and ToolMessage in types
        kinds = [r["kind"] for r in run_.records]
        assert {"SYSTEM", "HUMAN", "AI (tool request)", "TOOL (result)", "AI (response)", "AI (structured)"} <= set(kinds)
        call = next(r for r in run_.records if r["kind"] == "AI (tool request)")
        assert call["tool_calls"][0]["name"] == "validate_current_ruleset"
        res = next(r for r in run_.records if r["kind"] == "TOOL (result)")
        assert res["tool_name"] == "validate_current_ruleset" and '"is_valid"' in res["content"]

    def test_retry_after_invalid_structured_output(self):
        model = ScriptedChatModel()
        model.shared["invalid_next"] = 1
        run_ = run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                         max_retries=2, verbose=False)
        assert run_.attempts == 2 and run_.output is not None
        assert any("invalid" in n for n in run_.notes)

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
        with pytest.raises(AgentFailure):
            run_agent("Rules Lawyer", model, "s", "t", RulesValidationReport, 1, tools=self.tools(),
                      max_retries=1, verbose=False)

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
