"""
Run helpers shared by the CLI (main.py), the experiments and the Streamlit UI.
The interfaces only call these functions; all agent logic lives in agents/ and graph/.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Optional

import config
from agents.common import Deps, default_model_factory, make_context

from .playtest import PlaytestReport, probe_position
from .state import GameDesignState
from .workflow import (build_graph, checkpoint_summary, follow_up_input, get_state, new_thread_id, run_config,
                       start_input)

DRY_RUN_BANNER = ("DRY RUN: agents are driven by a SCRIPTED TEST MODEL, not an LLM. Tools, simulations and metrics are "
                  "real, but designs come from a fixed list - do not report these results as system performance.")


def preflight(dry_run: bool) -> list[str]:
    """Problems that would prevent a real run (missing key / vector DB)."""
    problems = []
    if dry_run:
        return problems
    key = "OPENAI_API_KEY" if config.LLM_PROVIDER == "openai" else "GOOGLE_API_KEY"
    if not os.getenv(key):
        problems.append(f"{key} is not set (copy .env.example to .env and add your key).")
    if not config.VECTOR_DB_DIR.exists():
        problems.append(f"Vector database missing at {config.VECTOR_DB_DIR}: run `python -m rag.ingest` first.")
    return problems


def make_deps(dry_run: bool = False, progress: Optional[Callable[[str], None]] = None,
              workers: Optional[int] = None) -> Deps:
    if not dry_run:
        return Deps(model_factory=default_model_factory, progress=progress, sim_workers=workers)
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from game_engine.examples import breakthrough_mini, checkers_lite, seed_design
    from rag.ingest import build_vector_store
    from utils.scripted_model import ScriptedChatModel

    bad = seed_design()
    bad.win_conditions[0].length = 9       # deliberately invalid, exercises the Rules Lawyer route
    model = ScriptedChatModel(designs=[bad, seed_design(), checkers_lite(), breakthrough_mini()])
    store, _ = build_vector_store(DeterministicFakeEmbedding(size=128),
                                  persist_dir=Path(tempfile.mkdtemp(prefix="bgi_dry_")) / "db")
    return Deps(model_factory=lambda agent: model, rag_store=store, progress=progress, sim_workers=workers)


class Session:
    """A graph with its MemorySaver; several threads can live in one session."""

    def __init__(self, dry_run: bool = False, progress=None, workers: Optional[int] = None):
        self.dry_run = dry_run
        self.deps = make_deps(dry_run, progress, workers)
        self.graph = build_graph(self.deps)

    def stream(self, inputs: dict, thread_id: str, max_iterations: int):
        """Yield (node, partial_update) pairs as the graph executes."""
        for chunk in self.graph.stream(inputs, run_config(thread_id, max_iterations), stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}

    def start(self, brief: str, thread_id: Optional[str] = None, max_iterations: int = config.MAX_ITERATIONS,
              min_fun: float = config.MIN_FUN_SCORE, profile: str = config.DEFAULT_PROFILE, seed: int = 7,
              verbose: bool = True):
        thread_id = thread_id or new_thread_id()
        inputs = start_input(brief, max_iterations, min_fun, profile, seed=seed, verbose=verbose)
        return thread_id, self.stream(inputs, thread_id, max_iterations)

    def follow_up(self, thread_id: str, feedback: str, extra_iterations: int = 2):
        inputs = follow_up_input(self.graph, thread_id, feedback, extra_iterations)
        return self.stream(inputs, thread_id, inputs["max_iterations"])

    def hack(self, thread_id: str, report: PlaytestReport, extra_iterations: int = 2):
        """Investigate a report and continue from the accepted game's checkpoint."""
        checkpoint = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        state = GameDesignState.model_validate(checkpoint.values)
        baseline = next((r for r in state.history if r.iteration == report.iteration), None)
        if baseline is None or not baseline.accepted or baseline.ruleset != report.ruleset:
            raise ValueError("The playtest report must reference an accepted version from this thread.")
        ctx = make_context(state, self.deps)
        ctx.ruleset = baseline.ruleset
        if self.deps.progress:
            self.deps.progress("Simulating continuations from the reported position…")
        evidence = probe_position(report, ctx)
        yield "simulator", {"playtest_baseline": evidence}
        inputs = follow_up_input(self.graph, thread_id, f"Investigate a playtest report about {report.issue.lower()}.",
                                 extra_iterations)
        incumbent = next((r for r in state.history if r.iteration == state.best_iteration), None)
        inputs.update(playtest=report, playtest_baseline=evidence, playtest_incumbent=incumbent,
                      current_ruleset=baseline.ruleset, final_rulebook=state.final_rulebook)
        try:
            yield from self.stream(inputs, thread_id, inputs["max_iterations"])
        except Exception:
            self.graph.update_state(checkpoint.config, {"status": state.status}, as_node="rulebook_writer")
            raise

    def state(self, thread_id: str) -> GameDesignState:
        return get_state(self.graph, thread_id)

    def checkpoints(self, thread_id: str) -> list[dict]:
        return checkpoint_summary(self.graph, thread_id)


def save_outputs(session: Session, thread_id: str, out_root: Path = config.OUTPUT_DIR) -> Path:
    """Persist everything needed for the report: history, plots, rulebook, messages, checkpoints."""
    from evaluation.visualization import plot_history

    st = session.state(thread_id)
    out = Path(out_root) / thread_id
    out.mkdir(parents=True, exist_ok=True)
    meta = {"thread_id": thread_id, "dry_run": session.dry_run, "provider": config.LLM_PROVIDER,
            "model": config.LLM_MODEL, "design_brief": st.design_brief, "status": st.status,
            "iterations": st.iteration, "best_iteration": st.best_iteration, "llm_calls": st.llm_calls,
            "total_games_simulated": st.total_games_simulated, "sim_profile": st.sim_profile,
            "min_fun_score": st.min_fun_score, "route_log": st.route_log, "errors": st.errors}
    if session.dry_run:
        meta["WARNING"] = DRY_RUN_BANNER
    (out / "run_summary.json").write_text(json.dumps(meta, indent=2))
    hist = [r.model_dump(mode="json") for r in st.history]
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    if st.final_ruleset:
        (out / "final_ruleset.json").write_text(st.final_ruleset.model_dump_json(indent=2), encoding="utf-8")
    if st.final_rulebook:
        text = (f"> {DRY_RUN_BANNER}\n\n" if session.dry_run else "") + st.final_rulebook
        (out / "rulebook.md").write_text(text, encoding="utf-8")
    with open(out / "message_log.jsonl", "w", encoding="utf-8") as f:
        for rec in st.message_log:
            f.write(json.dumps(rec, default=str) + "\n")
    (out / "checkpoints.json").write_text(json.dumps(session.checkpoints(thread_id), indent=2, default=str))
    if st.history:
        suffix = "DRY RUN - scripted test model, not LLM results" if session.dry_run else f"thread {thread_id}"
        plot_history(st.history, out / "plots", min_fun=st.min_fun_score, title_suffix=suffix)
    return out
