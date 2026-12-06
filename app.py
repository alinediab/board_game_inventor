"""
Streamlit interface (presentation only - all logic lives in agents/, graph/, game_engine/).

    streamlit run app.py
"""
from __future__ import annotations

import difflib
import json
import os

import pandas as pd
import streamlit as st

import config
from game_engine.describe import describe_rules
from game_engine.engine import RuleSetGame
from graph.runner import DRY_RUN_BANNER, Session, preflight, save_outputs
from graph.workflow import new_thread_id
from playground_ui import improved_game, playtest_form, render_playground, render_replay
from discussion_room_ui import render_entry, run_stream

st.set_page_config(page_title="Board Game Inventor", layout="wide")
st.title("Board Game Inventor")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Run settings")
    dry_run = st.toggle("Dry run (scripted test model, no API key)", value=False)
    brief = st.text_area("Design brief", "Invent an original two-player abstract strategy game that is easy to learn, "
                                         "fair for both players and full of tense decisions.", height=120)
    iterations = st.slider("Maximum iterations", 1, 8, config.MAX_ITERATIONS)
    min_fun = st.slider("Minimum Fun Score", 0, 100, int(config.MIN_FUN_SCORE))
    profile = st.selectbox("Simulation profile", list(config.SIMULATION_PROFILES),
                           index=list(config.SIMULATION_PROFILES).index(config.DEFAULT_PROFILE))
    seed = st.number_input("Random seed", value=7, step=1)
    start = st.button("Start game generation", type="primary", use_container_width=True)
    st.divider()
    if dry_run:
        st.caption("Mode · Dry run with scripted designs")
    else:
        st.caption(f"Mode · Live LLM · {config.LLM_PROVIDER} / {config.LLM_MODEL}")

key = "session_dry" if dry_run else "session_real"
if key not in st.session_state:
    st.session_state[key] = None
thread_key = f"thread-{key}"


def get_session() -> Session:
    if st.session_state[key] is None:
        # Worker processes inside Streamlit are unreliable on Windows (spawn start method):
        # simulate in-process there unless BGI_WORKERS is set explicitly. Results are identical.
        workers = 1 if (os.name == "nt" and not os.getenv("BGI_WORKERS")) else None
        st.session_state[key] = Session(dry_run=dry_run, workers=workers)
    return st.session_state[key]


if dry_run:
    st.warning(DRY_RUN_BANNER)

if start:
    problems = preflight(dry_run)
    if problems:
        st.error("Cannot start:\n\n- " + "\n- ".join(problems))
    else:
        session = get_session()
        thread = new_thread_id()
        st.session_state[thread_key] = thread
        st.session_state["studio-view"] = "The Studio"
        _, stream = session.start(brief, thread, iterations, float(min_fun), profile, int(seed), verbose=False)
        run_stream(session, thread, stream, f"Running thread `{thread}`…", f"Thread `{thread}` finished")
        save_outputs(session, thread)

thread = st.session_state.get(thread_key)
session = st.session_state[key]
if not thread or session is None:
    st.info("Configure the run in the sidebar and press **Start game generation**.")
    st.stop()

S = session.state(thread)
view = st.radio("Studio navigation", ["The Studio", "The Playground", "Behind the Victory"], horizontal=True,
                label_visibility="collapsed", key="studio-view")
if view != "The Studio":
    if view == "The Playground":
        match = render_playground(thread, S)
        cursor = len(match.actions) if match else 0
    else:
        match, cursor = render_replay(thread, S)
    if match:
        if S.playtest_retained:
            st.info(f"The previous game remains available. {S.playtest_retained}")
        accepted_match = any(r.iteration == match.iteration and r.accepted for r in S.history)
        if accepted_match and (report := playtest_form(match, cursor)) is not None:
            try:
                run_stream(session, thread, session.hack(thread, report),
                           "Investigating your playtest report…", "Playtest review finished")
            except Exception:
                st.error("The playtest review stopped before it could finish. Your match is still available.")
            else:
                S = session.state(thread)
                save_outputs(session, thread)
                if S.playtest_retained:
                    st.info(f"The previous game remains available. {S.playtest_retained}")
        improved_game(thread, S, match)
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Status", S.status)
c2.metric("Iterations", S.iteration)
c3.metric("Best iteration", S.best_iteration if S.best_iteration is not None else "-")
c4.metric("Games simulated", f"{S.total_games_simulated:,}")
c5.metric("LLM calls", S.llm_calls)

if not start and (entries := st.session_state.get(f"discussion-room-{thread}")):
    with st.expander("Agent Discussion Room"):
        for entry in entries:
            render_entry(entry)

with st.expander("Continue this thread (checkpoint continuity)"):
    fb = st.text_input("Follow-up request", "Make games a little shorter while keeping them balanced.")
    extra = st.number_input("Extra iterations", 1, 5, 2)
    if st.button("Continue from checkpoint"):
        run_stream(session, thread, session.follow_up(thread, fb, int(extra)),
                   "Continuing from the saved checkpoint…", "Follow-up finished")
        save_outputs(session, thread)
        st.rerun()

tabs = st.tabs(["Final game", "Validation", "Simulation", "Iterations", "Compare versions", "Fun Score",
                "Rulebook", "Messages & tool calls", "State & checkpoints"])
game = S.final_ruleset or S.current_ruleset

with tabs[0]:
    if game:
        st.subheader(game.name)
        st.write(game.description)
        st.code(RuleSetGame(game).render(RuleSetGame(game).initial_state()), language=None)
        st.markdown(describe_rules(game))
        with st.expander("RuleSet JSON"):
            st.json(game.model_dump(mode="json"))

with tabs[1]:
    if S.validation:
        st.write("**Deterministic validator:** " + S.validation.summary())
        if S.validation.errors:
            st.error("\n".join(f"- {e.code}: {e.message}" for e in S.validation.errors))
        if S.validation.warnings:
            st.warning("\n".join(f"- {w.code}: {w.message}" for w in S.validation.warnings))
        if S.validation.smoke_test:
            st.json(S.validation.smoke_test.model_dump())
    if S.validation_report:
        st.write("**Rules Lawyer report (structured output):**")
        st.json(S.validation_report.model_dump())

with tabs[2]:
    if S.balance_stats:
        b = S.balance_stats
        st.write(("Balanced" if b.is_balanced else "Unbalanced: " + "; ".join(b.violations)))
        rows = [{"matchup": k, "games": v.games, "P1 win": v.first_player_win_rate, "P2 win": v.second_player_win_rate,
                 "draw": v.draw_rate, "P1 share decisive": v.first_player_decisive_share,
                 "95% CI": f"{v.decisive_share_ci95[0]:.0%}-{v.decisive_share_ci95[1]:.0%}", "avg turns": v.avg_turns}
                for k, v in b.seat_stats.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        rows = [{"matchup": k, "stronger": v.stronger, "weaker": v.weaker, "games": v.games,
                 "stronger score": v.stronger_score, "win moving first": v.stronger_win_rate_moving_first,
                 "win moving second": v.stronger_win_rate_moving_second} for k, v in b.strength.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if b.warnings:
            st.caption(" | ".join(b.warnings))
    if S.balance_report:
        st.write("**Balance Analyst report (structured output):**")
        st.json(S.balance_report.model_dump())

with tabs[3]:
    if S.history:
        df = pd.DataFrame([{k: getattr(r, k) for k in ("iteration", "name", "outcome", "first_player_share", "draw_rate",
                                                         "avg_turns", "fun_score", "weakest_aspect", "composite")}
                           for r in S.history])
        st.dataframe(df, hide_index=True)
        plot_dir = config.OUTPUT_DIR / thread / "plots"
        cols = st.columns(3)
        for col, name in zip(cols, ["first_player_win_rate.png", "fun_score.png", "game_length.png"]):
            if (plot_dir / name).exists():
                col.image(str(plot_dir / name))
        st.write("**Agent feedback per iteration**")
        for f in S.feedback:
            st.markdown(f"- *iter {f.iteration}* **{f.agent}**: {f.summary}" +
                        "".join(f"\n    - {s}" for s in f.suggestions))

with tabs[4]:
    if len(S.history) >= 2:
        its = [r.iteration for r in S.history]
        a = st.selectbox("Version A", its, index=len(its) - 2)
        b_ = st.selectbox("Version B", its, index=len(its) - 1)
        ra = next(r for r in S.history if r.iteration == a)
        rb = next(r for r in S.history if r.iteration == b_)
        table = pd.DataFrame([ra.model_dump(exclude={"ruleset"}), rb.model_dump(exclude={"ruleset"})],
                             index=[f"iteration {a}", f"iteration {b_}"]).T.astype(str)
        st.dataframe(table, use_container_width=True)
        diff = difflib.unified_diff(ra.ruleset.model_dump_json(indent=1).splitlines(),
                                    rb.ruleset.model_dump_json(indent=1).splitlines(),
                                    f"iteration {a}", f"iteration {b_}", lineterm="")
        st.code("\n".join(diff) or "(identical rules)", language="diff")
    else:
        st.info("At least two versions are needed.")

with tabs[5]:
    if S.fun_metrics:
        f = S.fun_metrics
        st.metric("Fun Score", f"{f.fun_score:.1f} / 100", help=f.limitations)
        st.dataframe(pd.DataFrame([{"metric": k, "normalized": v.normalized, "weight": f.weights[k],
                                    "reliable": v.reliable, "note": v.note} for k, v in f.metrics.items()]),
                     hide_index=True)
        st.caption(f"Agency factor {f.agency_factor}. {f.limitations}")
    if S.fun_report:
        st.write("**Fun Critic report (structured output):**")
        st.json(S.fun_report.model_dump())

with tabs[6]:
    if S.final_rulebook:
        st.markdown(S.final_rulebook)
        st.download_button("Download rulebook.md", S.final_rulebook, file_name="rulebook.md")
    else:
        st.info("No rulebook yet.")

with tabs[7]:
    agents = sorted({r["agent"] for r in S.message_log})
    pick = st.multiselect("Agents", agents, default=agents)
    kinds = sorted({r["kind"] for r in S.message_log})
    kpick = st.multiselect("Message types", kinds, default=kinds)
    for r in S.message_log:
        if r["agent"] not in pick or r["kind"] not in kpick:
            continue
        with st.expander(f"iter {r['iteration']} | {r['agent']} | {r['kind']} <{r['class']}>"
                         + (f" -> {r['tool_calls'][0]['name']}" if r["tool_calls"] else "")
                         + (f" <- {r['tool_name']}" if r["tool_name"] else "")):
            if r["tool_calls"]:
                st.json(r["tool_calls"])
            if r["content"]:
                st.text(r["content"][:6000])

with tabs[8]:
    st.write("**Checkpoints saved by MemorySaver** (newest first):")
    st.dataframe(pd.DataFrame(session.checkpoints(thread)), hide_index=True)
    st.write("**Execution path:** " + " -> ".join(S.route_log))
    if S.errors:
        st.write("**Handled errors / notes:**")
        st.code("\n".join(S.errors))
    with st.expander("Raw state (excluding messages and traces)"):
        st.json(json.loads(S.model_dump_json(exclude={"messages", "message_log", "simulation", "simulation_cache",
                                                     "history"})))
