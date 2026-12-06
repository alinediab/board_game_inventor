"""Render the studio conversation from existing workflow updates."""
from __future__ import annotations

import streamlit as st

from utils.message_inspector import print_inspection

ROLES = {
    "designer": ("Designer", "🎨"),
    "rules_lawyer": ("Rules Lawyer", "⚖️"),
    "simulator": ("Simulation Engine", "⚙️"),
    "balance_analyst": ("Balance Analyst", "📊"),
    "fun_critic": ("Fun Critic", "🎲"),
    "finalize": ("Studio", "🎬"),
    "rulebook_writer": ("Rulebook Writer", "📖"),
}


def studio_entry(node: str, update: dict) -> tuple[str, list[str], list[dict]]:
    lines = []
    if node == "designer" and (rules := update.get("current_ruleset")):
        lines = [f"{rules.name} · iteration {update['iteration']}", rules.description, *update["designer_changes"]]
    if validation := update.get("validation"):
        lines.append(validation.summary())
    if report := update.get("validation_report"):
        lines.extend([report.summary, *report.errors, *report.ambiguities, *report.suggested_corrections])
    if summary := update.get("simulation_summary"):
        if "reused_from_iteration" in summary:
            lines.append(f"Reused {summary['total_games']:,} games from iteration {summary['reused_from_iteration']}.")
        else:
            lines.append(f"{summary['total_games']:,} games in {summary['seconds']:.1f}s.")
        for name, result in summary["matchups"].items():
            lines.append(f"{name.replace('_', ' ')} · P1 {result['seat0_wins']} · P2 {result['seat1_wins']}"
                         f" · Draws {result['draws']}")
    for field, label in (("playtest_baseline", "Original position probe"), ("playtest_probe", "Revision position probe")):
        if probe := update.get(field):
            if result := probe.get("result"):
                lines.append(f"{label} after action {probe['position']} · {result['games']} continuations "
                             f"({result['strategy_a']} vs {result['strategy_b']}, both seat assignments) · "
                             f"P1 {result['seat0_wins']} · P2 {result['seat1_wins']} · Draws {result['draws']}")
            else:
                lines.append(f"{label} · {probe['note']}")
    if report := update.get("balance_report"):
        lines.extend([report.identified_imbalance, report.likely_cause, *report.supporting_statistics,
                      *report.suggested_modifications])
    if report := update.get("fun_report"):
        lines.extend([f"Fun Score {report.fun_score:.1f} / 100", report.diagnosis, *report.supporting_evidence,
                      report.suggested_modification])
    if node == "finalize":
        lines.extend(update.get("route_log", []))
    if node == "rulebook_writer" and (book := update.get("final_rulebook")):
        sections = book.split("\n\n", 3)
        lines.append(sections[0].lstrip("# "))
        if len(sections) > 1 and sections[1].startswith("## Overview\n"):
            lines.append(sections[1].removeprefix("## Overview\n"))
    if not any(lines):
        lines.extend(f.summary for f in update.get("feedback", []))
    tools = [rec for rec in update.get("message_log", []) if rec["kind"] == "TOOL (result)"]
    return node, [line for line in lines if line], tools


def render_entry(entry) -> None:
    node, lines, tools = entry
    name, avatar = ROLES.get(node, ("Studio", "🎬"))
    with st.chat_message(name, avatar=avatar):
        st.markdown(f"**{name}**")
        for line in lines:
            st.write(line)
        if tools:
            with st.expander("Tool results"):
                for tool in tools:
                    st.caption(tool["tool_name"] or "Tool output")
                    st.text(tool["content"][:6000])


def run_stream(session, thread, stream, label, completed) -> None:
    entries = st.session_state.setdefault(f"discussion-room-{thread}", [])
    st.subheader("Agent Discussion Room")
    room = st.container()
    progress = st.empty()
    old_progress = session.deps.progress
    session.deps.progress = progress.caption
    try:
        with st.status(label, expanded=False) as box:
            for node, update in stream:
                print_inspection(update.get("message_log", []))
                entry = studio_entry(node, update)
                entries.append(entry)
                with room:
                    render_entry(entry)
                message = f"**{node}** updated `{', '.join(sorted(update))}`"
                if validation := update.get("validation"):
                    message += " · " + ("VALID" if validation.is_valid else "INVALID")
                if (fun := update.get("fun_metrics")) and (balance := update.get("balance_stats")):
                    share = balance.primary.first_player_decisive_share
                    if share is not None:
                        message += f" · P1 share {share:.1%} · Fun {fun.fun_score:.1f}"
                box.write(message)
            box.update(label=completed, state="complete")
    finally:
        session.deps.progress = old_progress
        progress.empty()
