"""Streamlit views for interactive matches."""
from __future__ import annotations

from collections import defaultdict
from html import escape

import streamlit as st

import config
from game_engine.board import owner, piece_of
from game_engine.describe import describe_rules
from game_engine.move_generator import describe_move
from game_engine.playground import Match, OPPONENTS
from graph.playtest import ISSUES, PlaytestReport, position_snapshot


def square(game, index: int) -> str:
    row, col = game.geom.rc(index)
    return f"{chr(97 + col)}{row}"


def move_squares(move: tuple) -> tuple[int, ...]:
    if move[0] == "place":
        return (move[1],)
    if move[0] == "move":
        return tuple(i for i in move[1:] if i >= 0)
    return ()


def board_snapshot(game, state, highlighted=(), values=None, *, max_value=1, decimals=0) -> None:
    cells = []
    for row in range(game.geom.rows - 1, -1, -1):
        for col in range(game.geom.cols):
            i = game.geom.idx(row, col)
            value = state.board[i]
            piece = f"{'●' if value > 0 else '◆'} {game.symbols[piece_of(value)]}" if value else "·"
            ink = "#83c7ff" if value > 0 else "#ffd08a" if value else "#a5b5c6"
            value_here = values.get(i) if values is not None else None
            alpha = .16 + .72 * value_here / max_value if value_here is not None else 0
            tint = f"linear-gradient(rgba(111,65,187,{alpha}),rgba(111,65,187,{alpha})),"
            border = "#eab874" if i in highlighted else "#364957"
            caption = f"{value_here:.{decimals}f}" if value_here is not None else square(game, i)
            cells.append(
                f'<div role="listitem" title="{square(game, i)}" style="display:grid;place-content:center;'
                f'min-height:3rem;text-align:center;border:1px solid {border};border-radius:.35rem;'
                f'background:{tint}{("#152535" if (row + col) % 2 else "#1e3040")};color:{ink}">'
                f'<strong>{escape(piece)}</strong><small style="color:#e4e9f0">{caption}</small></div>'
            )
    st.html(f'<div role="list" aria-label="Game board" style="display:grid;'
            f'grid-template-columns:repeat({game.geom.cols},minmax(0,1fr));gap:.23rem;max-width:680px">'
            + "".join(cells) + "</div>")


def show_search(game, state, search, *, heatmaps: bool) -> None:
    action = describe_move(search.move, game.geom)
    if search.immediate_win:
        st.write(f"**{action}** wins immediately under the rules. The tactical check chose it before tree search.")
        return
    result = search.result
    visits = {move: n for move, n, _ in result.child_stats}
    rewards = {move: value for move, _, value in result.child_stats}
    n = visits[search.move]
    tied_rewards = [rewards[move] for move, count in visits.items() if move != search.move and count == n]
    why = "received the most visits"
    if tied_rewards:
        why = ("tied for most visits and had the higher mean reward" if rewards[search.move] > max(tied_rewards)
               else "tied for most visits and mean reward and was expanded first among the tied moves")
    st.write(f"**{action}** {why} ({n} of {result.iterations}). "
             f"Its mean search reward was **{rewards[search.move]:.2f}** on a 0–1 scale.")
    if search.filtered:
        st.caption(f"The tactical filter excluded {len(search.filtered)} action(s) with a known immediate loss.")
    st.caption("Rewards summarize the sampled rollouts and cutoff evaluations from the mover’s perspective.")
    if not heatmaps:
        return
    effort, value_heat = defaultdict(int), {}
    for move, count, value in result.child_stats:
        target = move[2] if move[0] == "move" else move[1] if move[0] == "place" else None
        if target is not None:
            effort[target] += count
            value_heat[target] = max(value, value_heat.get(target, 0))
    a, b = st.columns(2)
    with a:
        st.markdown("**Search effort**")
        board_snapshot(game, state, move_squares(search.move), effort, max_value=max(effort.values(), default=1))
        st.caption("Visits summed by destination.")
    with b:
        st.markdown("**Estimated move value**")
        board_snapshot(game, state, move_squares(search.move), value_heat, decimals=2)
        st.caption("Highest sampled mean reward per destination. Unsearched squares show their coordinates.")
    st.dataframe([
        {"Action": describe_move(move, game.geom), "Selected": move == search.move,
         "Visits": visits.get(move, 0), "Mean reward": rewards.get(move),
         "Search status": "Tactically filtered" if move in search.filtered else "Searched" if move in visits else "Unvisited"}
        for move in sorted(game.legal_moves(state), key=lambda m: (m != search.move, -visits.get(m, 0)))
    ], hide_index=True)


def play_board(match: Match) -> None:
    game, state = match.game, match.state
    legal = list(dict.fromkeys(game.legal_moves(state))) if match.human_to_move else []
    board_key = f"play-board-{match.id}-{state.plies}"
    origins = {move[1] for move in legal if move[0] == "move"}
    placements = {move[1]: move for move in legal if move[0] == "place"}
    selection_key = f"{board_key}-source"
    source = st.session_state.get(selection_key)
    destinations = {}
    for move in legal:
        if move[0] == "move" and move[1] == source:
            destinations.setdefault(move[2], []).append(move)
    choices_key = f"{board_key}-destination"

    def act(move):
        if match.play_human(move, state.plies):
            st.session_state.pop(selection_key, None)
            st.session_state.pop(choices_key, None)

    def select(index):
        if index in destinations:
            choices = destinations[index]
            if len(choices) == 1:
                act(choices[0])
            else:
                st.session_state[choices_key] = index
        elif index in origins:
            st.session_state[selection_key] = None if index == source else index
            st.session_state.pop(choices_key, None)
        elif source is None and index in placements:
            act(placements[index])

    st.caption("Blue ● Player 1   ·   Amber ◆ Player 2   ·   Highlighted squares are legal choices")
    with st.container(key="play_board", width=720):
        st.markdown(
            "<style>.st-key-play_board [data-testid='stHorizontalBlock']{gap:.3rem;flex-wrap:nowrap}"
            ".st-key-play_board [data-testid='stColumn']{min-width:0;flex:1 1 0}"
            ".st-key-play_board button{min-height:3rem;padding:.15rem;white-space:nowrap}"
            ".st-key-play_board button p{font-size:clamp(.68rem,2vw,1rem)}"
            ".st-key-play_board button:disabled{opacity:.85;"
            "background:color-mix(in srgb,currentColor 5%,transparent)}</style>",
            unsafe_allow_html=True,
        )
        for row in range(game.geom.rows - 1, -1, -1):
            cells = st.columns(game.geom.cols)
            for col, cell in enumerate(cells):
                i = game.geom.idx(row, col)
                value = state.board[i]
                label = square(game, i)
                if value:
                    marker = "🔵" if owner(value) == 0 else "🔶"
                    label = f"{marker} {game.symbols[piece_of(value)]}"
                enabled = i in origins or i in destinations or (source is None and i in placements)
                cell.button(label, help=square(game, i), key=f"{board_key}-cell-{i}",
                            type="primary" if enabled else "secondary", disabled=not enabled,
                            width="stretch", on_click=select, args=(i,))
    if source is not None:
        st.caption(f"Selected {square(game, source)}. Click it again to clear the selection.")
    for move in destinations.get(st.session_state.get(choices_key), []):
        st.button(describe_move(move, game.geom), key=f"{board_key}-choice-{move}",
                  on_click=act, args=(move,))
    for move in legal:
        if move[0] == "swap":
            st.button("Swap sides (pie rule)", key=f"{board_key}-swap",
                      on_click=act, args=(move,))


def action_history(match: Match) -> None:
    if match.actions:
        st.dataframe([
            {"Action": i, "Turn": item.turn + 1, "Player": item.seat + 1,
             "Move": describe_move(item.move, match.game.geom)}
            for i, item in enumerate(match.actions, 1)
        ], hide_index=True, height=240)
    else:
        st.caption("Moves will appear here as you play.")


def reset_match(key, match):
    st.session_state[key] = Match(match.game.rules, match.iteration, match.opponent, match.human, match.config)


def improved_game(thread, design, match):
    if not design.follow_up_from_iteration or design.playtest_retained:
        return
    if design.final_ruleset is None or design.best_iteration is None:
        return
    if design.best_iteration <= design.follow_up_from_iteration:
        if design.playtest is None:
            st.info(f"The follow-up kept iteration {design.best_iteration}. No revised version was selected.")
        return
    if design.best_iteration == match.iteration:
        return

    def start_improved():
        st.session_state[f"match-{thread}"] = Match(design.final_ruleset, design.best_iteration,
                                                     match.opponent, match.human, match.config)
        st.session_state["studio-view"] = "The Playground"

    if design.playtest is not None:
        st.success(f"Improved game available · {design.final_ruleset.name}, iteration {design.best_iteration}")
        st.button("Play the improved game", type="primary", on_click=start_improved)
    else:
        version = next(r for r in design.history if r.iteration == design.best_iteration)
        st.info(f"This match uses iteration {match.iteration}. The Studio selected iteration {version.iteration} "
                f"after the follow-up · {game_status(version)}.")
        st.button("Play the selected version", type="primary", on_click=start_improved)


def playtest_form(match: Match, cursor: int) -> PlaytestReport | None:
    position_ply = max(0, min(cursor, len(match.actions) - int(match.state.done)))
    with st.popover("Hack My Game", type="primary", icon="🛠️"):
        with st.form(f"playtest-{match.id}"):
            issue = st.selectbox("What did you notice?", ISSUES)
            observation = st.text_area("Describe what happened", max_chars=2000,
                                       placeholder="Which move or rule led to the issue?")
            st.caption(f"Your report includes iteration {match.iteration}, the board after action {position_ply}, "
                       "the move history, the opponent and the current result.")
            if st.form_submit_button("Investigate report", type="primary"):
                if not observation.strip():
                    st.error("Describe the issue so the studio can investigate it.")
                    return None
                return PlaytestReport(
                    iteration=match.iteration, ruleset=match.game.rules, issue=issue, observation=observation.strip(),
                    position_ply=position_ply, position=position_snapshot(match.positions[position_ply]),
                    actions=[(a.seat, a.move) for a in match.actions], opponent=match.opponent, human=match.human,
                    outcome=match_outcome(match), enjoyment=match.enjoyment,
                )
    return None


def game_status(record) -> str:
    return "Accepted" if record.accepted else "Experimental"


def render_replay(thread: str, design) -> tuple[Match | None, int]:
    st.header("Behind the Victory")
    key = f"match-{thread}"
    match = st.session_state.get(key)
    if match is None or not match.state.done:
        st.info("Finish a match in the Playground to review it here.")
        return None, 0
    st.subheader(match.game.name)
    record = next(r for r in design.history if r.iteration == match.iteration)
    st.caption(f"Iteration {match.iteration} · {game_status(record)} · {OPPONENTS[match.opponent]} · {match_outcome(match)}")

    def rematch():
        reset_match(key, match)
        st.session_state["studio-view"] = "The Playground"

    st.button("Rematch", type="primary", on_click=rematch)
    if not match.actions:
        board_snapshot(match.game, match.state)
        return match, 0
    game = match.game
    slider_key = f"replay-{match.id}"
    ai_actions = [i for i, action in enumerate(match.actions, 1) if action.seat != match.human]
    estimates = [(i, a.search.result.value) for i, a in enumerate(match.actions, 1)
                 if a.search and a.search.result]
    swings = {i for (_, prior), (i, value) in zip(estimates, estimates[1:]) if abs(value - prior) >= .20}

    def label(i):
        if i == 0:
            return "Starting position"
        item = match.actions[i - 1]
        after = match.positions[i]
        important = i in swings or after.done or (item.move[0] == "move" and item.move[3] >= 0) or (
            item.search and (item.search.immediate_win or (
                item.search.filtered and len(item.search.filtered) == len(game.legal_moves(match.positions[i - 1])) - 1
            ))
        )
        actor = "You" if item.seat == match.human else "AI"
        return f"{'★ ' if important else ''}{i}. {actor} · {describe_move(item.move, game.geom)}"

    if ai_actions:
        jump_key = f"jump-{match.id}"

        def jump():
            if (target := st.session_state[jump_key]) is not None:
                st.session_state[slider_key] = target

        st.selectbox("Jump to an AI decision", ai_actions, index=None, format_func=label, key=jump_key, on_change=jump)
    st.caption("★ marks captures, match endings, decisive tactical checks, and estimated reward shifts of 0.20 or more.")
    st.session_state.setdefault(slider_key, len(match.actions))
    cursor = st.select_slider("Replay action", options=range(len(match.actions) + 1), format_func=label, key=slider_key)
    action = match.actions[cursor - 1] if cursor else None
    board_snapshot(game, match.positions[cursor], move_squares(action.move) if action else ())
    if action and action.seat != match.human:
        st.subheader("AI decision")
        if action.search:
            show_search(game, match.positions[cursor - 1], action.search, heatmaps=True)
        else:
            st.caption(f"{OPPONENTS[match.opponent]} chose this action without tree-search telemetry.")
    with st.expander("Move history"):
        action_history(match)
    return match, cursor


def match_outcome(match: Match) -> str:
    state = match.state
    if not state.done:
        return "In progress"
    result = "Draw" if state.winner is None else "Victory" if state.winner == match.human else "Defeat"
    return f"{result} · {state.end_reason}"


def render_playground(thread: str, design) -> Match | None:
    st.header("The Playground")
    key = f"match-{thread}"
    match = st.session_state.get(key)
    playable = {r.iteration: r for r in design.history if r.valid}
    if not playable:
        st.info("A generated design becomes playable here once it passes deterministic validation.")
        return None
    versions = sorted(playable, key=lambda i: (playable[i].accepted, i == design.best_iteration, i), reverse=True)
    with st.expander("Match setup", expanded=match is None or versions[0] != match.iteration):
        with st.form(f"setup-{thread}-{versions[0]}"):
            version = st.selectbox("Game version", versions,
                                   format_func=lambda i: f"{playable[i].name} · iteration {i} · {game_status(playable[i])}")
            opponent = st.selectbox("Opponent", OPPONENTS, index=2, format_func=OPPONENTS.get)
            human = st.radio("Your seat", [0, 1], format_func=lambda i: f"Player {i + 1}", horizontal=True)
            if st.form_submit_button("Start match", type="primary"):
                cfg = config.simulation_config(design.sim_profile, seed=design.seed)
                match = st.session_state[key] = Match(playable[version].ruleset, version, opponent, human, cfg)
    if match is None:
        return None
    if not match.state.done and not match.human_to_move:
        with st.spinner(f"{OPPONENTS[match.opponent]} is thinking…"):
            match.play_opponent()
    state = match.state
    st.subheader(match.game.name)
    if not playable[match.iteration].accepted:
        st.info("Experimental game · Passed rules validation. Full acceptance criteria are pending or unmet.")
    st.caption(f"Iteration {match.iteration} · You are Player {match.human + 1} · {OPPONENTS[match.opponent]}")
    if state.done:
        if state.winner is None:
            st.info(match_outcome(match))
        elif state.winner == match.human:
            st.success(match_outcome(match))
        else:
            st.error(match_outcome(match))
    else:
        st.write(f"**Your turn** · Turn {state.turn + 1} · {state.actions_left} action(s) left")
    st.caption(f"Reserves {state.reserves[0]} / {state.reserves[1]} · Captures {state.captures[0]} / {state.captures[1]}")
    play_board(match)
    st.button("Restart match", on_click=reset_match, args=(key, match))
    if state.done:
        def navigate_replay():
            st.session_state["studio-view"] = "Behind the Victory"

        def save_rating():
            match.enjoyment = st.session_state[rating_key]

        st.button("Review the match", type="primary", on_click=navigate_replay)
        rating_key = f"enjoyment-{match.id}"
        st.radio("How enjoyable was this match? (optional)", [1, 2, 3, 4, 5],
                 index=match.enjoyment - 1 if match.enjoyment else None, key=rating_key,
                 horizontal=True, on_change=save_rating, help="1 = not enjoyable, 5 = very enjoyable.")
        st.caption("Your rating is stored with this match, separately from the simulated Fun Score.")
    elif match.human_to_move:
        st.button("Ask the Strategist for a hint", on_click=match.get_hint)
        if match.hint:
            show_search(match.game, state, match.hint[1], heatmaps=False)
    with st.expander("Move history"):
        action_history(match)
    with st.expander("How to play"):
        st.markdown(describe_rules(match.game.rules))
    return match
