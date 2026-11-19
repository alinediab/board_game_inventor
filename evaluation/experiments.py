"""
Experiments (all numbers come from real executions):

    python -m evaluation.experiments benchmarks  [--profile standard]   # metric validation, no LLM
    python -m evaluation.experiments sensitivity [--profile standard]   # do balance knobs move the metrics? no LLM
    python -m evaluation.experiments improvement --iterations 5          # full multi-agent run, needs an API key

Results are written to results/<experiment>/ (JSON, Markdown table, PNG plots).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import config
from evaluation.balance_metrics import compute_balance_statistics
from evaluation.benchmarks import CoinFlipGame
from evaluation.fun_metrics import compute_fun_metrics
from evaluation.visualization import plot_bars
from game_engine.engine import RuleSetGame
from game_engine.examples import breakthrough_mini, checkers_lite, connect_four, seed_design, tic_tac_toe
from game_engine.ruleset import PlacementConstraint
from game_engine.simulator import run_simulation_suite

RESULTS = config.ROOT / "results"


def evaluate(game, cfg) -> dict:
    t0 = time.perf_counter()
    sim = run_simulation_suite(game, cfg)
    bal = compute_balance_statistics(sim, config.BALANCE_THRESHOLDS)
    fun = compute_fun_metrics(sim, config.FUN_CONFIG)
    p = bal.primary
    return {
        "games_simulated": sim.total_games, "seconds": round(time.perf_counter() - t0, 1),
        "p1_share_decisive": p.first_player_decisive_share, "p1_share_ci95": p.decisive_share_ci95,
        "p1_win_rate": p.first_player_win_rate, "p2_win_rate": p.second_player_win_rate, "draw_rate": p.draw_rate,
        "random_p1_share": bal.seat_stats["random_selfplay"].first_player_decisive_share,
        "mcts_p1_share": bal.seat_stats["mcts_selfplay"].first_player_decisive_share,
        "balanced": bal.is_balanced, "violations": bal.violations,
        "ladder_score": bal.strength["mcts_ladder"].stronger_score,
        "greedy_vs_random_score": bal.strength["greedy_vs_random"].stronger_score,
        "mcts_vs_greedy_score": bal.strength["mcts_vs_greedy"].stronger_score,
        "avg_turns_mcts": sim.matchups["mcts_selfplay"].avg_turns,
        "fun_score": fun.fun_score, "weakest": fun.weakest_aspect, "agency": fun.agency_factor,
        "unreliable": fun.unreliable_metrics,
        "metrics": {k: round(v.normalized, 3) for k, v in fun.metrics.items()},
        "metric_notes": {k: v.note for k, v in fun.metrics.items()},
    }


def _fmt(v, p=".2f"):
    return "-" if v is None else format(v, p)


def write_table(rows: dict, path: Path, title: str, cfg) -> None:
    names = ["uncertainty", "lead_changes", "comebacks", "meaningful_choices", "skill_depth", "length"]
    lines = [f"# {title}", "", f"Simulation profile: {cfg.model_dump(exclude={'workers'})}", "",
             "| Game | P1 share (greedy) | 95% CI | draws | balanced | " + " | ".join(names) + " | Fun Score | weakest |",
             "|---|---|---|---|---|" + "---|" * len(names) + "---|---|"]
    for name, r in rows.items():
        ci = r["p1_share_ci95"]
        lines.append(f"| {name} | {_fmt(r['p1_share_decisive'], '.1%')} | {ci[0]:.0%}-{ci[1]:.0%} | {r['draw_rate']:.0%} | "
                     f"{'yes' if r['balanced'] else 'no'} | " + " | ".join(f"{r['metrics'][n]:.2f}" for n in names)
                     + f" | **{r['fun_score']:.1f}** | {r['weakest']} |")
    lines += ["", "Metric notes:"]
    for name, r in rows.items():
        lines.append(f"- **{name}**: " + "; ".join(f"{k}: {v}" for k, v in r["metric_notes"].items()))
    path.write_text("\n".join(lines) + "\n")


def run_benchmarks(profile: str, workers: int | None = None) -> dict:
    cfg = config.simulation_config(profile, workers=workers)
    out = RESULTS / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    games = {
        "Coin flip (control)": CoinFlipGame(seed=1),
        "Tic-tac-toe": RuleSetGame(tic_tac_toe()),
        "Connect Four": RuleSetGame(connect_four()),
        "Five Stones (seed design)": RuleSetGame(seed_design()),
        "Checkers Lite": RuleSetGame(checkers_lite()),
        "Breakthrough Mini": RuleSetGame(breakthrough_mini()),
    }
    rows = {}
    for name, g in games.items():
        c = cfg.model_copy(update={"workers": 1}) if isinstance(g, CoinFlipGame) else cfg
        rows[name] = evaluate(g, c)
        print(f"{name:28s} fun={rows[name]['fun_score']:5.1f} P1share={_fmt(rows[name]['p1_share_decisive'], '.1%')} "
              f"({rows[name]['seconds']}s)", flush=True)
    (out / "benchmarks.json").write_text(json.dumps({"profile": profile, "config": cfg.model_dump(), "results": rows},
                                                    indent=2, default=str))
    write_table(rows, out / "benchmarks.md", "Benchmark validation of the evaluation metrics", cfg)
    labels = list(rows)
    plot_bars(labels, [rows[k]["fun_score"] for k in labels], out / "benchmark_fun_scores.png",
              "Fun Score of benchmark games", "Fun Score (0-100)", line=config.MIN_FUN_SCORE, xlim=(0, 100))
    shares = [rows[k]["p1_share_decisive"] or 0 for k in labels]
    plot_bars(labels, shares, out / "benchmark_first_player_share.png",
              "Player 1 share of decisive games (greedy self-play)", "Share of decisive games won by Player 1",
              band=(0.45, 0.55), fmt="{:.0%}", xlim=(0, 1))
    return rows


def sensitivity_variants() -> dict:
    v = {}
    v["Five Stones: baseline (6x6, 4 in a row)"] = seed_design()
    r = seed_design(); r.turn.pie_rule = True
    v["+ pie rule"] = r
    r = seed_design(); r.turn.actions_per_turn = 2; r.turn.first_turn_actions = 1
    v["+ Connect6-style turns (1 then 2)"] = r
    r = seed_design(); r.win_conditions[0].length = 5
    v["line length 5"] = r
    r = seed_design(); r.board_rows = r.board_cols = 8; r.placement.reserve_per_player = 32; r.end.max_turns = 64
    v["8x8 board"] = r
    r = seed_design(); r.placement.constraint = PlacementConstraint.GRAVITY
    v["gravity placement"] = r
    v["Breakthrough: 6x6, 2 rows"] = breakthrough_mini()
    v["Breakthrough: 8x6 (deeper board)"] = breakthrough_mini(rows=8, cols=6)
    r = breakthrough_mini(); r.setup = r.setup[:1]
    v["Breakthrough: 1 starting row"] = r
    return v


def run_sensitivity(profile: str, workers: int | None = None) -> dict:
    cfg = config.simulation_config(profile, workers=workers)
    out = RESULTS / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, rs in sensitivity_variants().items():
        rows[name] = evaluate(RuleSetGame(rs), cfg)
        print(f"{name:42s} fun={rows[name]['fun_score']:5.1f} P1share={_fmt(rows[name]['p1_share_decisive'], '.1%')} "
              f"draws={rows[name]['draw_rate']:.0%} ({rows[name]['seconds']}s)", flush=True)
    (out / "sensitivity.json").write_text(json.dumps({"profile": profile, "results": rows}, indent=2, default=str))
    write_table(rows, out / "sensitivity.md", "Sensitivity of the metrics to single rule changes", cfg)
    labels = list(rows)
    plot_bars(labels, [rows[k]["p1_share_decisive"] or 0 for k in labels], out / "sensitivity_first_player_share.png",
              "Effect of single rule changes on first-player advantage", "Player 1 share of decisive games (greedy)",
              band=(0.45, 0.55), fmt="{:.0%}", xlim=(0, 1))
    plot_bars(labels, [rows[k]["fun_score"] for k in labels], out / "sensitivity_fun_scores.png",
              "Effect of single rule changes on the Fun Score", "Fun Score (0-100)", line=config.MIN_FUN_SCORE,
              xlim=(0, 100))
    return rows


def run_improvement(brief: str, iterations: int, profile: str, thread: str | None) -> Path:
    from graph.runner import Session, preflight, save_outputs
    from main import consume, print_summary

    problems = preflight(dry_run=False)
    if problems:
        raise SystemExit("Cannot run the improvement experiment:\n- " + "\n- ".join(problems))
    session = Session()
    thread, stream = session.start(brief, thread, iterations, config.MIN_FUN_SCORE, profile, verbose=True)
    consume(stream)
    print_summary(session, thread)
    out = save_outputs(session, thread, RESULTS / "improvement")
    print(f"Saved history and plots to {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["benchmarks", "sensitivity", "improvement"])
    ap.add_argument("--profile", default="standard", choices=list(config.SIMULATION_PROFILES))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--iterations", type=int, default=config.MAX_ITERATIONS)
    ap.add_argument("--thread", default=None)
    ap.add_argument("--brief", default="Invent an original two-player abstract strategy game that is easy to learn, "
                                       "fair for both players and full of tense decisions.")
    a = ap.parse_args()
    if a.experiment == "benchmarks":
        run_benchmarks(a.profile, a.workers)
    elif a.experiment == "sensitivity":
        run_sensitivity(a.profile, a.workers)
    else:
        run_improvement(a.brief, a.iterations, a.profile, a.thread)


if __name__ == "__main__":
    main()
