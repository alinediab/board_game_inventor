"""
Command-line interface.

    python main.py --brief "a short tactical race game" --iterations 5 --profile standard
    python main.py --follow-up "make games shorter"         # continue the same thread (checkpointing)
    python main.py --interactive                             # keep asking for follow-ups
    python main.py --dry-run --iterations 3 --profile quick  # no API key: scripted test model (see banner)

During execution the CLI prints every agent message (System / Human / AI tool
request / Tool result / AI response / AI structured output), every partial
state update produced by a node, and finally the MemorySaver checkpoint
history of the thread.
"""
from __future__ import annotations

import argparse
import sys

import config
from graph.runner import DRY_RUN_BANNER, Session, preflight, save_outputs
from graph.workflow import new_thread_id

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def describe_update(node: str, upd: dict) -> str:
    keys = sorted(upd.keys())
    bits = []
    if "iteration" in upd:
        bits.append(f"iteration={upd['iteration']}")
    if upd.get("current_ruleset") is not None and node == "designer":
        bits.append(f"ruleset='{upd['current_ruleset'].name}'")
    if upd.get("validation") is not None and node == "rules_lawyer":
        bits.append("VALID" if upd["validation"].is_valid else f"INVALID ({len(upd['validation'].errors)} errors)")
    if upd.get("balance_stats") is not None:
        b = upd["balance_stats"]
        share = b.primary.first_player_decisive_share
        bits.append(f"P1 share={share:.1%}" if share is not None else "P1 share=n/a")
        bits.append("balanced" if b.is_balanced else f"UNBALANCED ({b.imbalance_direction})")
    if upd.get("fun_metrics") is not None:
        bits.append(f"Fun Score={upd['fun_metrics'].fun_score:.1f}")
    if "status" in upd:
        bits.append(f"status={upd['status']}")
    return f"{BOLD}>> STATE UPDATE from node '{node}'{RESET}: {', '.join(bits)}\n   {DIM}partial update keys: {keys}{RESET}"


def consume(stream, show_updates=True):
    for node, upd in stream:
        if show_updates:
            print("\n" + describe_update(node, upd), flush=True)


def print_summary(session: Session, thread_id: str):
    st = session.state(thread_id)
    print(f"\n{BOLD}=== RUN SUMMARY (thread '{thread_id}') ==={RESET}")
    print(f"status: {st.status} | iterations: {st.iteration} | LLM calls: {st.llm_calls} | "
          f"games simulated: {st.total_games_simulated}")
    print("path: " + " -> ".join(st.route_log))
    print(f"\n{'iter':>4} {'name':<24} {'outcome':<26} {'P1 share':>9} {'draws':>6} {'turns':>6} {'fun':>6} {'composite':>9}")
    for r in st.history:
        f = lambda v, p: "-" if v is None else format(v, p)  # noqa: E731
        print(f"{r.iteration:>4} {r.name[:24]:<24} {r.outcome:<26} {f(r.first_player_share, '.1%'):>9} "
              f"{f(r.draw_rate, '.0%'):>6} {f(r.avg_turns, '.1f'):>6} {f(r.fun_score, '.1f'):>6} {r.composite:>9.1f}")
    if st.final_ruleset:
        print(f"\nFINAL GAME: {st.final_ruleset.name} (iteration {st.best_iteration})")
    if st.errors:
        print(f"\n{len(st.errors)} handled errors/notes (see run_summary.json); first: {st.errors[0][:200]}")
    rows = session.checkpoints(thread_id)
    print(f"\n{BOLD}=== CHECKPOINTS saved by MemorySaver for thread '{thread_id}': {len(rows)} ==={RESET}")
    print(f"{'step':>4} {'source':<6} {'next':<18} {'iter':>4} {'status':<24} {'versions':>8} {'messages':>8}  id")
    for r in rows[:12]:
        print(f"{str(r['step']):>4} {str(r['source']):<6} {','.join(r['next'])[:18]:<18} {r['iteration']:>4} "
              f"{str(r['status']):<24} {r['versions_evaluated']:>8} {r['messages']:>8}  {r['checkpoint_id']}")
    if len(rows) > 12:
        print(f"   ... {len(rows) - 12} older checkpoints")


def main(argv=None):
    ap = argparse.ArgumentParser(description="The Board Game Inventor - multi-agent LangGraph system")
    ap.add_argument("--brief", default="Invent an original two-player abstract strategy game that is easy to learn, "
                                       "fair for both players and full of tense decisions.")
    ap.add_argument("--iterations", type=int, default=config.MAX_ITERATIONS)
    ap.add_argument("--min-fun", type=float, default=config.MIN_FUN_SCORE)
    ap.add_argument("--profile", default=config.DEFAULT_PROFILE, choices=list(config.SIMULATION_PROFILES))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--thread", default=None, help="thread id (default: random)")
    ap.add_argument("--follow-up", default=None, help="after the run, continue the same thread with this request")
    ap.add_argument("--extra-iterations", type=int, default=2)
    ap.add_argument("--interactive", action="store_true", help="ask for follow-up requests after each run")
    ap.add_argument("--quiet", action="store_true", help="do not print agent messages")
    ap.add_argument("--dry-run", action="store_true", help="scripted test model instead of an LLM (no API key)")
    ap.add_argument("--workers", type=int, default=None, help="simulation worker processes")
    args = ap.parse_args(argv)
    if args.iterations < 1 or ((args.follow_up or args.interactive) and args.extra_iterations < 1):
        ap.error("Iteration limits must be at least 1.")

    problems = preflight(args.dry_run)
    if problems:
        print("Cannot start:\n- " + "\n- ".join(problems))
        return 2
    if args.dry_run:
        print(f"\n{BOLD}{DRY_RUN_BANNER}{RESET}\n")
    session = Session(dry_run=args.dry_run, workers=args.workers,
                      progress=None if args.quiet else (lambda m: print(f"   [simulator] {m}", flush=True)))
    thread = args.thread or new_thread_id()
    print(f"{BOLD}Starting thread '{thread}'{RESET} | provider={config.LLM_PROVIDER}/{config.LLM_MODEL} | "
          f"profile={args.profile} | max iterations={args.iterations} | min Fun Score={args.min_fun}")
    _, stream = session.start(args.brief, thread, args.iterations, args.min_fun, args.profile, args.seed,
                              verbose=not args.quiet)
    consume(stream)
    print_summary(session, thread)
    out = save_outputs(session, thread)
    print(f"\nOutputs saved to {out}")

    follow_ups = [args.follow_up] if args.follow_up else []
    while True:
        if not follow_ups and args.interactive:
            try:
                text = input("\nFollow-up request for the same thread (empty = quit): ").strip()
            except EOFError:
                text = ""
            if not text:
                break
            follow_ups.append(text)
        if not follow_ups:
            break
        fb = follow_ups.pop(0)
        before = len(session.checkpoints(thread))
        print(f"\n{BOLD}=== CONTINUING thread '{thread}' from its checkpoint ({before} checkpoints) with: {fb!r} ==={RESET}")
        consume(session.follow_up(thread, fb, args.extra_iterations))
        print_summary(session, thread)
        out = save_outputs(session, thread)
        print(f"\nOutputs saved to {out}")
    st = session.state(thread)
    if st.final_rulebook:
        print(f"\nRulebook: {out / 'rulebook.md'}")
    return 0 if st.status.startswith("completed") else 1


if __name__ == "__main__":
    sys.exit(main())
