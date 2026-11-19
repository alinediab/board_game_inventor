"""Tests of the balance statistics and fun metrics (pure Python)."""
import pytest

from evaluation.balance_metrics import BalanceThresholds, compute_balance_statistics, wilson_interval
from evaluation.benchmarks import CoinFlipGame
from evaluation.fun_metrics import (FunConfig, compute_fun_metrics, count_lead_changes, decided_point,
                                    length_score, smooth)
from evaluation.scoring import balance_factor, composite_score, meets_all_criteria
from game_engine.engine import RuleSetGame
from game_engine.examples import connect_four, tic_tac_toe
from game_engine.simulator import (GameTrace, MatchupResult, SimulationConfig, SimulationResults,
                                   run_simulation_suite)


def matchup(label, a, b, games, s0, s1, a_wins=None, a_as0=None, traces=None, turns=20.0):
    draws = games - s0 - s1
    a_wins = s0 if a_wins is None else a_wins
    return MatchupResult(label=label, strategy_a=a, strategy_b=b, games=games, seat0_wins=s0, seat1_wins=s1,
                         draws=draws, a_wins=a_wins, b_wins=s0 + s1 - a_wins, a_as_seat0=a_as0 or games // 2,
                         avg_turns=turns, traces=traces or [])


def sim_with(greedy=(400, 200, 200), ladder=(20, 16), gvr=(100, 90), traces=None, mcts_turns=20.0):
    g, s0, s1 = greedy
    ms = matchup("mcts_selfplay", "mcts", "mcts", len(traces or []), 0, 0, traces=traces, turns=mcts_turns)
    return SimulationResults(ruleset_fingerprint="x", config=SimulationConfig(), total_games=1000, seconds=0, matchups={
        "random_selfplay": matchup("random_selfplay", "random", "random", 1000, 500, 500),
        "greedy_selfplay": matchup("greedy_selfplay", "greedy", "greedy", g, s0, s1),
        "greedy_vs_random": matchup("greedy_vs_random", "greedy", "random", gvr[0], 50, 50, a_wins=gvr[1]),
        "mcts_ladder": matchup("mcts_ladder", "mcts_strong", "mcts", ladder[0], 10, 10, a_wins=ladder[1]),
        "mcts_selfplay": ms,
    })


def trace(p0, winner, gaps=None):
    n = len(p0)
    return GameTrace(winner=winner, plies=n, turns=n, movers=[i % 2 for i in range(n)], p0_estimates=p0,
                     gaps=gaps or [0.3] * n, gap_se=[0.01] * n, n_legal=[5] * n)


# ------------------------------------------------------------- balance ---
class TestBalance:
    def test_wilson(self):
        lo, hi = wilson_interval(50, 100)
        assert lo == pytest.approx(0.404, abs=0.002) and hi == pytest.approx(0.596, abs=0.002)
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_balanced(self):
        b = compute_balance_statistics(sim_with(greedy=(400, 200, 200)))
        assert b.is_balanced and b.imbalance_direction == "none"
        assert b.primary.first_player_decisive_share == 0.5

    def test_first_player_advantage(self):
        b = compute_balance_statistics(sim_with(greedy=(400, 280, 120)))
        assert not b.is_balanced and b.imbalance_direction == "first_player"
        assert b.primary.first_player_win_rate == 0.7

    def test_second_player_advantage(self):
        b = compute_balance_statistics(sim_with(greedy=(400, 150, 250)))
        assert b.imbalance_direction == "second_player"

    def test_share_ignores_draws_but_drawish_flagged(self):
        # 30% P1, 10% P2, 60% draws: raw P1 rate looks fine, decisive share does not
        b = compute_balance_statistics(sim_with(greedy=(400, 120, 40)))
        assert b.primary.first_player_decisive_share == 0.75
        assert not b.is_balanced and any("drawish" in v.lower() for v in b.violations)

    def test_thresholds_configurable(self):
        th = BalanceThresholds(max_first_player_share=0.65, min_first_player_share=0.35)
        assert compute_balance_statistics(sim_with(greedy=(400, 240, 160)), th).is_balanced

    def test_strength_by_seat(self):
        b = compute_balance_statistics(sim_with())
        st = b.strength["greedy_vs_random"]
        assert st.stronger == "greedy" and st.stronger_score == pytest.approx(0.9)

    def test_balance_factor_and_composite(self):
        bal = compute_balance_statistics(sim_with(greedy=(400, 200, 200)))
        unbal = compute_balance_statistics(sim_with(greedy=(400, 300, 100)))   # share 0.75
        assert balance_factor(bal) == 1.0 and balance_factor(unbal) == pytest.approx(0.2)
        fun = compute_fun_metrics(sim_with(traces=[]))
        assert composite_score(bal, fun) == fun.fun_score
        assert not meets_all_criteria(True, unbal, fun, 0)


# ---------------------------------------------------------------- fun ---
class TestFunHelpers:
    def test_smooth_fills_missing_and_keeps_final(self):
        out = smooth([None, 0.6, None, 0.2, 1.0], 3)
        assert len(out) == 5 and out[-1] == 1.0 and out[0] == pytest.approx(0.55)

    def test_decided_point(self):
        assert decided_point([0.5, 0.9, 0.4, 0.85, 0.9, 1.0], 0.8) == 3
        assert decided_point([0.5, 0.5, 1.0], 0.8) == 2

    def test_lead_changes_hysteresis_ignores_noise(self):
        assert count_lead_changes([0.52, 0.47, 0.55, 0.45, 0.58], 0.1) == 0
        assert count_lead_changes([0.7, 0.3, 0.7, 0.5, 0.2], 0.1) == 3

    def test_length_score(self):
        assert length_score(30, 12, 60) == 1.0
        assert length_score(6, 12, 60) == 0.0 and length_score(9, 12, 60) == 0.5
        assert length_score(120, 12, 60) == 0.0 and length_score(90, 12, 60) == 0.5


class TestFunMetrics:
    def exciting_traces(self):
        # winner trailed (comeback), two lead changes, decided late
        a = [0.5, 0.6, 0.7, 0.3, 0.25, 0.3, 0.6, 0.7, 0.75, 0.85, 1.0]
        b = [0.5, 0.4, 0.3, 0.7, 0.75, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0]
        return [trace(a, 0), trace(b, 1), trace(a, 0), trace(b, 1)]

    def dull_traces(self):
        a = [0.9] * 10 + [1.0]
        return [trace(a, 0, gaps=[0.0] * 11) for _ in range(4)]

    def test_exciting_beats_dull(self):
        f1 = compute_fun_metrics(sim_with(traces=self.exciting_traces()))
        f2 = compute_fun_metrics(sim_with(traces=self.dull_traces()))
        assert f1.fun_score > f2.fun_score
        assert f1.metrics["comebacks"].normalized == 1.0
        assert f1.metrics["lead_changes"].raw >= 1   # smoothing absorbs the shortest swing
        assert f2.metrics["uncertainty"].normalized == 0.0

    def test_insufficient_samples_marked_unreliable(self):
        f = compute_fun_metrics(sim_with(traces=self.exciting_traces()[:2]))
        assert {"uncertainty", "comebacks"} <= set(f.unreliable_metrics)
        assert f.metrics["uncertainty"].normalized == 0.0

    def test_short_games_excluded(self):
        short = [trace([0.5, 0.2, 1.0], 0) for _ in range(6)]
        f = compute_fun_metrics(sim_with(traces=short))
        assert "uncertainty" in f.unreliable_metrics

    def test_agency_guard_removes_drama_without_skill(self):
        no_skill = sim_with(traces=self.exciting_traces(), ladder=(20, 10), gvr=(100, 50))
        f = compute_fun_metrics(no_skill)
        assert f.agency_factor == 0.0
        assert f.metrics["comebacks"].normalized == 0.0 and f.metrics["uncertainty"].normalized == 0.0

    def test_insignificant_skill_advantage_not_counted(self):
        f = compute_fun_metrics(sim_with(traces=self.exciting_traces(), ladder=(10, 6), gvr=(100, 56)))
        assert f.metrics["skill_depth"].normalized == 0.0

    def test_noisy_gaps_not_meaningful(self):
        traces = self.exciting_traces()
        for t in traces:
            t.gap_se = [0.2] * len(t.gaps)   # gap 0.3 < 2 * 0.2
        f = compute_fun_metrics(sim_with(traces=traces))
        assert f.metrics["meaningful_choices"].raw == 0.0

    def test_weights_configurable_and_normalized(self):
        sim = sim_with(traces=self.exciting_traces())
        cfg = FunConfig(weights={"uncertainty": 1, "lead_changes": 0, "comebacks": 0,
                                 "meaningful_choices": 0, "skill_depth": 0, "length": 0})
        f = compute_fun_metrics(sim, cfg)
        assert f.fun_score == pytest.approx(100 * f.metrics["uncertainty"].normalized, abs=0.01)
        assert sum(compute_fun_metrics(sim).weights.values()) == pytest.approx(1.0)

    def test_weakest_aspect(self):
        f = compute_fun_metrics(sim_with(traces=self.exciting_traces(), mcts_turns=200))
        assert f.metrics["length"].normalized == 0.0
        assert f.weakest_aspect in f.metrics


# --------------------------------------------------- benchmark validation ---
QUICK = SimulationConfig(random_games=300, greedy_games=150, greedy_vs_random_games=60, mcts_vs_greedy_games=6,
                         mcts_ladder_games=10, mcts_selfplay_games=8, mcts_iterations=100, workers=1)


@pytest.fixture(scope="module")
def benchmark_results():
    out = {}
    for name, game in {"coin_flip": CoinFlipGame(seed=1), "tic_tac_toe": RuleSetGame(tic_tac_toe()),
                       "connect_four": RuleSetGame(connect_four())}.items():
        sim = run_simulation_suite(game, QUICK)
        out[name] = (compute_balance_statistics(sim), compute_fun_metrics(sim))
    return out


class TestBenchmarks:
    def test_coin_flip_has_no_skill_and_low_fun(self, benchmark_results):
        bal, fun = benchmark_results["coin_flip"]
        assert fun.metrics["skill_depth"].normalized == 0.0 and fun.agency_factor == 0.0
        assert fun.metrics["meaningful_choices"].raw < 0.05
        assert fun.fun_score < 15

    def test_tic_tac_toe_flagged(self, benchmark_results):
        bal, fun = benchmark_results["tic_tac_toe"]
        assert not bal.is_balanced                       # P1 favoured / drawish under imperfect play
        assert fun.metrics["meaningful_choices"].raw > 0.2   # blunders are possible: choices matter

    def test_ordering(self, benchmark_results):
        f = {k: v[1].fun_score for k, v in benchmark_results.items()}
        assert f["coin_flip"] < f["tic_tac_toe"] < f["connect_four"]
