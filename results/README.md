# Results

Every number in this folder comes from real executions of the code in this repository.

| Folder | Experiment | LLM? | How to regenerate |
|---|---|---|---|
| `benchmarks/` | Validation of the balance and fun metrics on reference games (coin-flip control, tic-tac-toe, Connect Four, Five Stones, Checkers Lite, Breakthrough Mini) | no | `python -m evaluation.experiments benchmarks --profile thorough` |
| `sensitivity/` | Effect of single rule changes (pie rule, Connect6-style turns, line length, board size, gravity, Breakthrough depth) on first-player advantage and Fun Score | no | `python -m evaluation.experiments sensitivity --profile thorough` |
| `improvement/` | The self-improvement experiment: full multi-agent run, history and plots per iteration | **yes** | `python -m evaluation.experiments improvement --iterations 5 --profile standard` |

`improvement/` is empty in the submitted starting point because the LLM run must be executed with your own API key. Commit the folder it creates (`results/improvement/<thread_id>/`), including `history.json` and `plots/`, and report the numbers exactly as produced, whether or not the game improves.

Notes for interpretation
- Fairness numbers use one seed per configuration. Read them together with the 95% confidence intervals in the tables.
- Fun Scores depend on the simulation budget (MCTS iterations and number of games). Compare games only under the same profile. For example, Breakthrough Mini scores 64.8 under `standard` and 70.4 under `thorough`.
- A curiosity we checked: in one earlier `standard` run, several different rulesets gave exactly 185 Player 1 wins out of 400 greedy games. The per-game winner vectors differ (about 50% agreement) and other seeds give different totals, so this was a coincidence of the totals for that seed, not a shared-randomness bug.
