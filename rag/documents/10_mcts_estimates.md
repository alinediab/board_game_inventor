---
title: Monte Carlo Tree Search and what its estimates mean
audience: balance, fun
topics: MCTS, search, win probability estimates, evaluation agents
sources: L. Kocsis & C. Szepesvari, "Bandit based Monte-Carlo Planning", ECML 2006; C. Browne et al., "A Survey of Monte Carlo Tree Search Methods", IEEE TCIAIG 4(1), 2012; F. Teytaud & O. Teytaud, "On the Huge Benefit of Decisive Moves in Monte-Carlo Tree Search Algorithms", IEEE CIG 2010; M. Lanctot, M. Winands, T. Pepels & N. Sturtevant, "Monte Carlo Tree Search with Heuristic Evaluations using Implicit Minimax Backups", IEEE CIG 2014
---
# MCTS and its estimates

Monte Carlo Tree Search builds a search tree incrementally. Each iteration selects a path through the tree using a bandit formula (UCT, by Kocsis and Szepesvari) that balances exploiting moves with good average results and exploring rarely tried moves, expands one new node, plays a simulated continuation (rollout), and backs up the result. The survey by Browne and colleagues describes many variants.

Two well-known enhancements are used in this project: playing an immediately winning move and avoiding moves that allow the opponent an immediate win (decisive and anti-decisive moves, Teytaud and Teytaud), and blending a heuristic minimax value into node selection (implicit minimax backups, Lanctot and colleagues), which helps in tactical games such as Breakthrough.

## Interpreting the estimates
- The average reward of the chosen move is an *estimate* of the mover's chances, given this search budget and this rollout policy. It is not a calibrated probability.
- With few iterations the estimate is noisy; differences of a few percentage points between moves are often meaningless. Standard errors can be approximated from the number of visits.
- Estimates tend to move towards certainty near the end of a game, when the search can see the result, and stay near 50% when the search cannot see far enough. Shallow search therefore makes tactical games look more uncertain than they are.
- When a larger search budget consistently beats a smaller one, the game rewards deeper thinking, which is evidence of strategic depth.
