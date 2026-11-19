---
title: Simulation-based balance testing and its limits
audience: balance
topics: game balance, simulation, statistics, confidence intervals, competitive fairness
sources: A. Jaffe, A. Miller, E. Andersen, Y-E. Liu, A. Karlin & Z. Popovic, "Evaluating Competitive Game Balance with Restricted Play", AIIDE 2012; standard statistics (Wilson score interval)
---
# Simulation-based balance testing

Automated balance testing plays many games between software agents and inspects the outcomes. Jaffe and colleagues proposed *restricted play*: compare an unrestricted agent with agents that are restricted in some way (for example never using a particular action) to quantify how important each element of the game is. The general lesson is that agents make it possible to ask precise "what if" questions about balance, quickly and cheaply, before human playtesting.

## Measuring first-player advantage
- Use the same agent in both seats so that any difference between seats comes from the rules.
- Report wins, losses and draws separately. The share of decisive games won by the first player (P1 wins / (P1 wins + P2 wins)) is not distorted by a high draw rate, while the raw win rate can hide a strong first-player advantage behind many draws.
- Always attach a confidence interval. With 400 decisive games a 95% interval around 50% is roughly +/- 5 percentage points; with 20 games it is roughly +/- 22 points, so small samples cannot distinguish 50% from 65%.

## Limits of agent-based balance
- Agents are biased: a random player exaggerates the advantage of whoever creates threats first; a weak heuristic player may never discover the strongest plan; a limited search player may miss deep tactics.
- A 50% first-player share for weak agents does not prove fairness for experts. Connect Four looks balanced between weak players although it is a proven first-player win with perfect play.
- Therefore use several agent types, compare them, and treat the result as evidence rather than proof.

## Interpreting imbalance
When the first player wins too often, look for tempo-related causes (races that are too short, lines that are too easy) and consider compensation (pie rule, komi, reduced first turn, extra reserve for the second player). When the second player wins too often, check whether compensation is too generous or whether the first move commits the first player to a weakness (as with adjacency or gravity constraints).
