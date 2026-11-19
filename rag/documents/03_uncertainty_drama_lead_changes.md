---
title: Uncertainty, drama and lead changes
audience: fun
topics: uncertainty, lead changes, drama, outcome predictability, automated game evaluation
sources: C. Browne, Automatic Generation and Evaluation of Recombination Games, PhD thesis, Queensland University of Technology, 2008; C. Browne & F. Maire, "Evolutionary Game Design", IEEE Transactions on Computational Intelligence and AI in Games 2(1), 2010
---
# Uncertainty, drama and lead changes

Cameron Browne's Ludi system generated new abstract board games automatically and evaluated them by playing them with computer agents and measuring dozens of aesthetic criteria. The study compared the measurements with the rankings of human players. One of the games invented this way, Yavalath, became commercially published. Criteria of this kind include:
- **Uncertainty**: how long the outcome stays in doubt. A game whose winner is clear after a few moves offers little suspense; one that stays open until late keeps both players engaged.
- **Drama**: whether a player who is behind can still recover, i.e. whether the eventual winner was at some point in a poor position.
- **Lead changes**: how often the advantage switches from one player to the other.
- **Decisiveness and duration**: whether games actually end with a winner, and whether they last an appropriate number of moves.

## Caveats
- More is not automatically better. A game whose lead changes every move is chaotic: it suggests that moves have random or self-cancelling effects, and good play is not rewarded. Moderate numbers of lead changes, combined with evidence that skill matters, are the healthy pattern.
- Uncertainty that comes from luck is different from uncertainty that comes from balanced, skilful play. A coin flip is maximally uncertain and has no strategy at all.
- These measurements depend on the agents used to play the games; weak agents make games look more uncertain than they are for strong players.

## Rule changes that typically increase uncertainty and lead changes
- Add counter-play: give the defending side a way to strike back (captures, blocking placements, multi-objective win conditions).
- Avoid snowballing: if gaining material makes it easier to gain even more, early leads become decisive.
- Make winning conditions require sustained effort (longer lines, longer races, more captures) so that a single mistake is not immediately fatal.
