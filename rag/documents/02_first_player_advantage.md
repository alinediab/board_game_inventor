---
title: First-player advantage and compensation mechanisms
audience: designer, balance
topics: game balance, competitive fairness, first-move advantage, komi, pie rule, Connect6
sources: L. V. Allis, Searching for Solutions in Games and Artificial Intelligence, PhD thesis, University of Limburg, 1994; J. D. Allen (independent Connect Four solution, 1988); I-C. Wu & D-Y. Huang, "A New Family of k-in-a-row Games", Advances in Computer Games 11, 2006; J. Nash, strategy-stealing argument for Hex (c. 1949)
---
# First-player advantage and compensation

In most two-player, perfect-information games where both players have the same moves, moving first is an advantage: the first player is always one action ahead. Several classic games have been solved and confirm this:
- Tic-tac-toe is a draw with perfect play, but under imperfect (e.g. random) play the first player wins far more often.
- Connect Four (7x6) is a first-player win with perfect play; it was solved independently by James D. Allen and by Victor Allis in 1988.
- Free-style Gomoku on 15x15 was proved a first-player win by Allis and colleagues using threat-space search.
- Hex cannot end in a draw, and John Nash's strategy-stealing argument shows that the first player has a winning strategy (without saying what it is).

## Compensation mechanisms
Designers use several standard tools to offset the advantage:
- **Pie rule (swap rule)**: after the first move, the second player may choose to take over that position. The first player is then motivated to make a move that is neither too strong nor too weak. Widely used in Hex.
- **Komi**: in Go, the second player receives bonus points to compensate for moving second. Any game decided by score can adopt the idea.
- **Reduced first turn**: in Connect6 (Wu and Huang), the first player places one stone and afterwards each player places two. After each of a player's turns that player has one stone more than the opponent, which removes the structural first-move advantage of k-in-a-row games.
- **Extra resources for the second player**: e.g. an extra reserve piece.
- **Restricting the first move**, for example forbidding the centre on the first turn.

## Diagnosing the cause of imbalance
- In n-in-a-row games, a large first-player advantage usually means lines are too easy to complete relative to the board: the attacker creates double threats before the defender can respond. Longer required lines, larger boards, or Connect6-style placement reduce it.
- In race games (reach the far row), the first player is one tempo ahead; longer boards, blocking interactions or capture options give the second player counter-play.
- A strong *second*-player advantage often comes from over-compensation (too much komi, too many extra pieces).
