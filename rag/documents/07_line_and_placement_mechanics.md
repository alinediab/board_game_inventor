---
title: Placement and n-in-a-row mechanics
audience: designer
topics: game mechanics, placement, connection games, gravity, adjacency, k-in-a-row
sources: L. V. Allis, Searching for Solutions in Games and Artificial Intelligence, PhD thesis, 1994; I-C. Wu & D-Y. Huang, "A New Family of k-in-a-row Games", 2006; C. Browne, Connection Games: Variations on a Theme, A K Peters, 2005
---
# Placement and n-in-a-row mechanics

Placement games add one piece per turn to the board and never move them. The family of k-in-a-row games (tic-tac-toe, Gomoku, Connect Four, Connect6) is the best-studied example.

## The key parameters
- **Line length versus board size**: short lines on large boards favour the attacker strongly (double threats appear quickly), which mostly benefits the first player. Long lines on small boards may be impossible to complete against any defence, giving draws.
- **Gravity** (pieces fall to the lowest empty cell of a column, as in Connect Four) reduces the number of options from every empty cell to one per column, makes threats depend on height ("zugzwang" situations where nobody wants to play under a threat), and changes which cells are reachable.
- **Adjacency constraints** (a new piece must touch an existing piece) keep play compact and increase interaction, but reduce the number of options.
- **Pieces per turn**: Connect6's rule of one stone on the first turn and two afterwards was proposed specifically to neutralise the first-move advantage.
- **Reserves**: a limited number of pieces per player can end the game when both run out; with a score outcome this rewards efficient placement.

## Combining placement with movement
Allowing a player either to place a reserve piece or to move a piece already on the board (as in many "moving" variants of tic-tac-toe) prevents the board from simply filling up, keeps games from ending in a filled-board draw and increases the variety of decisions.

## Typical problems and remedies
- Strong first-player advantage: lengthen the line, enlarge the board, add the pie rule, use Connect6-style first turn, or give the second player extra reserve pieces.
- Too many draws: shorten the line, shrink the board, or let players move pieces after placement.
