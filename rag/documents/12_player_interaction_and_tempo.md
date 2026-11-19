---
title: Player interaction, tempo and threats
audience: designer, fun
topics: player interaction, tempo, threats, blocking, zugzwang, initiative
sources: G. S. Elias, R. Garfield & K. R. Gutschera, Characteristics of Games, MIT Press, 2012; L. V. Allis, Searching for Solutions in Games and Artificial Intelligence, 1994 (threats in Connect Four and Gomoku)
---
# Player interaction, tempo and threats

Interaction means that one player's actions change what the other player can or wants to do. Abstract games with little interaction feel like two solitaire puzzles played side by side; the player who solves theirs faster wins.

## Forms of interaction on a board
- **Blocking**: occupying cells the opponent needs (lines, paths).
- **Capturing**: removing the opponent's material or threatening to do so.
- **Threats and forced replies**: a threat to win next turn forces a response; a *double threat* cannot be answered and usually decides the game. Games in which double threats are easy to create tend to favour the player who moves first.
- **Zugzwang**: positions in which any move worsens one's position; gravity games such as Connect Four are rich in such situations because playing under a threat gives the opponent the cell above.

## Tempo
Tempo is the value of having the next move. In races and in k-in-a-row games tempo is decisive, which is why the first player is often favoured. Mechanics that let the defender gain tempo back (captures that also advance, placements that block and build at the same time) make the game more balanced and more interactive.

## Design implications
- If games are decided by who moves first, add interaction that lets the second player disrupt the first player's plan.
- If games are slow and passive, add mechanics that create threats (captures, promotions, shorter win distances).
- Measure interaction indirectly: when the strongest move is usually a response to the opponent's last move, the game is interactive.
