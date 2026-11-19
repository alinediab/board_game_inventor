---
title: Movement, capture and race mechanics
audience: designer
topics: game mechanics, movement, capture, promotion, race games, Breakthrough, checkers
sources: D. Troyka, Breakthrough (2000; winner of the 2001 8x8 Game Design Competition); standard rules of draughts/checkers; C. Browne, Automatic Generation and Evaluation of Recombination Games, 2008
---
# Movement, capture and race mechanics

## Movement patterns
Pieces can step (one cell), slide (several empty cells in a line, blocked by pieces) or leap (like a chess knight, ignoring pieces in between). Direction sets matter a great deal:
- **Forward-only movement** guarantees progress and therefore termination pressure, but removes retreat and defensive manoeuvring.
- **Orthogonal or all-direction movement** allows defence and repositioning, but can lead to long, repetitive games unless there is strong interaction.
- **Sideways movement** adds flexibility without allowing retreat.

## Capture styles
- **Displacement** (chess-style): move onto the enemy piece to remove it. Combined with diagonal-only captures for forward-moving pieces it creates the tense exchanges of Breakthrough.
- **Jump capture** (checkers-style): leap over an adjacent enemy to an empty cell beyond. It needs empty space, so crowded boards reduce captures.
- **Forced capture**: if a capture is available it must be taken. This creates tactics (sacrifices that force the opponent into a bad position) but also reduces choice.

## Race games
Breakthrough, designed by Dan Troyka, is a race: pawns move one step forward or diagonally forward, capture only diagonally forward, and the first pawn to reach the opponent's home row wins. The rule set is tiny yet strategically rich because every advance creates both a threat and a vulnerability. Because the first player is one tempo ahead in a race, board depth and the number of starting rows strongly affect balance.

## Promotion
A piece reaching the far row can be promoted to a stronger type (the king in checkers). Promotion turns a race into a material advantage and is a natural comeback or snowball mechanism depending on how strong the promoted piece is.

## Design checks
- Every piece needs a way to make progress or to interact; static pieces only block.
- Elimination victories require some capture mechanism; reaching the far row requires forward-capable movement.
- If games are long and drawn, increase forward pressure or capture power; if they are decided too quickly, add defensive options or deepen the board.
