# Fluxion

## Overview
Fluxion is a tactical game of maneuvering and capture for two players. Players control five pawns on a 7x7 board, aiming to reach the opposite side or capture all enemy pieces.

## Objective
Reach the opponent's home row with any of your pawns or eliminate all of the opponent's pawns.

## Components
A 7x7 board and 10 pawns (5 for Player 1, 5 for Player 2).

## Board setup
The board is a 7x7 grid. Columns are labeled a-g, and rows are labeled 0-6. Row 0 is Player 1's home row, and row 6 is Player 2's home row.

## Initial positions
Player 1's pawns start at b0, c0, d0, e0, f0. Player 2's pawns start at b6, c6, d6, e6, f6.

## Players
Player 1 moves first. Player 1 controls the pawns starting on row 0, and Player 2 controls the pawns starting on row 6.

## Turn sequence
Players alternate turns. Each turn consists of two actions, where an action is defined as moving one of your pawns. If a player has no legal actions, their turn ends early. Player 1 has only one action on their first turn.

## Legal movements and placement
Pawns can move one square in any of the 8 directions (horizontally, vertically, or diagonally) to an adjacent empty square. Captures follow the same movement pattern.

## Capturing
Pawns capture by moving one square in any of the 8 directions onto a square occupied by an enemy piece. The enemy piece is removed from the board.

## Special mechanics
Each turn consists of two actions. As a balancing mechanic, Player 1 is limited to only one action on their very first turn.

## Winning the game
You win immediately if one of your pawns reaches the opponent's home row or if you eliminate all of your opponent's pawns. Winning conditions are checked after each action.

## Draws and the end of the game
The game ends in a draw if 100 turns (total for both players) are completed without a winner. If a player has no legal actions at the start of their turn, they lose.

## Example of play
Player 1 begins by moving their pawn from d0 to e1. Player 2 then moves their pawn from d6 to c5, followed by c5 to d4. Player 1 moves e1 to d2. Player 2 moves d4 to e3, then captures the pawn at d2. Player 1 responds by moving c1 to d2, capturing the opponent's pawn. The game continues until a player reaches the opponent's home row or eliminates all opposing pieces. In the example game, Player 1 wins by reaching the far row.

## Strategy tips
- Prioritize controlling the center of the board to maximize your movement options.
- Be cautious when advancing pawns, as they can be captured by enemy pieces moving in any of the 8 directions.
- Use your two actions per turn to set up defensive positions or create multiple threats simultaneously.

## Example game transcript (real simulator output)
```
Initial position:
 6 | . p p p p p .
 5 | . . . . . . .
 4 | . . . . . . .
 3 | . . . . . . .
 2 | . . . . . . .
 1 | . . . . . . .
 0 | . P P P P P .
     -------------
     a b c d e f g
Action 1: Player 1 plays d0-e1
Action 2: Player 2 plays d6-c5
Action 3: Player 2 plays c5-d4
Action 4: Player 1 plays e1-d2
 6 | . p p . p p .
 5 | . . . . . . .
 4 | . . . p . . .
 3 | . . . . . . .
 2 | . . . P . . .
 1 | . . . . . . .
 0 | . P P . P P .
     -------------
     a b c d e f g
Action 5: Player 1 plays b0-c1
Action 6: Player 2 plays d4-e3
Action 7: Player 2 plays e3xd2
Action 8: Player 1 plays c1xd2
 6 | . p p . p p .
 5 | . . . . . . .
 4 | . . . . . . .
 3 | . . . . . . .
 2 | . . . P . . .
 1 | . . . . . . .
 0 | . . P . P P .
     -------------
     a b c d e f g
Action 9: Player 1 plays d2-d3
Action 10: Player 2 plays c6-d6
Action 11: Player 2 plays d6-c6
Action 12: Player 1 plays d3-c4
 6 | . p p . p p .
 5 | . . . . . . .
 4 | . . P . . . .
 3 | . . . . . . .
 2 | . . . . . . .
 1 | . . . . . . .
 0 | . . P . P P .
     -------------
     a b c d e f g
Action 13: Player 1 plays c0-c1
Action 14: Player 2 plays e6-e5
... (3 more actions)
Final position:
 6 | . p . P . p .
 5 | . . . . p . .
 4 | . . . . . . .
 3 | . . . . . . .
 2 | . . . . . . .
 1 | . . P . . . .
 0 | . . . . P P .
     -------------
     a b c d e f g
Result after 8 turns: Player 1 reached the far row
```

## Rules Reference: Fluxion
_Generated automatically from the RuleSet executed by the simulator._

### Components
- A board of 7 rows x 7 columns. Columns are labelled a-g, rows 0-6. Row 0 is Player 1's home row (drawn at the bottom); Player 2's home row is the top row.
- Piece type **pawn** (symbol P for Player 1, p for Player 2).

### Setup
Player 1 starts with 5 pieces and Player 2 with 5 pieces, placed as shown:
```
 6 | . p p p p p .
 5 | . . . . . . .
 4 | . . . . . . .
 3 | . . . . . . .
 2 | . . . . . . .
 1 | . . . . . . .
 0 | . P P P P P .
     -------------
     a b c d e f g
```
Player 1 moves first.

### Turn sequence
Players alternate turns. Each turn consists of 2 action(s); exception: Player 1's very first turn has 1 action(s). If a player has no legal action left during a turn, the turn ends early.
An action is: move one of your pieces on the board.

### Movement and capture
'Forward' means towards the opponent's home row (up for Player 1, down for Player 2).
- **pawn**:
  - steps one cell in any of the 8 directions onto an empty cell; captures by moving the same way onto a cell occupied by an enemy piece, removing it.

### Winning
- You win immediately when a pawn reaches the opponent's home row.
- You win immediately when your opponent has no pieces left on the board.
Win conditions are checked after each of your actions.

### End of the game, draws and scoring
- If a player has no legal action at the start of their turn, that player loses.
- The game ends after 100 turns in total (both players' turns counted); then the game is a draw.

## Evaluation summary (from simulation)
- Selected version: iteration 3 (rejected_fun), composite score 47.6
- Player 1 share of decisive games (greedy self-play): 46.0%; draw rate 0.0%; average length 13.2 turns
- Fun Score: 47.6 / 100 (weakest aspect: meaningful_choices)
- Metrics: uncertainty 1.00, lead_changes 0.13, comebacks 0.28, meaningful_choices 0.02, skill_depth 0.40, length 1.00
- Limitations: all figures come from simulated agents (random, greedy and MCTS players). The Fun Score is a set of measurable proxies for interesting play, not a measurement of human enjoyment.