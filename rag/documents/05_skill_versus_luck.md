---
title: Skill, luck and strategic depth
audience: fun, balance, designer
topics: skill depth, luck, strategic depth, skill chains, agent-based evaluation
sources: G. S. Elias, R. Garfield & K. R. Gutschera, Characteristics of Games, MIT Press, 2012; F. Lantz, A. Isaksen, A. Jaffe, A. Nealen & J. Togelius, "Depth in Strategic Games", AAAI Workshop on What's Next for AI in Games, 2017; J. Schell, The Art of Game Design (lens of skill vs. chance), 2008
---
# Skill, luck and strategic depth

Games sit on a spectrum from pure luck (the outcome does not depend on decisions) to pure skill. Elias, Garfield and Gutschera argue that most good games mix the two deliberately, and that the amount of luck should suit the audience and the game length. Purely deterministic abstract games, like those generated in this project, have no random elements, so their "luck" comes only from players' mistakes.

## Depth as a ladder of skill
Lantz and colleagues describe strategic depth through the idea of a *skill chain*: in a deep game there is a long sequence of increasingly skilled players, each of whom reliably beats the previous one. In a shallow game, a modest amount of skill is enough to play near-perfectly and further improvement stops paying off (tic-tac-toe is the standard example: once both players know the basic patterns every game is a draw).

A practical way to measure this with software agents is to compare agents of increasing strength under identical conditions, for example a search algorithm with a small budget against the same algorithm with a larger budget, and a simple heuristic player against a random player. If the stronger agent does not win clearly, either the game lacks depth or its outcome is dominated by something else (such as the first-move advantage).

## Design implications
- If doubling the thinking time does not improve results, look for rules that make decisions irrelevant: forced moves, too few options, or a win condition that is decided almost immediately.
- If a simple heuristic beats deep search, the game may be dominated by one obvious plan (for example rushing a single piece forward).
- Depth usually grows with the number of interacting concerns a player must balance: offence versus defence, material versus position, short-term versus long-term goals.
