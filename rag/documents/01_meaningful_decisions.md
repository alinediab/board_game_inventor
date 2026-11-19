---
title: Meaningful and interesting decisions
audience: designer, fun
topics: decision-making, strategic depth, meaningful choices
sources: Sid Meier, "Interesting Decisions", GDC 2012 talk; K. Salen & E. Zimmerman, Rules of Play: Game Design Fundamentals, MIT Press, 2003; J. Schell, The Art of Game Design: A Book of Lenses, 2008
---
# Meaningful and interesting decisions

A widely quoted view of game design, attributed to Sid Meier, is that a game is "a series of interesting decisions". A decision is interesting when the player has several plausible options, the options lead to noticeably different futures, and the best option is not obvious. Decisions fail to be interesting in three typical ways: the choice is forced (only one legal or sensible move), the choice is trivial (one option is clearly dominant), or the choice is irrelevant (every option leads to the same result, as in pure luck games).

Salen and Zimmerman describe *meaningful play* as arising when the relationship between an action and its outcome is both discernable (the player can perceive what the action did) and integrated (the action affects the rest of the game, not only the current moment). In an abstract board game this means a move should change the board in a way that matters several turns later: it creates a threat, blocks one, gains material, gains tempo or gives up position.

Schell's book offers a "lens" for meaningful choices: ask whether players face choices with real trade-offs, and whether there are dominant strategies that make the other options pointless.

## Practical implications for rule design
- Give pieces more than one way to act (for example a quiet move and a capturing move) so that every turn involves a trade-off.
- Avoid rules that create long forced sequences; forced captures, for example, reduce choice whenever they apply.
- Win conditions that can be pursued in more than one way (e.g. reach the far row OR capture a number of pieces) create strategic tension between offence and defence.
- Board size affects choice: very small boards make most options equivalent or quickly exhausted; very large boards dilute the impact of each move.
- In a simulation-based evaluation, a "meaningful" decision can be approximated as one where a search player estimates a clearly better outcome for its best action than for a typical alternative.
