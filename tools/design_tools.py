"""Designer-only tool: the catalogue of mechanics the simulator supports."""
from __future__ import annotations

import json

from langchain_core.tools import StructuredTool

from game_engine.ruleset import MECHANICS_CATALOGUE


def make_mechanics_tool() -> StructuredTool:
    def list_supported_mechanics() -> str:
        """List every mechanic the game engine can execute (directions, capture modes, placement constraints,
        win conditions, balance knobs) and the supported limits. Only these may be used in a RuleSet."""
        return json.dumps(MECHANICS_CATALOGUE, indent=1)

    return StructuredTool.from_function(func=list_supported_mechanics, name="list_supported_mechanics",
                                        description=list_supported_mechanics.__doc__)
