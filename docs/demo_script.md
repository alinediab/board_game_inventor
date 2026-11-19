# Demonstration script (maximum 4 minutes)

**Before recording**
- `.env` holds a working key and `python -m rag.ingest` has been run.
- Run `pytest -q` once so the test result can be shown.
- Do one full rehearsal of the live run with `--profile quick` so you know its timing. If the live run is slower than the budget, record it once and cut the waiting time (say so in the video).
- Terminal font is large; window split between terminal and browser.

Command for the live run (about 2-3 minutes with the quick profile):
```bash
python main.py --iterations 4 --profile quick --thread demo --follow-up "make games shorter but keep them balanced" --extra-iterations 1
```

| Time | Show on screen | Say (requirement covered) |
|---|---|---|
| 0:00-0:20 | `docs/langgraph_architecture.png` | "Five LLM agents in a LangGraph workflow: Designer, Rules Lawyer, Balance Analyst, Fun Critic, Rulebook Writer, plus a Python simulator node. Dashed edges are conditional: invalid, unbalanced or not-fun games go back to the Designer." (multi-agent graph, conditional routing) |
| 0:20-0:35 | `graph/state.py` (scroll once) | "Shared state is a Pydantic BaseModel with nested models, Optional fields and reducers. The graph is compiled with MemorySaver." (state, checkpointing) |
| 0:35-1:15 | Start the command. Point at the Designer's block: SYSTEM, HUMAN, **AI (tool request)** `search_design_knowledge`, **TOOL (result)** with retrieved chunks, **AI (structured)** `DesignerOutput` | "Each message is printed with its LangChain type. This AIMessage requests a tool. This ToolMessage is the vector-RAG result from Chroma. This is Structured Output Mode: the RuleSet is a Pydantic object the engine runs directly." (message types, tool calls, RAG, SOM) |
| 1:15-1:40 | Rules Lawyer block: `validate_current_ruleset` tool call and result; the line `STATE UPDATE from node 'rules_lawyer': VALID/INVALID` | "The Rules Lawyer runs our custom validator, including a smoke test in the engine. The STATE UPDATE line lists exactly which keys this node changed: partial updates." If invalid: "Here the conditional edge sends it back to the Designer." (custom tool, partial updates, routing) |
| 1:40-2:15 | `[Game Simulator] ... games in X s` line, then the Balance Analyst calling `get_balance_statistics` and Fun Critic calling `compute_fun_metrics` | "Python plays a few thousand games (random, greedy and MCTS players), with no LLM involved. The analysts call different tools: balance statistics and fun metrics are computed in Python, and the agents interpret them." (different toolsets, real computation) |
| 2:15-2:40 | A second `designer (iteration 2)` block: HUMAN message showing the feedback and history table | "The Designer receives the structured feedback and the evaluation history and revises the rules. This is the iteration loop in action." (coordination via state) |
| 2:40-3:05 | RUN SUMMARY table and the CHECKPOINTS table; then the line `CONTINUING thread 'demo' from its checkpoint` | "Every node wrote a checkpoint for thread 'demo'. The follow-up request continues the same thread: the history and best version are restored from MemorySaver and iteration numbering continues." (checkpointing, continuity) |
| 3:05-3:35 | `streamlit run app.py` (already open on a finished run): Iterations tab plots, Compare versions diff, Fun Score tab, Rulebook tab | "The interface shows the iterations, compares versions and shows the Fun Score and the generated rulebook. The rulebook's rules reference is generated from the same RuleSet the simulator executes." (interface, rulebook) |
| 3:35-3:55 | Terminal: `pytest -q` result line | "The engine was tested independently, along with the metrics, routing, the iteration limit, checkpointing and recovery from bad LLM output." (testing) |
| 3:55-4:00 | Fun Score tab caption | "The Fun Score is a set of measured proxies, not a measure of human enjoyment." |

Tips
- If the run ends before an "unbalanced" or "invalid" path appears, show that path from the dry run (`python main.py --dry-run --iterations 3 --profile quick`, whose first design is deliberately invalid) and say clearly that it is the scripted test mode.
- Keep `--profile quick` for the live demo. The report's numbers should come from `standard` or `thorough` runs.
