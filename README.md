# The Board Game Inventor
### A self-playing, self-evaluating multi-agent system (COE548 Final Project)

**Team:** Aline Diab, Karim Nehme, Lana Al Fliti · Lebanese American University · Repository: https://github.com/alinediab/board_game_inventor

Five specialised LLM agents, coordinated by a **LangGraph** workflow, invent a two-player board game, check its rules, play thousands of simulated games, measure fairness and gameplay characteristics, and revise the rules until the game meets the evaluation criteria (or the iteration budget runs out). The final game gets a complete rulebook.

```
Designer -> Rules Lawyer -[valid]-> Simulator -> Balance Analyst -[balanced]-> Fun Critic -[fun >= 70]-> Finalize -> Rulebook Writer
   ^             |                                     |                             |
   +--[invalid]--+-------------------[unbalanced]------+------------[fun < 70]-------+
```

![LangGraph architecture](docs/langgraph_architecture_compact.png)

Blue boxes are LLM agents, gray boxes are Python nodes, dashed arrows are conditional edges. The full diagram with every edge, [`docs/langgraph_architecture.png`](docs/langgraph_architecture.png), is generated from the compiled graph (`python -m graph.diagram`); the compact version above is drawn by `docs/make_architecture_compact.py`.

### Results at a glance
- **Self-improvement experiment** (Google Gemini `gemini-3.1-flash-lite`, free tier, 5 iterations, standard profile): 74 LLM calls, 8,160 simulated games, no handled errors. The agents invented **Fluxion**, a capture-and-race game on a 7x7 board.
- **Fairness held** in every valid version (Player 1 won 46-49% of decisive games). The Rules Lawyer rejected one invalid design (iteration 2) before simulation.
- **Fun Score improved from 41.2 to 47.6** (iteration 3), then one change made games collapse to 3-5 turns and the score dropped to 31.8. Finalize kept the best version (iteration 3), not the last one.
- **The target of 70 was not reached.** We report this as is: only one of our six reference games (Breakthrough Mini, 70.4) reaches it either.
- **112 automated tests pass**, including independent tests of the game engine.

Full results: [`results/improvement/game-d697f1d2/`](results/improvement/game-d697f1d2/) (history, final rules, rulebook, message log, checkpoints, plots).

---

## 1. Key engineering decisions

1. **The simulator is independent of the LLM.** LLMs design and revise rules. Python executes every game (`game_engine/`), so thousands of games cost nothing, run in seconds and are reproducible with fixed seeds. No LLM call happens inside a simulation.
2. **Scores are measured, never generated.** Win rates, the six fun metrics and the Fun Score are computed by Python from recorded simulations. Agents interpret the numbers but cannot change them: graph nodes overwrite any number an LLM reports with the computed value, and routing uses only the computed values. If the system needs several iterations, or never reaches the target, the results say so.
3. **A controlled mechanics library.** The Designer must output a Pydantic `RuleSet` built from a fixed set of supported building blocks: 8 direction sets, step / slide / leap movement, 3 capture modes, 4 placement constraints, promotion, 4 win conditions, 3 end-of-game outcomes, plus balance knobs (pie rule, komi, Connect6-style first turn, extra reserve). The validator rejects anything outside it. The same engine runs tic-tac-toe, Connect Four, Breakthrough, a checkers variant and every generated game.

## 2. What each component does

| Component | Kind | Tools / inputs | Output |
|---|---|---|---|
| **Game Designer** | LLM agent | `search_design_knowledge` (RAG), `list_supported_mechanics` | `DesignerOutput` (contains a `RuleSet`), structured output |
| **Rules Lawyer** | LLM agent | `validate_current_ruleset` (custom validator + engine smoke test), `get_executable_rules_summary` | `RulesValidationReport`, structured output |
| **Game Simulator** | Python node | `run_game_simulation` (custom tool) | `SimulationResults`: 5 matchups, about 2-7k games |
| **Balance Analyst** | LLM agent | `get_balance_statistics` (custom), `run_custom_matchup` (custom), `search_balance_knowledge` (RAG) | `BalanceReport`, structured output |
| **Fun Critic** | LLM agent | `compute_fun_metrics` (custom), `search_engagement_knowledge` (RAG) | `FunReport`, structured output |
| **Finalize** | Python node | history | best valid version |
| **Rulebook Writer** | LLM agent | `get_rules_reference`, `get_example_game` (real simulated game), `search_rulebook_guidance` (RAG) | `Rulebook`, structured output, plus an auto-generated rules reference |

Each agent's toolset is different.

### Simulation suite (per iteration)
| Matchup | Purpose |
|---|---|
| `random_selfplay` | first-move advantage under no-skill play (many games) |
| `greedy_selfplay` | **primary fairness signal**: the same weak strategic player in both seats |
| `greedy_vs_random` | does a little skill beat none? |
| `mcts_vs_greedy` | search vs a hand-written heuristic |
| `mcts_ladder` | MCTS with 4x budget vs 1x budget, same algorithm (skill depth) |
| `mcts_selfplay` | strong play with recorded win estimates and decision gaps (fun metrics) |

Players: **Random**; **Greedy** (immediate win, else best 1-ply heuristic, 10% exploration); **MCTS**, which is UCT plus decisive/anti-decisive move filtering (Teytaud & Teytaud 2010) plus implicit minimax backups (Lanctot et al. 2014). Every matchup alternates who moves first, and every game has its own seed. Results are identical with or without parallel worker processes.

### Fairness criteria (`evaluation/balance_metrics.py`)
- Balanced if Player 1 wins **45-55% of decisive games** in greedy self-play (and the raw P1 win rate is at most 55%), and the draw rate is at most 50%.
- The P1 share of *decisive* games is used because a raw win rate can hide a strong first-player advantage behind many draws.
- 95% Wilson intervals are reported, and MCTS self-play is a secondary warning signal.
- **Limitation:** 50% between simulated agents is evidence, not proof, of fairness. Connect Four looks balanced to our agents, yet it is a proven first-player win under perfect play.

### Fun Score (`evaluation/fun_metrics.py`)
`Fun = 100 x (0.25 Uncertainty + 0.15 Lead changes + 0.15 Comebacks + 0.20 Meaningful choices + 0.15 Skill depth + 0.10 Length)`. The weights are configurable and normalised to sum to 1.

| Metric | Measured as (normalised to [0,1]) |
|---|---|
| Uncertainty | the point (fraction of the game) after which the eventual winner's smoothed MCTS estimate stays at or above 0.80 |
| Lead changes | switches between "P1 clearly ahead" (>0.60) and "P2 clearly ahead" (<0.40). Peaked scoring: 2-3 per game = 1, 7 or more = 0 (chaos is not drama) |
| Comebacks | share of decisive games whose winner was at or below 0.35 at some point, relative to a 30% target |
| Meaningful choices | share of decisions whose best-vs-median value gap is at least 0.10 **and** more than 2 standard errors, relative to a 30% target |
| Skill depth | 0.6 x ladder score + 0.4 x greedy-vs-random score. Each component counts only if the advantage is statistically significant |
| Length | 1 inside 12-60 turns, with linear decay outside |

Safeguards:
- An **agency guard** scales uncertainty, lead changes and comebacks by how much skill matters, so luck is not rewarded as drama.
- Metrics with too few samples are flagged **unreliable** and earn 0.
- Short games are excluded from trace metrics.

**These are proxies for interesting play, not a measurement of human enjoyment.** MCTS estimates are search statistics, not calibrated probabilities.

## 3. Installation

```bash
git clone https://github.com/alinediab/board_game_inventor.git && cd board_game_inventor
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
```
Requires Python 3.10 or newer (tested on 3.10 and 3.13).

**API key.** We used **Google Gemini on the free tier**. Create a free key at https://aistudio.google.com/apikey and put these lines in `.env`:
```
LLM_PROVIDER=google
GOOGLE_API_KEY=your-key-here
LLM_MODEL=gemini-3.1-flash-lite
EMBEDDING_PROVIDER=google
EMBEDDING_MODEL=models/gemini-embedding-001
```
OpenAI also works (`LLM_PROVIDER=openai` and `OPENAI_API_KEY`). Each person running the project uses their own key in their own `.env`. Never commit `.env` or share a key: `.env` is already in `.gitignore`.

Graphviz (`dot`) is optional and only needed to re-render the PNG diagram.

### Build the vector database (RAG)
```bash
python -m rag.ingest                                         # embeds rag/documents/*.md into ./vector_db (Chroma)
python -m rag.ingest --query "reduce first player advantage" --role balance   # optional retrieval check
```
This step is reproducible: the 13 attributed documents in `rag/documents/` are split into chunks, embedded with the configured embedding model (`gemini-embedding-001` in our runs; OpenAI `text-embedding-3-small` is also supported) and stored in a persisted Chroma collection using cosine distance. Re-running the script rebuilds it from scratch.

## 4. Running

```bash
# Full multi-agent run (CLI). Prints every message, tool call, tool result and partial state update.
python main.py --iterations 5 --profile standard

# Same, then continue the SAME thread from its MemorySaver checkpoint with a follow-up request
python main.py --iterations 4 --follow-up "make games shorter but keep them balanced"
python main.py --interactive          # keeps asking for follow-ups on the same thread

# Streamlit interface
streamlit run app.py

# No API key? Pipeline check with a scripted test model (clearly labelled; NOT LLM results)
python main.py --dry-run --iterations 3 --profile quick
```
Each run saves its outputs to `outputs/<thread_id>/`: `history.json`, `final_ruleset.json`, `rulebook.md`, `message_log.jsonl`, `checkpoints.json`, `run_summary.json` and `plots/`.

**Simulation profiles** (`config.py`): `quick` (about 900 games per iteration, for a live demo), `standard` (about 2,000), `thorough` (about 5,000).

### Experiments
```bash
python -m evaluation.experiments benchmarks  --profile thorough   # metric validation (no LLM)
python -m evaluation.experiments sensitivity --profile thorough   # effect of single rule changes (no LLM)
python -m evaluation.experiments improvement --iterations 5       # the self-improvement experiment (needs a key)
python -m graph.diagram                                           # regenerate the architecture diagram
```
### Interactive game development workflow (Streamlit)

The Streamlit interface extends the automated design workflow with human playtesting and explainable AI. The existing LangGraph pipeline, deterministic engine and evaluation criteria remain the foundation of the application.

<img width="1920" height="833" alt="image" src="https://github.com/user-attachments/assets/e40401c6-0042-48c7-89b7-4c5a98e8a292" />

#### The Studio and Agent Discussion Room

- Configure the design brief, iteration budget, minimum Fun Score, simulation profile and random seed, then start game generation.
- Follow the Designer, Rules Lawyer, Simulator, Balance Analyst, Fun Critic and Rulebook Writer through the Agent Discussion Room. The interface presents their proposals, validation findings, simulation statistics, recommendations and tool results.
- Inspect the final ruleset, simulation results, iteration history, version comparisons and rulebook. The Messages & Tool Calls and State & Checkpoints views expose the underlying execution rather than only the final answer.
- Use the execution status and evaluation results to distinguish a game that meets the acceptance criteria from a valid experimental design selected when the iteration budget is exhausted.

#### The Playground — human vs. AI

The generated ruleset defines the interactive board. Human gameplay reuses the same Python engine and algorithmic opponents used in automated evaluation, rather than a separate hardcoded implementation of a particular board game.

The available player strategies are Random, Greedy, standard MCTS and strong MCTS (with a larger search budget). Legal actions, turn progression, captures and terminal conditions are determined by the engine. This is particularly important for generated rulesets that permit multiple actions per turn. The user can play a match and rematch the opponent without invoking an LLM for every move.

#### Behind the Victory — explainable AI

The post-match analysis exposes recorded AI decisions and allows the user to inspect earlier board positions. For MCTS decisions, two complementary spatial visualisations are available:

| Heatmap | Interpretation |
|---|---|
| Search effort | Search visits associated with candidate actions or their destinations. |
| Estimated move value | Sampled mean rewards associated with explored actions. |

The selected action and action-level statistics help explain the actual decision mechanism, including visit-based selection and tactical decisions where applicable. These are search statistics, not calibrated win probabilities or hidden LLM reasoning. The analysis makes the same search algorithm useful for automated evaluation, interactive gameplay and decision inspection.

#### Hack My Game — human-in-the-loop refinement

Human playtesting provides an additional source of feedback beyond computational fairness and fun metrics. Through Hack My Game, a player can report an unfair mechanic, repetitive strategy, dominant opening or another gameplay issue. The complaint and available match evidence can inform a follow-up revision of the generated rules.

The existing LangGraph thread and checkpoint mechanism support continuation from the previous design context. The agents can use the feedback, available simulation evidence and retrieved design knowledge to propose a revision, which is subject to the original deterministic validation and evaluation criteria. A complaint is a hypothesis to investigate, not proof of an exploit; a new version is not necessarily an improvement.

The resulting workflow connects generation, automated evaluation, human gameplay, AI decision analysis and iterative refinement. Human feedback complements rather than replaces the computational Fun Score.

#### Inspecting LangChain messages during execution

The runtime message inspector and Messages & Tool Calls view are used to examine the actual execution trace:

| Message type | Role in the workflow |
|---|---|
| `SystemMessage` | Role-specific instructions and constraints passed to an agent. |
| `HumanMessage` | Design brief or task-specific input, including follow-up feedback. |
| `AIMessage` (response) | Model response, including the raw response associated with structured output. |
| `AIMessage` (tool request) | Model request to invoke a tool, with its name, arguments and call ID. |
| `ToolMessage` | Tool result associated with the corresponding tool-call ID. |

The terminal trace and stored message log provide evidence of message handling and tool interactions; parsed Pydantic outputs are distinct from the raw model messages. Dry-run traces must be interpreted as scripted execution, not real LLM generation.
### Tests
```bash
pytest -q
```
127 tests (`127 passed`):
- the game engine, tested independently: RuleSet validation, move generation, execution, wins, draws, termination fuzzing over random RuleSets, and a known random tic-tac-toe statistic;
- balance and fun metrics, including the benchmark ordering coin flip < tic-tac-toe < Connect Four;
- RAG plumbing;
- the agent runner: message types, retries, structured-output failures;
- routing, the iteration safeguard, recovery from LLM failures, checkpointing and thread continuity, and the Streamlit app.

The tests use a scripted model and deterministic fake embeddings, so they need no API key. Every tool and simulation in them executes for real.

## 5. COE548 requirements: where to find them

| Requirement | Implementation |
|---|---|
| At least 3 distinct LLM agents | 5 agents in `agents/` (Designer, Rules Lawyer, Balance Analyst, Fun Critic, Rulebook Writer) |
| Functional LangGraph with multiple nodes and edges | `graph/workflow.py`: 7 nodes, 17 edges |
| Conditional routing | `graph/routing.py`: 6 routing functions, 15 conditional edges |
| Shared state coordination | `graph/state.py` `GameDesignState`: agents communicate only through the state |
| At least 3 tools, including vectorized RAG | 13 LangChain tools in `tools/`: 4 role-filtered Chroma RAG tools + 9 custom tools |
| Custom tools | validation, simulation, custom matchup, balance statistics, fun metrics, rules reference, example game |
| Different toolsets for at least 2 agents | each agent has its own set (table above, asserted in `tests/test_workflow.py`) |
| Pydantic BaseModel state | `GameDesignState(BaseModel)` with str, int, float, bool, list, dict, nested models, Optional fields |
| Partial state updates and reducers | nodes return dicts of changed keys; `operator.add` / `add_messages` reducers. The CLI prints the keys of every update |
| MemorySaver checkpointing | `build_graph(... MemorySaver())` with thread IDs; `checkpoint_summary`, `follow_up_input` (continuity), `get_state_history` |
| Structured Output Mode | `with_structured_output(Schema, method="function_calling", include_raw=True)` in `agents/base.py`, with retry on validation errors |
| HumanMessage / AIMessage / ToolMessage / SystemMessage inspection | `utils/message_inspector.py`, printed live during execution and stored in `state.message_log` |
| Tool-call inspection | names, arguments, ids and results are printed; AI tool requests, regular AI replies and structured outputs are distinguished |
| Prompting and conversation management | role-specific system prompts; each agent receives a condensed, task-specific context (history table plus latest feedback) instead of the full multi-agent transcript |
| Error handling and safeguards | LLM retries, deterministic fallback reports, the iteration limit, the consecutive-failure limit, the recursion limit, engine termination guarantees, and the rule that invalid games never reach simulation |
| Reproducible repository | pinned requirements, `.env.example`, ingestion script, fixed seeds, `--dry-run`, tests |

## 6. Project structure
```
agents/        designer.py rules_lawyer.py simulator_node.py balance_analyst.py fun_critic.py rulebook_writer.py
               base.py (2-phase agent runner) schemas.py (structured-output schemas) common.py
game_engine/   ruleset.py board.py move_generator.py win_conditions.py engine.py players.py mcts.py
               simulator.py validator.py describe.py examples.py
tools/         rag_tool.py validation_tool.py simulation_tool.py balance_tool.py fun_metrics_tool.py
               design_tools.py rulebook_tools.py context.py
graph/         state.py routing.py workflow.py runner.py diagram.py
rag/           ingest.py retriever.py documents/ (13 attributed knowledge documents)
evaluation/    balance_metrics.py fun_metrics.py scoring.py benchmarks.py experiments.py visualization.py
utils/         llm.py (provider factory) message_inspector.py scripted_model.py (tests / dry-run only)
tests/         test_engine.py test_metrics.py test_workflow.py test_app.py
results/       benchmark and sensitivity results + improvement/game-d697f1d2/ (the 5-iteration Gemini run)
docs/          architecture diagrams, report draft, demo script, sample (dry-run) output
main.py  app.py  config.py  requirements.txt  .env.example
```

## 7. API usage and cost
- We used Google Gemini on the **free tier**, so our runs cost nothing. Our 5-iteration experiment made 74 chat-model calls (recorded as `llm_calls` in `run_summary.json`); building the RAG database makes about 40 embedding calls. The free tier allows 15 requests per minute, so a 5-iteration run takes several minutes.
- With OpenAI (paid), a run of the same size costs a few cents with a small model.
- No LLM is called during simulation, validation or metric computation.

## 8. Limitations
- The supported mechanics are intentionally limited: two players, rectangular boards, no hidden information, no dice, single jumps only (no multi-jump chains).
- The agents are not experts. Balance and depth judgements are only as strong as the random, greedy and MCTS players. With a 150-iteration search, MCTS underestimates deep tactics (e.g. in Breakthrough), which can inflate "uncertainty".
- The Fun Score is a weighted set of proxies whose targets were calibrated on a handful of reference games. It has not been validated against human preferences.
- Benchmark fairness numbers come from one seed per configuration (with confidence intervals). Run with several seeds for stronger claims.
- Gemini 3+ models require "thought signatures" in tool-calling histories, which langchain-google-genai 2.1.x (the last version compatible with LangChain 0.3) does not keep. `utils/gemini_compat.py` patches this. Free Gemini keys may also hit "high demand" (503) on the newest models; `gemini-3.1-flash-lite` worked reliably in our tests. The free tier also allows only 15 requests per minute per model, so all agents share a client-side rate limiter (12/min by default for Gemini, `LLM_REQUESTS_PER_MINUTE`), and rate-limit errors are retried after the delay the provider suggests.
- The `--dry-run` mode and the test-suite use a scripted model. Its outputs show the pipeline works, not that it designs good games.

## 9. Acknowledgements and sources
- Course material and examples: COE548/COE549 repository by Dr. Samer Saab Jr. (https://github.com/samer-saabjr/COE549). Patterns adapted: `ChatOpenAI`/`OpenAIEmbeddings` setup, Chroma vector store, `create_react_agent`, message printing.
- Libraries: LangChain, LangGraph, Pydantic, Chroma, Streamlit, Matplotlib, pandas, pytest.
- Algorithms: UCT (Kocsis & Szepesvari, 2006); MCTS survey (Browne et al., 2012); decisive moves (Teytaud & Teytaud, 2010); implicit minimax backups (Lanctot et al., 2014); Wilson score interval.
- Game-design ideas (summarised in our own words in `rag/documents/`, each file lists its sources): Browne (2008) and Browne & Maire (2010) on automated game evaluation; Salen & Zimmerman (2003); Schell (2008); Koster (2004); Elias, Garfield & Gutschera (2012); Lantz et al. (2017); Jaffe et al. (2012); Allis (1994); Wu & Huang (2006); Troyka's Breakthrough (2000).
- Code: no third-party code was copied beyond the course patterns listed above.
