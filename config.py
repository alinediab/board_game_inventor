"""
Central configuration. Values can be overridden with environment variables
(see .env.example) or from the CLI / Streamlit interface.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from evaluation.balance_metrics import BalanceThresholds
from evaluation.fun_metrics import FunConfig
from game_engine.simulator import SimulationConfig

load_dotenv()

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("BGI_OUTPUT_DIR", ROOT / "outputs"))
RAG_DOCS_DIR = ROOT / "rag" / "documents"
VECTOR_DB_DIR = Path(os.getenv("BGI_VECTOR_DB_DIR", ROOT / "vector_db"))
VECTOR_COLLECTION = "game_design_knowledge"

# ------------------------------------------------------------------ LLM
# provider: "openai" (course default) or "google" (Gemini)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5.6-luna" if LLM_PROVIDER == "openai" else "gemini-3.1-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))   # designer creativity; analysts use 0
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", LLM_PROVIDER).lower()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "text-embedding-3-small" if EMBEDDING_PROVIDER == "openai" else "models/gemini-embedding-001")
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))       # retries per agent call on errors / invalid output
LLM_RATE_LIMIT_WAIT_S = float(os.getenv("LLM_RATE_LIMIT_WAIT_S", "20"))  # base wait after a rate-limit / busy error
# Client-side pacing of chat-model requests (0 = unlimited). Gemini's free tier allows 15 requests/minute
# per model, so the default for Google stays safely below that.
LLM_REQUESTS_PER_MINUTE = float(os.getenv("LLM_REQUESTS_PER_MINUTE", "12" if LLM_PROVIDER == "google" else "0"))
LLM_TIMEOUT_S = int(os.getenv("LLM_TIMEOUT_S", "180"))
GOOGLE_TRANSPORT = os.getenv("GOOGLE_TRANSPORT", "rest")      # "rest" or "grpc" (Gemini only)

# ------------------------------------------------------------ workflow
MAX_ITERATIONS = int(os.getenv("BGI_MAX_ITERATIONS", "5"))
MIN_FUN_SCORE = float(os.getenv("BGI_MIN_FUN_SCORE", "70"))
MAX_CONSECUTIVE_FAILURES = 2      # designer failures in a row before the graph finalises early
RAG_TOP_K = 4

# ---------------------------------------------------------- simulation
_cpus = max(1, (os.cpu_count() or 1))
DEFAULT_WORKERS = int(os.getenv("BGI_WORKERS", str(min(4, _cpus))))

SIMULATION_PROFILES: dict[str, SimulationConfig] = {
    # fast enough for tests and a live demo (~5-15 s per iteration on a laptop)
    "quick": SimulationConfig(random_games=600, greedy_games=200, greedy_vs_random_games=60,
                              mcts_vs_greedy_games=8, mcts_ladder_games=10, mcts_selfplay_games=8,
                              mcts_iterations=100),
    # default: thousands of games per evaluation (~15-60 s per iteration)
    "standard": SimulationConfig(random_games=1500, greedy_games=400, greedy_vs_random_games=100,
                                 mcts_vs_greedy_games=12, mcts_ladder_games=16, mcts_selfplay_games=12,
                                 mcts_iterations=150),
    # for the final report experiments
    "thorough": SimulationConfig(random_games=4000, greedy_games=1000, greedy_vs_random_games=200,
                                 mcts_vs_greedy_games=24, mcts_ladder_games=32, mcts_selfplay_games=24,
                                 mcts_iterations=200),
}
DEFAULT_PROFILE = os.getenv("BGI_SIM_PROFILE", "standard")


def simulation_config(profile: str | None = None, seed: int | None = None, workers: int | None = None) -> SimulationConfig:
    cfg = SIMULATION_PROFILES[profile or DEFAULT_PROFILE].model_copy()
    cfg.workers = DEFAULT_WORKERS if workers is None else workers
    if seed is not None:
        cfg.seed = seed
    return cfg


BALANCE_THRESHOLDS = BalanceThresholds()
FUN_CONFIG = FunConfig()
