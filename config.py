import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "memory.db"

# Embedding API
EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "http://localhost:8080/v1/embeddings")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-0.6b")
EMBEDDING_DIM = 1024

# Reranker: any Jina/Cohere-style /rerank endpoint (OpenRouter by default); empty key turns reranking off
RERANK_API_URL = os.getenv("RERANK_API_URL", "https://openrouter.ai/api/v1/rerank")
RERANK_API_KEY = os.getenv("RERANK_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen/qwen3-reranker-8b")
# Share RRF keeps in the final order: relevance + weight * (rrf / top rrf). At 0.05 the whole
# RRF spread (incl. acted boost + verified bonus) can flip a relevance gap of at most 0.05, so
# clear cross-encoder margins still win and the RRF bonuses break near-ties instead of evaporating.
RERANK_RRF_WEIGHT = float(os.getenv("RERANK_RRF_WEIGHT", "0.05"))

# Standing answers (standing.py): an OpenAI-compatible chat endpoint; empty key turns them off
SYNTH_API_URL = os.getenv("SYNTH_API_URL", "https://openrouter.ai/api/v1/chat/completions")
SYNTH_API_KEY = os.getenv("SYNTH_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")
SYNTH_MODEL = os.getenv("SYNTH_MODEL", "anthropic/claude-haiku-5.5")
# OpenRouter routing that only uses zero-data-retention endpoints and fails instead of falling back
OPENROUTER_ZDR = {"provider": {"zdr": True, "data_collection": "deny", "require_parameters": True}}

# Server Bindings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8420"))

# Authorized agent bearer tokens -> agent identity
# You can customize these tokens or add more agents
import json
# token -> agent identity; file is mode 600 and must exist or the server will not start
TOKENS = json.loads((BASE_DIR / "tokens.json").read_text())
