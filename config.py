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

# Reranker (OpenRouter /rerank); empty key turns reranking off
RERANK_API_URL = os.getenv("RERANK_API_URL", "https://openrouter.ai/api/v1/rerank")
RERANK_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen/qwen3-reranker-8b")

# Auto-capture fact extraction (OpenRouter chat completions); empty key turns /propose off
EXTRACT_API_URL = os.getenv("EXTRACT_API_URL", "https://openrouter.ai/api/v1/chat/completions")
EXTRACT_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "google/gemini-2.5-flash-lite")

# Server Bindings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8420"))

# Authorized agent bearer tokens -> agent identity
# You can customize these tokens or add more agents
import json
# token -> agent identity; file is mode 600 and must exist or the server will not start
TOKENS = json.loads((BASE_DIR / "tokens.json").read_text())
