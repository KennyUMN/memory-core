# memory-core

Shared long-term memory for AI coding agents. One server stores facts, decisions, and runbooks, and every agent (Claude Code, Codex, Antigravity) reads and writes the same memory over MCP or a REST API.

I run it on a home server and use it daily across agents, so a fact one agent learns (a port, a deploy step, a design decision) is there for the next one.

## Features

- **MCP server** at `/mcp` with ten tools: `memory_profile`, `memory_recall`, `memory_remember`, `memory_forget`, `memory_verify` (confirm a fact still holds, or retire it), `memory_timeline`, `memory_search_docs`, `memory_delta` (what was added or retired since a time), `memory_inbox` (list, approve, or reject auto-captured facts from the chat, after the user confirms), and `memory_context_pack` (profile, top memories, recent episodes, up to three facts unchecked for 30+ days under `to_verify`, and the scope's pending `inbox`, in one call for session start).
- **Scope hints**: when `recall` or `context_pack` targets a scope that holds no memories of its own, the reply carries `scope_hint` naming look-alike scopes (`project:bandar` → `project:bandar-tracker`), since such a recall otherwise falls back to global without saying so.
- **Provenance and freshness**: `remember` takes a `source`; `recall` returns each fact's `age_days`, the scope's `newest_in_scope`, and with `include_superseded` the replaced facts and why they were retired.
- **Skill sources**: GitHub repos of `SKILL.md` files are cloned and indexed as `kind=skill` memories in the `skills-archive` scope, with one-click updates on the dashboard.
- **REST API** under `/api/v1/*` (remember, recall, forget, verify, browse, stats, usage, events) for scripts and non-MCP clients.
- **Hybrid retrieval**: SQLite FTS5 (BM25) plus dense embeddings (Qwen3-Embedding-0.6B through any OpenAI-compatible endpoint), fused with Reciprocal Rank Fusion. If the embedding service is down, recall falls back to BM25 instead of failing. Memories with NULL embeddings remain retrievable via BM25.
- **Write hygiene**: near-duplicate detection on `remember` (cosine ≥ 0.90 within a scope, skipped when dedup=True), explicit `supersedes` for replacing old facts (rejected with 409 if the target is missing or already retired), soft-delete with a reason on `forget` (persisted in `retired_reason`), and automatic redaction of API keys, AWS keys, PEM private keys, and tokens before storage.
- **Resilient embeddings**: nullable embeddings allow saving memories when the embedder is unavailable (tracking pending row IDs for backfill via `missing_embeddings` and `set_embedding`).
- **Per-agent auth and usage log**: each agent gets its own bearer token; every recall, remember, and forget is logged with the agent name, so the dashboard shows who uses what.
- **Dashboard** at `/dashboard` for browsing memories, usage, and history, and for reviewing auto-captured facts.
- **Backups**: `backup.py` takes a consistent SQLite snapshot and keeps the newest 14.

## Auto-capture inbox

When a session ends, `hooks/capture_session.py` sends the tail of the conversation to `POST /api/v1/propose`. The server strips secrets from it, asks an LLM (`EXTRACT_MODEL` through OpenRouter, which needs `OPENROUTER_API_KEY`) for up to eight durable facts, drops any that are already stored or already waiting (a reworded repeat of a pending proposal counts at cosine ≥ 0.85, `PENDING_DUPLICATE_THRESHOLD`; a correction of a pending fact can score that high too, so the older wording then stays in the inbox), and queues the rest as proposals. Proposals live in their own table and never show up in recall. You review them in the dashboard's Inbox view, or in chat through `memory_inbox`; only approved facts become memories, and each one records its proposal and session in `source`.

The hook uses only the standard library, scopes facts to `project:<repo folder>` (worktrees map to their main repo), and always exits 0, so a failed capture never breaks the session. Set `MEMORY_CORE_URL` and `MEMORY_CORE_TOKEN` in your shell, then add this to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "SessionEnd": [
      { "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/capture_session.py", "timeout": 15 } ] }
    ]
  }
}
```

## Session-start nudge

`hooks/session_context.py` is the other half of the loop. At session start it asks the server for the repo scope's context pack and pending inbox, then injects a few lines into the session: how many auto-captured facts wait for review, which facts have gone 30+ days without a check (with their ids, for `memory_verify`), and look-alike scopes when the repo's own scope is empty. It prints nothing when nothing needs action, gives up after 3 seconds, and always exits 0. Add it next to the capture hook:

```json
{
  "hooks": {
    "SessionStart": [
      { "matcher": "startup|clear", "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_context.py", "timeout": 10 } ] }
    ]
  }
}
```

## Stack

Python, FastAPI, MCP Python SDK (Streamable HTTP), SQLite with FTS5, httpx.

## Run

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt

cp tokens.example.json tokens.json   # put real random tokens here; never commit it
chmod 600 tokens.json
cp .env.example .env                 # point EMBEDDING_API_URL at your embedding server
set -a; . ./.env; set +a

python server.py                     # serves on :8420
```

Connect an MCP client:

```json
{
  "type": "http",
  "url": "http://<host>:8420/mcp",
  "headers": { "Authorization": "Bearer <token from tokens.json>" }
}
```

## Test

```bash
python test_memory.py
```

The test uses a temporary database and needs a reachable embedding endpoint.
