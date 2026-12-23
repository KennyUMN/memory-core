# memory-core

Shared long-term memory for AI coding agents. One server stores facts, decisions, and runbooks, and every agent (Claude Code, Codex, Antigravity) reads and writes the same memory over MCP or a REST API.

I run it on a home server and use it daily across agents, so a fact one agent learns (a port, a deploy step, a design decision) is there for the next one.

## Features

- **MCP server** at `/mcp` with ten tools: `memory_profile`, `memory_recall`, `memory_remember`, `memory_forget`, `memory_verify` (confirm a fact still holds, or retire it), `memory_timeline`, `memory_search_docs`, `memory_delta` (what was added or retired since a time), `memory_get` (full text by id, for brief lines cut short and marked `[~N tok]`), and `memory_context_pack` (profile, pinned `open_handoffs`, top memories, recent episodes, and up to three facts unchecked for 30+ days under `to_verify`, in one call for session start).
- **Cross-agent handoffs**: save unfinished follow-ups with `kind="handoff"` and retire them with `memory_forget` (or one click on the dashboard) once resolved; `memory_context_pack` pins active handoffs ahead of general facts. A handoff saved with `closes_when` retires itself (see [Self-closing handoffs](#self-closing-handoffs)).
- **One spelling per scope**: every read and write lowercases a prefixed scope and folds it into an existing scope with the same name key, so `project:BandarTracker` and `project:bandartracker` both land in `project:bandar-tracker`. The dashboard lists remaining look-alike scopes (`project:bandar` next to `project:bandar-tracker`) with a Merge button backed by `POST /api/v1/scopes/merge`.
- **Scope hints**: when `recall` or `context_pack` targets a scope that holds no memories of its own, the reply carries `scope_hint` naming look-alike scopes (`project:bandar` → `project:bandar-tracker`), since such a recall otherwise falls back to global without saying so.
- **Provenance and freshness**: `remember` takes a `source`; `recall` returns each fact's `age_days`, the scope's `newest_in_scope`, and with `include_superseded` the replaced facts and why they were retired.
- **Skill sources**: GitHub repos of `SKILL.md` files are cloned and indexed as `kind=skill` memories in the `skills-archive` scope, with one-click updates on the dashboard. Bulk kinds (`skill`, `doc_chunk`) stay out of default `memory_recall` unless `kinds` names them or `scope` is `skills-archive`.
- **REST API** under `/api/v1/*` (remember, recall, context-pack, forget, verify, browse, stats, usage, events) for scripts and non-MCP clients.
- **Hybrid retrieval**: SQLite FTS5 (BM25) plus dense embeddings (Qwen3-Embedding-0.6B through any OpenAI-compatible endpoint), fused with Reciprocal Rank Fusion and reordered by an optional cross-encoder reranker. The final order blends the two (`relevance + RERANK_RRF_WEIGHT × rrf/top_rrf`, default weight 0.05) so the fused score's acted-scope boost and verified trust bonus break near-ties instead of being discarded, while a clear reranker margin still wins; `rerank_score` itself stays the raw cross-encoder score. The reranker talks to any Jina/Cohere-style `/rerank` endpoint: `RERANK_API_URL` (OpenRouter by default), `RERANK_API_KEY` (falls back to `OPENROUTER_API_KEY`), `RERANK_TIMEOUT` (seconds, default 4) and `RERANK_CANDIDATES` (pool size, default 20). If the embedding service is down, recall falls back to BM25 instead of failing. Memories with NULL embeddings remain retrievable via BM25.
- **Write hygiene**: near-duplicate detection on `remember` (cosine ≥ 0.90 within a scope, skipped when dedup=True), write-time `conflict_candidates` (cosine 0.62–0.89 within a scope) so agents catch and retire contradicted facts immediately, explicit `supersedes` for replacing old facts (rejected with 409 if the target is missing or already retired), soft-delete with a reason on `forget` (persisted in `retired_reason`), and automatic redaction of API keys, AWS keys, PEM private keys, and tokens before storage.
- **Resilient embeddings**: nullable embeddings allow saving memories when the embedder is unavailable (tracking pending row IDs for backfill via `missing_embeddings` and `set_embedding`).
- **Per-agent auth and usage log**: each agent gets its own bearer token; every recall, context pack, remember, verify, and forget is logged with the agent name, so the dashboard shows who uses what.
- **Dashboard** at `/dashboard` for browsing memories, usage, and history, replaying which cards each session was given, when, and which it acted on (Log, Sessions; also linked from each card), resolving open handoffs, and retiring outdated or duplicate cards.
- **Backups**: `backup.py` takes a consistent SQLite snapshot and keeps the newest 14.

## Session-start brief

Agents only save facts when they call `memory_remember` themselves. `hooks/session_context.py` delivers those facts automatically at session start: it asks the server for the repo scope's context pack (`include_global=false`), then injects open `handoff` items, the repo's top active memories, the repo's own facts unchecked for 30+ days (`memory_verify`), and look-alike scopes when the repo's own scope is empty. It prints nothing when nothing needs attention, gives up after 3 seconds, and always exits 0. Set `MEMORY_CORE_URL` and `MEMORY_CORE_TOKEN`, then wire it into Claude Code (`~/.claude/settings.json`) or Antigravity (`~/.gemini/config/hooks.json`):

```json
{
  "hooks": {
    "SessionStart": [
      { "matcher": "startup|clear|compact", "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_context.py", "timeout": 10 } ] }
    ]
  }
}
```

For Antigravity (`hooks.json`), the same script auto-detects the `SessionStart` / `PreInvocation` payload and emits `injectSteps`:

```json
{
  "memory-core-brief": {
    "SessionStart": [
      { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_context.py", "timeout": 10 }
    ]
  }
}
```

Wire the same script to `SubagentStart` to brief Claude Code subagents, which start without the parent session's context. They get the standing brief and the repo's newest facts in at most 1,200 characters, without open handoffs or upkeep requests, and the hook retires and verifies nothing:

```json
{ "hooks": { "SubagentStart": [ { "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_context.py", "timeout": 5 } ] } ] } }
```

## Prompt recall

`hooks/prompt_recall.py` runs on Claude Code's `UserPromptSubmit`, so agents get the facts that match a prompt without deciding to call `memory_recall`. It recalls in the repo scope (`include_global=false`, keeping noisy global facts out) and injects at most three facts whose cross-encoder `rerank_score` is at least 0.5, falling back to cosine similarity of 0.5 when the reranker is off or too slow: the hook gives up after 3 s, so the server stops waiting for the reranker 2.5 s into a hook request and answers in fused order. A fact unchecked for 30+ days, or whose file anchor no longer holds in this checkout (badged `[anchor moved: path]`), must clear 0.75 (cosine 0.65). Facts already injected earlier in the session are not repeated, and short prompts (under 20 characters), slash commands, harness payloads, bare URLs, plugin-read instructions, and short confirmations are skipped. A resume prompt ("lanjut", "continue", "where did we leave off", up to three extra words) injects the repo's open handoffs and its five newest memories, plus the usual recall when the prompt is long enough to search. The SessionStart brief records the ids it shows, so neither hook repeats them. A compaction fires SessionStart with source `compact`: the hook clears the session's record, because the summary dropped what was injected, and re-sends only the open handoffs, so prompt recall brings other facts back when a later prompt matches them. Match `compact` in the SessionStart hook as shown above. Requests carry `X-Memory-Source: hook`, so these automatic recalls stay out of the dashboard's weak-query list. Like the brief, it prints nothing when nothing matches and always exits 0.

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/prompt_recall.py", "timeout": 5 } ] }
    ]
  }
}
```

## File recall

`hooks/file_recall.py` runs on Claude Code's `PreToolUse` (`Read|Edit|Write|MultiEdit`), so agents get memories anchored to a file right before opening or editing it. It resolves the target path relative to the repo root and queries `GET /api/v1/anchors` (a sub-10 ms SQLite lookup with no embedding or reranker call), skipping muted facts, files outside the repo, and files or ids already shown in the session. Writing a `project:*` fact, decision, or procedure without explicit `anchors` automatically extracts repo-relative file paths into `source.auto_anchors` (keeping explicit `source.anchors` auto-verification separate); run `python backfill_anchors.py` once on the server to populate existing memories.

```json
{
  "hooks": {
    "PreToolUse": [
      { "matcher": "Read|Edit|Write|MultiEdit", "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/file_recall.py", "timeout": 3 } ] }
    ]
  }
}
```

## Auto-memory mirror

Claude Code keeps its own auto-memory files in `~/.claude/projects/<folder>/memory/*.md` on one machine, where Antigravity and other machines never see them. `hooks/mirror_auto_memory.py` copies each file into memory-core as one fact tagged `auto-memory`, in the repo's scope (`global` for the home folder, `project:<folder>` for a folder under home that is not a git checkout). A changed file supersedes its earlier copy, a deleted file retires it, and a local state file (`~/.config/memory-core/auto-memory-mirror.json`) keeps unchanged files from costing a request. Files that mention passwords, secrets, API keys, private keys, or bearer tokens never leave the machine. Run `python3 hooks/mirror_auto_memory.py --all` once per machine to backfill (add `--dry-run` to preview), then wire it as a `SessionEnd` hook, where it mirrors only the session's own project:

```json
{
  "hooks": {
    "SessionEnd": [
      { "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/mirror_auto_memory.py", "timeout": 15 } ] }
    ]
  }
}
```

## Git baton

`hooks/session_end.py` runs at session end and reads only git, with no LLM involved. When the checkout has uncommitted changes to tracked files or commits that are on no remote, it saves one `kind=handoff` memory in the repo scope, such as "A session on macbook ended on branch feat/x at abc1234 with 2 uncommitted file(s) (server.py, usage.py) and 1 commit(s) on no remote." The baton is tagged `auto-git`, `branch:<name>`, and `checkout:<host>:<hash>`. Each later session end replaces it, and once the branch is clean and pushed, the session-end or session-start hook on the same checkout retires it. A hook never touches batons from another checkout, so a clean clone on a second machine leaves the first machine's baton in place. Untracked files are named in a baton but never cause one. The startup brief labels a baton written on another host ("WIP on laptop: continue it there or coordinate; do not redo it here"), and the dashboard's Git batons list counts how many were closed (branch clean and pushed), replaced, dismissed by hand, or are still open. Wire it next to the brief:

```json
{
  "hooks": {
    "SessionEnd": [
      { "hooks": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_end.py", "timeout": 15 } ] }
    ]
  }
}
```

## Self-closing handoffs

An agent can save a handoff with `closes_when`, up to three conditions that together mean the work is done:

| Condition | Holds when |
|---|---|
| `{"pr": 22}` or `{"pr": 22, "repo": "owner/name"}` | GitHub reports the pull request as merged, asked through the local `gh` CLI |
| `{"commit": "abc1234"}` | the commit is in the remote default branch (a squash merge changes the sha, so use `pr` there) |
| `{"path": "src/a.py", "contains": "text"}` | the file on the remote default branch holds the text; without `contains`, the file exists |

At session start, `hooks/session_context.py` checks the conditions of the repo's open handoffs before it prints the brief, and retires each handoff whose conditions all hold. The retire reason names the proof, such as `closes_when met: PR #22 merged`. Commits and files are read from the default branch as last fetched, so uncommitted or unmerged work never closes a handoff. A condition the hook cannot decide (no remote, no `gh`, offline) leaves the handoff open, and the checks share a budget of 2.5 seconds. Undo on the dashboard brings a handoff back without its conditions, so the next session does not retire it again.

Leave `closes_when` out when anything would remain after the merge, such as a deploy or a manual check. To add it to an existing handoff, accept triage's suggestion on the dashboard (see Handoff review) or save the handoff again with `supersedes`.

## Standing answers

`standing.py` writes one short brief per scope from that scope's active facts. It's like Hindsight's mental models, except the LLM runs in a nightly job instead of on every write. Each brief is a `standing_answer` memory. Its `source.fact_ids` lists the facts it was built from, and every bullet cites the ids it rests on. A scope is rewritten only when that id set changes (a fact was added, superseded, or retired), and the new brief supersedes the old one. Handoffs, episodes, git batons, and bulk kinds never feed a brief. Briefs stay out of recall, delta, and the pack's `memories`, and appear only as `standing_answer` in `memory_context_pack`, which the SessionStart brief renders right after open handoffs.

The job calls any OpenAI-compatible chat endpoint (`SYNTH_API_URL`, `SYNTH_MODEL`) and uses `SYNTH_API_KEY`, which falls back to `OPENROUTER_API_KEY`. On OpenRouter every request carries `provider: {zdr: true, data_collection: "deny"}`, so it runs only on endpoints that retain no prompts and fails rather than fall back. With no key it refuses to run. It reads `data/memory.db` directly, so run it on the server host:

```bash
python standing.py --dry-run          # list the scopes that would be rewritten; no model call
python standing.py --scope project:x  # one scope
0 3 * * * cd ~/stacks/memory-core && venv/bin/python standing.py   # nightly cron
```

## Memory use and muting

When a session ends, `hooks/session_end.py` reads its transcript and reports which injected memories the agent acted on. A memory counts as used when the agent writes its `#id`, opens it with `memory_get`, or verifies, forgets, or supersedes it. A report covers the whole session and replaces that session's earlier one. Antigravity has no session-end event, so wire the same script to `Stop`, where it sends only the use report and writes no git baton:

```json
{ "memory-core-use": { "Stop": [ { "type": "command", "command": "python3 /path/to/memory-core/hooks/session_end.py", "timeout": 5 } ] } }
```

A `fact` or `episode` shown in 8 or more sessions within 60 days, and used in none of them, is muted: automatic briefs skip it and show the next newest memory instead. Prompt recall, `memory_recall`, and `memory_context_pack` still return it, and the dashboard marks it "muted in briefs". It can still appear in the list of facts not checked for 30+ days. Verifying it restarts the count, and it also comes back once the old sessions leave the window. Decisions, procedures, and core facts are never muted, because an agent can follow them without citing them. Only reports that count `memory_get` are considered, so muting starts from sessions after this version.

## Handoff triage

Agents often save finished-work notes and settled facts as `handoff`, and the SessionStart brief then pins them as open work in every session. `triage.py` asks the same chat endpoint as `standing.py` (same key, same zero-retention pinning) whether each open handoff still names something to do, check, decide, or watch (`task`) or only records what is true or done (`fact`). When unsure, the model is told to answer `task`. Facts are reclassified in place, keeping their id and history. Each change is logged as a `reclassify` event with the model's reason, so the dashboard's changes list shows it with an Undo button. Confirmed tasks are logged as `triage_checked` and skipped for 7 days (`--force` rechecks them sooner), while git batons (they retire themselves), handoffs younger than two days, and handoffs anyone has ever changed back to `handoff` are never sent, so an Undo sticks. When a task's text names the PR, commit, or file that would finish it, triage also stores a suggested `closes_when` for the review list below; it never attaches one itself. Run it before `standing.py`, so the converted facts feed that night's briefs:

```bash
python triage.py --dry-run            # ask the model and print verdicts; change nothing
python triage.py --scope project:x    # one scope
python triage.py --force              # recheck tasks within the 7-day cooldown
45 2 * * * cd ~/stacks/memory-core && venv/bin/python triage.py    # nightly cron
```

## Nightly consolidation

`consolidate.py` sweeps same-scope active memories whose embeddings score at least 0.72 (the band where write-time `conflict_candidates` often go unretired) using the same zero-retention chat endpoint as `standing.py`. Clear updates (`supersede_old`) or pure repeats (`duplicate_keep_older`) are soft-retired with a reason citing the kept `#id`, so Chronicle Undo reverses any mistake; memories a person ever restored are skipped permanently. Ambiguous overlaps are queued onto the dashboard triage desk (retire older, retire newer, or keep both), and confirmed distinct pairs are cached for 30 days. Run it after `triage.py` and before `standing.py`:

```bash
python consolidate.py --dry-run          # print verdicts without retiring or queuing anything
python consolidate.py --scope project:x  # one scope
python consolidate.py --force            # recheck pairs within the 30-day cooldown
```

## Handoff review

The dashboard's "Needs you" section opens with the triage desk: one queue, one full card at a time. Handoffs come first, then look-alike scopes, then facts unchecked for 30+ days, the most returned first. Keys: `c` accept, `v` still true, `x` close or retire, `s` snooze, `m` merge, `u` undo, `o` open, `j`/`k` next and previous. Undo reverses a close, retire, or snooze; after an accept or verify it only brings the card back, and a scope merge has no undo. The desk takes manual handoffs that need a decision: those with a suggested `closes_when`, those shown in 5 or more sessions that never acted on them, and those open for 14+ days.

- **Accept** attaches the suggested conditions exactly as shown. Until then a suggestion changes nothing.
- **Close** retires the handoff. Undo with `u`, under "Changed on its own", or with **Restore card** on the retired card. Restoring a card that was replaced also retires its replacement, after a confirmation.
- **Snooze** keeps it out of startup briefs and resume prompts for 7 days, after which it comes back by itself. **Wake** ends a snooze early. Explicit recall still finds a snoozed handoff.

Startup briefs also list ignored handoffs after all others, so the three visible places go to work that still gets picked up. Git batons are never ranked down, and a handoff back from a snooze keeps its normal place for a week.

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
## Deploy

```bash
DEPLOY_HOST=user@host make deploy          # DRY_RUN=1 prints the plan, FORCE=1 overrides the drift guard
```

`make deploy` runs `make check`, then ships the committed `HEAD` (not the working tree) over SSH. It copies only files that differ from production, keeps production's `EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, `RERANK_API_URL` and `RERANK_API_KEY` lines in `config.py`, backs up the replaced files and snapshots the database, restarts the `memory-core` unit, and rolls back if the dashboard does not answer 200 or the new process logs an error. It refuses to overwrite a production file whose content matches no version in git, since that means someone edited it on the server.
