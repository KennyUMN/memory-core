import importlib.util
import io
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HOOK_PATH = Path(__file__).resolve().parent.parent / "hooks" / "prompt_recall.py"
spec = importlib.util.spec_from_file_location("prompt_recall", HOOK_PATH)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)

SCOPE = "project:demo"
ENV = {"MEMORY_CORE_URL": "http://memory.test:8420", "MEMORY_CORE_TOKEN": "t"}
PROMPT = "deploy the dashboard to the homeserver please"
RELEVANT = {"id": 1, "scope": SCOPE, "content": "Homeserver Tailscale IP is 100.69.70.66.",
            "similarity": 0.52, "rerank_score": 0.93}
NOISE = {"id": 2, "scope": SCOPE, "content": "next-up run 3 proposed five ideas.",
         "similarity": 0.44, "rerank_score": 0.001}


def days_ago(n):
    return (datetime.now(timezone.utc) - timedelta(days=n)).isoformat()


def git_repo(tmp_path):
    repo = tmp_path / "demo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def stdin(cwd, prompt=PROMPT, session_id="s1"):
    return json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": session_id,
                       "cwd": str(cwd), "prompt": prompt})


def fake_call(results, calls=None):
    def call(url, token, body):
        if calls is not None:
            calls.append(body)
        return {"scope": body["scope"], "results": results}
    return call


def test_is_confident_gates_on_rerank_score_not_similarity():
    assert hook.is_confident(RELEVANT)
    assert not hook.is_confident(NOISE)
    assert hook.is_confident({"similarity": 0.6})
    assert not hook.is_confident({"similarity": 0.44})
    assert not hook.is_confident({})


def test_stale_facts_clear_a_higher_gate_and_render_badged():
    stale_marginal = {**RELEVANT, "id": 3, "rerank_score": 0.6, "valid_from": days_ago(45)}
    stale_strong = {**RELEVANT, "id": 4, "rerank_score": 0.8, "valid_from": days_ago(45)}
    stale_verified = {**RELEVANT, "id": 5, "rerank_score": 0.6,
                      "valid_from": days_ago(90), "verified_at": days_ago(2)}
    assert not hook.is_confident(stale_marginal)
    assert hook.is_confident(stale_strong) and hook.is_confident(stale_verified)
    assert not hook.is_confident({**stale_marginal, "rerank_score": None, "similarity": 0.6})
    assert hook.is_confident({**stale_marginal, "rerank_score": None, "similarity": 0.7})
    text = hook.render(SCOPE, [stale_strong])
    assert "#4 [project:demo] [unchecked 45d] Homeserver Tailscale IP" in text


def test_run_holds_marginal_stale_facts_out_of_injection(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    stale_marginal = {**RELEVANT, "id": 3, "rerank_score": 0.6, "valid_from": days_ago(45)}
    assert hook.run(stdin(git_repo(tmp_path)), ENV, fake_call([stale_marginal])) == ""


def anchored(anchor, **fields):
    return {**RELEVANT, "scope": SCOPE, "source": {"anchors": [anchor]}, **fields}


def test_facts_whose_anchor_moved_are_badged_and_clear_the_higher_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    (repo / "config.py").write_text("PORT = 9000\n")
    (repo / "sub").mkdir()
    moved = {"path": "config.py", "contains": "8420"}
    facts = [anchored(moved, id=1), anchored(moved, id=2, rerank_score=0.6),
             anchored({"path": "config.py", "contains": "9000"}, id=3, rerank_score=0.6)]
    text = hook.run(stdin(repo / "sub"), ENV, fake_call(facts))
    assert "#1 [project:demo] [anchor moved: config.py] Homeserver" in text
    assert "#2" not in text and "#3 [project:demo] Homeserver" in text


def test_relative_anchors_of_other_scopes_are_not_checked_here(tmp_path):
    repo = git_repo(tmp_path)
    (repo / "config.py").write_text("PORT = 9000\n")
    relative = anchored({"path": "config.py", "contains": "8420"}, scope="global")
    absolute = anchored({"path": str(repo / "config.py"), "contains": "8420"}, scope="global")
    tags = [f["anchor_tag"] for f in hook.tag_moved_anchors([relative, absolute], SCOPE, str(repo))]
    assert tags == ["", f" [anchor moved: {repo / 'config.py'}]"]


def test_resume_prompt_badges_a_moved_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    (repo / "config.py").write_text("PORT = 9000\n")
    fact = {**RECENT, "source": {"anchors": [{"path": "config.py", "contains": "8420"}]}}
    text = hook.run(stdin(repo, prompt="lanjut"), ENV, no_recall, FakeBrowse([fact]))
    assert "#29 [fact] [anchor moved: config.py] memory_get" in text


def test_run_injects_confident_facts_as_data(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    calls = []
    text = hook.run(stdin(git_repo(tmp_path)), ENV, fake_call([RELEVANT, NOISE], calls))
    assert calls == [{"query": PROMPT, "scope": SCOPE, "k": hook.RECALL_K, "include_global": False}]
    assert "#1 [project:demo] Homeserver Tailscale IP" in text and "#2" not in text
    assert text.index(hook.DATA_NOTICE) < text.index("#1")


def test_run_drops_global_results_for_repo_scopes(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    global_fact = {**RELEVANT, "id": 9, "scope": "global"}
    assert hook.run(stdin(git_repo(tmp_path)), ENV, fake_call([global_fact])) == ""
    assert [r["id"] for r in hook.pick([global_fact], set(), scope="global")] == [9]


def test_run_is_silent_when_nothing_is_confident(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    assert hook.run(stdin(git_repo(tmp_path)), ENV, fake_call([NOISE])) == ""


def test_run_does_not_repeat_facts_within_a_session(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    assert "#1" in hook.run(stdin(repo), ENV, fake_call([RELEVANT]))
    assert hook.run(stdin(repo), ENV, fake_call([RELEVANT])) == ""
    assert "#1" in hook.run(stdin(repo, session_id="s2"), ENV, fake_call([RELEVANT]))


def test_run_skips_short_prompts_slash_commands_noise_and_missing_config(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    calls = []
    payload = "<task-notification>\n<task-id>b0151pu90</task-id>\n<status>completed</status>"
    skipped = (
        "fix it",
        "/next-up find ideas for this repo",
        "   ",
        payload,
        "https://vercel.com/kennyumns-projects",
        "https://example.com/a https://example.com/b",
        "Read /Users/kennyvws/.claude/plugins/cache/pstack-claude/skills/poteto/SKILL.md",
        "Read ~/.agents/skills/next-up/SKILL.md",
        "okay implement the #1+#2",
        "oke bangun #1 + #3 terlebih dahulu",
        "oke jalankan next level ideasnya",
        "yes, please implement both now",
    )
    for prompt in skipped:
        assert hook.run(stdin(repo, prompt=prompt), ENV, fake_call([RELEVANT], calls)) == "", prompt
    assert hook.run(stdin(repo), {}, fake_call([RELEVANT], calls)) == ""
    assert hook.run(stdin(tmp_path), ENV, fake_call([RELEVANT], calls)) == ""  # not a git repo
    assert calls == []

    # Substantive prompts that include a URL, a normal Read, or an opener + real topic still recall.
    kept = (
        "check why https://vercel.com/kennyumns-projects failed to deploy",
        "Read server.py and check why recall timed out yesterday",
        "ok fix the webhook retry bug in server.py",
        "oke jalankan eval_recall.py untuk cek reranker",
    )
    for prompt in kept:
        assert hook.worth_recalling(prompt), prompt


def test_unsafe_session_id_disables_the_seen_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    for _ in range(2):
        assert "#1" in hook.run(stdin(repo, session_id="../../etc/x"), ENV, fake_call([RELEVANT]))
    assert not (tmp_path / "seen").exists()


def test_query_is_clipped(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    calls = []
    hook.run(stdin(git_repo(tmp_path), prompt="x" * 5000), ENV, fake_call([], calls))
    assert len(calls[0]["query"]) == hook.MAX_QUERY_CHARS


def test_main_exits_zero_and_prints_nothing_when_server_is_unreachable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    monkeypatch.setenv("MEMORY_CORE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin(git_repo(tmp_path))))
    assert hook.main() == 0
    assert capsys.readouterr().out == ""


def test_main_emits_user_prompt_submit_context(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    monkeypatch.setattr(hook, "recall", fake_call([RELEVANT]))
    monkeypatch.setenv("MEMORY_CORE_URL", ENV["MEMORY_CORE_URL"])
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin(git_repo(tmp_path))))
    assert hook.main() == 0
    out = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert out["hookEventName"] == "UserPromptSubmit" and "#1" in out["additionalContext"]


def test_recall_request_is_labeled_as_hook_traffic(monkeypatch):
    seen = {}

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout):
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["url"] = req.full_url
        return Reply(b'{"results": []}')

    monkeypatch.setattr(hook.urllib.request, "urlopen", fake_urlopen)
    hook.recall("http://memory.test:8420/", "t", {"query": "q"})
    assert seen["url"] == "http://memory.test:8420/api/v1/recall"
    assert seen["headers"]["x-memory-source"] == "hook"


class FakeBrowse:
    """Serves browse pages: handoffs for kind=handoff, everything newest first otherwise."""

    def __init__(self, items):
        self.items, self.paths = items, []

    def __call__(self, url, token, path):
        self.paths.append(path)
        assert path.startswith("/api/v1/browse?") and "scope=project%3Ademo" in path
        kind = "handoff" if "kind=handoff" in path else None
        return {"items": [m for m in self.items if kind is None or m["kind"] == kind]}


HANDOFF = {"id": 30, "kind": "handoff", "scope": SCOPE, "content": "Deploy cce4efa to the homeserver."}
RECENT = {"id": 29, "kind": "fact", "scope": SCOPE, "content": "memory_get returns full text by id."}


def no_recall(url, token, body):
    raise AssertionError("a resume prompt must not run a semantic recall")


def test_is_resume_matches_short_continue_prompts_only():
    for prompt in ["lanjut", "Lanjutkan!", "continue", "gas", "where did we leave off?", "lanjut yang tadi ya"]:
        assert hook.is_resume(prompt), prompt
    for prompt in ["gas price of ethereum today please", "continue reading the docs about the auth flow now",
                   "fix the bug", "<task-notification>lanjut"]:
        assert not hook.is_resume(prompt), prompt


def test_resume_prompt_injects_open_handoffs_and_newest_memories_once(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    browse = FakeBrowse([HANDOFF, RECENT])
    text = hook.run(stdin(git_repo(tmp_path), prompt="lanjut"), ENV, no_recall, browse)
    assert text.index(hook.DATA_NOTICE) < text.index("Open handoffs") < text.index("#30 [handoff] Deploy")
    assert text.index("Newest memories") < text.index("#29 [fact] memory_get")
    assert text.count("#30") == 1
    assert hook.run(stdin(tmp_path / "demo", prompt="continue"), ENV, no_recall, browse) == ""


def test_resume_prompt_leaves_out_snoozed_handoffs_and_muted_facts(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    browse = FakeBrowse([{**HANDOFF, "snoozed_until": "2999-01-01T00:00:00+00:00"}, RECENT,
                         {**RECENT, "id": 28, "muted": True}])
    text = hook.run(stdin(git_repo(tmp_path), prompt="lanjut"), ENV, no_recall, browse)
    assert "#30" not in text and "#28" not in text and "#29" in text


def test_resume_prompt_is_silent_when_the_repo_holds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    assert hook.run(stdin(git_repo(tmp_path), prompt="lanjut"), ENV, no_recall, FakeBrowse([])) == ""


def test_short_prompts_that_are_not_resumes_still_skip_the_server(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    def unreachable(*args):
        raise AssertionError("no request expected")
    assert hook.run(stdin(git_repo(tmp_path), prompt="fix the bug"), ENV, unreachable, unreachable) == ""

def load_session_context():
    spec = importlib.util.spec_from_file_location("session_context", HOOK_PATH.parent / "session_context.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resume_prompt_long_enough_to_search_also_recalls(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    calls = []
    prompt = "where did we leave off on the deploy"
    text = hook.run(stdin(git_repo(tmp_path), prompt=prompt), ENV, fake_call([RELEVANT], calls), FakeBrowse([HANDOFF]))
    assert calls and calls[0]["query"] == prompt and calls[0]["include_global"] is False
    assert "#30 [handoff]" in text and "#1 [project:demo] Homeserver" in text


def test_resume_block_skips_what_the_startup_brief_already_showed(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    pack = {"scope": SCOPE, "open_handoffs": [HANDOFF], "memories": []}
    start_stdin = json.dumps({"session_id": "s1", "cwd": str(repo), "hook_event_name": "SessionStart"})
    assert "#30" in load_session_context().run(start_stdin, ENV, lambda url, token, path, body: pack)
    text = hook.run(stdin(repo, prompt="lanjut"), ENV, no_recall, FakeBrowse([HANDOFF, RECENT]))
    assert "#30" not in text and "#29 [fact]" in text


def test_antigravity_pre_invocation_recalls_once_per_user_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    calls = []
    monkeypatch.setattr(hook, "recall", fake_call([RELEVANT], calls))
    monkeypatch.setenv("MEMORY_CORE_URL", ENV["MEMORY_CORE_URL"])
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    payload = json.dumps({
        "hookEventName": "PreInvocation",
        "conversationId": "conv-123",
        "workspacePaths": [str(repo)],
        "lastUserInput": PROMPT,
        "invocationNum": 1,
    })
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert hook.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert "#1 [project:demo] Homeserver Tailscale IP" in out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert len(calls) == 1

    # Second PreInvocation in same turn with same lastUserInput skips HTTP recall and returns {}
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert hook.main() == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert len(calls) == 1

    # A short intervening turn updates the prompt marker so a later repeat of an earlier resume prompt runs again
    short_turn = json.dumps({
        "hookEventName": "PreInvocation",
        "conversationId": "conv-123",
        "workspacePaths": [str(repo)],
        "lastUserInput": "run tests",
    })
    assert hook.run(short_turn, ENV, fake_call([], calls)) == ""
    resume_turn = json.dumps({
        "hookEventName": "PreInvocation",
        "conversationId": "conv-123",
        "workspacePaths": [str(repo)],
        "lastUserInput": "lanjut",
    })
    assert "#30 [handoff]" in hook.run(resume_turn, ENV, no_recall, FakeBrowse([HANDOFF]))
    assert hook.run(short_turn, ENV, fake_call([], calls)) == ""
    fresh = {"id": 31, "kind": "handoff", "scope": SCOPE, "content": "New handoff after short turn."}
    assert "#31 [handoff]" in hook.run(resume_turn, ENV, no_recall, FakeBrowse([HANDOFF, fresh]))


def test_antigravity_pre_invocation_fails_open_with_empty_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    monkeypatch.setenv("MEMORY_CORE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    payload = json.dumps({
        "hookEventName": "PreInvocation",
        "conversationId": "conv-fail",
        "workspacePaths": [str(git_repo(tmp_path))],
        "lastUserInput": PROMPT,
    })
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert hook.main() == 0
    assert json.loads(capsys.readouterr().out) == {}
