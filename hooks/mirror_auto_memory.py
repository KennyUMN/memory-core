#!/usr/bin/env python3
"""Mirror Claude Code auto-memory files (~/.claude/projects/<dir>/memory/*.md) into memory-core.

Claude Code keeps these files on one machine, so other agents (Antigravity) and other machines never
see them. Each file becomes one memory-core fact in the repo's scope (global for the home folder),
tagged auto-memory. A changed file supersedes its earlier copy, a deleted file retires it, and files
that mention credentials are never sent. A local state file remembers each file's hash and memory id,
so an unchanged file costs no request.

As a SessionEnd hook it mirrors only the session's own project folder. Run it with --all once per
machine to backfill every project, and add --dry-run to preview the plan without writing anything.

Stdlib only. As a hook it never fails the session: every error ends in a quiet exit 0.
"""
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import git_baton  # noqa: E402
from session_context import project_scope  # noqa: E402

REQUEST_TIMEOUT = 10.0
PROJECTS_DIR = Path.home() / ".claude" / "projects"
STATE_PATH = Path.home() / ".config" / "memory-core" / "auto-memory-mirror.json"
INDEX_FILE = "MEMORY.md"
MAX_CONTENT_CHARS = 6000
MIRROR_TAG = "auto-memory"
SOURCE_HEADER = {"X-Memory-Source": "hook"}
# A file that talks about credentials stays on this machine: redaction cannot catch every password.
CREDENTIAL_RE = re.compile(r"(?i)\b(passwords?|passwd|secrets?|api[_ -]?keys?|private key|bearer)\b")
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.S)

Post = Callable[[str, dict], Dict[str, Any]]
State = Dict[str, Dict[str, Any]]


def encode(name: str) -> str:
    """Claude Code's folder spelling of a path: every non-alphanumeric character becomes '-'."""
    return re.sub(r"[^A-Za-z0-9]", "-", name)


def decode(encoded: str, root: Path = Path("/")) -> Optional[Path]:
    """The existing directory whose encoded path is `encoded`, preferring longer names on ambiguity."""
    if encoded == "":
        return root
    try:
        children = sorted((c for c in os.listdir(root) if (root / c).is_dir()), key=len, reverse=True)
    except OSError:
        return None
    for child in children:
        head = "-" + encode(child)
        if encoded == head or encoded.startswith(head + "-"):
            found = decode(encoded[len(head):], root / child)
            if found:
                return found
    return None


def scope_for(folder: str, home: Optional[Path] = None) -> Optional[str]:
    """global for the home folder, project:<repo> for a git checkout, project:<folder> for another
    folder under home, and None for anything else (temp scratch folders, vanished paths)."""
    home = home or Path.home()
    path = decode(folder)
    if path is None or home not in (path, *path.parents):
        return None
    if path == home:
        return "global"
    return project_scope(str(path)) or f"project:{path.name.lower()}"


def parse(text: str) -> Tuple[Dict[str, str], str]:
    """Top-level `key: value` frontmatter (plus metadata.type as `type`) and the body."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text.strip()
    meta = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.strip().partition(":")
        if sep and value.strip():
            meta.setdefault(key.strip(), value.strip().strip("'\""))
    return meta, text[match.end():].strip()


def to_fact(path: Path, text: str) -> str:
    meta, body = parse(text)
    head = meta.get("description") or meta.get("name") or path.stem
    return f"{head}\n\n{body}"[:MAX_CONTENT_CHARS]


def memory_files(folder_path: Path) -> List[Path]:
    memory_dir = folder_path / "memory"
    if not memory_dir.is_dir():
        return []
    return sorted(p for p in memory_dir.glob("*.md") if p.name != INDEX_FILE)


def plan(folder_path: Path, state: State) -> Dict[str, List[Any]]:
    """What a sync of one project folder would do: send changed files, skip flagged ones, retire deleted ones."""
    files = memory_files(folder_path)
    send, flagged = [], []
    for path in files:
        text = path.read_text(errors="replace")
        if CREDENTIAL_RE.search(text):
            flagged.append(path)
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if state.get(str(path), {}).get("sha") != digest:
            send.append((path, digest, to_fact(path, text)))
    live = {str(p) for p in files}
    prefix = str(folder_path / "memory") + os.sep
    gone = [k for k in state if k.startswith(prefix) and k not in live]
    return {"send": send, "flagged": flagged, "gone": gone}


def remember(post: Post, fact: str, scope: str, path: Path, old_id: Optional[int]) -> Optional[int]:
    """Save fact (superseding old_id); the saved id, or None when the server kept an existing duplicate."""
    meta, _ = parse(path.read_text(errors="replace"))
    body = {"facts": [fact], "scope": scope, "kind": "fact",
            "tags": [MIRROR_TAG, f"type:{meta.get('type', 'unknown')}", f"file:{path.stem}"],
            "source": f"claude auto-memory {git_baton.this_host()}:{path.relative_to(Path.home())}"}
    try:
        reply = post("/api/v1/remember", {**body, "supersedes": old_id} if old_id else body)
    except urllib.error.HTTPError as exc:
        if exc.code != 409:  # 409: the old copy was already retired (by hand, usually); save fresh
            raise
        reply = post("/api/v1/remember", body)
    saved = reply.get("saved_ids") or []
    return saved[0] if saved else None


def sync_folder(folder: str, state: State, post: Post) -> Dict[str, Any]:
    """Mirror one project folder; mutates state and returns counts for the report."""
    scope = scope_for(folder)
    if not scope:
        return {"folder": folder, "skipped": "not a git checkout or home folder"}
    todo = plan(PROJECTS_DIR / folder, state)
    for path, digest, fact in todo["send"]:
        old = state.get(str(path), {}).get("id")
        state[str(path)] = {"sha": digest, "id": remember(post, fact, scope, path, old)}
    for key in todo["gone"]:
        old = state.pop(key).get("id")
        if old:
            post("/api/v1/forget", {"id": old, "reason": "Claude auto-memory file was deleted"})
    return {"folder": folder, "scope": scope, "sent": len(todo["send"]), "retired": len(todo["gone"]),
            "flagged": [p.name for p in todo["flagged"]]}


def make_post(url: str, token: str) -> Post:
    def post(path: str, body: dict) -> Dict[str, Any]:
        req = urllib.request.Request(
            url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", **SOURCE_HEADER})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read())
    return post


def load_state() -> State:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: State) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1, sort_keys=True))


def folders_to_sync(argv: List[str], payload: Dict[str, Any]) -> List[str]:
    if "--all" in argv:
        return sorted(p.name for p in PROJECTS_DIR.iterdir() if (p / "memory").is_dir())
    cwd = payload.get("cwd")
    return [encode(str(cwd))] if cwd and (PROJECTS_DIR / encode(str(cwd)) / "memory").is_dir() else []


def dry_run(folders: List[str], state: State) -> List[Dict[str, Any]]:
    report = []
    for folder in folders:
        todo = plan(PROJECTS_DIR / folder, state)
        report.append({"folder": folder, "scope": scope_for(folder), "send": [p.name for p, _, _ in todo["send"]],
                       "flagged": [p.name for p in todo["flagged"]], "retire": len(todo["gone"])})
    return report


def main(argv: List[str]) -> int:
    hook_mode = "--all" not in argv
    try:
        payload = json.loads(sys.stdin.read() or "{}") if hook_mode else {}
        folders, state = folders_to_sync(argv, payload), load_state()
        if "--dry-run" in argv:
            print(json.dumps(dry_run(folders, state), indent=1))
            return 0
        url, token = os.environ.get("MEMORY_CORE_URL"), os.environ.get("MEMORY_CORE_TOKEN")
        if not (url and token and folders):
            return 0
        post = make_post(url, token)
        report = []
        try:
            report = [sync_folder(f, state, post) for f in folders]
        finally:
            save_state(state)  # keep progress already made even if a later folder fails
        if not hook_mode:
            print(json.dumps(report, indent=1))
    except Exception as exc:  # mirroring is best effort and must never fail the session
        print(f"memory-core auto-memory mirror skipped: {exc!r}", file=sys.stderr)
        return 0 if hook_mode else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
