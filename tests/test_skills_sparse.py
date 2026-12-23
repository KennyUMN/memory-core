import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import skills  # noqa: E402


def git(repo, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=repo, check=True,
                   capture_output=True)


def test_sparse_pattern_anchors_one_folder_and_escapes_glob_characters():
    assert skills._sparse_pattern("") == "/*"
    assert skills._sparse_pattern("skills/pdf") == "/skills/pdf/"
    assert skills._sparse_pattern("a[1]/b*") == "/a\\[1\\]/b\\*/"


def test_checkout_keeps_only_folders_that_hold_a_skill(tmp_path):
    src = tmp_path / "src"
    for rel in ("skills/pdf/SKILL.md", "skills/pdf/ref.md", "docs/huge.bin", "README.md"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    git(src, "init", "-q")
    git(src, "add", ".")
    git(src, "commit", "-qm", "init")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--no-checkout", str(src), str(clone))
    skills._checkout_skill_dirs(clone, "HEAD")
    assert (clone / "skills/pdf/ref.md").exists()
    assert not (clone / "docs").exists() and not (clone / "README.md").exists()


def test_checkout_refuses_a_repo_without_skills(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "x").write_text("x")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "init")
    with pytest.raises(skills.SkillSourceError):
        skills._checkout_skill_dirs(tmp_path, "HEAD")


def test_resolve_skill_dir_accepts_the_advertised_client_path(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "SOURCES_DIR", tmp_path)
    (tmp_path / "repo/pdf").mkdir(parents=True)
    (tmp_path / "repo/pdf/SKILL.md").write_text("x")
    want = (tmp_path / "repo/pdf").resolve()
    assert skills.resolve_skill_dir("repo/pdf") == want
    assert skills.resolve_skill_dir(f"{skills.CLIENT_ROOT}/repo/pdf/SKILL.md") == want
    with pytest.raises(ValueError):
        skills.resolve_skill_dir(f"{skills.CLIENT_ROOT}/../../etc")
