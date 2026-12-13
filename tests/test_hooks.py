import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "scripts" / "git-hooks" / "pre-commit"

HOME_PATH = "/" + "Users" + "/" + "someone/data/file.csv"
BARE_PREFIX = "/" + "Users" + "/"


@pytest.fixture
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
           "HOME": str(tmp_path)}

    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                              check=check)

    git("init", "-q", "-b", "main")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    shutil.copy(HOOK, hooks / "pre-commit")
    (hooks / "pre-commit").chmod(0o755)
    git("config", "core.hooksPath", "hooks")

    def write(rel, content="ok\n"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
        git("add", "--", rel)

    def commit():
        return git("commit", "-q", "-m", "test", check=False)

    def commits():
        return int(git("rev-list", "--all", "--count").stdout.strip() or 0)

    return type("Repo", (), {"write": staticmethod(write), "commit": staticmethod(commit),
                             "commits": staticmethod(commits), "git": staticmethod(git),
                             "path": tmp_path})


def assert_rejected(repo, reason):
    result = repo.commit()
    assert result.returncode != 0, "the commit should have been refused"
    assert "REJECTED" in result.stderr and reason in result.stderr, result.stderr
    assert repo.commits() == 0


def test_clean_files_are_accepted(repo):
    repo.write("README.md", "hello\n")
    repo.write("src/code.py", "x = 1\n")
    result = repo.commit()
    assert result.returncode == 0, result.stderr
    assert repo.commits() == 1


@pytest.mark.parametrize("rel,reason", [
    ("notes/brief.md", "is under notes/"),
    ("sub/notes/x.txt", "is under notes/"),
    ("cache/run.json", "is under cache/"),
    ("demo/index.html", "is under demo/"),
    ("site/index.html", "is under site/"),
    ("site/run/quick/e1_validity.json", "is under site/"),
    ("site/run_log.txt", "is under site/"),
    ("site-real/index.html", "is under site-real/"),
    (".env", "is a .env file"),
    ("configs/.env", "is a .env file"),
    (".venv/lib/x.py", "is under a .venv folder"),
    (".venv.nosync/lib/x.py", "is under a .venv folder"),
])
def test_private_locations_are_rejected(repo, rel, reason):
    repo.write(rel)
    assert_rejected(repo, reason)


def test_only_the_output_folders_of_the_run_are_meant_not_every_name_with_site_in_it(repo):
    repo.write("website.md", "ok\n")
    repo.write("docs/site/notes.md", "ok\n")
    repo.write("scripts/build_site.py", "x = 1\n")
    assert repo.commit().returncode == 0


def test_file_over_5_mb_is_rejected_and_one_at_the_limit_is_not(repo):
    repo.write("ok.bin", b"\0" * (5 * 1024 * 1024))
    assert repo.commit().returncode == 0
    repo.write("big.bin", b"\0" * (5 * 1024 * 1024 + 1))
    result = repo.commit()
    assert result.returncode != 0 and "is larger than 5 MB" in result.stderr
    assert repo.commits() == 1


def test_home_directory_path_is_rejected(repo):
    repo.write("config.toml", f'data = "{HOME_PATH}"\n')
    assert_rejected(repo, "contains a home-directory path")


def test_home_directory_path_in_a_binary_file_is_rejected(repo):
    repo.write("blob.bin", b"\x00\x01\xff" + HOME_PATH.encode() + b"\x00")
    assert_rejected(repo, "contains a home-directory path")


def test_bare_prefix_in_prose_is_accepted(repo):
    repo.write("RULES.md", f"The hook rejects files that contain the text `{BARE_PREFIX}`.\n")
    repo.write("hooks/pre-commit", HOOK.read_text())
    assert repo.commit().returncode == 0


def test_staged_content_is_checked_not_the_working_copy(repo):
    repo.write("a.txt", f"path {HOME_PATH}\n")
    (repo.path / "a.txt").write_text("clean now\n")
    assert_rejected(repo, "contains a home-directory path")
    repo.git("add", "a.txt")
    assert repo.commit().returncode == 0


def test_one_bad_file_blocks_the_whole_commit_and_all_are_listed(repo):
    repo.write("good.py", "x = 1\n")
    repo.write("notes/a.md")
    repo.write(".env", "K=V\n")
    result = repo.commit()
    assert result.returncode != 0
    assert "notes/a.md" in result.stderr and ".env" in result.stderr and "good.py" not in result.stderr
    assert repo.commits() == 0


def test_deleting_a_tracked_file_is_not_blocked(repo):
    repo.write("keep.txt")
    assert repo.commit().returncode == 0
    repo.git("rm", "-q", "keep.txt")
    assert repo.commit().returncode == 0


def test_file_names_with_spaces_are_handled(repo):
    repo.write("notes/my brief.md")
    assert_rejected(repo, "is under notes/")


def test_hook_in_the_repository_is_executable_and_enabled():
    assert HOOK.stat().st_mode & 0o111
    out = subprocess.run(["git", "config", "--get", "core.hooksPath"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode == 0:
        assert out.stdout.strip() == "scripts/git-hooks"
