import ast
import io
import re
import subprocess
import tokenize
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

OWNER = "2026 HealthTwin contributors"
COPYRIGHT_LINE = "SPDX-FileCopyrightText: " + OWNER
OLD_NAME = "use" + "trace"
CODE_LICENSE = "Apache-2.0"
DOCS_LICENSE = "CC-BY-4.0"
TAG = re.compile(r"SPDX-License-Identifier: ([A-Za-z0-9.+-]+)")
COPYRIGHT = re.compile(r"SPDX-FileCopyrightText: (.+?)\s*(?:-->)?$", flags=re.M)

SOURCE_SUFFIXES = {".py", ".sh", ".toml", ".cfg", ".yaml", ".yml"}
SOURCE_NAMES = {"Makefile", ".gitignore", ".gitattributes", ".env.example", "pre-commit", "constraints.txt"}
NO_HEADER = {"LICENSE"}

REQUIRED_IGNORES = ["notes/", "cache/", "demo/", "site/", "site-real/", ".env", ".venv/", ".venv.nosync/",
                    "__pycache__/", "*.egg-info/", ".DS_Store"]

HOME_PATH = re.compile(rb"/Users/[A-Za-z0-9._-]")
EM_DASH = "—"


def committable_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"],
                             cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    files = [ROOT / p for p in out.decode().split("\0") if p]
    return [f for f in files if f.is_file()]


def head(path: Path, lines: int = 5) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readline() for _ in range(lines))


def as_regex(glob: str) -> re.Pattern:
    out, k = "", 0
    while k < len(glob):
        if glob.startswith("**", k):
            out, k = out + ".*", k + 2
        elif glob[k] == "*":
            out, k = out + "[^/]*", k + 1
        else:
            out, k = out + re.escape(glob[k]), k + 1
    return re.compile(out)


def reuse_tables() -> list[dict]:
    tables = tomllib.loads((ROOT / "REUSE.toml").read_text(encoding="utf-8"))["annotations"]
    for t in tables:
        t["paths"] = [t["path"]] if isinstance(t["path"], str) else list(t["path"])
    return tables


def licence_of(path: Path, tables: list[dict]) -> tuple[str | None, str | None]:
    name = path.relative_to(ROOT).as_posix()
    covering = [t for t in tables if any(as_regex(g).fullmatch(name) for g in t["paths"])]
    if covering:
        return covering[-1]["SPDX-FileCopyrightText"], covering[-1]["SPDX-License-Identifier"]
    top = head(path, 6)
    owner, licence = COPYRIGHT.search(top), TAG.search(top)
    return (owner.group(1) if owner else None), (licence.group(1) if licence else None)


def test_source_files_are_under_apache_2_0_with_their_copyright_line():
    tables, missing = reuse_tables(), []
    for f in committable_files():
        if f.name in NO_HEADER:
            continue
        if f.suffix in SOURCE_SUFFIXES or f.name in SOURCE_NAMES:
            if licence_of(f, tables) != (OWNER, CODE_LICENSE):
                missing.append(str(f.relative_to(ROOT)))
    assert not missing, f"not under Apache-2.0 with the copyright line of the file: {missing}"


def test_python_files_hold_no_comment_no_docstring_and_no_licence_header():
    bad = []
    for f in committable_files():
        if f.suffix != ".py":
            continue
        source = f.read_text(encoding="utf-8")
        comments = [t for t in tokenize.generate_tokens(io.StringIO(source).readline)
                    if t.type == tokenize.COMMENT and not (t.start == (1, 0) and t.string.startswith("#!"))]
        scopes = [n for n in ast.walk(ast.parse(source))
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        if comments or any(ast.get_docstring(n, clean=False) is not None for n in scopes):
            bad.append(str(f.relative_to(ROOT)))
    assert not bad, f"a comment or a docstring: {bad}"


def test_docs_are_under_cc_by_4_0_with_their_copyright_line():
    tables, missing = reuse_tables(), []
    for f in committable_files():
        if f.suffix == ".md" and f.name not in NO_HEADER:
            if licence_of(f, tables) != (OWNER, DOCS_LICENSE):
                missing.append(str(f.relative_to(ROOT)))
    assert not missing, f"not under CC-BY-4.0 with the copyright line of the file: {missing}"


def test_the_old_name_of_the_project_stands_nowhere():
    named, holding = [], []
    for f in committable_files():
        name = f.relative_to(ROOT).as_posix()
        if OLD_NAME in name.lower():
            named.append(name)
        if OLD_NAME.encode() in f.read_bytes().lower():
            holding.append(name)
    assert not named, f"the old name in the name of a file: {named}"
    assert not holding, f"the old name inside a file: {holding}"
    script = (ROOT / "scripts" / "build_synthea_params.py").read_text(encoding="utf-8")
    assert f'"# {COPYRIGHT_LINE}",' in script
    for table in ("synthea_params.csv", "synthea_events.csv"):
        assert (ROOT / "data" / table).read_text(encoding="utf-8").splitlines()[0] == f"# {COPYRIGHT_LINE}"
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "healthtwin"' in project and 'healthtwin = "healthtwin.cli:main"' in project
    assert (ROOT / "src" / "healthtwin" / "__init__.py").is_file()
    assert "healthtwin.protocol.packet_v2.verify" in (ROOT / "configs" / "tamper.toml").read_text(encoding="utf-8")
    assert "HEALTHTWIN_REAL_DIR" in (ROOT / ".env.example").read_text(encoding="utf-8")


def test_docs_do_not_use_the_em_dash():
    bad = [str(f.relative_to(ROOT)) for f in committable_files()
           if f.suffix == ".md" and EM_DASH in f.read_text(encoding="utf-8")]
    assert not bad, f"em dash found in: {bad}"


def test_gitignore_has_the_required_entries():
    entries = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()}
    assert [e for e in REQUIRED_IGNORES if e not in entries] == []


def test_private_paths_are_ignored_by_git():
    for p in ("notes/brief.md", "cache/x.json", "demo/index.html", "site/index.html", "site/run/quick/e1.json",
              "site-real/index.html", ".env", ".venv/x", ".venv.nosync/x"):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT)
        if r.returncode == 128:
            pytest.skip("not a git checkout")
        assert r.returncode == 0, f"{p} is not ignored"


def test_no_committable_file_is_private_large_or_has_a_home_path():
    bad = []
    for f in committable_files():
        rel = f.relative_to(ROOT).as_posix()
        if (rel.startswith(("notes/", "cache/", "demo/", "site/", "site-real/")) or f.name == ".env"
                or "/.venv" in "/" + rel):
            bad.append((rel, "private location"))
        if f.stat().st_size > 5 * 1024 * 1024:
            bad.append((rel, "larger than 5 MB"))
        if HOME_PATH.search(f.read_bytes()):
            bad.append((rel, "home-directory path"))
    assert not bad, bad


def test_text_files_have_lf_line_ends_in_every_checkout():
    rules = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "* text=auto eol=lf" in rules and "*.png binary" in rules and "*.woff2 binary" in rules
    kept = {line.split()[0] for line in rules if line.endswith(" -text")}
    assert kept == {"fonts/SpaceGrotesk-OFL.txt"}
    crlf = []
    for f in committable_files():
        data = f.read_bytes()
        if b"\0" in data[:8192]:
            continue
        if b"\r\n" in data and f.relative_to(ROOT).as_posix() not in kept:
            crlf.append(str(f.relative_to(ROOT)))
    assert not crlf, f"CRLF line ends: {crlf}"
    assert b"\r\n" in (ROOT / "fonts" / "SpaceGrotesk-OFL.txt").read_bytes()


def test_reference_simulation_is_present_and_hook_is_executable():
    assert (ROOT / "reference" / "redteam_sim.py").is_file()
    hook = ROOT / "scripts" / "git-hooks" / "pre-commit"
    assert hook.is_file() and hook.stat().st_mode & 0o111
