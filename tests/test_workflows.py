import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def text_of(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def block(text: str, key: str) -> list[str]:
    lines = text.splitlines()
    at = next(k for k, line in enumerate(lines) if line.strip() == key)
    indent = len(lines[at]) - len(lines[at].lstrip())
    out = []
    for line in lines[at + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        if line.strip():
            out.append(line.strip())
    return out


def test_the_platform_jobs_start_by_hand_only():
    text = text_of("platforms.yml")
    assert block(text, "on:") == ["workflow_dispatch:"]
    for trigger in ("push:", "pull_request:", "schedule:", "workflow_run:"):
        assert trigger not in text, trigger
    assert "os: [windows-latest, macos-latest]" in text and "fail-fast: false" in text
    assert block(text, "permissions:") == ["contents: read"] and "secrets." not in text


def test_the_platform_jobs_run_the_command_of_the_readme_and_nothing_before_it():
    text = text_of("platforms.yml")
    commands = [l.strip()[len("run: "):] for l in text.splitlines() if l.strip().startswith("run: ")]
    assert commands == ["python run.py --no-open --strict", 'python scripts/run_summary.py >> "$GITHUB_STEP_SUMMARY"']
    spec = importlib.util.spec_from_file_location("healthtwin_test_workflows_run", ROOT / "run.py")
    run = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run
    spec.loader.exec_module(run)
    args = run.parse_args(commands[0].split()[2:])
    assert args.no_open and args.strict and not args.full and not args.real
    summary = text.split("- name: Verdicts of the run", 1)[1].split("- name:", 1)[0]
    assert "shell: bash" in summary and "if: always()" in summary


def test_both_workflows_keep_the_page_with_the_same_files():
    ci, platforms = text_of("ci.yml"), text_of("platforms.yml")
    paths = block(platforms, "path: |")
    assert paths == ["site/", "configs/claims.toml", "configs/tamper.toml"]
    page_job = ci.split("\n  page:\n", 1)[1]
    assert block(page_job, "path: |") == paths
    keep = platforms.split("- name: Keep the page", 1)[1]
    assert "if: always()" in keep and "name: healthtwin-page-${{ matrix.os }}" in keep
    action = set(re.findall(r"actions/upload-artifact@(v\d+)", ci + platforms))
    assert len(action) == 1
    assert (re.findall(r"actions/(?:checkout|setup-python)@v\d+", platforms)
            == re.findall(r"actions/(?:checkout|setup-python)@v\d+", page_job))
    assert 'python-version: "3.11"' in platforms and "constraints.txt" in block(platforms, "cache-dependency-path: |")
