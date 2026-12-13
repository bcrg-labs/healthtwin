import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "docs" / "for_reviewers.md"

CALL_TERMS = "https://opening.science/apply/health-twin-privacy-2026/terms/"
CALL_PAGE = "https://opening.science/apply/health-twin-privacy-2026/"
QUOTES = (
    "The linked artefact must run on public or synthetic data.",
    "One documented command rebuilds the main results on public or synthetic data, with pinned dependencies and no paid licence.",
    "Every file needs an SPDX licence tag.",
    "main claim and confirming or refuting measurement",
    "Criteria: novelty, a deciding experiment, openness, relevance to health twins",
    "Your contribution to the call must allow verification by the person the data are about.",
    "Not funded on its own: encryption or secure computation presented as a privacy guarantee",
    "an artefact re-run, a claim check",
    "Within the proposal, state what your privacy claim protects, against whom, what it means for one person over a "
    "lifetime, and its cost in usefulness.",
)
SECTIONS = {1: "Claims", 2: "What it means", 3: "Story", 4: "Explore", 5: "The seal", 6: "Reproduce"}


def load(name: str):
    key = "healthtwin_test_reviewers_" + name.replace(".", "_").replace("/", "_")
    spec = importlib.util.spec_from_file_location(key, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def note() -> str:
    return NOTE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def flat(note) -> str:
    return " ".join(note.split())


@pytest.fixture(scope="module")
def table(note) -> list[list[str]]:
    rows = [line for line in note.splitlines() if line.startswith("| ")]
    assert rows[0].startswith("| The call says | Source | On the page | Command | Files |")
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def test_the_note_quotes_the_call_in_the_words_the_page_uses(flat, table):
    for quote in QUOTES:
        assert f'"{quote}"' in flat, quote
    site = load("scripts/build_site.py")
    for key, words in site.CALL.items():
        assert words in flat, key
        assert any(words in q for q in QUOTES), key
    said = [re.fullmatch(r'"(.+)"', row[0]) for row in table]
    assert all(said) and len(table) == 12
    for match in said:
        assert any(match.group(1) in q for q in QUOTES), match.group(1)
    assert "“" not in flat and "”" not in flat


def test_the_note_names_the_two_pages_of_the_call_and_when_they_were_read(flat, table):
    assert CALL_TERMS in flat and CALL_PAGE + " " in flat
    assert "the Call Terms of 30 October 2026" in flat and "both read on 22 November 2026" in flat
    assert {row[1].split(",")[0] for row in table} == {"Call Terms", "Call page"}
    by_quote = {row[0].strip('"'): row[1] for row in table}
    assert by_quote["an artefact re-run, a claim check"] == "Call Terms"
    assert by_quote["Criteria: novelty, a deciding experiment, openness, relevance to health twins"] == (
        'Call page, "Selection and dates"')
    assert by_quote["its cost in usefulness"] == 'Call Terms, "Your application"'
    assert by_quote["The linked artefact must run on public or synthetic data."] == "Call Terms"


def test_every_section_the_note_names_is_a_section_of_the_page(table, flat):
    template = (ROOT / "scripts" / "site_template.html").read_text(encoding="utf-8")
    tabs = re.findall(r'<a href="#\w+" data-view="\w+">([^<]+)</a>', template)
    assert tabs == [SECTIONS[k] for k in sorted(SECTIONS)]
    named = re.findall(r"\b([1-6]) (Claims|What it means|Story|Explore|The seal|Reproduce)\b", " ".join(r[2] for r in table))
    assert named and all(SECTIONS[int(k)] == name for k, name in named)
    assert all(re.match(r"[1-6] ", row[2]) for row in table)
    for k, name in re.findall(r"\*\*Section ([1-6]), ([^.]+)\.\*\*", flat):
        assert SECTIONS[int(k)] == name
    assert "The page of a run has six sections" in flat and "Nine claims." in flat
    assert ("Claims 1 to 5 hold **design targets**: values the method was built to meet on synthetic data during its "
            "design. They are preliminary evidence; the confirmatory test is E6, whose analysis is pre-registered in "
            "`docs/prereg_e6.md`.") in flat
    assert "It has not been run yet." in flat
    site = load("scripts/build_site.py")
    assert site.OPEN_BY_DEFAULT is None and "Every claim is closed when the page loads" in flat
    assert f'"{site.PROTOTYPE_LABEL}"' in flat
    source = (ROOT / "scripts" / "build_site.py").read_text(encoding="utf-8")
    for heading in ("Where the data come from", "<h2>Commands</h2>", "What just ran", "<h2>This run ", "<h2>Licences</h2>"):
        assert heading in source, heading
    for heading in ("Where the data come from", "Commands", "What just ran", "This run", "Licences"):
        assert f'"{heading}"' in flat, heading


def test_every_file_the_note_names_exists_and_every_command_is_real(note, flat, table):
    run = load("run.py")
    names = set(re.findall(r"`([^`\n]+)`", note))
    written_by_the_run = {"site/index.html", "site/run_manifest.json", "site/run_log.txt"}
    commands = {n for n in names if n.startswith(("python3 ", "healthtwin "))}
    files = {n for n in names - commands if "/" in n or n.endswith((".txt", ".toml", ".py", ".md", ".json"))}
    assert written_by_the_run <= files
    for name in sorted(files - written_by_the_run):
        assert (ROOT / name).is_dir() if name.endswith("/") else (ROOT / name).is_file(), name
    assert commands == {"python3 run.py", "python3 run.py --full", "python3 run.py --strict", "healthtwin verify"}
    for command in commands - {"healthtwin verify"}:
        run.parse_args(command.split()[2:])
    assert 'sub.add_parser("verify"' in (ROOT / "src" / "healthtwin" / "cli.py").read_text(encoding="utf-8")
    others = names - files - commands
    assert others == {"refuted_if", "healthtwin-page", "--strict"}, others
    import tomllib
    claims = tomllib.loads((ROOT / "configs" / "claims.toml").read_text(encoding="utf-8"))["claim"]
    assert len(claims) == 9 and all(c["refuted_if"].strip() for c in claims)
    assert {c["kind"] for c in claims[:5]} == {"design target"} and [c["kind"] for c in claims[5:]] == [
        "pre-specified", "equality check", "equality check", "pre-specified"]
    by_quote = {row[0].strip('"'): row[4] for row in table}
    assert "e3_framing.json" in by_quote["against whom"] and "e5_crowd.json" in by_quote["what it means for one person over a lifetime"]
    assert "e1_validity.json" in by_quote["its cost in usefulness"]


def test_what_the_note_says_about_time_versions_and_ci_is_what_the_code_says(flat):
    run, site = load("run.py"), load("scripts/build_site.py")
    assert f"`python3 run.py --full` repeats the full experiments ({run.FULL_RUN_TIME})" in flat
    assert site.FULL_RUN_TIME == run.FULL_RUN_TIME
    assert "needs Python 3.11 or newer and nothing else" in flat and f"fixed by `{run.CONSTRAINTS}`" in flat
    assert ("tested with Python 3.11 and 3.13 on macOS and with Python 3.11 on Linux in CI; the pinned packages have "
            "wheels for 3.11 to 3.14.") in flat and run.PINNED_FOR == "Python 3.11 to 3.14"
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "name: healthtwin-page" in ci and "\n  page:\n" in ci and "retention-days: 90" in ci and "\nname: CI\n" in "\n" + ci
    assert 'the workflow "CI"' in flat and 'the job "page"' in flat and "keeps one for 90 days" in flat
    assert "60 persons over 2 years" in flat and run.PROFILES["quick"]["size"] == "60 persons, 2 years"
    assert "exit code 2" in flat and '"Target not met" or "Differs"' in flat


def test_the_relative_links_of_the_docs_go_to_files_that_exist():
    for doc in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            assert (doc.parent / target.split("#", 1)[0]).resolve().exists(), f"{doc.name}: {target}"
