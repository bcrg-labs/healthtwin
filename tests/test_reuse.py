import hashlib
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

LICENSE_TEXTS = {
    "Apache-2.0": "074e6e32c86a4c0ef8b3ed25b721ca23aca83df277cd88106ef7177c354615ff",
    "CC-BY-4.0": "d557539df68e771cc1eedcc91d13f70fca930e508d11eedcafa4b15db49e3744",
    "CC0-1.0": "a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499",
    "OFL-1.1": "8eea8287e5876b539670cadb82e99f9a7afddec6f6730811be1daf25d2e9bcfd",
}
OURS = "2026 HealthTwin contributors"
TAG = re.compile(r"SPDX-License-Identifier: ([A-Za-z0-9.+-]+)")
COPYRIGHT = re.compile(r"SPDX-FileCopyrightText: (.+?)\s*(?:-->)?$", flags=re.M)


def committed_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return sorted(p for p in out.decode().split("\0") if p and (ROOT / p).is_file())


def needs_no_tag(path: str) -> bool:
    return path.startswith("LICENSES/") or path == "LICENSE"


def header(path: str) -> tuple[str | None, str | None]:
    with open(ROOT / path, "rb") as f:
        top = f.read(1200)
    if b"\0" in top:
        return None, None
    lines = "\n".join(top.decode("utf-8", errors="replace").splitlines()[:6])
    licence, owner = TAG.search(lines), COPYRIGHT.search(lines)
    return (owner.group(1) if owner else None), (licence.group(1) if licence else None)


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


@pytest.fixture(scope="module")
def tables() -> list[dict]:
    doc = tomllib.loads((ROOT / "REUSE.toml").read_text(encoding="utf-8"))
    assert doc["version"] == 1 and set(doc) == {"version", "annotations"}
    for t in doc["annotations"]:
        t["paths"] = [t["path"]] if isinstance(t["path"], str) else list(t["path"])
        assert isinstance(t["SPDX-FileCopyrightText"], str) and isinstance(t["SPDX-License-Identifier"], str)
        assert set(t) <= {"path", "paths", "precedence", "SPDX-FileCopyrightText", "SPDX-License-Identifier", "SPDX-FileComment"}
    return doc["annotations"]


def table_of(path: str, tables: list[dict]) -> dict | None:
    covering = [t for t in tables if any(as_regex(g).fullmatch(path) for g in t["paths"])]
    return covering[-1] if covering else None


def expected(path: str) -> set[str]:
    if path.startswith("fonts/") and not path.endswith(".md"):
        return {"OFL-1.1"}
    if path.startswith("results/") or (path.startswith("data/") and path.endswith((".csv", ".json"))):
        return {"CC-BY-4.0", "CC0-1.0"}
    if path.endswith(".md") or path.startswith("figures/"):
        return {"CC-BY-4.0"}
    return {"Apache-2.0"}


def test_every_committed_file_has_a_licence_tag_of_the_right_kind(tables):
    untagged, twice, wrong, used = [], [], [], set()
    for path in committed_files():
        if needs_no_tag(path):
            continue
        owner, licence = header(path)
        table = table_of(path, tables)
        if licence and table and table.get("precedence") != "override":
            twice.append(path)
        if table:
            owner, licence = table["SPDX-FileCopyrightText"], table["SPDX-License-Identifier"]
        if not licence or not owner:
            untagged.append(path)
            continue
        used.add(licence)
        if licence not in expected(path):
            wrong.append(f"{path}: {licence}")
    assert not untagged, f"no licence tag and no copyright notice: {untagged}"
    assert not twice, f"tagged in the file and in REUSE.toml: {twice}"
    assert not wrong, f"a licence that the kind of the file does not allow: {wrong}"
    assert used == set(LICENSE_TEXTS)


def test_the_texts_of_the_licences_are_those_of_the_spdx_list_and_no_other_file_is_there():
    found = sorted(p.name for p in (ROOT / "LICENSES").iterdir())
    assert found == sorted(f"{name}.txt" for name in LICENSE_TEXTS)
    for name, digest in LICENSE_TEXTS.items():
        assert hashlib.sha256((ROOT / "LICENSES" / f"{name}.txt").read_bytes()).hexdigest() == digest, name
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")[:200]
    for name in ("Inter-OFL.txt", "SpaceGrotesk-OFL.txt"):
        assert "SIL Open Font License, Version 1.1" in (ROOT / "fonts" / name).read_text(encoding="utf-8")


def test_every_table_of_reuse_toml_covers_a_file_and_only_one_file_is_covered_twice(tables):
    files = [p for p in committed_files() if not needs_no_tag(p)]
    for t in tables:
        for glob in t["paths"]:
            assert any(as_regex(glob).fullmatch(p) for p in files), f"{glob} covers no committed file"
    several = [p for p in files if sum(any(as_regex(g).fullmatch(p) for g in t["paths"]) for t in tables) > 1]
    assert several == ["results/real/e4_real.json"]
    assert as_regex("figures/*.png").fullmatch("figures/headline.png") and not as_regex("figures/*.png").fullmatch("figures/a/b.png")
    assert as_regex("results/**").fullmatch("results/reference/full/results_extra.json")
    covered = sorted({p.split("/")[0] for p in files if table_of(p, tables)})
    assert covered == [".env.example", ".gitattributes", ".github", ".gitignore", ".zenodo.json", "CITATION.cff", "Makefile",
                       "README.md", "REUSE.toml", "configs", "constraints.txt", "data", "docs", "experiments", "figures",
                       "fonts", "pyproject.toml", "reference", "results", "run.py", "scripts", "src", "tests"]
    assert [p for p in files if p.startswith("data/") and table_of(p, tables)] == ["data/drand/quicknet.json"]
    in_the_file = [p for p in files if not table_of(p, tables)]
    assert in_the_file == ["data/drand/SOURCE.md", "data/real_sources.md", "data/synthea_events.csv", "data/synthea_params.csv",
                           "fonts/README.md"]
    assert all(header(p)[1] for p in in_the_file)


def test_what_is_ours_and_what_is_not(tables):
    drand = table_of("data/drand/quicknet.json", tables)
    assert drand["SPDX-License-Identifier"] == "CC0-1.0"
    assert drand["SPDX-FileCopyrightText"] == "2026 HealthTwin contributors (selection and format)"
    for said in ("public outputs of the drand quicknet network", "League of Entropy", "No rights are claimed in them"):
        assert said in drand["SPDX-FileComment"], said
    for font, text in (("fonts/Inter-400.woff2", "Inter-OFL.txt"), ("fonts/SpaceGrotesk-500-700.woff2", "SpaceGrotesk-OFL.txt")):
        owner = table_of(font, tables)["SPDX-FileCopyrightText"]
        first = (ROOT / "fonts" / text).read_text(encoding="utf-8").splitlines()[0]
        assert first in (f"Copyright (c) {owner}", f"Copyright {owner}") and table_of(f"fonts/{text}", tables)["SPDX-FileCopyrightText"] == owner
    real = table_of("results/real/e4_real.json", tables)
    assert real["SPDX-License-Identifier"] == "CC-BY-4.0" and "licensed under CC BY 4.0" in real["SPDX-FileComment"]
    source = (ROOT / "data" / "real_sources.md").read_text(encoding="utf-8")
    quoted = " ".join(line[2:] for line in source.split("Citation required by the terms of use:", 1)[1].splitlines()
                      if line.startswith("> "))
    assert quoted.startswith("Thambawita, V.,") and quoted.endswith("https://doi.org/10.1145/3339825.3394926")
    assert quoted in real["SPDX-FileComment"]
    for path in ("results/reproduce/e1_validity.json", "figures/headline.png", "run.py", "src/healthtwin/cli.py", "README.md"):
        assert table_of(path, tables)["SPDX-FileCopyrightText"] == OURS


def test_the_readme_and_the_page_say_which_licence_covers_what():
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    section = readme.split("## License", 1)[1]
    for said in ("Apache-2.0", "CC BY 4.0", "CC0 1.0", "SIL Open Font License 1.1", "`REUSE.toml`", "`LICENSES/`"):
        assert said in section, said
    page = (ROOT / "scripts" / "build_site.py").read_text(encoding="utf-8")
    card = page.split("<h2>Licences</h2>", 1)[1].split("</section>", 1)[0]
    for said in ("Apache-2.0", "CC BY 4.0", "CC0 1.0", "SIL Open Font License 1.1", "REUSE.toml"):
        assert said in card, said
