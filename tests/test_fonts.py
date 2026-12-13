import ast
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "fonts"
LIMIT = 200 * 1024


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("subset_fonts", ROOT / "scripts" / "subset_fonts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_folder_holds_the_fonts_their_licences_and_nothing_else(script):
    names = {p.name for p in FONTS.iterdir()}
    assert names == set(script.FONTS) | {n for _, n in script.LICENCES.values()} | {"README.md"}
    for name in script.FONTS:
        assert (FONTS / name).read_bytes()[:4] == b"wOF2", name
    assert sum((FONTS / name).stat().st_size for name in script.FONTS) <= LIMIT


def test_the_readme_records_every_file_with_its_size_and_sha256(script):
    readme = (FONTS / "README.md").read_text()
    for name in script.FONTS:
        data = (FONTS / name).read_bytes()
        row = next(line for line in readme.splitlines() if line.startswith(f"| `{name}`"))
        assert f"| {len(data)} |" in row and hashlib.sha256(data).hexdigest() in row, name
    total = sum((FONTS / name).stat().st_size for name in script.FONTS)
    assert f"Together {total:,} bytes." in readme


def test_the_sources_are_the_official_releases_with_recorded_checksums(script):
    readme = (FONTS / "README.md").read_text()
    for name, (url, sha) in script.ARCHIVES.items():
        assert url in readme and sha in readme, name
        assert re.fullmatch(r"https://github\.com/(rsms/inter|floriankarsten/space-grotesk)/releases/download/.+\.zip", url)
    assert "JetBrains" not in readme


def test_each_typeface_has_its_open_font_licence_next_to_it(script):
    readme = (FONTS / "README.md").read_text()
    for owner, name in (("The Inter Project Authors", "Inter-OFL.txt"),
                        ("The Space Grotesk Project Authors", "SpaceGrotesk-OFL.txt")):
        text = (FONTS / name).read_text()
        assert owner in text.splitlines()[0] and "SIL OPEN FONT LICENSE Version 1.1" in text
        assert text.splitlines()[0].strip() in readme
        assert not re.search(r"with Reserved Font Name", text, flags=re.I)


def test_the_script_opens_no_connection_and_checks_the_archives(script, tmp_path):
    tree = ast.parse((ROOT / "scripts" / "subset_fonts.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert not imported & {"urllib", "http", "socket", "requests", "ssl", "subprocess", "ftplib"}
    wrong = tmp_path / "Inter-4.1.zip"
    wrong.write_bytes(b"not the archive")
    with pytest.raises(SystemExit, match="is not the recorded"):
        script.read_archive(wrong, "inter")


def test_the_page_build_does_not_need_the_subsetting_tools():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    runtime = " ".join(project["dependencies"] + project["optional-dependencies"]["proto"])
    assert "brotli" not in runtime and "fonttools" not in runtime
    assert any(d.startswith("brotli") for d in project["optional-dependencies"]["dev"])


def test_the_fonts_hold_the_characters_and_the_tabular_figures_the_page_uses(script):
    pytest.importorskip("brotli")
    ttlib = pytest.importorskip("fontTools.ttLib")
    for name, (_, _, weights) in script.FONTS.items():
        font = ttlib.TTFont(FONTS / name)
        chars = font.getBestCmap()
        assert all(ord(c) in chars for c in "Target met 0123456789 %.,:;()+-/"), name
        assert "tnum" in {r.FeatureTag for r in font["GSUB"].table.FeatureList.FeatureRecord}, name
        if weights:
            axis, = font["fvar"].axes
            assert (axis.axisTag, axis.minValue, axis.maxValue) == ("wght", *weights)
        assert "SIL Open Font License" in font["name"].getDebugName(13)
    assert "fontTools" in sys.modules
