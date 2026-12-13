import json
import re
import tomllib
from pathlib import Path

import healthtwin

ROOT = Path(__file__).resolve().parents[1]
AFFILIATION = "Edinburgh Napier University, School of Computing, Engineering and the Built Environment"
AUTHORS = [("Özcan", "Abdullah Veli"), ("Canberk", "Berk"), ("Buchanan", "William J."), ("Cakir", "Lal Verda")]


def value(text: str) -> str:
    text = text.strip()
    return json.loads(text) if text.startswith('"') else text


def cff() -> dict:
    lines = [l for l in (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#")]
    out, key = {}, None
    for line in lines:
        top = re.match(r"([a-z-]+):(.*)$", line)
        if top:
            key = top.group(1)
            out[key] = value(top.group(2)) if top.group(2).strip() not in ("", ">-") else []
        elif key in ("authors", "keywords", "references", "abstract"):
            out[key].append(line)
    out["abstract"] = [" ".join(p.split()) for p in "\n".join(out["abstract"]).split("\n\n")]
    out["keywords"] = [value(l.strip()[2:]) for l in out["keywords"]]
    people, block = [], out["authors"]
    for line in block:
        item = re.match(r"\s+(- )?([a-z-]+): (.*)$", line)
        if item.group(1):
            people.append({})
        people[-1][item.group(2)] = value(item.group(3))
    out["authors"] = people
    return out


def zenodo() -> dict:
    return json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))


def test_the_citation_file_has_what_the_format_requires():
    c = cff()
    assert c["cff-version"] == "1.2.0" and c["type"] == "software"
    assert c["message"] == "If you use this software, please cite it using the metadata from this file."
    assert c["title"] and c["authors"]
    assert set(c) == {"cff-version", "message", "type", "title", "abstract", "authors", "version", "license",
                      "repository-code", "keywords", "references"}
    assert c["repository-code"] == "https://github.com/bcrg-labs/healthtwin"


def test_the_authors_are_the_same_four_in_the_same_order_in_both_files():
    c, z = cff(), zenodo()
    assert [(a["family-names"], a["given-names"]) for a in c["authors"]] == AUTHORS
    assert [p["name"] for p in z["creators"]] == [f"{family}, {given}" for family, given in AUTHORS]
    assert all(a["affiliation"] == AFFILIATION for a in c["authors"])
    assert all(p["affiliation"] == AFFILIATION for p in z["creators"])
    for a, p in zip(c["authors"], z["creators"]):
        assert ("orcid" in a) == ("orcid" in p)
        if "orcid" in a:
            assert re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", p["orcid"]) and a["orcid"] == "https://orcid.org/" + p["orcid"]
        assert set(a) <= {"family-names", "given-names", "affiliation", "orcid"}
        assert set(p) <= {"name", "affiliation", "orcid"}
    for name in ("CITATION.cff", ".zenodo.json"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]", text), name


def test_title_version_licence_keywords_and_abstract_agree_everywhere():
    c, z = cff(), zenodo()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert c["version"] == z["version"] == project["version"] == healthtwin.__version__ == "0.3.0"
    assert c["license"] == z["license"] == project["license"] == "Apache-2.0"
    assert c["title"] == z["title"] == "HealthTwin: Verifiable Personal Digital Twin Assistant for Next Generation Health Systems"
    assert c["keywords"] == z["keywords"] and len(c["keywords"]) == len(set(c["keywords"])) == 9
    readme = (ROOT / "README.md").read_text(encoding="utf-8").split("# HealthTwin\n", 1)[1].split("\n## ", 1)[0]
    paragraphs = [" ".join(p.split()) for p in readme.strip().split("\n\n")]
    assert paragraphs[0] == f"**{c['title']}**" and project["description"].startswith(c["title"] + ". ")
    first_two = paragraphs[1:3]
    assert c["abstract"] == first_two
    assert z["description"] == "".join(f"<p>{p}</p>" for p in first_two)
    assert z["upload_type"] == "software" and z["access_right"] == "open"
    assert set(z) == {"title", "description", "upload_type", "access_right", "creators", "version", "license", "keywords",
                      "related_identifiers"}


def test_the_real_data_set_is_named_as_a_reference_in_both_files():
    doi = "10.1145/3339825.3394926"
    assert zenodo()["related_identifiers"] == [{"identifier": f"https://doi.org/{doi}", "relation": "references"}]
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    reference = text.split("references:", 1)[1]
    assert f"doi: {doi}" in reference and 'title: "PMData: A Sports Logging Dataset"' in reference
    source = (ROOT / "data" / "real_sources.md").read_text(encoding="utf-8")
    cite = " ".join(l[2:] for l in source.split("Citation required by the terms of use:", 1)[1].splitlines() if l.startswith("> "))
    people = list(zip(re.findall(r'- family-names: "([^"]+)"', reference), re.findall(r'given-names: "([^"]+)"', reference)))
    names = cite.split(" PMData: A Sports Logging Dataset.")[0].replace(", and ", ", ").split(", ")
    cited = [(names[k], names[k + 1] if names[k + 1].endswith(".") else names[k + 1] + ".") for k in range(0, len(names), 2)]
    assert len(people) == 26 and people == cited
    assert people[0] == ("Thambawita", "V.") and people[-1] == ("Halvorsen", "P.")


def test_the_readme_says_how_to_cite_and_names_both_files():
    assert "notes" not in zenodo()
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "How to cite" in re.findall(r"^## (.+)$", text, flags=re.M)
    section = " ".join(text.split("## How to cite", 1)[1].split("\n## ", 1)[0].split())
    assert "`CITATION.cff`" in section and "`.zenodo.json`" in section
