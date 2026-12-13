import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

MIN_PYTHON = (3, 11)
ROOT = Path(__file__).resolve().parent
INSTALL_TARGET = ".[proto]"
CONSTRAINTS = "constraints.txt"
PINNED_FOR = "Python 3.11 to 3.14"
NEEDED_MODULES = ("numpy", "scipy", "pandas", "cryptography", "matplotlib", "py_ecc", "healthtwin")
STEPS = 6
PROTOTYPE_FILES = ["packet.json", "verify.json", "tamper.json", "on_device_record.json", "contents.json"]

EXPERIMENTS = (
    ("e1_validity", "E1 validity: is an honest service ever accused?"),
    ("e2_frontier", "E2 frontier: how fast is each kind of use detected?"),
    ("feedback_strength", "Feedback: what if the person reacts to a value the service shows?"),
    ("e3_framing", "E3 framing: can a person frame an honest service?"),
    ("e5_crowd", "E5 crowd: groups of persons who pool their public evidence"),
    ("a5b_disclosure", "A5b: a cheating service that learns the nudge some days late"),
    ("negative_control", "Negative control: the audit run in the one way the design forbids"),
)
FULL_RUN_TIME = "about 20 minutes on a 10-core laptop; longer with fewer cores"
PROFILES = {
    "quick": dict(config="configs/quick.toml", size="60 persons, 2 years", usual="about 1 minute"),
    "reproduce": dict(config="configs/reproduce.toml", size="728 persons, 5 years",
                      usual="about 12 minutes on 10 cores, longer with fewer"),
}
PMDATA_NOTICE = (
    "PMData (Thambawita et al., MMSys 2020), from its official page https://datasets.simula.no/pmdata/",
    "Licence: Creative Commons Attribution 4.0 (CC BY 4.0). Size of the download: about 1.4 GB.",
    "It holds the wearable records of real participants. The page built from it must not be passed on.",
)
PMDATA_BYTES = 1416129266


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="run.py", description="HealthTwin in one command: set up, run the audit on synthetic data, "
                                   "run the sealed prototype and report on every claim.")
    ap.add_argument("--full", action="store_true",
                    help="the reproduce profile (728 persons, 5 years; %s) instead of the quick one" % FULL_RUN_TIME)
    ap.add_argument("--real", action="store_true",
                    help="add the real wearable data set PMData (CC BY 4.0); it is downloaded after a question, "
                         "and everything is written under site-real/")
    ap.add_argument("--page-only", action="store_true",
                    help="run nothing again: rebuild the page from the results of the last run")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in a browser")
    ap.add_argument("--strict", action="store_true",
                    help="end with exit code 2 when the verdict of a claim is \"Target not met\" or \"Differs\" "
                         "(without it such a verdict is a result to read and the exit code stays 0)")
    ap.add_argument("--_resumed", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_site", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.profile = "reproduce" if args.full else "quick"
    return args


def site_dir(args, root=ROOT):
    if args._site:
        return Path(args._site)
    return Path(root) / ("site-real" if args.real else "site")


def in_icloud_folder(root, home=None):
    if sys.platform != "darwin":
        return False
    root = Path(root).resolve()
    home = Path.home() if home is None else Path(home)
    drive = home / "Library" / "Mobile Documents"
    if drive in root.parents:
        return True
    for name in ("Desktop", "Documents"):
        if (home / name) in root.parents and (drive / "com~apple~CloudDocs" / name).exists():
            return True
    return False


def venv_dir(root=ROOT, home=None):
    root = Path(root)
    for name in (".venv.nosync", ".venv"):
        if (root / name).is_dir():
            return root / name
    return root / (".venv.nosync" if in_icloud_folder(root, home) else ".venv")


def venv_python(venv, windows=None):
    windows = (os.name == "nt") if windows is None else windows
    return Path(venv) / ("Scripts" if windows else "bin") / ("python.exe" if windows else "python")


def environment(prefix=None, windows=None):
    windows = (os.name == "nt") if windows is None else windows
    folder = rel(sys.prefix if prefix is None else prefix)
    command = folder.rstrip("/\\") + ("/Scripts/" if windows else "/bin/") + "healthtwin"
    return {"folder": folder, "healthtwin": command.replace("/", "\\") if windows else command}


def python_is_new_enough(version=None):
    return tuple((version or sys.version_info)[:2]) >= MIN_PYTHON


def scrub(text, root=ROOT, home=None, site=None):
    home = str(Path.home() if home is None else home)
    text = text.replace(str(root), "<repo>")
    if site is not None:
        text = text.replace(str(site), "<site>")
    return text.replace(home, "~") if len(home) > 1 else text


class Log(object):
    def __init__(self, path, append=False, echo=True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        if not append:
            self.path.write_text("", encoding="utf-8")

    def _write(self, text):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(scrub(text, site=self.path.parent) + "\n")

    def say(self, text=""):
        if self.echo:
            print(text, flush=True)
        self._write(text)

    def note(self, text):
        self._write(text)

    def run(self, cmd, cwd=ROOT, env=None):
        self.note("$ " + " ".join(str(c) for c in cmd))
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=child_env(env), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        tail = []
        for line in proc.stdout:
            line = line.rstrip("\n")
            self.note("  " + line)
            tail = (tail + [line])[-25:]
        return proc.wait(), tail

    def failed(self, what, tail):
        self.say("")
        self.say("FAILED: " + what)
        for line in tail:
            self.say("    " + line)
        self.say("The full output is in " + rel(self.path))


def child_env(env=None):
    out = dict(os.environ if env is None else env)
    out["PYTHONUTF8"] = "1"
    return out


def tolerant_output():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def rel(path, root=ROOT):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)


def seconds(t):
    return "%.0f s" % t if t >= 10 else "%.1f s" % t


def step_line(k, title, sentence):
    return "[%d/%d] %s: %s" % (k, STEPS, title, sentence)


def real_data_setting():
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from healthtwin.config import REAL_DIR_VAR, load_env
        value = load_env().get(REAL_DIR_VAR, "").strip()
    finally:
        sys.path.remove(str(ROOT / "src"))
    return Path(value).expanduser() if value else None


def explain_real_setting():
    return ["--real needs a folder for the real data, outside this repository, and none is set.",
            "  1. Copy .env.example to .env (it is never committed).",
            "  2. Set HEALTHTWIN_REAL_DIR in it to an empty folder of your choice with 1.5 GB free.",
            "  3. Run the command again.",
            "Nothing was downloaded and nothing was run."]


def environment_is_ready(python):
    if not Path(python).is_file():
        return False
    code = ("import %s, pathlib; print(pathlib.Path(healthtwin.__file__).resolve())" % ", ".join(NEEDED_MODULES))
    try:
        out = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and (ROOT / "src").resolve() in Path(out.stdout.strip()).parents


def set_up(args, log):
    log.say(step_line(1, "Environment", "a virtual environment inside this folder, with the packages HealthTwin "
                                        "needs (seconds once it exists; a minute or two for the first install, "
                                        "which downloads them)"))
    venv = venv_dir()
    python = venv_python(venv)
    if not python.is_file():
        log.say("  creating %s with Python %s" % (rel(venv), platform.python_version()))
        code, tail = log.run([sys.executable, "-m", "venv", venv])
        if code != 0 or not python.is_file():
            log.failed("the virtual environment could not be created (on Debian or Ubuntu, "
                       "install the python3-venv package)", tail)
            return None
    if environment_is_ready(python):
        log.say("  %s is ready; nothing to install" % rel(venv))
        return python
    log.say("  installing the packages into %s (this is the only step that uses the network)" % rel(venv))
    code, tail = log.run([python, "-m", "pip", "install", "--disable-pip-version-check", "-c", CONSTRAINTS,
                          "-e", INSTALL_TARGET])
    if code != 0 or not environment_is_ready(python):
        log.failed("the packages could not be installed. Their versions are fixed in %s; ready-made packages of "
                   "those versions exist for %s (this is Python %s)"
                   % (CONSTRAINTS, PINNED_FOR, platform.python_version()), tail)
        return None
    return python


def pinned(path=None):
    out = {}
    with open(str(path or ROOT / CONSTRAINTS), encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                name, version = line.split("==", 1)
                out[package_name(name)] = version.strip()
    return out


def package_name(name):
    out = name.strip().lower()
    for sign in ("_", "."):
        out = out.replace(sign, "-")
    while "--" in out:
        out = out.replace("--", "-")
    return out


def packages(installed=None):
    if installed is None:
        from importlib import metadata
        installed = {}
        for dist in metadata.distributions():
            if dist.metadata["Name"]:
                installed[package_name(dist.metadata["Name"])] = dist.version
    differ = {}
    for name, version in sorted(pinned().items()):
        if name in installed and installed[name] != version:
            differ[name] = {"installed": installed[name], "pinned": version}
    return {"constraints": CONSTRAINTS, "as_pinned": not differ, "differ": differ}


def run_experiments(args, log, python, run_dir):
    profile = PROFILES[args.profile]
    out = run_dir / args.profile
    log.say(step_line(2, "Experiments", "simulated services, honest and cheating, are audited on synthetic "
                                        "persons (%s); every experiment is seeded (%s)"
                      % (profile["size"], profile["usual"])))
    for name, sentence in EXPERIMENTS:
        t0 = time.time()
        code, tail = log.run([python, "experiments/%s.py" % name, "--config", profile["config"], "--out", out])
        if code != 0:
            log.failed("experiment %s" % name, tail)
            return False
        log.say("  %-70s %8s" % (sentence, seconds(time.time() - t0)))
    return True


def run_prototype(args, log, python, run_dir):
    out = run_dir / "proto"
    log.say(step_line(3, "Prototype", "the twin, a cheating insurer and the auditor exchange 60 days of messages "
                                      "over HTTP on this machine, with real drand rounds read from data/drand; "
                                      "then the packet is checked with healthtwin verify, and the same days are "
                                      "computed once more with the code of the experiments (about 45 s). This part "
                                      "is a prototype: its cryptography has not been independently audited."))
    code, tail = log.run([python, "-m", "healthtwin.cli", "proto", "--out", out])
    if code != 0:
        log.failed("the prototype", tail)
        return None
    code, tail = log.run([python, "-m", "healthtwin.cli", "verify", out / "packet.json", "--json", out / "verify.json"])
    doc = json.loads((out / "timings.json").read_text(encoding="utf-8"))
    v = doc["verdict"]
    result = dict(packet_valid=bool(v["valid"]), public_e_value=v["e_value"], public_alarm=bool(v["alarm"]),
                  verify_exit_code=code, audit_days=doc["audit_days"], seed=doc["seed"],
                  verify_equals_the_auditor=doc["verified_again_with_healthtwin_verify"]["equals_the_auditor"])
    log.say("  packet %s; public vault (e-value) %.3g, %s; healthtwin verify %s"
            % ("valid" if result["packet_valid"] else "INVALID", result["public_e_value"],
               "alarm" if result["public_alarm"] else "no alarm in 60 days",
               "accepts it and gives the same value" if code == 0 and result["verify_equals_the_auditor"]
               else "does NOT agree"))
    if code != 0 or not result["packet_valid"]:
        log.failed("the packet of the prototype is not valid", tail)
        return None
    equality = prototype_equality(args, log, python, run_dir)
    if equality is None:
        return None
    result["equality"] = equality
    return result


def prototype_equality(args, log, python, run_dir):
    out = run_dir / "proto"
    runs = [out]
    if args.full:
        long_run = run_dir / "proto_730"
        log.say("  --full: the prototype once more over 730 audit days with the constants of the experiments "
                "(180 warm-up days, private windows of 35 and 120 days; about 5 minutes)")
        code, tail = log.run([python, "-m", "healthtwin.cli", "proto", "--out", long_run, "--constants", "experiment",
                              "--days", "730"])
        if code != 0:
            log.failed("the prototype over 730 audit days", tail)
            return None
        runs.append(long_run)
    cmd = [python, "experiments/proto_equality.py"]
    for folder in runs:
        cmd += ["--run", folder]
    code, tail = log.run(cmd + ["--out", out / "equality.json"])
    if code != 0 or not (out / "equality.json").is_file():
        log.failed("the comparison of the prototype with the code of the experiments", tail)
        return None
    doc = json.loads((out / "equality.json").read_text(encoding="utf-8"))
    days = [r["audit_days"] for r in doc["runs"]]
    log.say("  the same audit computed with the code of the experiments (%s audit days): %d numbers compared, %s"
            % (" and ".join(str(d) for d in days), doc["numbers_compared"],
               "all equal" if doc["all_equal"] else "%d DIFFER" % doc["numbers_differing"]))
    return {"all_equal": doc["all_equal"], "numbers_compared": doc["numbers_compared"],
            "numbers_differing": doc["numbers_differing"], "audit_days": days}


def tamper_check(args, log, python, run_dir):
    out = run_dir / "proto"
    log.say(step_line(4, "Tamper check", "five altered copies of the evidence packet are made in a temporary folder "
                                         "and given to the verifier of healthtwin verify; configs/tamper.toml says which "
                                         "rules must refuse each. Then the packet is searched for the heart rate and "
                                         "the nudge (about 15 s, longer with few processor cores)"))
    code, tail = log.run([python, "-m", "healthtwin.proto.tamper", "--packet", out / "packet.json",
                          "--verdict", out / "verify.json", "--out", out / "tamper.json"])
    if code != 0 or not (out / "tamper.json").is_file():
        log.failed("the tamper check", tail)
        return None
    doc = json.loads((out / "tamper.json").read_text(encoding="utf-8"))
    for k, row in enumerate(doc["copies"], start=1):
        log.say("  %d. %-52s %s" % (k, row["title"] + ":", ("refused under " + ", ".join(row["rules"])) if row["refused"]
                                    else "ACCEPTED by the verifier"))
    log.say("  %d of %d altered copies refused as specified; the unaltered copy is %s"
            % (doc["refused_as_specified"], doc["of"], "valid" if doc["unaltered_valid"] else "NOT valid"))
    code, tail = log.run([python, "-m", "healthtwin.proto.contents", "--run", out, "--out", out / "contents.json"])
    if code != 0 or not (out / "contents.json").is_file():
        log.failed("the check of what the packet holds", tail)
        return None
    holds = json.loads((out / "contents.json").read_text(encoding="utf-8"))
    log.say("  the packet holds %d series of numbers; %s" % (
        holds["series_of_numbers_in_the_packet"],
        "none is the true heart rate, the heart rate that was sent or the nudge"
        if holds["nothing_of_the_record_is_in_the_packet"] else "FOUND in it: %s" % holds["found"]))
    return {"refused_as_specified": doc["refused_as_specified"], "of": doc["of"],
            "unaltered_valid": doc["unaltered_valid"], "altered_audit_day": doc["altered_day"]["audit_day"],
            "packet_holds_nothing_of_the_twins_record": holds["nothing_of_the_record_is_in_the_packet"]}


def rerun_check(args, log, run_dir):
    from healthtwin import rerun
    log.say(step_line(5, "Re-run check", "the numbers of this run against the committed results of the same "
                                         "profile (results/%s); a difference tells about the platform and is "
                                         "not a failure (under a second)" % args.profile))
    names = ["%s.json" % name for name, _ in EXPERIMENTS]
    check = rerun.compare_folders(run_dir / args.profile, ROOT / "results" / args.profile, names)
    check["profile"] = args.profile
    check["summary"] = rerun.summary(check)
    log.say("  experiments: " + check["summary"])
    for name, row in check["files"].items():
        log.note("  %s: %s" % (name, json.dumps(row)))
    proto = rerun.compare_folders(run_dir / "proto", ROOT / "results" / "proto",
                                  PROTOTYPE_FILES + (["equality.json"] if args.full else []))
    proto["summary"] = rerun.summary(proto)
    log.say("  prototype (evidence packet, verdict of the verifier, tamper check, the twin's own record%s): %s"
            % (", comparison with the code of the experiments" if args.full else "", proto["summary"]))
    check["prototype_files"] = proto
    return check


def build_page(args, log, site):
    log.say(step_line(6, "Page", "one file that works offline: the claims with their verdicts, what the privacy claim "
                                 "means, the story, the seal as this run checked it, and how to reproduce (a few "
                                 "seconds)"))
    cmd = [sys.executable, "scripts/build_site.py", "--site", site] + (["--real"] if args.real else [])
    code, tail = log.run(cmd)
    page = site / "index.html"
    if code != 0 or not page.is_file():
        log.failed("the page could not be built", tail)
        return None
    return page


def claim_lines(args, run_dir):
    from healthtwin import claims as cl
    cf = cl.load(ROOT / "configs" / "claims.toml")
    mine, committed = cl.Results(run_dir), cl.Results(ROOT / "results")
    full = args.profile == cf.verdict_profile
    this_run = cl.evaluate(cf, mine, args.profile)
    reference = cl.evaluate(cf, committed, cf.verdict_profile)
    if full:
        head = ["Verdicts are this run's own (%s). The committed results stand next to them."
                % PROFILES[args.profile]["size"]]
    else:
        head = ["Verdicts come from the committed full run (results/%s: %s)."
                % (cf.verdict_profile, PROFILES[cf.verdict_profile]["size"]),
                "This run used the quick profile (%s). Its numbers are noisy: they are shown next to"
                % PROFILES["quick"]["size"],
                "each verdict and never change it. Run with --full to get verdicts from your own machine."]
    lines, data = [], []
    for k, (own, ref) in enumerate(zip(this_run, reference), start=1):
        decisive, other = (own, ref) if full else (ref, own)
        word = cl.verdict(cf, decisive) or "no verdict (%s)" % (decisive.why_not or "no result")
        if full:
            side = "committed: %s" % (cl.verdict(cf, other) or "no verdict (%s)" % (other.why_not or "no result"))
        else:
            side = "this run: %s" % cl.numbers_line(cf, other)
        lines.append("  %d. %s: %s. %s" % (k, own.claim.title, word, side[0].upper() + side[1:] + "."))
        data.append({"id": own.claim.id, "title": own.claim.title, "kind": own.claim.kind,
                     "verdict": cl.verdict(cf, decisive),
                     "verdict_from": "this run" if full else "committed results",
                     "this_run": cl.to_json(cf, own), "committed": cl.to_json(cf, ref)})
    return head, lines, data, cf


def negative_verdicts(data, cf):
    negative = (cf.meta["verdict_not_met"], cf.meta["verdict_differs"])
    return [d for d in data if d["verdict"] in negative]


def strict_exit(args, log, data, cf):
    bad = negative_verdicts(data, cf)
    if not args.strict or not bad:
        return 0
    log.say("--strict: %d claim%s with the verdict %s; exit code 2."
            % (len(bad), "" if len(bad) == 1 else "s", " or ".join(sorted({'"%s"' % d["verdict"] for d in bad}))))
    return 2


def git_state(root=ROOT):
    def git(*a):
        try:
            out = subprocess.run(["git"] + list(a), cwd=str(root), capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout if out.returncode == 0 else None

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    return {"commit": commit.strip() if commit else None, "dirty": None if status is None else bool(status.strip())}


def versions():
    out = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    for name in ("numpy", "scipy"):
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    return out


def seeds(profile):
    import tomllib
    with open(ROOT / PROFILES[profile]["config"], "rb") as f:
        doc = tomllib.load(f)
    out = {}
    for table, values in doc.items():
        if isinstance(values, dict):
            for key, value in values.items():
                if key == "seed" or key.endswith("_seed"):
                    out["%s.%s" % (table, key)] = value
    return out


def sha256_of(paths, base):
    out = {}
    for path in paths:
        if Path(path).is_file():
            out[Path(path).relative_to(base).as_posix()] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return out


def utc(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_manifest(args, site, started, ended, steps, claims_data, cf, rerun, prototype, status, tamper=None):
    run_dir = site / "run"
    names = cf.result_files()
    mine = [run_dir / n if "/" in n else run_dir / args.profile / n for n in names]
    mine += sorted((run_dir / args.profile).glob("*.json")) + sorted((run_dir / "proto").glob("*.json"))
    mine += sorted((run_dir / "proto_730").glob("*.json"))
    mine.append(run_dir / "page_data.json")
    committed = [ROOT / "results" / n if "/" in n else ROOT / "results" / cf.verdict_profile / n for n in names]
    committed += [ROOT / "results" / args.profile / ("%s.json" % name) for name, _ in EXPERIMENTS]
    return {
        "manifest_version": 1,
        "command": "run.py" + "".join(" " + f for f, on in (("--full", args.full), ("--real", args.real),
                                                             ("--page-only", args.page_only),
                                                             ("--no-open", args.no_open),
                                                             ("--strict", args.strict)) if on),
        "status": status,
        "git": git_state(),
        "versions": versions(),
        "environment": environment(),
        "packages": packages(),
        "profile": args.profile,
        "profile_size": PROFILES[args.profile]["size"],
        "data": "synthetic and real (PMData); do not redistribute" if args.real else "synthetic only",
        "network": "pip install on the first run" + ("; the PMData download" if args.real else "")
                   + "; no experiment and no part of the prototype opens a connection to another machine",
        "seeds": dict(seeds(args.profile), **({"prototype.seed": prototype["seed"]} if prototype else {})),
        "started_utc": utc(started), "ended_utc": utc(ended), "seconds": round(ended - started, 1),
        "steps": steps,
        "prototype": prototype,
        "tamper_check": tamper,
        "rerun_check": rerun,
        "claims": claims_data,
        "results_files_sha256": {"this_run": sha256_of(dict.fromkeys(mine), site),
                                 "committed": sha256_of(dict.fromkeys(committed), ROOT)},
    }


def write_manifest(site, manifest):
    path = site / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return path


def real_data_present(folder):
    pm = Path(folder) / "pmdata"
    archive = pm / "pmdata.zip"
    return (archive.is_file() and archive.stat().st_size == PMDATA_BYTES
            and any(pm.glob("**/fitbit/resting_heart_rate.json")))


def get_real_data(args, log, python, run_dir, ask=input):
    folder = real_data_setting()
    log.say("Real data: " + PMDATA_NOTICE[0])
    for line in PMDATA_NOTICE[1:]:
        log.say("  " + line)
    if real_data_present(folder):
        log.say("  the data are already in the folder named by HEALTHTWIN_REAL_DIR; nothing is downloaded")
    else:
        if not sys.stdin or not sys.stdin.isatty():
            log.say("  The download needs a yes from a person, and this run has no terminal to ask on.")
            log.say("  Run scripts/get_real_data.sh by hand, then this command again.")
            return False
        if ask("  Download it now into the folder named by HEALTHTWIN_REAL_DIR? [y/N] ").strip().lower() not in ("y", "yes"):
            log.say("  not downloaded; stopping here")
            return False
        bash = shutil.which("bash")
        if bash is None:
            log.say("  scripts/get_real_data.sh needs bash, curl and unzip (on Windows: Git Bash or WSL)")
            return False
        t0 = time.time()
        code, tail = log.run([bash, "scripts/get_real_data.sh"])
        if code != 0:
            log.failed("the download of PMData", tail)
            return False
        log.say("  downloaded and checked against the recorded SHA-256 (%s)" % seconds(time.time() - t0))
    t0 = time.time()
    code, tail = log.run([python, "experiments/e4_real.py", "--out", run_dir / "real"])
    if code != 0:
        log.failed("experiment E4 on the real data", tail)
        return False
    log.say("  %-70s %8s" % ("E4 real spectra: the same audit on real wearable series", seconds(time.time() - t0)))
    return True


def run_inside(args, log, started, env_seconds):
    site = site_dir(args)
    run_dir = site / "run"
    python = sys.executable
    steps = [{"step": "environment", "seconds": round(env_seconds, 1)}]
    prototype = rerun = tamper = None
    other = packages()["differ"]
    if other:
        log.say("  note: %d package%s of this environment differ%s from %s (%s); the numbers of this run may "
                "differ in their last digits from the committed ones"
                % (len(other), "" if len(other) == 1 else "s", "s" if len(other) == 1 else "", CONSTRAINTS,
                   ", ".join("%s %s, pinned %s" % (n, d["installed"], d["pinned"]) for n, d in sorted(other.items()))))

    def timed(name, fn, *a):
        t0 = time.time()
        result = fn(*a)
        steps.append({"step": name, "seconds": round(time.time() - t0, 1)})
        return result

    def finish(status):
        head, lines, data, cf = claim_lines(args, run_dir)
        manifest = build_manifest(args, site, started, time.time(), steps, data, cf, rerun, prototype, status, tamper)
        path = write_manifest(site, manifest)
        return head, lines, path, data, cf

    if args.page_only:
        old = site / "run_manifest.json"
        if not old.is_file():
            log.say("--page-only needs the results of an earlier run, and %s holds none. "
                    "Run the command once without --page-only." % rel(site))
            return 1
        args.profile = json.loads(old.read_text(encoding="utf-8"))["profile"]
        args.full = args.profile == "reproduce"
        log.say("Steps 2 to 5 are skipped: the results of the last run (%s profile) are used as they are."
                % args.profile)
        page = timed("page", build_page, args, log, site)
        if page is None:
            return 1
        head, lines, data, cf = claim_lines(args, run_dir)
        report(log, site, head, lines, None, started, page)
        open_page(args, page)
        return strict_exit(args, log, data, cf)

    if run_dir.exists():
        shutil.rmtree(run_dir)
    if not timed("experiments", run_experiments, args, log, python, run_dir):
        finish("failed in the experiments")
        return 1
    if args.real and not timed("real data", get_real_data, args, log, python, run_dir):
        finish("stopped at the real data")
        return 1
    prototype = timed("prototype", run_prototype, args, log, python, run_dir)
    if prototype is None:
        finish("failed in the prototype")
        return 1
    tamper = timed("tamper check", tamper_check, args, log, python, run_dir)
    if tamper is None:
        finish("failed in the tamper check")
        return 1
    rerun = timed("re-run check", rerun_check, args, log, run_dir)
    finish("complete")
    page = timed("page", build_page, args, log, site)
    if page is None:
        finish("failed in the page")
        return 1
    head, lines, manifest_path, data, cf = finish("complete")
    report(log, site, head, lines, manifest_path, started, page)
    open_page(args, page)
    return strict_exit(args, log, data, cf)


def open_page(args, page):
    if not args.no_open:
        import webbrowser
        webbrowser.open(Path(page).resolve().as_uri())


def report(log, site, head, lines, manifest_path, started, page=None):
    log.say("")
    log.say("What the results say about each claim (configs/claims.toml)")
    for line in head:
        log.say("  " + line)
    log.say("")
    for line in lines:
        log.say(line)
    log.say("")
    if page is not None:
        log.say("The page:             %s (open it in a browser; it needs no network)" % rel(page))
    log.say("Results of this run:  %s/" % rel(site / "run"))
    if manifest_path is not None:
        log.say("Manifest:             %s (commit, versions, seeds, times, SHA-256 of every results file)"
                % rel(manifest_path))
    log.say("Full output:          %s" % rel(log.path))
    log.say("Done in %s." % seconds(time.time() - started))


def main(argv=None):
    tolerant_output()
    args = parse_args(argv)
    if not python_is_new_enough():
        print("HealthTwin needs Python %d.%d or newer; this is Python %s.\nInstall a newer Python and run the "
              "command with it, for example: python3.12 run.py" % (MIN_PYTHON + (platform.python_version(),)))
        return 1
    site = site_dir(args)
    if args._resumed is not None:
        started, env_seconds = (float(x) for x in args._resumed.split(","))
        return run_inside(args, Log(site / "run_log.txt", append=True), started, env_seconds)

    if args.real and real_data_setting() is None:
        print("\n".join(explain_real_setting()))
        return 1
    started = time.time()
    log = Log(site / "run_log.txt", append=args.page_only)
    log.say("HealthTwin: %s" % ("the page, from the results of the last run" if args.page_only else
                              "one run in the %s profile (%s)" % (args.profile, PROFILES[args.profile]["size"])))
    log.note("started %s; %s" % (utc(started), platform.platform()))
    python = set_up(args, log)
    if python is None:
        return 1
    env_seconds = time.time() - started
    argv = list(sys.argv[1:] if argv is None else argv) + ["--_resumed", "%r,%r" % (started, env_seconds)]
    return subprocess.call([str(python), str(ROOT / "run.py")] + argv, cwd=str(ROOT), env=child_env())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. What was written so far is under site/; run the command again to start over.")
        sys.exit(130)
