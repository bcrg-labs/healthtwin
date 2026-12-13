# HealthTwin

**HealthTwin: Verifiable Personal Digital Twin Assistant for Next Generation Health Systems**

HealthTwin is a person-side audit of whether a service uses a health field that the
person's digital twin shares with it.

The twin adds a small, sealed, keyed dither to the resting heart rate it sends. An
anytime-valid e-process then tests whether the service's daily outputs move with that
dither. Validity comes from the randomness the twin itself draws, not from a model of
the person or of the service.

## Run it

```sh
python3 run.py          # on Windows: py run.py
```

Python 3.11 or newer is all it needs: no data, no settings file, no account. Tested with
Python 3.11 and 3.13 on macOS and with Python 3.11 on Linux in CI; the pinned packages
have wheels for 3.11 to 3.14. The first run makes a virtual environment inside the
folder and installs the packages in the versions fixed by `constraints.txt`; that is
its only use of the network. The rest takes about 2 minutes on a laptop, and you will
see:

- **in the terminal**, six steps, each with one sentence that says what it does: the
  audit of simulated services on synthetic persons, the sealed prototype, five altered
  evidence packets given to the verifier, the comparison with the committed numbers.
  It ends with one line per claim and its verdict;
- **in the browser**, one page that works offline, `site/index.html`. Its first screen
  draws the idea in three steps and gives each of the nine claims one line with its
  result and its verdict; a click on a claim opens its target, the numbers and the
  checks. The page also says what the privacy claim means, tells the story in eight
  scenes, lets you follow one person day by day, shows the sealed protocol as the run
  checked it, and says how to reproduce everything.

![The first screen of the page: the question, the idea in three steps, how many claims meet their target, one line on what just ran, and the nine claims, each with its result in one line and its verdict](figures/page_claims.png)

*The first screen of the page after `python3 run.py`, in a window of 1280 by 800:
the idea, the nine claims and whether they held. Every person
is synthetic and every service is simulated.*

`python3 run.py --full` (about 20 minutes on a 10-core laptop; longer with fewer cores)
repeats the full experiments, so that the verdicts come from your own run. To look at
the page without running anything, take the artifact `healthtwin-page` of the latest run
of the workflow "CI" on GitHub, unpack it and open `site/index.html`.

Reviewing HealthTwin for the call "Verifiable privacy for digital health twins"?
[docs/for_reviewers.md](docs/for_reviewers.md) maps each request of the call to a
section of the page, a command and a file. What the command does in detail, and its
other flags, is under [Commands](#commands).

## Status

Early research code. The package is ported from a seeded reference simulation
(`reference/redteam_sim.py` and two supplementary scripts) and reproduces its
numbers exactly when run in the reference profile. Nothing here is ready for real use.

Done so far:

- stream generators: the reference one, and one driven by Synthea records on a real
  calendar (`data/synthea_params.csv`, `data/synthea_events.csv`);
- simulated honest and cheating services;
- the keyed two-layer dither, whose innovations come from a secret key and a public
  beacon;
- the public tier (same-day bets, verifiable by a third party) and the private tier
  (delayed bets on the person's device over a 120-day window), the passive baseline,
  the feedback check and crowd pooling;
- the sealed protocol at simulation level: key commitment, beacon, signed receipts and
  input cut-off statements, the evidence packet and its verification;
- the false-accusation attacks and the rules that close them;
- replay of real wearable data (PMData) through the same code;
- experiments E1 (validity), E2 (detection frontier), E3 (framing), E4 (real spectra)
  and E5 (crowd), a feedback-strength sweep, a negative control (the audit run with
  the sent value in its model of the score, which the design forbids), a story figure,
  a headline figure, one command that runs everything and builds an offline page, and a
  command line.

Not done yet: the blind-service experiment (E6; drafts of its interface page,
pre-registration and analysis script are in `docs/` and `experiments/`).

**Prototype with real cryptography (version 0.2).** Next to the simulated protocol
there is an end-to-end prototype: real rounds of the drand quicknet beacon, verified
offline; a verifiable random function (ECVRF, RFC 9381) in place of the keyed hash;
and a twin, a service and an auditor that talk over HTTP on one machine. **It is a
prototype, and its cryptography has not been independently audited.** The
experiments E1 to E5 do not use it and their numbers are unchanged. See
`docs/prototype.md`.

## Setup

Python 3.11 or newer. Tested with Python 3.11 and 3.13 on macOS and with Python 3.11 on
Linux in CI; the pinned packages have wheels for 3.11 to 3.14. `pyproject.toml` names
the packages HealthTwin needs, and `constraints.txt` fixes the exact version of each of
them and of everything they bring along: the versions with which the committed results
were made. `python3 run.py` installs with that file by itself; by hand:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -c constraints.txt -e ".[dev]"
git config core.hooksPath scripts/git-hooks
cp .env.example .env    # then edit the paths; .env is never committed
```

## Commands

```sh
python3 run.py   # everything in one command (about 2 minutes after the first install); see below
make test        # the test suite (about 4 minutes); pure Python, no browser, no network
make test-page   # the tests that open the page in headless Chrome (seconds); skipped where there is no Chrome
make quick       # all experiments at 60 persons and 2 years (under a minute)
make reproduce   # the same at 5 years; 400 reference and 728 package persons (about 10 minutes)
make real        # experiment E4 on real wearable series; needs the real data, see below
make demo        # the page with the real PMData participants, as demo/index.html; needs the real data, see below
make proto       # prototype: twin, service and auditor over HTTP, real beacon rounds; then the tamper check (under a minute)
make vrf         # prototype: the audit with VRF innovations against the keyed hash (about 7 minutes on 10 cores)
make proto-equality  # prototype: every number against the code of the experiments, 60 and 730 audit days (about 6 minutes)
```

`python3 run.py` (on Windows `py run.py`; `make run` calls it) needs nothing but
Python 3.11 or newer: no `.env`, no data and no set-up. It creates the virtual
environment if there is none, runs the quick experiments and the prototype, gives
five altered copies of the prototype's evidence packet to the verifier, compares
the numbers with the committed ones, and prints what the results say about each claim
of `configs/claims.toml`. A verdict ("Target met" or "Target not met") comes from the
reproduce profile only: a default run shows the verdicts of the committed full results
next to its own quick numbers, and `--full` gives the verdicts of your own run. Everything is written under `site/`, which is never committed:
`site/run/` (the results), `site/run_manifest.json` (commit, versions, seeds, times and
the SHA-256 of every results file) and `site/run_log.txt` (the full output). Other
flags: `--real` adds the real data set, asks before it downloads and writes under
`site-real/`; `--page-only` runs nothing again; `--no-open` is for machines without a
browser; `--strict` ends with exit code 2 when a verdict is "Target not met" or
"Differs" (without it such a verdict is a result to read, and the exit code is 0).
Only `pip install` and `--real` use the network. The command ends by building
`site/index.html`, one page that works offline, and opens it; the page is described
below.

`make test` includes exactness tests of both tiers on 2,000 simulated persons whose
service does not use the field, and parity tests that compare the package with the
reference at array level. Longer horizons run with `python -m pytest -m slow`.

On every push, GitHub Actions runs `make test`, `make test-page` and `make quick` on
Python 3.11 (`.github/workflows/ci.yml`). A second job runs `python run.py --no-open
--strict` from a fresh checkout, writes the verdict of every claim onto its summary and
keeps the page as the artifact `healthtwin-page`, together with the two files of
`configs/` that the page links to. A separate workflow, "Platforms", runs the same
command on Windows and on macOS; it is started by hand. CI needs no secrets and
downloads no data. The
page tests drive the Chrome of the machine over a pipe, with the standard library only;
nothing is downloaded for them, and where there is no Chrome they are skipped and say so.
No test opens a connection to another machine: the real beacon rounds are read from
`data/drand`, and a fixture fails any test that reaches for the network.

Every experiment prints two sets of numbers. The package profile is what counts. The
reference profile switches the package back to the reference's choices and must
equal the committed reference results in every compared cell. The decisions that
separate the two profiles, and the evidence for each, are in `docs/decisions.md`.

## Command line

`healthtwin` is installed in the virtual environment only. Activate the environment
(`. .venv/bin/activate`) or type the path: `.venv/bin/healthtwin`, on Windows
`.venv\Scripts\healthtwin`. The page of a run shows the command for its own packet.

```sh
healthtwin packet --out packet.json --service cheat_same --person 0 # a simulated person's evidence packet
healthtwin verify packet.json                                       # check the rules, recompute the public e-value
healthtwin report --service cheat_lag1 --person 0                   # the report a person would see
healthtwin frontier                                                 # the detection frontier from the results
healthtwin proto --out out/                                         # prototype: three programs, real beacon rounds, VRF proofs
healthtwin verify results/proto/packet.json                         # a packet of the prototype (version 2), rule by rule
healthtwin verify results/proto/packet.json --json verdict.json     # the same verdict as data
```

`docs/protocol.md` describes the protocol, its rules and the packet;
`docs/prototype.md` the prototype with real cryptography.

## Data

- Synthea: `make quick` and `make reproduce` need no Synthea batch; they read the
  two small derived tables in `data/`. `python scripts/build_synthea_params.py`
  rebuilds them from the batch named by `HEALTHTWIN_SYNTHEA_DIR`. Every assumed effect
  size is listed in `configs/synthea_map.toml`.
- Real data: `scripts/get_real_data.sh` downloads PMData from its official page into
  `HEALTHTWIN_REAL_DIR`, outside the repository. Source, licence, checksums and the
  changes made are recorded in `data/real_sources.md`. Real series are never committed.

## The page and the figures

```sh
python3 run.py                                         # runs everything and opens site/index.html
python3 run.py --page-only                             # builds the page again from the last run (seconds)
make demo                                              # the same page with the real PMData participants, as demo/index.html
python scripts/make_headline_figure.py                 # figures/headline.png and .svg, from results/reproduce
python scripts/make_story_figure.py                    # figures/story_synthea.png and .svg
python scripts/make_story_figure.py --source pmdata    # written under demo/, not committed
python scripts/demo_screens.py                         # screenshots under demo/screens/, not committed
python scripts/demo_screens.py --readme                # figures/page_claims.png, from the page of a default run
```

There is one page, built by `scripts/build_site.py`, with six sections:

1. **Claims.** Every claim of `configs/claims.toml` with its target, the numbers of the
   full run, the numbers of this run and the verdict. A claim without a results file
   reads "Result pending".
2. **What it means.** The call's four questions, answered with numbers from the results.
3. **Story.** Eight scenes. A run starts on the first audit day, with empty vaults and no
   alarm, and takes 18 seconds; the space bar plays and pauses, the arrow keys change the
   scene. In a window of at least 900 by 540 pixels a scene takes exactly the room under
   the header, so nothing has to be scrolled on a presentation screen.
4. **Explore.** One person's audit day by day: the true and the sent heart rate, the
   nudge, the service score and the two vaults. The player, the day and the state of
   both vaults stay at the top while the page scrolls.
5. **The seal.** The prototype run of this run: how many beacon rounds and proofs were
   verified, one audit day in its six steps, five altered copies of the evidence packet
   with what the verifier said to each (`configs/tamper.toml` fixed the expected rules
   before the check existed), the eleven rules with the result of `healthtwin verify`,
   and what the packet holds and does not hold. Without a run the section shows the
   committed 60-day run of `results/proto` and says so.
6. **Reproduce.** The commands, the data files with their checksums, the manifest of the
   run, the licences and the limits.

A glossary opens from every section. The page loads nothing from the network: its two
fonts (Inter and Space Grotesk, SIL Open Font License, see `fonts/README.md`) are inside
it. A small badge on each card says where its numbers come from, this run or the
committed results. Colours have one meaning each: blue is the nudge and the value that
carries it, orange is a target that is not met, an alarm or an accusation, gray is the
true value and evidence that is still building; links, buttons and the focus ring are
ink. The light theme is the reference look, and a dark one can be switched on.

A default page shows synthetic persons only (Synthea) and may be shared. With `--real`,
and with `make demo`, the persons include PMData participants (real data, CC BY 4.0):
that page carries a notice that it must not be passed on, and it is written under
`site-real/` or `demo/`, which are git-ignored. The services are always simulated.

`scripts/demo_screens.py` drives headless Chrome over a pipe, without a socket, and
needs the standard library only. `HEALTHTWIN_CHROME` in `.env` can name the browser.

## Reference runs

```sh
python reference/redteam_sim.py --quick --out=results/reference
python reference/redteam_extra.py --quick --out=results/reference/quick
python reference/redteam_frontier_k120.py --quick --out=results/reference/quick
```

Without `--quick` the runs use 400 persons and 5 years. The two supplementary scripts
use the same file names in both modes, so give them `--out=results/reference/full`.

## Limits

The audit measures use of the transmitted field only. It cannot see copies of the
heart rate that a service obtains from another source.

The prototype with real cryptography is a prototype. Its cryptography has not been
independently audited, its verifiable random function is not constant time, and it
runs on one machine over plain HTTP. `docs/prototype.md` lists its limits.

## How to cite

`CITATION.cff` says how to cite HealthTwin; `.zenodo.json` holds the same facts for the
archive of each release.

## License

Code is licensed under Apache-2.0 (see `LICENSE`). Documentation and figures are
licensed under CC BY 4.0. Data tables and results are licensed under CC BY 4.0, except
`data/drand/quicknet.json`, which is under CC0 1.0: its values are public outputs of
the drand network, and no rights are claimed in them. The two fonts of the page belong
to their authors and are under the SIL Open Font License 1.1.

Every file has a licence tag (SPDX): in `REUSE.toml`, or in its own first lines for the
few files that keep them (under `data/` and `fonts/`). The texts of the four licences
are in `LICENSES/`. The layout follows the REUSE specification 3.3; `tests/test_reuse.py`
checks it.
