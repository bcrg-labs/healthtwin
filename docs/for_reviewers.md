# For reviewers

HealthTwin is a contribution to the call "Verifiable privacy for digital health twins".
This note is for whoever re-runs the artefact and checks its claims. It says how to
run it, where each thing the call asks for is answered, and what to look at first.

## Run it

In the folder of the repository:

```sh
python3 run.py          # on Windows: py run.py
```

The command needs Python 3.11 or newer and nothing else: no data, no settings file and
no account. It was tested with Python 3.11 and 3.13 on macOS and with Python 3.11 on
Linux in CI; the pinned packages have wheels for 3.11 to 3.14. Its first step makes a virtual environment inside the folder and installs
the packages in the versions fixed by `constraints.txt`. That install is the only use
of the network. The rest takes about 2 minutes on a laptop:

1. simulated services, honest and cheating, are audited on synthetic persons;
2. the sealed prototype runs: a twin, an insurer and an auditor as three programs that
   exchange 60 days of messages on this machine, with real rounds of a public
   randomness beacon that are stored in the repository;
3. five altered copies of the prototype's evidence packet are given to the verifier;
4. the numbers of the run are compared with the committed ones;
5. one page is built, `site/index.html`, and opened. It works without a network.

The terminal ends with one line per claim. The same lines, the versions, the seeds, the
times and the SHA-256 of every results file are in `site/run_manifest.json`.

`python3 run.py --full` repeats the full experiments (about 20 minutes on a 10-core
laptop; longer with fewer cores). After it, the verdicts on the page come from your own
run, with the committed numbers next to them. After the default command the verdicts
are those of the committed full results, and a badge on each card says so.

To see the page without running anything: every push builds it on GitHub Actions. Open
the latest run of the workflow "CI", read the verdicts on the summary of the job
"page", or download the artifact `healthtwin-page`, unpack it and open `site/index.html`.
GitHub asks for a sign-in before it hands out an artifact, and keeps one for 90 days.

## Where the call's requests are answered

The words in the first column are the call's own. They come from two pages, both read
on 22 November 2026:

- the Call Terms of 30 October 2026:
  https://opening.science/apply/health-twin-privacy-2026/terms/
- the call page, Version 1 of 1 November 2026:
  https://opening.science/apply/health-twin-privacy-2026/

The page of a run has six sections; the numbers below are theirs.

| The call says | Source | On the page | Command | Files |
| --- | --- | --- | --- | --- |
| "The linked artefact must run on public or synthetic data." | Call Terms | 6 Reproduce, "Where the data come from" | `python3 run.py` | `data/synthea_params.csv`, `data/synthea_events.csv`, `data/drand/quicknet.json` |
| "One documented command rebuilds the main results on public or synthetic data, with pinned dependencies and no paid licence." | Call page, "Open source requirement" | 6 Reproduce, "Commands" | `python3 run.py --full` | `run.py`, `constraints.txt` |
| "Every file needs an SPDX licence tag." | Call page, "Open source requirement" | 6 Reproduce, "Licences" | | `REUSE.toml`, `LICENSES/`, `tests/test_reuse.py` |
| "main claim and confirming or refuting measurement" | Call Terms | 1 Claims: each claim with how it is measured, its target and its verdict | `python3 run.py` | `configs/claims.toml` |
| "Criteria: novelty, a deciding experiment, openness, relevance to health twins" | Call page, "Selection and dates" | 1 Claims; the last card of 6 Reproduce names the confirmatory test | `python3 run.py --full` | for "a deciding experiment": the field `refuted_if` of every claim in `configs/claims.toml`, and `docs/prereg_e6.md` |
| "what your privacy claim protects" | Call Terms, "Your application" | 2 What it means, first card | | `docs/protocol.md` |
| "against whom" | Call Terms, "Your application" | 2 What it means, second card | `python3 run.py --full` | `results/reproduce/e2_frontier.json`, `results/reproduce/e3_framing.json` |
| "what it means for one person over a lifetime" | Call Terms, "Your application" | 2 What it means, third card | `python3 run.py --full` | `results/reproduce/e1_validity.json`, `results/reproduce/e5_crowd.json` |
| "its cost in usefulness" | Call Terms, "Your application" | 2 What it means, fourth card | `python3 run.py --full` | `results/reproduce/e1_validity.json` |
| "Your contribution to the call must allow verification by the person the data are about." | Call page | 2 What it means, first note; 4 Explore, the private vault; 5 The seal | `healthtwin verify` (section 6 shows it for the packet of the run) | `docs/protocol.md`, `results/proto/packet.json` |
| "Not funded on its own: encryption or secure computation presented as a privacy guarantee" | Call page | 2 What it means, second note: the guarantee is statistical, and cryptography only seals the order of the messages | | `docs/protocol.md`, `docs/prototype.md` |
| "an artefact re-run, a claim check" | Call Terms | 1 Claims, "What just ran" with the re-run check; 6 Reproduce, "This run" | `python3 run.py --strict` | `site/run_manifest.json` and `site/run_log.txt`, written by the run |

The four questions of "Your application" are one sentence in the Call Terms: "Within the
proposal, state what your privacy claim protects, against whom, what it means for one
person over a lifetime, and its cost in usefulness."

## Ten minutes with the page

1. **Section 1, Claims.** Nine claims. The first screen draws the idea in three steps
   and gives each claim one line with its result and its verdict. A click on a row
   opens the target, the numbers of the full run, the numbers of your run, how the claim
   is measured and its checks. Every claim is closed when the page loads; claim 3 is the
   boundary between what can be proven to anyone and what only the person sees.
2. **Section 5, The seal.** One day of the protocol in six steps, the five altered
   packets with the rule that refused each, and the eleven rules with the result of the
   verifier. The page labels this part as the code does: "Prototype. The cryptography
   here has not been independently audited."
3. **Section 6, Reproduce.** The commands, the data files with their checksums, and the
   manifest of your run with the time of every step.

## How to read a verdict

- Claims 1 to 5 hold **design targets**: values the method was built to meet on
  synthetic data during its design. They are preliminary evidence; the confirmatory
  test is E6, whose analysis is pre-registered in `docs/prereg_e6.md`.
- Claims 6 and 9 are **pre-specified**: their criteria were committed before the
  experiment or the check existed, and the history of the repository shows the order.
- Claims 7 and 8 are **equality checks**: two computations must give the same numbers.
  Run on the same machine they do, bit for bit. Across machines the last digits of
  floating-point results can differ; the re-run check reports such differences, and
  they are not a failure.
- A verdict comes from the full profile only. The numbers of a default run are from 60
  persons over 2 years and are noisy; they are shown next to each verdict and never
  change it.
- E6 is the blind-service experiment: services written by someone else, with their
  labels sealed, and thresholds fixed before the services are seen. It has not been run
  yet.
- `--strict` ends the command with exit code 2 when a verdict is "Target not met" or
  "Differs". Without it such a verdict is a result to read, and the exit code is 0.

## Limits

The limits are stated once, in the section "Limits" of the [README](../README.md), and
the page repeats them in its last section.
