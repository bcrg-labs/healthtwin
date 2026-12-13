# The prototype with real cryptography

**Prototype. The cryptography here has not been independently audited.** Nothing in
this note is ready for real use. The experiments E1 to E5 do not use any of it: they
keep the keyed hash and the simulated beacon, and their numbers are unchanged.

## What it shows

The sealed protocol of `docs/protocol.md`, run from end to end with the parts that the
simulation only stood in for:

- **a real public beacon:** rounds of the quicknet chain of drand (League of Entropy),
  each checked against the chain's published public key, with no network access;
- **a verifiable random function** in place of the keyed hash: the twin proves each
  day's innovations, and the secret key is never opened;
- **three programs that talk over HTTP** on one machine: the twin (the phone's side),
  the service (an insurer) and the auditor (registry and verifier);
- **the time of every step**, in milliseconds.

## One audit day

```text
twin                                service                         beacon
 | declared data of day t  ---------> |
 | <--------- signed receipt, naming round r (still to come)
 |                                                           round r is published
 | get round r, check the BLS signature  <--------------------------------|
 | VRF(secret key, round r) -> innovations and proof
 | shared heart rate (with the dither)  -> |
 | <--------- score, signed cut-off statement naming round r
```

Before the first day the twin registers its commitment with the auditor, who signs the
round before which it arrived. After the last day the twin closes the audit and hands
the auditor the evidence packet: the declared data, the scores, the service's
signatures, and for every day the round with its signature and the proof. The auditor
runs the check of `healthtwin verify`. The twin runs both tiers of the test on its own
device as well.

## Running it

```sh
make proto                                             # 60 audit days, a cheating service, then the tamper check; under a minute
healthtwin proto --out DIR --service honest_coach --days 120
healthtwin proto --out DIR --constants experiment --days 730 # 180 warm-up days, private windows of 35 and 120 days
healthtwin proto --out DIR --live --days 20            # rounds from a drand relay as they are published
make proto-equality                                    # every number against the code of the experiments, about 6 minutes
healthtwin verify results/proto/packet.json            # the packet of the committed run, rule by rule
healthtwin verify PACKET --json FILE                   # the same verdict as data, with the public e-value of every day
```

The three programs can be started by hand, each in a terminal of its own:

```sh
python -m healthtwin.proto.service --kind cheat_same --schedule FIRST,STEP --warmup-days 28 --days 88
python -m healthtwin.proto.auditor --schedule FIRST,STEP
python -m healthtwin.proto.twin --service http://127.0.0.1:PORT --auditor http://127.0.0.1:PORT --schedule FIRST,STEP --out DIR
```

`FIRST,STEP` is the round of the last warm-up day and the number of rounds between two
days. `healthtwin proto` picks them and starts all three.

By default the rounds are replayed from `data/drand/quicknet.json` (740 real rounds,
one per day; see `data/drand/SOURCE.md`) and nothing leaves the machine. A deviation
from what was asked: the rounds are real, but their dates (2024-11-06 to 2026-11-15)
do not match the dates of the simulated calendar; they were meant to be aligned with
the calendar of the quick runs (2024-01-02 to 2025-12-31). With `--live`
the twin fetches each round from a drand relay when it is published, one audit day
every 6 seconds. No test and no experiment uses `--live`.

## What is real and what is not

| Part | In the prototype |
| --- | --- |
| Beacon rounds and their signatures | Real. Verified with `py_ecc` against the pinned key of the chain |
| Verifiable random function | Real: ECVRF-EDWARDS25519-SHA512-TAI of RFC 9381, in `healthtwin.dither.vrf`. It passes the three test vectors of the RFC. Written with Python integers; not constant time |
| Signatures of service and registry | Real Ed25519 (`cryptography`); the keys are made from fixed seeds |
| Transport | HTTP on 127.0.0.1, three processes. No TLS, no authentication of the caller |
| The service | Simulated: one of the honest or cheating services of the experiments, scored day by day |
| The person | Simulated: one Synthea-linked person. By default the short constants of the real-data replay (28 warm-up days without dither, one private window of 35 days); with `--constants experiment` the constants of experiments E1 to E5 (180 warm-up days, private windows of 35 and 120 days, 8 padding days) |
| Time | With `--live`, the wall clock and the beacon's timetable. In a replay the rounds are years old, so a round counts as "still to come" until a program has been told of it: the replay orders events, it does not time them |
| Who the keys belong to | Not addressed. A packet cannot say whether its service key and registry key are the right ones |

## The pieces

**Beacon** (`healthtwin.protocol.drand`). A round is the network's BLS signature of the
SHA-256 hash of the round number; the 32 random bytes of the round are the SHA-256
hash of the signature. The chain's public key and hash are pinned in the source.

**Innovations** (`healthtwin.dither.vrf_stream`). One VRF evaluation per day. Its input
holds a tag, the chain hash, the round number and the 32 random bytes of the round.
The 64 output bytes feed both layers of the dither: bytes 0 to 6 give the innovation
of the white layer, bytes 7 to 13 that of the matched layer, each through the exact
52-bit map of the keyed-hash path. The burn-in of the matched filter comes from one
more evaluation on the round of the last warm-up day, stretched with SHAKE-256.
Everything after the innovations, the filter and the designs, is the code of the
keyed-hash path.

**Signed messages** (`healthtwin.protocol.receipts`). The receipt of day t is the
service's signature of (day, round number, digest of the declared data). The cut-off
statement is its signature of (day, round number, score, whether the shared field
arrived). The registration is the registry's signature of (commitment, round before
which it arrived).

**Commitment** (`healthtwin.protocol.commit`). A hash of the VRF public key, the design,
the budget and the committed filter value.

**Packet, version 2** (`healthtwin.protocol.packet_v2`). Like version 1 it holds nothing
derived from the audited field except the committed filter value: no true heart rate,
no shared heart rate, no dither. `healthtwin verify` reads both versions.

**Rules.** R1 to R11 of `docs/protocol.md`. Two kinds of breach are kept apart.

- **What breaks validity voids the packet.** Declared data that were not fixed before
  the beacon round (attack A1), a missing day, a damaged beacon signature, a changed
  or borrowed proof, a receipt for another round, an edited score, a commitment that
  does not open, a public key of small order. If any of these were tolerated, an
  honest service could be made to look guilty, or the e-value would not be what it
  claims. A void packet is no evidence; a registry counts it as an e-value of 0.
- **What only lowers the power gives a warning.** Proofs that were released before the
  close (R9). An honest service does not read the shared field, so knowing the dither
  cannot make it look guilty and the e-value keeps its guarantee. The packet records
  the audit day s of the release, stays valid and keeps its e-value, and
  `healthtwin verify` prints: "the proofs were released on audit day s, before the audit
  was closed. An alarm is valid. The absence of an alarm does not show that the values
  of audit day s and earlier were not used after day s." A registry counts such a
  packet with its e-value. Voiding it would throw away a valid alarm and would give a
  service a way to kill a packet: get the proofs leaked.

`tests/test_proto.py` builds each of these cases.

**The tamper check.** `make proto` and the one-command run (`python3 run.py`) also make
five altered copies of the packet they have just written and give each to the verifier:
a forged beacon round, the round of the day before used again (attack A1), a day
without the shared heart rate (attack A4), an edited score, and a public key of small
order (A1 again). `configs/tamper.toml` defines the copies and the rules that must
refuse each; it was committed before the check existed (`docs/protocol.md`, "Altered
packets"). The verdicts are in `results/proto/tamper.json`: all five are refused under
the rules that were specified, and the unaltered copy is valid. The outcome was
expected by construction, since the unit tests cover alterations of these kinds; the
check shows it on the packet a reader has in hand.

## The files of a run

`healthtwin proto --out DIR` writes four files, and `make proto` two more:

| File | What it holds |
| --- | --- |
| `packet.json` | The evidence packet: what a person hands to others |
| `verify.json` | The verdict of `healthtwin verify`, rule by rule, with the public e-value of every audit day. It holds no time |
| `timings.json` | The verdicts of the auditor and of the twin, and the time of every step. The times are not reproducible |
| `on_device_record.json` | The twin's own record: the true heart rate, the heart rate that was sent, the nudge, the scores and the twin's two vaults. In real use this record stays on the person's device and is shown to nobody. It is a file here only because the person is synthetic. It is not part of the packet, and the verifier never reads it |
| `tamper.json` | The tamper check (see above) |
| `contents.json` | A check that no series of numbers in the packet equals the true heart rate, the heart rate that was sent or the nudge of the record |

## Times

Measured on one laptop (Apple arm64, Python 3.11) on 2026-12-12, three processes,
60 audit days, replayed rounds. They are not reproducible from a seed; `make proto`
measures them again and writes `results/proto/timings.json`.

| Step, per audit day | median | 95% |
| --- | --- | --- |
| 1. Declared data to the service, signed receipt back (HTTP round trip) | 0.6 ms | 0.7 ms |
| 2. Check the BLS signature of the round | 160 ms | 162 ms |
| 3. VRF proof | 3.1 ms | 3.4 ms |
| 3. Dither from the innovations | 0.1 ms | 0.1 ms |
| 4. Shared field to the service, score and cut-off statement back | 1.0 ms | 1.1 ms |
| The whole day on the twin | 165 ms | 167 ms |

| Once per audit of 60 days | time |
| --- | --- |
| Register the commitment | 8 ms |
| Build the packet (60 KB) | 2 ms |
| The auditor verifies the packet | 10.0 s |
| of which: BLS signatures of the 60 rounds | 9.7 s (162 ms per day) |
| of which: 60 VRF proofs | 0.21 s (3.6 ms per day) |
| of which: 121 Ed25519 signatures | 11 ms |
| of which: the public e-process | 0.6 ms |

Nearly all of the time is the pairing check of the beacon signature, which `py_ecc`
does in pure Python. Everything else in a day takes about 5 ms.

**Waiting for the beacon.** One run with `--live` (20 audit days, one every 6 seconds,
one relay, one home connection, 2026-11-17; `results/proto/timings_live.json`): the
signature of a round was in the twin's hands 0.64 s after the round's own time in the
median, and 0.79 s at the 95% mark. Checking it took another 0.16 s. Quicknet
publishes a round every 3 seconds, so a receipt can name a round that is at most
3 seconds away: between the receipt and the shared field the twin then waits for at
most about 4 seconds, nearly all of it for the beacon. This is one measurement on one
connection, not a bound.

## Speed of the VRF, and a faster option

A proof takes 3.2 ms and a verification 3.6 ms per person and day
(`results/vrf/timing.json`, same laptop). For one person that is nothing: one proof a
day. For a simulation it adds up: 728 persons over 5 years are 1.3 million proofs,
about 71 minutes in one process. The equivalence run spreads the persons over all
cores and needs about 4 minutes for 728 persons over 2 years.

What was tried: libsodium, through PyNaCl, for the scalar multiplications. It was not
faster than the Python code (about 0.9 ms for one multiplication of a variable point,
three per proof), so it was dropped and there is one code path.

What would be faster, and was not measured here: a compiled implementation of the
whole function, and for the beacon a compiled pairing library in place of `py_ecc`.
Both would matter for simulations and for a verifier that checks many packets. A
phone that makes one proof and checks one round a day does not need them.

## Does the audit behave the same with the VRF?

`make vrf` audits the same 728 persons three times over 2 years: with the keyed hash
and a simulated beacon (the path of E1 to E5), with the keyed hash and real rounds,
and with the VRF and real rounds. The criterion was fixed before the run: an exact
paired test in each of 30 cells (5 services, 3 tiers, 2 horizons), with a Bonferroni
correction at 5%.

Result (`results/vrf/equivalence.json`): no cell rejects. The smallest p-value is
0.146, against a threshold of 0.0017. The two keyed-hash arms differ from each other
by more (smallest p-value 0.092). The 95% intervals of the differences are at most 4.8
percentage points wide on either side, so a difference of that size could have been
missed. Not rejecting is not a proof of equality. The reason to expect equality is
that no test of the audit looks at where an innovation comes from, only at its law,
and the VRF innovations pass the same checks of that law as the keyed-hash ones
(`tests/test_vrf.py`), and the exactness test of both tiers on a short horizon
(`tests/test_exactness_vrf.py`).

## Does the prototype compute what the experiments compute?

Yes, bit for bit, on one machine. `tests/test_proto.py` takes the same person from the same seed, the
same beacon rounds and the VRF as the source of the innovations, and computes the
audit twice: once through the prototype (three parties over HTTP, the dither formed
day by day, the scores returned by the service, the packet checked by the auditor),
and once with the code of the experiments alone (the dither in one piece, the
simulated service in one piece, `run_audit`). The shared heart rate, the scores, the
public e-value on every day and the private e-value on every day, for every window,
are equal as floating-point numbers, not approximately. The test suite does this on a
short horizon (40 audit days, short constants); the slow run does it with the
constants of the experiments over 730 audit days (180 warm-up days, private windows of
35 and 120 days).

The same comparison is a results file (`results/proto/equality.json`, written by
`make proto-equality`, about 6 minutes). It reads each prototype run from its files:
the packet, the verdict of the verifier, and the twin's own record
(`on_device_record.json`; the person is synthetic, and in real use that record stays
on the person's device). For the committed 60-day run 447 numbers are compared, and
for a run of 730 audit days with the constants of the experiments 5,679; all are
equal. The one-command run (`python3 run.py`) repeats the comparison on its own
60-day run, and on both runs with `--full`.

Run on the same machine, the prototype and the code of the experiments give the same
numbers bit for bit. Across machines, the last digits of floating-point results can
differ; the re-run check of each run reports how much. The page shows that number for
its own run, in section 5.

The committed files were written on macOS, on an arm64 processor. Three runs on other
machines have been measured, all with Python 3.11 and the pinned packages. In each of
them the prototype of the run equalled the code of the experiments in all 447 numbers,
and the files of the experiments were identical to the committed ones. What differed
is how far the prototype files of the run lay from the committed ones:

| Run | Machine | Prototype files against the committed ones |
| --- | --- | --- |
| Commit `74868ae`, workflow "CI", job "page" | Linux, x86_64 | 156 numbers differ, by at most 2.42e-14 |
| Commit `d622cb4`, workflow "Platforms", job "windows-latest" | Windows, x86_64 (Python 3.11.9) | 160 numbers differ, by at most 2.42e-14 |
| Commit `d622cb4`, workflow "Platforms", job "macos-latest" | macOS, arm64 | identical |

In these three runs the difference appeared on the two x86_64 machines and not on the
arm64 one, the kind of processor on which the committed files were made.

The tests therefore check the comparison on prototype runs that they make themselves,
on the machine of the test (`tests/test_proto_equality.py`), where every number must
be equal. One test computes the committed 60-day run again: the heart rate that was
sent, the scores and the days of the first alarms must come back exactly, and the
vaults are allowed a difference of 1e-12. That number is a tolerance of that test, not
the criterion of claim 8: claim 8 stays "every number is equal", with both sides
computed on one machine.

**A private e-value of 0.53 for a service that uses today's value.** The first long
run (730 audit days, short constants, one person) ended with a public e-value of 224,
an alarm on audit day 419, and a private e-value of 0.53, although in the experiments
the private tier catches same-day use in nearly every person. The cause is the short
constants, not a difference between the prototype and the experiments. Every number
from here to the end of this section is written by one seeded script, which uses the
code of the experiments and takes about 3 minutes:

```sh
python experiments/proto_redraws.py --out results/proto     # writes results/proto/redraws.json
```

- The experiment code alone gives the same two numbers for that person, to the last
  bit.
- With the short constants the private bets start after 28 warm-up days, with a
  response to the heart rate that is estimated from very little data. For this person
  the private e-value was 0.63 on audit day 60 and 0.0055 on day 90, reached its
  lowest value, 0.0040, on day 144, and then grew about 130-fold to 0.53 on day 730.
  The early bets lost; the later ones won.
- The short constants cost power in general. For 300 Synthea-linked persons (keyed
  hash, same-day use, 730 audit days) the 35-day private window alarmed in 71% of
  persons with the short constants and in 86% with the constants of the experiments,
  and the private e-value ended below 0.1 in 6.7% of persons with the short constants
  against 0.7% with the constants of the experiments (none with the 120-day window,
  which alarmed in 90%).
- They cost this person more than most. With the same person, the same service noise
  and the dither key drawn again 400 times (keyed hash), the private tier alarmed in
  only 25% of the draws, and half of the draws ended below 1. A private e-value of
  0.53 is an ordinary draw for this person with the short constants.

**One run with the constants of the experiments.** One person, one run, 730 audit days
over HTTP, the same cheating service (`healthtwin proto --constants experiment --days
730`, about 4 minutes for the audit and 2 more for the last check of the packet; its
packet of 693 KB is not committed). The packet was valid,
and all three computations of the public e-value agreed. The script above computes
the same run with the experiment code. E-values along the audit:

| Audit day | public | private, 35-day window | private, 120-day window |
| --- | --- | --- | --- |
| 90 | 0.40 | 0.37 | 1.00 |
| 180 | 0.40 | 0.22 | 0.22 |
| 270 | 0.38 | 0.32 | 0.36 |
| 360 | 0.79 | 0.46 | 0.60 |
| 450 | 1.05 | 0.47 | 0.89 |
| 540 | 1.12 | 0.59 | 0.60 |
| 630 | 1.35 | 1.32 | 1.07 |
| 730 | 0.55 | 1.83 | 1.67 |

**This run found nothing in two years, and that is an unlucky draw, not the rule.**
It was checked rather than assumed. With the same person, the same service noise and
the same rounds, the VRF key was drawn again 200 times: the 120-day private window
alarmed in 86.5% of the draws and ended below 1 in 2% of them, the public tier alarmed
in 57%. The run above is the first of
those 200 keys, the one the seed gives, and it lies at the 4% mark. With the keyed
hash in place of the VRF, 400 draws gave 85.8% and 64%, so the two sources agree for
this person too. What makes this key unlucky can be seen: its dither runs against the
service's own noise (correlation -0.07 over the 730 days, 1.8 standard deviations
from zero), which cancels about a third of what the use adds to the score.

A single person is a small sample of an audit. A person's alarm depends on the draw
of their key, and for about one key in fifty a cheating service of this strength
goes unnoticed by this person for two years. The rates of the project are the ones
of the experiments, over hundreds of persons.

The seed and the key of this run stay as they are. A run that looks unlucky is not
replaced by a better-looking one. The runs of this section were made once more when
the labels of the protocol took the present name of the project, because every output
of the VRF depends on those labels; each was made once and is reported as it came.


## Limits

- Not audited. The VRF is our own implementation of an RFC, checked against its test
  vectors and not by anybody else.
- Not constant time. The Python arithmetic leaks through timing. It must not be used
  where an attacker can time the holder of a secret key.
- One machine, plain HTTP, keys from fixed seeds, no identities.
- The proofs give away past innovations. They should stay with the verifier until
  the audit is closed (R9). Nothing technical enforces that, and a breach costs power
  against delayed use (attack A5b), not validity.
- A beacon that is late, stops or is replaced is not handled.
- The clock question is open: the service decides by its own clock that a round is
  still to come. In a replay there is no real clock at all.
- The committed run is short (60 audit days) and ends without an alarm, as expected
  for one person. Two longer runs of 730 audit days were made and not committed; they
  are described above. With the short constants the public e-value passed 20 on audit
  day 419; with the constants of the experiments neither tier alarmed. Each is one
  person and one run. The statistical results of the project come from the simulated
  path.
