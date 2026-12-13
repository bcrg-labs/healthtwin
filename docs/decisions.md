# Design decisions

This file records decisions that fix an open point of the design or that depart from
the reference simulation, with the evidence each one rests on. Every number below
comes from a committed result file and can be regenerated with `make reproduce`.

Two profiles are used throughout. The *package profile* is the design as it stands
and gives the numbers that count. The *reference profile* switches every departure
off; it must reproduce the reference simulation exactly, and it does in every
compared cell (140 cells at 400 persons and 5 years).

All decisions in this file were taken on 2026-11-15, before any blind service of
experiment E6 was written or seen.

## 1. The private verdict uses one 120-day window

**Decision.** The private tier reports one verdict: the e-process of the 120-day bet
window, with its alarm at e = 20 (alpha = 0.05). Running the 35-day and the 120-day
window together, each at e = 40 (union bound), stays in the results as a sensitivity
analysis under the label `private_two_window`. Real data, which are short, use the
35-day window.

**Why it was open.** The design text asked for two windows, each tested at half the
error budget. The reference simulation ran one window at a time at the full budget.

**Evidence.** Package profile, 728 Synthea-linked persons, 5 years, 51 cheating cells
(5 services, 3 dither designs, 3 budgets, plus weak use) and 15 honest cells
(`results/reproduce/e2_frontier.json`, `results/reproduce/e1_validity.json`).

Single 120-day window against the two-window rule, share of persons detected:

| By | 120-day better | equal | 120-day worse | largest loss | largest gain |
| --- | --- | --- | --- | --- | --- |
| 1 year | 33 | 3 | 15 | 2.9 points | 6.3 points |
| 2 years | 44 | 3 | 4 | 0.4 points | 8.8 points |
| 5 years | 42 | 9 | 0 | none | 6.5 points |

The median detection day is earlier with the single window in 36 cells and later in
9; the largest delay is 28 days.

Main design (two-layer dither). Each cell: detected by 2 years / by 5 years / median
day; a dash means fewer than half were detected.

| Service | D | public | private (120 days) | 35 days | two windows |
| --- | --- | --- | --- | --- | --- |
| same day | 0.25 | 30% / 77% / 1087 | 57% / 96% / 659 | 54% / 95% / 692 | 50% / 95% / 725 |
| yesterday | 0.25 | 3% / 4% / - | 50% / 95% / 732 | 42% / 90% / 836 | 44% / 92% / 813 |
| 7-day mean | 0.25 | 3% / 5% / - | 26% / 74% / 1143 | 18% / 60% / 1531 | 20% / 69% / 1286 |
| 28-day mean | 0.25 | 2% / 3% / - | 17% / 63% / 1462 | 9% / 38% / - | 13% / 58% / 1645 |
| threshold insurer | 0.25 | 18% / 37% / - | 47% / 59% / 910 | 46% / 56% / 1071 | 47% / 58% / 919 |
| same day | 0.5 | 65% / 97% / 572 | 86% / 99% / 399 | 84% / 99% / 390 | 86% / 99% / 398 |
| yesterday | 0.5 | 3% / 4% / - | 79% / 100% / 441 | 71% / 99% / 483 | 77% / 100% / 464 |
| 7-day mean | 0.5 | 4% / 7% / - | 50% / 95% / 731 | 35% / 86% / 968 | 43% / 94% / 787 |
| 28-day mean | 0.5 | 2% / 2% / - | 33% / 84% / 962 | 13% / 54% / 1706 | 26% / 80% / 1061 |
| threshold insurer | 0.5 | 32% / 48% / - | 53% / 62% / 632 | 49% / 60% / 823 | 52% / 61% / 660 |
| same day, weak use | 0.5 | 16% / 51% / 1764 | 21% / 64% / 1379 | 18% / 56% / 1622 | 17% / 58% / 1580 |
| 28-day mean, weak use | 0.5 | 3% / 4% / - | 7% / 26% / - | 7% / 20% / - | 6% / 22% / - |
| same day | 1.0 | 93% / 100% / 286 | 98% / 100% / 269 | 97% / 100% / 228 | 98% / 100% / 251 |
| yesterday | 1.0 | 3% / 4% / - | 97% / 100% / 295 | 91% / 100% / 304 | 97% / 100% / 291 |
| 7-day mean | 1.0 | 5% / 12% / - | 77% / 100% / 495 | 57% / 95% / 653 | 72% / 99% / 528 |
| 28-day mean | 1.0 | 2% / 3% / - | 51% / 97% / 719 | 15% / 58% / 1589 | 44% / 94% / 790 |
| threshold insurer | 1.0 | 45% / 56% / 1098 | 56% / 66% / 512 | 53% / 63% / 617 | 55% / 65% / 535 |

Honest services, false-alarm share by 5 years over the 15 cells:

| Rule | lowest | mean | highest |
| --- | --- | --- | --- |
| public | 2.2% | 3.6% | 4.9% |
| private, 120-day window | 0.8% | 1.8% | 3.7% |
| 35-day window | 1.4% | 2.1% | 4.0% |
| two windows | 0.7% | 1.5% | 3.0% |

**What the single window costs.** The rule set by the project lead was to switch only
if the single window were at least as good everywhere. It is not, and the decision
was taken knowing this:

- No private verdict is possible before audit day 120, and each bet is resolved 85
  days later than in the 35-day window. Strong, fast use is therefore found a little
  later: in 15 cells fewer persons are detected within the first year (at most 2.9
  points fewer), and in 9 cells the median day is later (at most 28 days; in the main
  design at D = 1.0, same-day use, day 269 against day 251).
- The false-alarm share of honest services is higher than with the two-window rule in
  10 of the 15 cells (at most 3.7% against 3.0%). Both rules stay under 5%.

**The private tier is not protected against framing, and is not meant to be.** It
serves an honest person on their own device and is never used as evidence for a third
party. Experiment E3 measures what that means (`results/reproduce/e3_framing.json`).
An accuser who nudges their own steps across an insurer tier, in step with yesterday's
shared value (attack A2), makes an honest insurer look guilty to the private verdict
in 29% of persons within 5 years; with the 35-day window in 13%, with the two-window
rule in 22% (in the reference population 34%, 16% and 26%). The public tier is not
affected (2.6%). This 29% is the measured reason why private evidence cannot stand in
for public evidence. It is not a reason to shorten the window: no private window is
safe against an accuser who knows the dither. The decision for the 120-day window was
taken before this number was known and was confirmed afterwards.

**The feedback check does not notice this attack.** Under A2 it flags 3.0% of persons
with its 35-day window and 3.3% with a 120-day window, the same as with no attack at
all (2.6% and 3.3%). Among the persons it does not flag, the private verdict convicts
29% (13% with the 35-day window). The accuser moves the steps by about 250 on the
nudged days, a tenth of the day-to-day spread of steps (about 2,600), so the declared
steps themselves hardly move with the dither. The framing works because the honest
insurer's score jumps at 7,500 steps while the audit's model of the declared data uses
1,000-step bins: the small nudge is nearly all that is left in the residual. For the
sleep variant the check flags 2.6% and 2.7%, and 3.8% of the rest are convicted. The
check was built for another purpose, an honest person whose behaviour reacts to what a
service displays (section 6), and it does that job.

**What it gains.** Slow and weak use, the cases the private tier exists for, are found
in more persons: the 28-day mean at D = 0.5 in 84% against 80% within 5 years, weak
same-day use in 64% against 58%. At 5 years the single window is never worse. The rule
is also simpler to state and to pre-register: one window, one threshold, no union bound.

**Consequences for the hypotheses** (package profile, two-layer dither, D = 0.5):

- 28-day-mean use within 5 years: 84% (target at least 80%); with white dither 37%
  (expected at most 50%). Median day for same-day use: 399 against 361 with white
  dither, a ratio of 1.11 (limit 1.4).
- Yesterday's value within 2 years: 79% (target at least 70%).
- Honest services: private verdict at most 3.7%, public tier at most 4.9%.

## 2. The innovation uses an exact 52-bit map

**Decision.** `u = ((int56 >> 4) + 0.5) / 2**52`, with `int56` the first 7 bytes of the
HMAC-SHA256 digest read big-endian, and `eta` the standard normal quantile of `u`.

**Why.** The reference formula, `(int56 + 0.5) / 2**56`, is evaluated in double
precision, which holds 53 bits. It loses the `+ 0.5` for large integers and returns
exactly 1.0, hence an infinite innovation, for the 4 largest integers (probability
`4 / 2**56` per draw). A 53-bit variant has the same defect at its largest integer.
With 52 bits every value is an odd multiple of `2**-53`: exact in double precision,
strictly inside (0, 1), symmetric, and the same in every language with IEEE doubles.

**Effect.** None on any reported cell: the innovations differ from the reference ones
by at most 1.75e-12.

## 3. The transmitted value is clipped to 3 bpm

**Decision.** `U' = U + clip(rint(xi), -3, 3)`. The reference does not clip.

**Why.** The design promises that the transmitted value never differs from the true
one by more than 3 bpm. The bets are placed on the innovations, not on the rounded
dither, so clipping cannot affect validity.

**Effect.** In the package run (728 persons, 5 years, two-layer dither) 1 of 1.3
million person-days is clipped at D = 0.5 and none at D = 0.25. At D = 1.0 about
0.045% of person-days are clipped. In a like-for-like run on the same population (60
persons, 2 years) clipping changed 6 of 204 detection cells, all of them at D = 1.0.

## 4. The matched layer starts from its stationary law

**Decision.** Before the audit the matched filter is run through 1,500 burn-in
innovations derived from the person's key and the beacon of the last warm-up day
(label `matched-init` plus a counter). In the reference the filter starts from rest on
the first audit day.

**Why.** Started from rest, the matched layer needs some weeks to reach its budgeted
variance. With the burn-in it has it from the first day. The burn-in comes from the key
and a public beacon, so it is sealed and can be recomputed. It adds a decaying
component that is independent of every audit-day innovation: the public tier is
unchanged, and the private bets keep expectation 1.

## 5. The simulated population follows Synthea records on a real calendar

**Decision.** The package profile generates 728 adults of a Synthea batch (aged 18 or
more on 2021-01-01 and alive through 2025-12-31) on a calendar that ends on 2025-12-31.
Beta-blocker starts, conditions and infection visits fall on their recorded days.
Every effect size is an assumption and is listed, with its basis, in
`configs/synthea_map.toml`; no source has been verified yet.

**Synthea's heart-rate observations are not used.** They carry no person-specific
information: across the 728 adults the share of variance between persons is 0.45%
(ICC 0.0045), the values are spread evenly over 60 to 100 per minute, and consecutive
measurements of a person are uncorrelated. The baseline resting heart rate is a seeded
draw from the reference law (62 plus or minus 6, clipped to 45 to 85), shifted by age,
gender and conditions.

**BMI is used.** It is person-specific (ICC 0.95 over the 5 years before the warm-up).
A person counts as obese if the last adult BMI before the warm-up is 30 or more, fixed
for the run. The diagnosis record is not used because it never closes in this batch.

**Illness.** Recorded infection visits start an episode on their real day. They occur
about 0.25 times per person-year, while the reference generator has about 2.4 episodes;
seeded background episodes fill the gap so that the heart-rate spectrum stays comparable.

**Steps are not re-centred.** The population walks less than the reference one, and
this is kept on purpose: an older and heavier population does walk less.

| | Reference population | Package population |
| --- | --- | --- |
| Persons | 400 | 728 |
| Mean daily steps | 7,592 | 6,913 |
| Days under 5,000 steps | 14.8% | 22.8% |
| Days with 10,000 steps or more | 16.6% | 11.5% |
| Mean resting heart rate (warm-up) | 61.6 bpm | 63.0 bpm |
| Spread of persons' mean heart rate (SD) | 5.7 bpm | 7.2 bpm |
| Persons on a beta blocker | 8.7% | 22.3% |
| of whom starting during the audit | 8.7% | 5.9% |
| Persons within 1 SD of the insurer's 60 bpm threshold | 38% | 30% |

Where the differences come from, and what they do:

- **Steps.** The age shift lowers the mean by about 440 steps a day (23% of the cohort
  is 60 or older) and obesity by about 250 (25% of the cohort). Fewer days reach the
  insurer's upper tiers.
- **Beta blockers.** The reference gives a blocker to 8% of persons and starts every
  one during the audit. In the records 22% take one, most of them since before the
  warm-up, so their heart rate is lower throughout and only 6% show a level shift
  during the audit.
- **Threshold insurer.** This service adds a bonus when the transmitted heart rate is
  60 or less. The dither can only flip the bonus for persons whose heart rate is near
  60. The package population is more spread out, so fewer persons are near the
  threshold (30% within one standard deviation, against 38%), and the service is
  detected in fewer of them: 62% within 5 years, against 73% in the reference
  population (two-layer dither, D = 0.5, 120-day window).

## 6. Feedback check: design and what the strength sweep showed

**Decision.** The feedback check is the private bet with the person's own declared
fields (steps, sleep) as targets, over a 35-day window, the two targets averaged, with
its own alarm at e = 20. It is a flag on the private verdict, not an accusation. Its
bets are steered by the regression on the true field, as in the private tier; this is
kept as it is.

**The question.** The check exists to catch behavioural feedback strong enough to
disturb the private verdict: an honest service displays the transmitted value, the
person reacts, and the declared data move with the dither.

**Evidence.** The honest display service with the feedback raised in six steps, 728
persons, two-layer dither, D = 0.5 (`results/reproduce/feedback_strength.json`). A tip
is shown when the displayed heart rate is above its 28-day mean by the stated margin;
the person then walks fewer steps the next day.

| Level | reacts | step drop | tip margin | private false alarm, 2 y / 5 y | check flags, 2 y / 5 y |
| --- | --- | --- | --- | --- | --- |
| 1 (reference) | 70% | 2,500 | 2 bpm | 0.5% / 0.8% | 3.4% / 11.7% |
| 2 | 85% | 3,500 | 2 bpm | 0.8% / 1.2% | 11.5% / 49.6% |
| 3 | 100% | 4,500 | 2 bpm | 0.8% / 1.1% | 30.6% / 91.5% |
| 4 | 100% | 6,000 | 2 bpm | 0.8% / 1.2% | 49.2% / 97.9% |
| 5 | 100% | 8,000 | 2 bpm | 0.8% / 1.1% | 62.9% / 99.0% |
| 6 | 100% | 8,000 | 1 bpm | 0.7% / 1.6% | 85.2% / 99.9% |

Without any feedback the check flags 1.4% of persons within 2 years and 2.6% within 5.
The 35-day window and the two-window rule also stay at or under 2.2% at every level.

**Reading.** No level pushes a private false-alarm rate above 5%; the highest is 2.2%.
The private tier conditions on the declared steps, so a change of the steps that the
dither causes is absorbed by the regression and does not reach the residual. The check
itself responds to strength as intended, from 12% of persons at the reference level to
nearly all at the strongest within 5 years. There is therefore no level at which the
private verdict breaks while the check stays silent, and the alternative steering (a
regression on past dither) was not needed.

**Limits.** This holds for the display service tested here, whose score depends on the
declared steps in a way the regression can represent. A service whose score depended on
the person's behaviour through a field that is not declared would not be covered. At
the mild reference level the check flags few persons, because there is little to find;
a silent check does not certify that feedback is absent.

## 7. Real data: rules for PMData

**Decision.** Warm-up of 28 days; the matched layer uses an AR(1) fit; one private
window of 35 days. For each participant the longest stretch with at most 2 consecutive
missing days is used, missing days are filled with the previous value, and participants
with fewer than 80 days in that stretch are left out. This keeps 10 of the 14
participants that have a resting heart rate file (two of the 16 have none). Details and
checksums are in `data/real_sources.md`.

**Validity on real data.** With a participant's recorded days held fixed and only the
dither key drawn again 500 times, an honest service alarms in at most 3.8% of redraws
for every participant. The guarantee comes from the dither, not from a model of the
data.

**A threshold chosen after the results.** Experiment E4 reports that the power on
real spectra is not lower than on the synthetic population in the cells in which
either side detects the use in more than 10% of the series. The 10% was chosen after
the E4 results had been seen, to leave out the cells in which both sides sit at the
level of honest services. It was not fixed in advance, so the count of compared cells
is a description of the table and not a pre-registered test. The results file lists
every cell with both shares, compared or not, and carries the same note.

## 8. Sizes of the runs

**Decision.** `make reproduce` runs the reference profile with 400 persons, the size of
the reference full run, and the package profile with the whole cohort of 728. Both
cover 5 years. The run takes about 7 minutes on a laptop.

## 9. Prototype: a verifiable random function next to the keyed hash

Prototype. The cryptography here has not been independently audited.

**Decision.** The keyed hash (HMAC-SHA256) stays the default and the only source of
innovations in experiments E1 to E5. A second source, used by the prototype, is
ECVRF-EDWARDS25519-SHA512-TAI of RFC 9381, implemented in `healthtwin.dither.vrf` with
the standard library only.

- **Why this ciphersuite.** The services already sign with Ed25519, so no second
  curve is needed. Try-and-increment is the simplest way to hash to the curve; its
  running time depends on the input, which the RFC warns about for secret inputs.
  Here the input is a public beacon round.
- **Why our own code.** No maintained pure-Python package for this ciphersuite was
  found on PyPI. The module is about 290 lines, follows the RFC step by step and
  passes its three test vectors with their intermediate values. It is not constant
  time and has not been reviewed by anybody else.
- **One evaluation per day.** Both layers are read from one output, from different
  bytes (0 to 6 and 7 to 13), through the 52-bit map of section 2. The burn-in of the
  matched filter comes from one more evaluation, stretched with SHAKE-256.
- **The key is validated.** A verifier refuses a public key of small order, which
  would make the innovations independent of the beacon and known in advance.
- **libsodium was tried and dropped.** Through PyNaCl it was not faster than the
  Python arithmetic, so there is no second code path.

**Evidence.** The innovations pass the checks of their law (`tests/test_vrf.py`); both
tiers stay exact on a short horizon (`tests/test_exactness_vrf.py`: 240 persons, 150
days, in the test suite; 1,000 persons, one year, in the slow run); and on the same
728 persons over 2 years the alarm rates cannot be told apart from those of the keyed
hash in any of 30 cells (`results/vrf/equivalence.json`; smallest p-value 0.146
against a corrected threshold of 0.0017; a difference of up to 4.8 percentage points
in a cell could have been missed). A proof costs about 3 ms.

## 10. Prototype: real beacon rounds from a file

**Decision.** The prototype and the equivalence run use real rounds of the drand
quicknet chain, read from `data/drand/quicknet.json`: 740 rounds, the first round at
or after midnight UTC of each day from 2024-11-06 to 2026-11-15. Each was verified
against the chain's public key before it was written, and the key is pinned in the
source. Nothing downloads a round while a test, an experiment or the prototype runs,
except the prototype when it is started with `--live`.

**Why not in the experiments.** Quicknet started on 2023-08-23. The simulated
calendar runs from 2021 to 2025, so real rounds cannot cover it, and E1 to E5 keep
their simulated beacon.

**The library.** `py_ecc` (pure Python, MIT) does the pairing check, about 160 ms per
round. It is an optional dependency (`proto` extra) and is loaded only when a round is
verified. It brings `eth-typing`, `eth-utils` and, through them, `pydantic` and
`cytoolz`, of which the last two contain compiled code.

## 11. Prototype: proofs stay with the verifier until the close

**Decision.** R9 is a duty, not a condition of validity: the proofs of past days are
shown to the verifier only until the audit is closed. If they are released earlier,
the packet records the audit day of the release, stays valid and keeps its e-value,
and the verifier prints a warning. A registry counts it with its e-value.

**Why a warning and not a void packet.** Early release lowers the power of the audit
and leaves its validity alone. An honest service does not read the shared field, so
what it knows about the dither cannot change its false-alarm probability; an alarm
therefore stands. Voiding the packet would throw away a valid alarm, and it would give
a service a way to kill a packet by getting the proofs leaked. What is lost is stated
in the warning: with a release on day s, no alarm says nothing about values of day s
and earlier that were used after day s. The first version of the prototype voided
such a packet; that was wrong and was changed.

**The general line.** What breaks validity voids the packet (declared data after the
beacon round, a missing day, a signature, beacon round or proof that does not verify,
a public key of small order). What only lowers the power gives a warning.

**Rule R6 of version 1 does not follow this line, and stays as it is.** In the
simulated protocol (packet version 1) a key that is opened before the close voids the
packet. By the principle adopted in version 0.2 that should have been a warning too:
an early key helps a cheating service to hide (attack A5) and cannot make an honest
service look guilty. It was not changed, because version 1 is frozen as the simulated
protocol of `v0.1-freeze` and experiment E3 rests on it. The version proposed for real
use is version 2, in which the key is never opened, so this rule does not exist there.

**Evidence.** Attack A5b (`results/reproduce/a5b_disclosure.json`, 728 persons, 5
years). A cheating service that learns the dither of each day one day later is
detected in 2.8% of persons when it uses yesterday's value (99.9% when sealed) and in
2.1% when it uses a 28-day mean (84.1% when sealed). A delay longer than the memory of
the service changes nothing. Same-day use is not hidden by late traces. A stronger
service, which also removes what old innovations carry into recent days, gains
about 13 percentage points in one cell (7-day mean, one week of delay) and under 3
points elsewhere. The table is in `docs/protocol.md`.
