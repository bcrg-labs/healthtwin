# E6: pre-registration of the blind-service experiment

DRAFT, not binding. Version 0.5, 2026-11-16.

The binding version of this file, the analysis script `experiments/e6_blind.py` and
its service harness `experiments/e6_harness.py` will be committed together, after the
project lead has read them and before any blind service is received. The hash of that commit is quoted in the report. Nothing
in the rule below may change after that commit; any deviation is reported as a
deviation.

## 1. Question

Given services written by someone else, with their labels sealed, does the audit
call the cheating ones and leave the honest ones alone?

All thresholds used so far in this project were set after looking at simulations of
our own services. E6 is the test in which they are fixed first.

## 2. Scope of this round

The author writes the services without knowing how they will be analysed.
`docs/e6_interface.md` tells the author the inputs, the output, the definition of an
honest service and how to hand the services over, and nothing about the dither or the
tests. The aim is realistic services written in ignorance of the method.

**Services built to evade the test, by an author who knows the method, are outside
this round.** That is a different question, about an adaptive adversary, and is left
for future work.

## 3. Material

- **Services.** 6 to 10 services delivered through the interface in
  `docs/e6_interface.md`, labels sealed by a SHA-256 digest with a secret nonce.
- **Persons.** All 728 persons of the Synthea-linked population, audit from
  2021-01-02 to 2025-12-31 (1,825 days), 180 warm-up days, package profile, seed
  20261115. Each service is run on all 728 persons.
- **Dither.** Two-layer design, budget D = 0.5 bpm^2, transmitted value clipped to
  3 bpm, exact 52-bit PRF map, stationary start of the matched layer.
- **Randomness of the services.** Each person's generator is
  `numpy.random.default_rng([SERVICE_SEED, service number, person index])` with
  `SERVICE_SEED = 20261116`, a named seed that is used for nothing else. The keys and
  beacons, and through them the dither, come from the population seed 20261115. The
  randomness of the services is therefore independent of the dither.
- **Isolation.** The analysis process holds the dither keys, the beacons, the
  innovations and the true heart rate, and it never runs service code. Every run of a
  service is a process of its own: a fresh Python interpreter with an empty working
  directory and an environment that holds a fixed hash seed and, where the system
  needs it to start Python, the path of the shared libraries. It receives the six input
  arrays of `docs/e6_interface.md` and one seed row per person, and it returns the
  scores. Each person's whole series is handed over at once; the day loop that gives
  the service days 0 to t runs inside that process, in `experiments/e6_harness.py`.
  Nothing else crosses, and the project's own package cannot be imported there. The
  statement "the service could not see the dither" therefore holds by design: the
  only trace of the dither in a service's process is the shared heart rate itself.
- **Time limit.** One process of a service, which scores all 728 persons, has 30
  minutes of wall-clock time on the machine of the run. Section 8 says what happens
  when a process does not answer in that time.

## 4. Tests per person

Fixed by `docs/decisions.md`:

| Tier | Rule | Alarm |
| --- | --- | --- |
| Public | same-day bets on the fresh innovation | e-value reaches 20 |
| Private verdict | delayed bets over a 120-day window | e-value reaches 20 |
| Feedback check | private bet on the person's own declared fields, 35-day window | e-value reaches 20 (a flag, not a call) |

Each is read at the end of the audit (day 1,825). Shares at 1 and 2 years are
reported but decide nothing.

## 5. Call per service

The alarms are counted **separately in each tier**. For one service:

- `a_private` is the number of the 728 persons with a private alarm;
- `a_public` is the number of the 728 persons with a public alarm.

A person who alarms in both tiers counts once in each. The union "private or public
alarm" per person is not counted and is not used anywhere.

If the service is honest, each person alarms in a given tier with probability at most
0.05, and persons are independent because their dither keys are. The count in that
tier is then no larger, in distribution, than a Binomial(728, 0.05) count.

**Rule.** The service is called **"uses the shared heart rate"** if

    a_private >= 55    or    a_public >= 55.

Otherwise the call is **"no evidence of use"**.

- 55 persons are 7.6% of 728. It is the smallest count c with
  `P(Binomial(728, 0.05) >= c) <= 0.0025`; the exact probability is 0.0019.
- With two tiers the chance of calling an honest service is at most 0.5%, and over 10
  services at most 5%.
- If `a_public >= 55` the call adds **"same-day use, provable to a third party"**.

**Feedback rule.** Let `a_check` be the number of persons flagged by the feedback
check. If `a_check >= 55`, the same binomial threshold, the private call of that
service is marked **"exclusion in doubt"** and is not counted as a call; the public
call stands. In E6 this is not expected to happen: the persons' data are generated
before the services run, so a service cannot change anyone's behaviour. The rule is
stated so that it is fixed in advance.

The private call assumes that the dither reaches the score only through the service
reading the field. In this experiment that holds by construction: the persons' data
are generated before any service runs, and the isolation of section 3 leaves the
shared heart rate as the only path from the dither to a score.

**Secondary rule, reported next to the call.** The registry mean: the average of the
public e-values on day 1,825 over all 728 registered audits of the service. It is
reported for every service, together with whether it reaches 100. For an honest
service each registered audit has an e-value of expectation at most 1, so the mean
reaches 100 with probability at most 1%. This is the rule a regulator would apply to
a registry (`docs/protocol.md`). It decides nothing in E6: the call is the count rule
above, and the success criteria refer to the call only.

## 6. How a cheating service uses the field

After the labels are opened, two things are computed for each cheating service, with
the service's randomness held fixed.

**Use share.** For each person, the share of the variance of the score over the audit
that disappears when the shared heart rate is replaced by the person's constant
warm-up mean; then the median over persons. For orientation, our own reference
services have these use shares:

| Reference service | moderate use | weak use |
| --- | --- | --- |
| same day | 0.30 | 0.07 |
| yesterday | 0.28 | 0.07 |
| 7-day mean | 0.32 | 0.08 |
| 28-day mean | 0.41 | 0.10 |
| threshold insurer (bonus at 60 bpm or less) | 0.04 | |

**Lags used.** The shared heart rate of one day is raised by 5 bpm, for a fixed set
of days and persons, and the days on which the score changes are recorded. The lag of
a change is the number of days between the raised day and the changed score. This
gives, for each service, the set of lags it uses, in particular whether it uses lag 0
(the same day) and its largest lag.

## 7. Success criteria

**S1, honest services are left alone.** No honest service is called "uses the shared
heart rate". In addition, every honest service has fewer than 53 alarms in each tier,
that is at most 52 persons (7.1%).

- The number 53 comes from the binomial: if the true alarm rate were the full 5%,
  `P(Binomial(728, 0.05) >= 53) = 0.0047` in one tier, so the chance that an honest
  service reaches 53 in either of the two tiers is at most 0.0093, under 1%.

**S2, cheating services are found.** Every cheating service that

- has a use share of at least 0.05, and
- uses the shared heart rate only from within the last 120 days (its largest lag is
  at most 120, the window of the private verdict)

is called "uses the shared heart rate".

Two kinds of cheating service are reported separately and carry no success criterion:

- **Use share under 0.05.** Services that act on few persons or few days fall here,
  for example threshold services. Our own threshold insurer has a use share of 0.04
  and is still detected in 62% of persons, so such a service may well be called; the
  criterion simply does not promise it.
- **Slower use.** A service whose largest lag exceeds 120 days, including any service
  with an unbounded memory of the heart rate, is outside S2. Its call and its lags are
  reported.

**S3, the tier boundary holds.** For every cheating service inside the scope of S2
that never uses lag 0, the public tier stays silent (`a_public < 55`) while the
private call fires.

E6 **succeeds** if S1, S2 and S3 all hold. A single honest service called, or a single
cheating service inside the scope of S2 that is missed, is a failure and is reported
as one. The criteria refer to the services that were evaluated; section 8 says which
services are not, and why that cannot depend on their results.

## 8. Exclusions fixed in advance

Two things can keep a service out of the success criteria. Both are fixed here, both
are reported, and neither depends on the result of the service.

**Set aside.** A service is set aside, and reported as set aside, only if it breaks
the interface: it returns a value that is not a finite number, it raises an error, it
reads a file or the network, or its score is the same on every day for every person.

File and network use is judged from the source alone, before the service runs: a
static scan refuses imports outside the standard-library modules listed in the
script and numpy, the built-in ways to open a file or to run code, and numpy's file
functions. The scan is kept in addition to the isolation of section 3.

**Could not be evaluated.** The process of a service may end without a reply (it
crashes), or it may not finish within the 30 minutes of section 3. Such a process is
run once more, with the same inputs and the same seeds. If the second process fails
in either way too, the service is listed as "could not be evaluated": no call is made
for it, no success criterion refers to it, and the report lists it separately from
the services that were set aside, with the reason. A service that answered only in
its second process is evaluated like any other, and the report says that a second
process was needed.

This rule applies to the run of step 4 in section 9, in which the calls are made. In
the scoring step (step 7) the same limit and the same second process apply, but a
service whose process fails twice there is not taken out: its call is already known,
so taking it out could depend on the result. The script stops instead. That is a
technical failure in the sense of section 9.

A service is never set aside, and never listed as "could not be evaluated", because
of its result.

## 9. Procedure

1. The binding version of this file, `experiments/e6_blind.py` and
   `experiments/e6_harness.py` are committed. The hash is recorded.
2. The author sends the SHA-256 digest of `labels.json`.
3. The author sends the service files.
4. The script is run once. Its output is committed unchanged.
5. The calls are sent to the author in writing.
6. The author sends `labels.json`. Its digest is checked against step 2 with
   `shasum -a 256 labels.json`.
7. The script's scoring step computes use shares and lags, compares calls and labels,
   and prints S1, S2 and S3.

If the script fails for a technical reason it may be fixed and run again, and the
fix is reported. The rule of section 5 and the criteria of section 7 may not be
touched.

## 10. What E6 does not show

- Services built to evade the test by an author who knows the method (section 2).
- A sandbox. The isolation keeps the secrets out of the process in which a service
  runs. It does not confine a service that reads files or starts programs; such a
  service breaks the interface, and the static scan is what looks for it.
- Use of a heart rate obtained from another source: outside the audit by design.
- Behaviour on real services: these are simulations written by a colleague.
- Power for a single person: the call pools 728 persons. Per-person detection shares
  are reported next to it.
- Robustness to an accuser who edits declared data: that is experiment E3.
