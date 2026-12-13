# The sealed protocol, as simulated

This note describes the protocol that the code in `src/healthtwin/protocol` simulates,
the rules it enforces, what an evidence packet contains, and the points that are
still open for the cryptographic design. It is a simulation: message order is a
sequence number, the beacon is seeded random bytes, and service keys are generated
from seeds. Nothing here is a deployable protocol.

A second path runs the same protocol with real cryptography: real rounds of a public
beacon, a verifiable random function in place of the keyed hash, and three programs
that talk over HTTP. It is described at the end of this note and in
`docs/prototype.md`. **It is a prototype, and its cryptography has not been
independently audited.** Every experiment E1 to E5 uses the simulated path.

## Why a protocol is needed

The person knows the dither. A dishonest accuser can use that knowledge to move their
own declared data together with the dither, so that an honest service's output
follows it. In simulation this convicts an honest service in more than 90% of persons
(`results/reproduce/e3_framing.json`). Committing to the key is not enough: in an
interactive exchange the accuser sees today's dither before sending tomorrow's data.
The protocol fixes the order of messages so that the public tier cannot be gamed.

## Parties

- **Twin.** The person's agent. Holds the key and the true heart rate.
- **Service.** Receives declared data and the shared heart rate, returns a score.
- **Beacon.** Public randomness that nobody can predict in advance.
- **Registry.** Records commitments before audits start, and later the packets.
- **Verifier.** Anyone holding a packet.

## One audit

Before the audit the twin draws a 32-byte key and registers a commitment to the key,
the dither design, the budget and one filter value (see below).

Each audit day t:

1. The twin sends the declared data of day t (steps, sleep). The service returns a
   signed receipt for their digest.
2. The beacon round of day t is published.
3. The twin derives the day's innovations from the key and the round
   (HMAC-SHA256, then an exact 52-bit map to a standard normal), forms the dither and
   sends the shared heart rate.
4. The service returns the score and a signed input cut-off statement: apart from the
   shared field, the score used only inputs received before the round; and whether
   the shared field arrived.

After the last day the audit is closed. Only then the twin opens the key, and at once
registers a commitment to a new key for the next audit.

## Rules

A packet that breaks any rule is no evidence. A registry counts it as an e-value of 0.

| Rule | Requirement | What it closes |
| --- | --- | --- |
| R1 | The commitment precedes the first audit day | Choosing the key after seeing outputs |
| R2 | Each day's declared data and receipt precede that day's beacon round | A1: declared data shaped after seeing the dither |
| R3 | The shared field follows the beacon round | Keeps the innovation fresh on the day it is used |
| R4 | A signed input cut-off statement every day | A3: an input sent after the beacon, outside the receipted data |
| R5 | The shared field was sent on every day; one missing day voids the packet | A4: withholding on chosen days ("skip the missing days" is not a valid rule) |
| R6 | The key is opened only after the close, and a new commitment follows | A5: a service that learns the key computes the dither, undoes it, and uses the true value unseen |
| R7 | Receipts and statements verify and match the packet's data and outputs | Edited declared data or outputs |
| R8 | The opened values match the commitment | A swapped key, design, budget or filter value |

One attack keeps to every rule and cannot be closed in this trust model: the accuser
knows yesterday's shared value and can nudge today's declared data so that an honest
service seems to reward it (A2). This frames the private tier only. The public tier
bets on today's fresh innovation, which the accuser cannot know when declaring, and
is not affected. That is why delayed use is not offered as third-party evidence.

## The evidence packet

Contents: the commitment and its sequence number; the design and budget; the
protocol parameters; the service's public key; the declared data and the public
terms (calendar, weather) of every day; the service's outputs; the beacon round,
receipt, cut-off statement and sequence numbers of every audit day; the close; the
opened key; the committed filter value; the next commitment.

Not in the packet: the true heart rate, the shared heart rate, the dither. With the
key open the dither can be recomputed, so the shared value would give the true one
away.

**The one value derived from the field.** To rebuild the fresh innovation of the
two-layer and matched designs a verifier needs the stationary variance of the matched
filter per unit innovation (`matched_unit_var`). It comes from the AR fit of the
person's heart rate in the warm-up. It is one number per person, committed before the
audit. It summarises the autocorrelation of the person's heart rate; shifting the
heart rate by a constant leaves it unchanged, so it says nothing about the level. The
white design discloses nothing of this kind.

**Days before the audit.** The warm-up days appear with their declared data and
outputs, because the outcome regression is fitted on them. They carry no receipts.
Validity does not rest on them: every bet is placed on an audit day against that
day's fresh innovation, whatever the regression looks like.

**Verification.** `healthtwin verify packet.json` checks R1 to R8, recomputes the
innovations from the key and the beacon rounds, and recomputes the public e-process
with the same code as the audit. The result equals the audit's value bit for bit. For
a packet of the prototype it lists every rule with its result and says how many beacon
rounds, proofs and signatures it verified; `--json FILE` writes the same as data.

## Decisions above single packets

An accuser chooses which packets to show. Among many honest audits some reach a high
e-value by chance. Two rules prevent selective reporting:

- **Registry mean.** At a horizon fixed in advance, average the public e-values of all
  registered audits of a service, counting an audit with no valid packet as 0. The
  mean exceeds 20 with probability at most 5% for an honest service.
- **Registered group.** Pool the public bets of a group fixed in advance into one
  e-process, which may be watched continuously.

## A private alarm is not a ground for official action

The private tier is not protected against framing, by design. It serves an honest
person on their own device. An accuser who shapes their own declared data in step
with yesterday's shared value makes an honest insurer look guilty to the private tier
in 29% of persons within 5 years (attack A2, `docs/decisions.md`), and the feedback
check does not notice it.

It follows that a private alarm must not be what makes a regulator open a formal
audit of a service. If it were, a malicious person could have needless audits opened
against an honest service at will. A person may use a private alarm to decide for
themselves: to stop sharing the field, to change provider, to join a registered
group. An official decision is always taken on public evidence: valid packets, the
registry mean, or a registered group.

## What the simulation leaves out

- Real time. Order is a sequence number; there are no clocks, delays or losses.
- A real beacon and its failure modes. The prototype below verifies real rounds; it
  does not handle a beacon that stops or forks.
- A public-key infrastructure for services, and who compels a service to sign.
- Network observers, and any party other than the five above.

## The prototype with real cryptography

Prototype. The cryptography here has not been independently audited.

The prototype (`src/healthtwin/proto`, `docs/prototype.md`) replaces three simulated
parts and keeps everything else, including the tests of the audit.

| Simulated path (packet version 1) | Prototype (packet version 2) |
| --- | --- |
| The beacon is seeded bytes | Rounds of the drand quicknet chain; the verifier checks the network's BLS signature of each round against the pinned public key |
| Innovations by HMAC-SHA256 under a key that is opened after the audit | Innovations by a verifiable random function (ECVRF, RFC 9381); one proof per day; the secret key is never opened |
| Order of messages as sequence numbers | The service's receipt names the coming beacon round by number; the registry signs the round before which the commitment arrived |

**What the receipt now proves.** A round of the beacon cannot be computed before the
network publishes it. A service that signs "I received the declared data of day t,
and round r is still to come" has therefore fixed the declared data before the dither
of day t could be known to anybody, and the proof of day t, which is a proof for
round r, cannot have been made before round r. The service signs such a receipt only
while r is in the future by its own clock. The service is the party that a false
accusation would hurt, so its clock is the right one to trust for this.

**Rules on a version 2 packet.**

| Rule | Requirement in the prototype |
| --- | --- |
| R1 | The registry's signed statement names a round not later than the round of the first audit day |
| R2 | Each receipt names the round of its day and verifies for the declared data; the rounds increase from day to day |
| R3 | The proof of a day verifies for that day's round, so the shared field follows the round |
| R4 | A signed input cut-off statement every day, naming the round |
| R5 | No missing day |
| R6 | The audit is closed after its last day; no secret key is ever opened |
| R7 | Receipts and statements verify and match the data and outputs |
| R8 | The commitment opens to the VRF public key, the design, the budget and the filter value; the public key is valid |
| R9 | A duty, not a condition of validity: the proofs are not shown to anyone but the verifier before the close. A breach is recorded and gives a warning; the packet stays valid |
| R10 | Every round carries the signature of the pinned beacon chain |
| R11 | Every proof verifies under the committed public key |

**Two kinds of breach.** A breach of validity voids the packet: if it were tolerated,
an honest service could be made to look guilty, or the e-value would not be what it
claims. Declared data fixed after the beacon round (A1), a missing day (A4), a
signature, a beacon round or a proof that does not verify, a commitment that does not
open and a public key of small order are of this kind. A breach that only lowers the
power of the audit gives a warning: the packet stays valid and its e-value stands.
Proofs released before the close (R9) are of this kind.

**Why the public key is validated (R8).** A public key of small order makes the
output of the function the same for every input. An accuser who registers such a key
knows every innovation before the audit starts and can shape their declared data to
it, which is attack A1 again. The verifier refuses such a key
(`validate_key`, RFC 9381 section 5.4.5); a test builds the forged proofs and shows
that the check is what stops them.

### Altered packets

The one-command run (`python3 run.py`) makes five altered copies of the evidence packet
of its prototype run and gives each of them to the verifier. Each copy stands for a
route to cheating that this note names. `configs/tamper.toml` defines the copies and
the rules that must refuse each of them; it was committed before the check existed.
Every copy that alters a day alters the middle audit day (audit day 30 of 60), not the
first one, which follows the registration and could take a path of its own.

| Copy | What is altered | Route | Rules that must refuse it |
| --- | --- | --- | --- |
| 1 | One bit of the signature of the day's beacon round | A made-up random number | R10 |
| 2 | The round of the day before, with its true signature, in place of the day's own | A1: the dither is known before the data are declared | R2, R7, R11 |
| 3 | The record of the day says that the shared field was not sent | A4: withholding on chosen days | R5, R7 |
| 4 | The score of the day | An output edited after the fact | R7 |
| 5 | The public key, replaced by one of small order, with a commitment that matches it | A1 again | R8 |

A copy is refused as specified when the verifier declares it invalid, its violations
name exactly the listed rules, and, for copies 1 to 4, every violation names the
altered day. Copy 3 breaks R7 together with R5 because the service's cut-off statement
of that day says that the value arrived. With copy 5 the verifier stops at the key and
examines nothing else. One unaltered copy goes the same way and must be valid.

The unit tests of the verifier already build alterations of these kinds on a short
packet (`tests/test_proto.py`), so the outcome is expected by construction. The check
repeats them on the packet of the run that a reader has just made.

### Disclosure of proofs (R9) and attack A5b

With the keyed hash nothing about the innovations is shown until the key is opened
after the close. With the verifiable random function the twin can show a proof per
day, and that is the point of it: evidence can be checked while the key stays sealed.
But **the proof of a day gives away the innovations of that day.** Whoever holds the
proofs up to some day knows the dither up to that day.

R9: until the audit is closed, the proofs of past days go to the verifier only. They
are not shown to the service and are not published. No signature can enforce this. It
is a duty of the twin and of the verifier, and a verifier that passes proofs on to the
service weakens the audit quietly.

**A breach of R9 does not void the packet.** Early release lowers the power of the
audit and does not touch its validity. An honest service does not read the shared
field, so what it knows about the dither cannot change the probability of a false
alarm. The packet records the audit day s on which the proofs were released;
`healthtwin verify` treats the packet as valid, gives its e-value unchanged, and prints
this warning:

> The proofs were released on audit day s, before the audit was closed. An alarm is
> valid. The absence of an alarm does not show that the values of audit day s and
> earlier were not used after day s.

A registry counts such a packet with its e-value, not as 0. Voiding it would be
wrong twice: a valid alarm would be thrown away, and a service would gain a way to
kill a packet, namely to get the proofs leaked.

Attack A5b measures what a breach costs. A cheating service learns the dither of each
day d days later and uses the true heart rate wherever the value it reads is at least
d days old. Share of 728 persons whose private audit (120-day window) detects the
service within 5 years, two-layer dither, D = 0.5 bpm^2
(`results/reproduce/a5b_disclosure.json`):

| Service uses | sealed | d = 120 | d = 30 | d = 7 | d = 1 | key leaked |
| --- | --- | --- | --- | --- | --- | --- |
| yesterday's value | 99.9% | 99.9% | 99.9% | 99.9% | 2.8% | 2.8% |
| 7-day mean (today included) | 94.8% | 94.8% | 94.8% | 94.8% | 6.3% | 3.4% |
| 28-day mean (before today) | 84.1% | 84.1% | 84.1% | 6.5% | 2.1% | 2.1% |
| today's value | 99.5% | 99.5% | 99.5% | 99.5% | 99.5% | 4.1% |

- A delay longer than the memory of the service changes nothing: the service never
  holds a trace for a value it still reads.
- A delay shorter than its memory hides the use. One day of delay is enough against
  yesterday's value; one week removes most of a 28-day mean.
- Same-day use is not hidden by late traces at all. It is hidden only if the key
  itself leaks.

**A stronger service.** The matched layer of the dither is a filtered sum of past
innovations, and its filter is fitted to the warm-up, which the service received
without dither. A service that knows the innovations up to d days ago can therefore
also compute the part of the more recent dither that those old innovations still
carry, and remove it. The same run measures this service. At 5 years its gain is
largest for the 7-day mean with d = 7, which falls from 94.8% to 81.7%. The 28-day
mean with d = 7 falls from 6.5% to 3.7%, the 7-day mean with d = 1 from 6.3% to 4.8%,
today's value with d = 1 from 99.5% to 98.2%, and every other cell moves by less than
one percentage point.

The services' memories are not known in advance, so the duty is the simple one: no
proof leaves the verifier before the close. The numbers above say what a breach
costs, which is power against delayed use; they are the reason for the warning.

## Open points for the cryptographic design

These are questions for the design note, not decisions.

1. **The committed filter value.** Is one autocorrelation summary per person an
   acceptable disclosure? If not, the public tier can bet on the white innovation
   alone and disclose nothing, at a cost in power.
2. **Proving innovations without opening the key.** The prototype does this with
   ECVRF (RFC 9381): the twin proves each day's innovations and keeps the key. What
   stays open: the choice of ciphersuite and of the bytes that feed each layer; a
   review of the implementation, which is written with Python integers and is not
   constant time; and how a verifier is kept from passing proofs on (R9), which no
   signature enforces.
3. **Why the innovation must stay secret from the service during the audit.** The
   argument behind R6 should be written out, including what a service can infer from
   the shared values alone.
4. **Commitment format.** Field encoding, domain separation, and whether the filter
   value should have its own commitment.
5. **Binding the beacon.** In the prototype the receipt and the cut-off statement name
   the round by number, the VRF input holds the chain hash and the round number, and
   a fixed schedule says which round belongs to which day. What stays open: what
   happens when the beacon is late or stops, and whose clock decides that a round is
   still to come.
6. **Proof that the shared value was sent.** Today the service's statement says
   whether it arrived. A salted commitment to the shared value could bind what was
   sent without revealing it.
7. **The wording of the input cut-off statement**, and what a service can truthfully
   sign about inputs it obtains outside the gateway.
8. **The warm-up data**, which are not receipted.
9. **The registry.** Who runs it, and how a missing packet is established.
10. **A service that refuses a receipt (implementation).** If the service refuses the
    receipt of a day, or does not answer, the twin cannot share on that day, and rule
    R5 then voids the packet for a missing day. A cheating service can therefore kill
    an audit by refusing a single receipt. Proposed solution, open to review: a
    decision "this day is skipped" that is taken before the round of that day is
    published does not touch validity, whoever takes it, because it is taken without
    knowledge of the innovations of the day. The multiplier of such a day counts as 1
    and the packet is not voided. The packet is voided only if a day that has a
    receipt is not completed (attack A4). This is not implemented.
