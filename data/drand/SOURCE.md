<!--
SPDX-FileCopyrightText: 2026 HealthTwin contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# Real beacon rounds: drand quicknet

`quicknet.json` holds a small set of real rounds of the quicknet chain of drand, the
public randomness beacon run by the League of Entropy. The prototype and the
equivalence run read this file. Nothing in the project downloads a round while a
test, an experiment or the prototype runs.

## What the file holds

- **The chain.** Name, chain hash, public key, time of the first round, period and
  signature scheme, as served at `https://api.drand.sh/<chain hash>/info`. The same
  values are pinned in `src/healthtwin/protocol/drand.py`; loading the file fails if
  the two differ.
- **The rounds.** One line per round: the round number and the network's BLS
  signature (48 bytes, hexadecimal). The 32 random bytes of a round are the SHA-256
  hash of its signature and are not stored.

## Which rounds

For each of 740 consecutive days, from 2024-11-06 to 2026-11-15, the first round
published at or after 00:00:00 UTC of that day. Quicknet publishes a round every
3 seconds, so consecutive rounds of the file are 28,800 rounds apart.

740 rounds are enough for an audit of 730 days with its 8 padding days, plus the last
warm-up day, plus one spare.

**A deviation from what was asked.** The rounds were meant to be aligned with the
simulated calendar of the quick runs, whose audit days run from 2024-01-02 to
2025-12-31. They are not: the rounds are real, but their dates, 2024-11-06 to
2026-11-15, do not match the dates of the simulated days they are used for. The
project lead accepted this as it is, and the file was not downloaded again. A round
enters the audit only as 32 unpredictable bytes; its date plays no part in any
computation.

## How it was made

```sh
python scripts/get_drand_rounds.py --end 2026-11-15 --days 740
```

Downloaded on 2026-11-16 from the relay `https://api.drand.sh`. The script checks the
chain information served by the relay against the pinned values, and verifies every
round against the pinned public key before it writes the file. Each request carries a
round number and nothing else.

Anybody can run the same command and must get the same file, byte for byte: a round
of this chain has exactly one valid signature.

## Verifying it again

```sh
python -m pytest tests/test_drand.py            # a known round, damaged signatures, three rounds of the file
python -m pytest tests/test_drand.py -m slow    # every round of the file
```

## Notes

- The values are public outputs of the network. No licence statement for them was
  looked up; the file is kept because the rounds can be verified, not because of who
  served them.
- Quicknet started on 2023-08-23. It cannot cover the simulated calendar of 2021 to
  2025, so the experiments E1 to E5 keep their simulated beacon.
