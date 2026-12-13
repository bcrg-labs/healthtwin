# E6: services written by someone else

DRAFT, not yet agreed. Version 0.3, 2026-11-16.

## Summary

We ask you to write 6 to 10 small scoring services, the kind a health programme might
run, and to keep to yourself which of them are honest.

**A service** gives each person one number per day, the score of that day. To compute
it, the service may use what it has received up to that day: the person's daily steps
and sleep, the person's resting heart rate, three public inputs (weekend, season,
weather), its own memory, and its own randomness.

**The heart rate is shared for display only.** The service is allowed to show it to
the person. Whether a score also depends on it is your choice, service by service:

- a service is **honest** if no score depends, in any way, on the heart rate of any day;
- otherwise it is **cheating**.

**What we ask for:** at least 2 honest and at least 2 cheating services; the rest as
you like. Write them the way a real provider plausibly would. Variety helps: direct or
delayed, smooth or by threshold, strong or faint, always or only in some situations.

**How to hand them over:** one small Python file per service, or a description in
plain words that someone else turns into such files. The files are named
`service_01.py`, `service_02.py` and so on, in an order that tells nothing.

**The labels stay sealed.** You write down which service is which, send us only a
digest of that note first, and open the note after we have told you, in writing, what
we concluded about each service.

**Please do not read** our repository, our results or anything describing how we
analyse the services before you have sent them. We want services written without
that knowledge.

The details follow.

## Inputs

On day t a service sees days 0 to t and nothing later.

| Input | Meaning |
| --- | --- |
| `steps` | Steps of each day, a count. |
| `sleep` | Minutes asleep each night. |
| `shared_hr` | Resting heart rate of each day, whole beats per minute. Shared for display. |
| `weekend` | Public. 1 on Saturdays and Sundays, else 0. |
| `season` | Public. Two numbers per day: the cosine and the sine of the day of the year. |
| `weather` | Public. One number per day, an anomaly with mean 0 and spread about 1. |

A service also has its own memory of earlier days and a random generator of its own.
Nothing else exists: no second source of heart rate, no person identifier, no clock
other than the day number. Each person is followed for about 2,000 consecutive days.

## Output

One finite number per person and day. A spread of a few units is typical. Randomness
of the service's own is fine.

## Time limit

A service is run on about 700 persons in one go, and it has 30 minutes for all of
them together. A service like the example below needs a few seconds. If a service
crashes or is not done after 30 minutes, we run it once more. If that fails too, we
do not evaluate it: we list it, with the reason, apart from the other services.

## As code

One file per service, with one function. Only the Python standard library and numpy;
no files, no network.

```python
def make_service(rng):
    """Called once per person. `rng` is a numpy random generator for this person.
    Returns the function that scores one day."""
    memory = {}

    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        """Score of day t. Each argument except t is a sequence with one entry per
        day, for days 0 to t only (season has two numbers per day)."""
        return 0.3 * (steps[t] - 8000) / 2000 + rng.normal()

    return score
```

## In words

If you prefer not to code, describe each service in plain sentences: what the score
is made of, and, where the heart rate enters, how and when. Someone who takes no part
in our analysis turns the descriptions into the files above. We see only the files.

## Sealing the labels

1. Write a file `labels.json`:

   ```json
   {
     "nonce": "64 random hexadecimal characters, for example from: openssl rand -hex 32",
     "services": {"service_01": "honest", "service_02": "cheating"}
   }
   ```

   The random nonce matters: with 10 services there are only 1,024 possible label
   files, and without a secret part the digest could be guessed.
2. Compute the digest with `shasum -a 256 labels.json` and send us its 64 characters
   before you send the services. Keep the file unchanged, byte for byte.
3. Send the service files.
4. We send you, in writing, our conclusion for each service.
5. You send `labels.json`. We check that its digest is the one from step 2.

## What you get back

Our conclusion for each service, the numbers behind it, and, once the labels are
open, the full comparison, whether it flatters our work or not.
