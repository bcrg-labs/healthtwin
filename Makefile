PY ?= $(firstword $(wildcard .venv.nosync/bin/python .venv/bin/python) python3)

.PHONY: run test test-page quick reproduce demo real vrf proto proto-equality

run:
	$(PY) run.py

test:
	$(PY) -m pytest

test-page:
	$(PY) -m pytest -m browser -rs

quick:
	$(PY) experiments/e1_validity.py --config configs/quick.toml --out results/quick
	$(PY) experiments/e2_frontier.py --config configs/quick.toml --out results/quick
	$(PY) experiments/feedback_strength.py --config configs/quick.toml --out results/quick
	$(PY) experiments/e3_framing.py --config configs/quick.toml --out results/quick
	$(PY) experiments/e5_crowd.py --config configs/quick.toml --out results/quick
	$(PY) experiments/a5b_disclosure.py --config configs/quick.toml --out results/quick
	$(PY) experiments/negative_control.py --config configs/quick.toml --out results/quick

reproduce:
	$(PY) experiments/e1_validity.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/e2_frontier.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/feedback_strength.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/e3_framing.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/e5_crowd.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/a5b_disclosure.py --config configs/reproduce.toml --out results/reproduce
	$(PY) experiments/negative_control.py --config configs/reproduce.toml --out results/reproduce

demo:
	$(PY) scripts/build_site.py --site demo --real

real:
	$(PY) experiments/e4_real.py --out results/real

vrf:
	$(PY) experiments/vrf_equivalence.py --out results/vrf

proto:
	$(PY) -m healthtwin.cli proto --out results/proto
	$(PY) -m healthtwin.proto.tamper --packet results/proto/packet.json --verdict results/proto/verify.json --out results/proto/tamper.json
	$(PY) -m healthtwin.proto.contents --run results/proto --out results/proto/contents.json

proto-equality:
	$(PY) -m healthtwin.cli proto --out cache/proto_730 --constants experiment --days 730
	$(PY) experiments/proto_equality.py --run results/proto --run cache/proto_730 --out results/proto/equality.json
