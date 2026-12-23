# Offline workshop

This workshop takes 15 minutes, after the install.
You fit a noise model to counts and then test the fit on data that it never saw.
Everything runs offline on a laptop, with no account and no simulator framework.

At the end you can do four things.

- Predict which forecast scores higher before you run a score.
- Fit two error factors and score the fit on held-out shots or held-out circuits.
- Explain why a score on the training shots proves nothing.
- Explain why a factor near 1 can still come with a poor fit.

## Before the session

Install NoiseVault from a checkout of this repository, in a new virtual environment with Python 3.11 to 3.14.
The install needs the network, so do it before the session.

```bash
git clone https://github.com/dvgyl/noisevault.git
cd noisevault
pip install .
cd examples
```

The check script uses features that came after the 0.5.0 release, such as `RuleTest.reason`.
So the package from `pip install noisevault` does not match the kit.
The checkout still reports version 0.5.0.
From the next release, the package and the kit of that release will match.

The kit is the `examples` folder of the checkout.
It holds two counts files and a check script.

Run the check script in that folder.
It checks the profile fingerprint and the digest of each counts file, and then runs both exercises.
It takes about 10 seconds.

```text
$ python workshop_check.py
environment
  python 3.13.15, noisevault 0.5.0, numpy 2.5.5
  profile ibm_kingston@2026-04-15 nv:609c845ed934
  kingston-simulated.counts.json sha256:b1b70f902611 ok
  kingston-suite-simulated.counts.json sha256:39e4adb7c25d ok

exercise 1: shot split, new shots of the same circuits
  train sha256:7c227e48c5ae, test sha256:5976b6755a6d
  gate factor x1.97, readout factor x1.36
  training mismatch p = 0.41
  held-out log gain +0.00316 nats per shot
  worst ideal-result error 0.0035 on mirror
  on its own training shots: log gain +0.00238, p-value None, reason training_reuse

exercise 2: suite split, circuits that the fit never saw
  train: readout, readout_1, deep_d24_s0
  test_near: deep_d24_s2
  test_far: ghz_chain, mirror, single_qubit
  gate factor x1.75, readout factor x1.45
  training mismatch p = 0.92
  held-out log gain +0.01546 nats per shot
  worst ideal-result error 0.0181 on deep_d24_s2

workshop check passed
```

Your Python and NumPy versions can differ.
The other lines must match, apart from the last digit of a number.

## The data

Both counts files are simulations, not hardware results.
NoiseVault made them from the bundled `ibm_kingston@2026-04-15` profile with known factors.
The gate errors are 1.8 times the calibration, and the readout errors are 1.3 times the calibration.
Because you know the true factors, you can check what each method finds.

- `kingston-simulated.counts.json` holds 4 circuits with 4,000 shots each.
- `kingston-suite-simulated.counts.json` holds 7 circuits of the deep circuit set with 4,000 shots each. Three circuits are `train` circuits. One `test_near` circuit resembles them, and three `test_far` circuits differ from them.

## Exercise 1. New shots of the same circuits

Predict first.
The fitted profile and the unchanged calibration will score the same `test` shots.
Which one scores higher, and by about how much?

`split(0.5, seed=1)` puts half of the shots of each circuit in `train` and the other half in `test`.
The fit sees `train` only.

```python
from datetime import UTC, datetime

import noisevault as nv
from noisevault.counts import plan, simulate
from noisevault.score import paired

base = nv.load("ibm_kingston@2026-04-15")
# These lines make the counts of kingston-simulated.counts.json offline.
truth = {"gates": {"factor": 1.8}, "readout": {"factor": 1.3}}
device = base.model_copy(update={"unmodeled_error": truth})
run_at = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
data = simulate(device, plan(base), shots=4000, seed=1, run_at=run_at)

train, test = data.split(0.5, seed=1)
fit = base.compare(train).fitted_profile()
held_out = paired(fit.score(test), base.score(test))
reused = paired(fit.score(train), base.score(train))
print(f"held-out log gain {held_out.log.difference:+.5f}, reason {held_out.log.reason}")
print(f"training log gain {reused.log.difference:+.5f}, reason {reused.log.reason}")
# held-out log gain +0.00316, reason diagnostic_only
# training log gain +0.00238, reason training_reuse
```

The block makes the counts in memory, so it runs in any folder.
In the kit folder, use `data = load_counts("kingston-simulated.counts.json")` from `noisevault.counts` in its place.

The held-out log gain is the fitted log score minus the unchanged log score on the `test` shots, in nats per shot.
The fit forecasts new shots better than the unchanged calibration.

The second line scores the fit on its own training shots.
NoiseVault finds the reuse in the fit record and gives no p-value, because a fit always favors the shots that chose it.
Here the training gain is even smaller than the held-out gain, so a training score can mislead in either direction.

This split tests new shots of the same circuits under the same conditions.
It does not test a new circuit or a later day.

## Exercise 2. Circuits that the fit never saw

Predict first.
Will the fit help more or less on circuits that it never saw?

`compare` finds the roles from the circuit names.
It fits on the `train` circuits and scores the `test_near` and `test_far` circuits on the fixed forecast.

```python
from datetime import UTC, datetime

import noisevault as nv
from noisevault.counts import simulate
from noisevault.suite import role, suite

base = nv.load("ibm_kingston@2026-04-15")
# These lines make the counts of kingston-suite-simulated.counts.json offline.
names = {
    "readout",
    "readout_1",
    "deep_d24_s0",
    "deep_d24_s2",
    "ghz_chain",
    "mirror",
    "single_qubit",
}
truth = {"gates": {"factor": 1.8}, "readout": {"factor": 1.3}}
device = base.model_copy(update={"unmodeled_error": truth})
circuits = [c for c in suite(base) if c.name in names]
run_at = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
data = simulate(device, circuits, shots=4000, seed=1, run_at=run_at)

comparison = base.compare(data)
held = comparison.held_out
print(" ".join(f"{c.name}={role(c.name)}" for c in data.circuits))
print(f"gate x{comparison.gates.factor:.3g}, readout x{comparison.readout.factor:.3g}")
print(f"held-out log gain {held.log_gain:+.4f} nats per shot")
print(f"worst ideal-result error {held.worst_ideal_error:.4f} on {held.worst_ideal_circuit}")
# ghz_chain=test_far mirror=test_far single_qubit=test_far readout=train readout_1=train deep_d24_s0=train deep_d24_s2=test_near
# gate x1.75, readout x1.45
# held-out log gain +0.0155 nats per shot
# worst ideal-result error 0.0181 on deep_d24_s2
```

In the kit folder, `nv compare ibm_kingston@2026-04-15 kingston-suite-simulated.counts.json` prints the same numbers.
The block makes the same counts as the saved file, but the digest differs after version 0.5.0 because a counts file records its NoiseVault version.

Read three numbers together.

- **Training mismatch.** The fit p-value on the `train` circuits, which is p = 0.92 in the output of `workshop_check.py`. A small value means that two factors do not explain every training circuit.
- **Held-out log gain.** The unchanged log loss minus the fitted log loss on the held-out circuits.
- **Worst ideal-result error.** The largest error in the probability of the one ideal result of a held-out circuit.

Both intervals of this fit cover the true factors 1.8 and 1.3.
The held-out gain is positive on circuits that the fit never saw.
The worst ideal-result error shows the size of the largest remaining miss.

## Reflection. A factor near 1 with a poor fit

The [realism table](realism/table.md) holds an early hardware run on `ibm_fez` from 2026-11-12.
Its gate factor is x0.936, within 7% of the calibration.
Its fit p-value is 0.0025, the smallest value that 400 resampled fits can give.

Discuss these questions in pairs.

- Does the factor show that the calibration is accurate within 7%?
- What can a single factor absorb? Think of crosstalk, leakage and coherent rotations.
- Which number from Exercise 2 would you want for this run before you trust the profile?

A factor near 1 only means that a scaling of that error helps little.
The small p-value shows that two factors leave a mismatch that shot noise does not explain.
That run recorded no held-out score, so it cannot answer the third question.

## Optional. Check one framework

With one framework installed, `nv check` compares its export with the NoiseVault reference.
A pass shows that the export implements the profile as intended.
A pass does not measure how well the profile matches hardware.

```bash
pip install "noisevault[qiskit]"
nv check ibm_kingston@2026-04-15
```

## Data and rights

The counts files and the check script are part of NoiseVault under the Apache License 2.0.
The `ibm_kingston` profile comes from the `qiskit-ibm-runtime` fake backends, which are also under the Apache License 2.0.
Run `nv cite ibm_kingston@2026-04-15` to cite the profile with its fingerprint.
[NOTICE](../NOTICE) gives the source files and their licenses.
