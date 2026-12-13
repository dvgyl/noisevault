# Is my noise model any good?

A profile is a forecast of the counts that a device gives.
This page tests that forecast on counts in five steps.
The most important rule comes first.
Test a fitted profile only on shots or circuits that the fit did not see.

To follow along offline, download the example counts from `ibm_kingston@2026-04-15`.
NoiseVault simulated them at 1.8 times the gate errors and 1.3 times the readout errors.

```bash
curl -O https://raw.githubusercontent.com/dvgyl/noisevault/main/examples/kingston-simulated.counts.json
```

See [Measure a profile against hardware](recipes.md#measure-a-profile-against-hardware) to collect counts from a real device.
The [offline workshop](workshop.md) uses the same counts and a second file with held-out circuits.

## 1. Inspect the profile

```text
$ nv show ibm_kingston@2026-04-15
ibm_kingston@2026-04-15T07:15:15Z  nv:609c845ed934
device        IBM, Heron r2, superconducting, 156 qubits
...
readout       median error 9.52e-03 (P(1|0) 8.79e-03, P(0|1) 1.15e-02)
value ages    readout 0.7 h, T1 7.9 h, T2 7.8 h, 1q gates 7.2 h, 2q gates 6.5 h
              older than the calibration time (median)
```

Check two details first.

- **`value ages`.** Individual metrics often predate `calibrated_at` by hours or days.
- **Zero readout errors.** When a profile states a readout error of `0`, `nv show` lists those qubits. Hardware still errs occasionally on them, ruling out the unfloored profile. Use `nv score --floor` or `Profile.floored()` to replace stated zeros ([Scoring](scoring.md#ruled-out)).

## 2. Score the unchanged profile

```text
$ nv score ibm_kingston@2026-04-15 kingston-simulated.counts.json
counts kingston-simulated.counts.json, simulated, sha256:b1b70f902611
run 2026-04-16 09:30Z on ibm_kingston, qubits 148-149-150-151

model                        fingerprint   age  log score   excess  noise 95%  quadratic
ibm_kingston@2026-04-15  nv:609c845ed934  26 h   -0.85501  0.00362    0.00138    0.70980
```

Read `excess` against `noise 95%`.
`excess` measures how far the profile sits from the best possible forecast.
`noise 95%` is the 95th percentile of the excess in counts simulated from the profile itself, so it shows the shot noise of an exact profile.
Here `0.00362` exceeds `0.00138`, so the observed mismatch is larger than 95% of the simulated shot-noise values.
This shows a mismatch on these shots.
It does not show the cause of the mismatch, its size on other circuits, or which correction would remove it.
A `ruled out` column also appears whenever the profile assigns probability `0` to an observed outcome.

## 3. Fit on one half and score the other half

`MeasuredCounts.split(0.5, seed=1)` puts half of the shots of each circuit in `train` and the other half in `test`.
The fit sees `train` only.
The score then compares the fitted profile and the unchanged profile on `test`.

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
result = paired(fit.score(test), base.score(test))
print(f"held-out log gain {result.log.difference:+.5f} nats per shot")
print(f"approximate p = {result.log.p_value:.2g}, reason {result.log.reason}")
print(f"better {result.better}")
# held-out log gain +0.00316 nats per shot
# approximate p = 0.00041, reason diagnostic_only
# better neither
```

With the downloaded file, replace the lines that make `data` with `data = load_counts("kingston-simulated.counts.json")` from `noisevault.counts`.

The held-out log gain is the fitted log score minus the unchanged log score on the `test` shots.
A positive gain means that the fit gives a higher log score than the unchanged calibration on these held-out shots.
It does not show a gain on other circuits or on a later day.
A fit also does not need to improve every score or every circuit.
The p-value comes from a normal approximation, so NoiseVault labels it as a diagnostic.
`better` stays `neither` because the approximation alone cannot decide a winner ([Scoring](scoring.md#the-paired-test)).

This split gives new shots of the same circuits.
It does not test a new circuit or a later day.

## 4. The mistake to avoid

A fit that sees all shots is biased toward those shots, so a score on them is not a test.
The bias does not make every training score higher, and the training gain can be smaller than a held-out gain.
NoiseVault detects this reuse from the fit record of the profile.
It then shows the training improvement only.
The score of the fitted profile gives no p-value and no `noise 95%` value, and the paired comparison gives no p-value.

```python
from datetime import UTC, datetime

import noisevault as nv
from noisevault.counts import plan, simulate
from noisevault.score import paired

base = nv.load("ibm_kingston@2026-04-15")
truth = {"gates": {"factor": 1.8}, "readout": {"factor": 1.3}}
device = base.model_copy(update={"unmodeled_error": truth})
run_at = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
data = simulate(device, plan(base), shots=4000, seed=1, run_at=run_at)

fit = base.compare(data).fitted_profile()
reused = paired(fit.score(data), base.score(data))
print(f"training improvement {reused.log.difference:+.5f} nats per shot")
print(f"p-value {reused.log.p_value}, reason {reused.log.reason}")
# training improvement +0.00280 nats per shot
# p-value None, reason training_reuse
```

The command line gives the same result when you score a fitted profile on its training counts.

```text
$ nv compare ibm_kingston@2026-04-15 kingston-simulated.counts.json -o fitted.json
...
saved: fitted.json, ibm_kingston nv:934dd2abd552 with the fitted factors
$ nv score ibm_kingston@2026-04-15 fitted.json kingston-simulated.counts.json
...
note on fitted.json: the profile was fitted on shots of these counts, so the
  scores show the training improvement only, with no test

ibm_kingston@2026-04-15 against fitted.json:
  log score: mean difference 0.00280 per shot
    (training improvement only, the profile was fitted on these shots)
  quadratic score: mean difference 0.00020 per shot
    (training improvement only, the profile was fitted on these shots)
  verdict: none, training improvement only (a profile was fitted on these shots)
```

A fitted profile from an older release can hold the seven original fit fields, such as `counts` and `run_at`.
It does not hold the five newer lineage fields, such as `root_counts` and `fit_programs`.
NoiseVault still finds reuse when the scored counts have the `counts` digest of the fit.
For other counts of the same calibration or device, it prints a warning that the overlap is unknown.
A profile with no fit record, such as a calibration profile, gets no overlap check.

## 5. Score circuits that the fit never saw

A deep-suite run holds `train` circuits and held-out circuits.
`test_near` circuits resemble the training circuits, and `test_far` circuits differ from them.
`nv compare` fits on `train` only and scores the held-out circuits on the fixed forecast.

```bash
curl -O https://raw.githubusercontent.com/dvgyl/noisevault/main/examples/kingston-suite-simulated.counts.json
```

```text
$ nv compare ibm_kingston@2026-04-15 kingston-suite-simulated.counts.json
ibm_kingston@2026-04-15 nv:609c845ed934 on qubits 148-149-150-151
counts kingston-suite-simulated.counts.json, simulated, sha256:39e4adb7c25d
run 2026-04-16 09:30Z, 26 h after calibration

circuit      shots  profile TVD  fitted TVD  noise TVD 95%
readout       4000       0.0096      0.0033         0.0054
readout_1     4000       0.0112      0.0029         0.0050
deep_d24_s0   4000       0.1214      0.0122         0.0184

gate errors     x1.75 (95% interval 1.65 to 1.86)
readout errors  x1.45 (95% interval 1.29 to 1.64)
fit             within shot noise on every circuit (p = 0.92)
evidence        simulated
split           train fit (3 circuits), held-out (4 circuits)
held-out        log gain +0.0155 nats per shot against the unchanged calibration
                quadratic gain +0.0059 per shot
                worst ideal-result error 0.0181 on deep_d24_s2
                calibration TVD 0.0498 -> fitted TVD 0.0126

Factors multiply the profile's error rates, so x2 means about twice the errors.
On these qubits, the factors absorb crosstalk, leakage, coherent error and idle
error beyond T1 and T2. The profile from -o applies the factors to every qubit.
```

Read three lines together.

- **`fit`.** The training mismatch. A small p-value means that two factors do not explain every training circuit.
- **`log gain`.** The unchanged log loss minus the fitted log loss on the held-out circuits, in nats per shot.
- **`worst ideal-result error`.** The largest error in the probability of the one ideal result of a held-out circuit.

Both intervals cover the true factors 1.8 and 1.3.
The held-out lines show what the fit does on circuits that it never saw.

## What a score does not tell you

A score applies only to circuits like those in the counts file.

- **A factor near 1 does not prove accuracy.** A factor near 1 means that a scaling of that error helps little. Other errors can still leave large residuals, as the [realism table](realism/table.md) shows.
- **Short circuits leave wide intervals.** A fit on all shots of the first example file gives a gate interval from `1.74` to `2.58`. The [deep circuit set](recipes.md#run-the-deep-circuit-set) narrows that interval roughly 8 times at the same shot budget.
- **Repeated single-axis gates sit outside stochastic models.** Small coherent over-rotations add up when one gate repeats many times. On IBM hardware, 256 `sx` gates returned the ideal result in about 1% of shots where the calibration predicted about 70% ([Limitations](limitations.md#comparison-with-hardware)). `nv score` separates those probes into a [probe report](scoring.md#probe-circuits-and-what-a-score-leaves-out).
