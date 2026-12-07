# Is my noise model any good?

Three commands measure how closely a NoiseVault profile matches hardware counts.
You need a profile and a counts file.
To follow along offline, download the example counts from `ibm_kingston@2026-04-15`.
NoiseVault simulated them at 1.8 times gate errors and 1.3 times readout errors.

```bash
curl -O https://raw.githubusercontent.com/dvgyl/noisevault/main/examples/kingston-simulated.counts.json
```

See [Measure a profile against hardware](recipes.md#measure-a-profile-against-hardware) to collect counts from a real device.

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

## 2. Score the profile on the counts

```text
$ nv score ibm_kingston@2026-04-15 kingston-simulated.counts.json
counts kingston-simulated.counts.json, simulated, sha256:b1b70f902611
run 2026-04-16 09:30Z on ibm_kingston, qubits 148-149-150-151

model                        fingerprint   age  log score   excess  noise 95%  quadratic
ibm_kingston@2026-04-15  nv:609c845ed934  26 h   -0.85501  0.00362    0.00138    0.70980
```

Read `excess` against `noise 95%`.
`excess` measures how far the profile sits from the best possible forecast.
`noise 95%` is the 95th percentile of shot noise if the profile were exact.
Here `0.00362` exceeds `0.00138`, proving a real mismatch.
A `ruled out` column also appears whenever the profile assigns probability `0` to an observed outcome.

## 3. Fit factors and compare profiles

`nv compare` fits one gate factor and one readout factor, and `-o` saves the fitted profile.

```text
$ nv compare ibm_kingston@2026-04-15 kingston-simulated.counts.json -o fitted.json
...
gate errors     x2.16 (95% interval 1.74 to 2.58)
readout errors  x1.34 (95% interval 1.16 to 1.54)
fit             within shot noise on every circuit (p = 0.7)
evidence        simulated
split           no held-out split

saved: fitted.json, ibm_kingston nv:646a8066f2b5 with the fitted factors
```

Now rank both profiles together with `nv score`, which runs a paired test against the top model.

```text
$ nv score ibm_kingston@2026-04-15 fitted.json kingston-simulated.counts.json
model                        fingerprint   age  log score   excess  noise 95%  quadratic
fitted.json              nv:646a8066f2b5  26 h   -0.85221  0.00083    0.00142    0.71001
ibm_kingston@2026-04-15  nv:609c845ed934  26 h   -0.85501  0.00362    0.00138    0.70980

ibm_kingston@2026-04-15 against fitted.json:
  log score: fitted.json is better by 0.00280 per shot than
    ibm_kingston@2026-04-15 (z = 4.27, p = 1.9e-05, standard error 0.00065)
```

Because `fitted.json` was fitted on these same counts, evaluate any fitted profile on held-out shots or circuits for a fair test.
On deep-suite runs, `nv compare` splits training and held-out circuits automatically, and [Held-out data](scoring.md#held-out-data) shows how to split arbitrary files in five lines of Python.

## What a score does not tell you

A score applies only to circuits like those in the counts file.

- **Short circuits leave wide intervals.** Here the gate factor runs from `1.74` to `2.58`. The [deep circuit set](recipes.md#run-the-deep-circuit-set) narrows that interval roughly 8 times at the same shot budget.
- **Repeated single-axis gates sit outside stochastic models.** Small coherent over-rotations add up when one gate repeats many times. On IBM hardware, 256 `sx` gates returned the ideal result in about 1% of shots where the calibration predicted about 70% ([Limitations](limitations.md#comparison-with-hardware)). `nv score` separates those probes into a [probe report](scoring.md#probe-circuits-and-what-a-score-leaves-out).
