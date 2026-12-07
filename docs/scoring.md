# Score a profile as a forecast

A noise model assigns a probability to every outcome of a circuit, making it a probabilistic forecast of measured counts.
`nv score` and `noisevault.score` evaluate how well one or more profiles forecast a counts file without fitting any parameters.
They use strictly proper scoring rules, which award the highest expected score to the true distribution.

Whereas `nv compare` fits two error factors and checks whether they explain every circuit, `nv score` ranks arbitrary models directly against the same counts.
Any profile can be scored if the reference simulator can run the circuits on the measured qubits.
That includes profiles from another date, another device, or a hand-written file.

## Scoring rules

For outcome probability `p(x)` from the profile (with `unmodeled_error` applied) and measured frequency `f(x)`, a higher score is better.

- **Log score.** Each shot scores `ln p(x)`, giving circuit mean `sum_x f(x) ln p(x)`. For three or more outcomes, log score is the unique proper local rule up to scale.
- **Quadratic score.** Each shot scores `2 p(x) - sum_y p(y)^2`, equal to `1` minus the discrete Brier score. It stays finite even when a model is ruled out.

The total score averages across all shots of all scored circuits.
`same_calibration` checks whether the profile matches the counts file's `calibration_fingerprint`, and `calibration_age` equals `run_at - device.calibrated_at`.

## Ruled out

A profile can assign probability `0` to an outcome that actually occurred, often because of a stated `0` readout error.
`ruled_out` counts those shots, and the log score becomes `-inf`.
Even one impossible shot proves the hardware does not follow that exact model, though quadratic score can still rank ruled-out models.

Because a stated `0` usually reflects zero errors in vendor test shots, `nv show` lists `zero_readout_qubits`.
`nv score --floor` (or `Profile.floored()`) replaces each stated `0` with half the profile's smallest positive readout probability.

```python
import noisevault as nv

profile = nv.load("ibm_kingston")
floored = profile.floored()
print(profile.zero_readouts(), floored.short_fingerprint)
```

`floored()` updates the fingerprint and appends a provenance note.
When a profile has no positive readout probability anywhere, `floored()` returns it unchanged and `nv score` prints a hint.

## Excess and shot-noise reference

The saturated log score `sum_x f(x) ln f(x)` is the highest score possible on the measured counts.
The `excess` is the gap between saturated log score and profile log score, equal to the plug-in Kullback-Leibler divergence in nats per shot.

```text
excess = sum_x f(x) ln( f(x) / p(x) )
```

Shot noise makes `excess` positive even for a true model.
NoiseVault therefore draws 200 bootstrap datasets from the profile (seeded from the counts SHA-256) to compute `excess_noise_mean`, `excess_noise_95`, and the p-value `(1 + count(drawn >= measured)) / 201`.
A small p-value means the fixed profile does not match the device.

On hardware Class C runs (unattested probabilities, filtered results, enabled mitigation, or `"unknown"` origin), `nv score` prints the evidence class.
It keeps descriptive log and quadratic scores while suppressing the multinomial p-value (`null` in JSON).
Simulated files (`source: "simulated"`) always compute full p-values normally.

## The paired test

`paired(a, b)` tests whether forecast `a` or `b` scores higher on the same counts and circuits.
For each shot difference `d(x) = s_a(x) - s_b(x)` on circuit `c` with `N_c` shots, the normal statistic uses total difference `D = sum_c N_c mean_c` and variance `Var(D) = sum_c N_c var_c`.

To keep unseen rare outcomes from causing false rejections under the log rule, `paired` applies two safeguards.

- **Rare-outcome pooling.** Unseen outcomes with expected count below `1` under both profiles merge into a single pooled outcome.
- **Unseen-mass variance.** The Good-Turing plus rule-of-three bound `(n_1 + 3) / N_c` (where `n_1` counts singleton outcomes) multiplies the worst unseen `(d(x) - mean_c)^2` and adds to `var_c`.

In tests of a near-zero readout-error trap, these safeguards cut false verdicts from 92% to 0 of 4,000 runs.
On a 6-qubit benchmark at 5% nominal level, type-I error stayed conservative at 3.2%.
They remain heuristic guards rather than a worst-case guarantee against adversarial rare outcomes.

The log rule decides `better` (`"a"`, `"b"`, or `"neither"` at `p < 0.05`).
When one model is ruled out, the non-ruled-out model wins.
When both are ruled out, or when one assigns `0` to an unseen outcome the other expects, the quadratic rule decides.
Models report `"identical"` only when both `abs(total)` and standard error are at most `1e-12 * scale`.
A constant non-zero shift across every observed shot (`error == 0`, `abs(total) > 1e-12 * scale`) is therefore reported as `"tested"` with the winning side rather than `"identical"`.

The paired test assumes independent shots, sufficient shots for normality, and models fixed before seeing the scored counts.
`nv score` tests the top model against each other model with no multiple-testing correction, so pass only two models for a planned pairwise comparison.

## Held-out data

On deep-suite counts containing both `train` and held-out circuits (`test_near` or `test_far`), `nv compare` fits on `train` circuits only.
It then scores held-out circuits on the fixed forecast.
For arbitrary counts files, `MeasuredCounts.select(names)` filters circuits and `MeasuredCounts.split(fraction, seed)` splits each circuit's shots randomly without replacement.

```python
import noisevault as nv
from noisevault.counts import plan, simulate
from noisevault.score import paired, score

kingston = nv.load("ibm_kingston@2026-04-15")
device = kingston.model_copy(update={"unmodeled_error": {"gates": {"factor": 1.8}}})
counts = simulate(device, plan(kingston), shots=8000, seed=1)

train, test = counts.split(0.5, seed=1)
fitted = kingston.compare(train).fitted_profile()
result = paired(score(fitted, test), score(kingston, test))
print(result.better)
# a
```

Here `fitted` (`a`) beats the unscaled calibration on shots the fit never saw.

## CLI example

Score `ibm_kingston@2026-04-15` and `ibm_fez` on [`examples/kingston-simulated.counts.json`](../examples/kingston-simulated.counts.json).

```text
$ nv score ibm_kingston@2026-04-15 ibm_fez kingston-simulated.counts.json
counts kingston-simulated.counts.json, simulated, sha256:b1b70f902611
run 2026-04-16 09:30Z on ibm_kingston, qubits 148-149-150-151

model                             age  log score   excess  quadratic  ruled out
ibm_kingston@2026-04-15          26 h   -0.85501  0.00362    0.70980          0
ibm_fez                  other device       -inf      inf    0.70764         52

ibm_fez against ibm_kingston@2026-04-15:
  log score: ibm_fez is ruled out by 52 shots, so ibm_kingston@2026-04-15 is
    better
  quadratic score: ibm_kingston@2026-04-15 is better by 0.00217 per shot than
    ibm_fez (z = 9.00, p = 2.3e-19, standard error 0.00024)
```

`ibm_fez` states `P(1|0) = 0` on qubits 148 and 150, so 52 readout errors rule it out.
In wider terminals, `nv score` also displays `fingerprint` and `noise 95%`, and `--json` emits every per-circuit and paired metric.

## Probe circuits and what a score leaves out

By default, `score` and `nv score` exclude two circuit types from the exact ranking and list them in `Forecast.left_out`.

- **Probe circuits (`probe`).** Circuits named `axis_d<N>` or `periodic_d<N>` amplify coherent gate over-rotation and would dominate any stochastic model score.
- **Wide circuits (`too_wide`).** Circuits on more than 10 qubits exceed the exact density-matrix limit. Pass `--wide` to score wide Clifford circuits with Stim ([Wide circuits and detection events](wide-and-detectors.md)).

Passing explicit `circuits=` scores named probe circuits while still refusing circuits above 10 qubits.
`Profile.probe_report(counts)` reports measured versus forecast ideal probabilities and per-qubit wrong-bit fractions alongside `readout`.
It also reports the `axis_d256` to `axis_d64` growth ratio, which sits near 4 for stochastic error and near 16 for coherent over-rotation.
`nv score` prints this probe report below the ranking using the best-ranked profile.

```text
$ nv score ibm_kingston deep.counts.json
counts deep.counts.json, simulated, sha256:1a19462459e6
run 2026-04-16 09:30Z on ibm_kingston, qubits 148-149-150-151-147-152-153-154

model             fingerprint   age  log score   excess  noise 95%  quadratic
ibm_kingston  nv:609c845ed934  26 h   -1.30817  0.01135    0.01236    0.53290

3 probe circuits left out: periodic_d48, axis_d64, axis_d256
3 circuits on more than 10 qubits left out: clifford_n20_d15, clifford_n40_d15,
  clifford_n80_d13

probe circuits, not in the score; forecast by ibm_kingston

circuit       shots  ideal result  measured  forecast
periodic_d48   1250          0001     0.657     0.656
axis_d64       1250          0000     0.934     0.933
axis_d256      1250          0000     0.822     0.818

wrong bits, measured / forecast
qubit  readout   periodic_d48       axis_d64      axis_d256  growth
148      0.000  0.157 / 0.151  0.014 / 0.011  0.037 / 0.040     2.6
149      0.011  0.170 / 0.178  0.018 / 0.021  0.059 / 0.054     7.5
150      0.010  0.119 / 0.133  0.017 / 0.020  0.053 / 0.055     6.0
151      0.009  0.095 / 0.104  0.018 / 0.017  0.049 / 0.047     4.2
```

In this simulated run without coherent error, measured and forecast values agree and growth sits near 4.
On real IBM hardware, observed growth reached 11 to 20 on 7 of 8 qubits.
On `axis_d256`, wrong-bit fractions ranged from `0.36` to `0.90` against forecasts of `0.05` to `0.13`.
