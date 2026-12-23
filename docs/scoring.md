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
A profile fitted on the scored shots gets the same treatment.
Its `excess_noise_mean`, `excess_noise_95`, and `p_value` are `null`, and its text shows `-` in the `noise 95%` column.
In `nv score --wide`, such a model gives no rate p-values, no `events_margin` (`null` in JSON), and no verdict, and its text says `no test ran (training reuse)`.
Simulated files (`source: "simulated"`) compute full p-values, except for a profile fitted on the scored shots.

## The paired test

`paired(a, b)` compares forecast `a` and forecast `b` shot by shot on the same counts and circuits.
For each shot difference `d(x) = s_a(x) - s_b(x)` on circuit `c` with `N_c` shots, the normal statistic uses total difference `D = sum_c N_c mean_c` and variance `Var(D) = sum_c N_c var_c`.

The comparison is descriptive by default.
`PairedTest.better` and `RuleTest.better` are always `"neither"`, and `reason` says why no forecast wins.
The empirical `difference` stays in every result.
It is `null` in JSON when it has no value, for example when both forecasts give probability `0` to a measured shot.
A support conflict keeps the finite mean difference of the observed shots, because the conflict is on an outcome that no shot showed.

The normal values `standard_error`, `z`, and `p_value` are approximate diagnostics.
JSON labels them with `"diagnostic": "approximate_normal"`.
They are `null` on hardware Class C counts and when the fit of a profile used the scored shots.

| `reason` | Meaning |
| --- | --- |
| `identical_forecasts` | The two forecasts give the same scores. |
| `insufficient_evidence` | The normal diagnostic gives `p >= 0.05`, or no difference. |
| `diagnostic_only` | Only the normal approximation separates the forecasts. |
| `pooling_sensitive` | The diagnostic changes without the grouping of rare outcomes. |
| `support_conflict` | One forecast gives probability `0` to an unseen outcome that the other expects. |
| `numerical_failure` | No valid standard error exists. |
| `a_ruled_out`, `b_ruled_out` | A measured shot has probability `0` under that forecast. |
| `both_ruled_out` | Each forecast gives probability `0` to a measured shot. |
| `training_reuse` | The fit of a profile used shots of the scored counts. |
| `class_c_hardware` | Hardware Class C counts permit descriptive scores only. |

An observed shot with probability `0` falsifies a forecast exactly, with no approximation.
`outcome` is then `"ruled_out"`, and `reason` names the forecast.
The other forecast does not win, because one impossible shot says nothing about its accuracy.
`nv score` prints the ruled-out forecast and its number of impossible shots.

The test checks the original outcomes of each circuit before it groups any outcome.
Two safeguards then protect the normal diagnostic of the log rule against unseen rare outcomes.

- **Rare-outcome pooling.** Unseen outcomes with expected count below `1` under both profiles merge into a single pooled outcome.
- **Unseen-mass variance.** The Good-Turing plus rule-of-three bound `(n_1 + 3) / N_c` (where `n_1` counts singleton outcomes) multiplies the worst unseen `(d(x) - mean_c)^2` and adds to `var_c`.

## Three checks of the diagnostic

In each check, forecast `a` and forecast `b` have the same expected log score.
So each diagnostic alarm is false, and each winner would be false.
A diagnostic alarm is a finite `p_value` below `0.05`, also when `reason` is `pooling_sensitive`.
The sign of `difference` gives the forecast that the alarm points to.
A descriptive winner is a result with a `better` value other than `"neither"`.
Run the first two checks from a source checkout.
Each command prints the alarms and the descriptive winners, and stops with an error if a job has no diagnostic.
The third check is an exact calculation in `tests/test_score.py`.

| Check | Setting | False diagnostic alarms | Descriptive winners |
| --- | --- | --- | --- |
| `unseen` | `python -m study.score_checks unseen --jobs 4000 --shots 2000 --seed 42` | 0 of 4,000 | 0 of 4,000 |
| `hidden` | `python -m study.score_checks hidden --jobs 4000 --shots 2000 --seed 11` | 3,818 of 4,000 (95.45%) | 0 of 4,000 |
| Two outcomes | `A=(0.999, 0.001)`, `B=(0.995, 0.005)`, 2,000 shots, exact Binomial sum | 13.18% | 0% |

The `unseen` check is the favorable case.
Forecast `b` gives an unseen outcome almost no probability, and the safeguards hold the diagnostic quiet in all 4,000 jobs.
Without the safeguards, a plain normal test chose `b` in 3,670 of the 4,000 jobs (91.75%).
The diagnostic can still give an alarm on this pair of forecasts.
For example, 5 wrong readouts in the 2,000 shots of the first circuit give `p = 0.028` in favor of `a`.

The `hidden` check is the opposite case.
A rare outcome that balances the expected scores hides among 50 other rare outcomes.
Pooling merges it with them, and the merged variance is too small.
The diagnostic then points to `b` in 3,818 of the 4,000 jobs (95.45%).
Without the pooling, the same jobs give 0 alarms.

The two-outcome check needs no pooling at all.
The rare outcome has the true probability `q = 0.002487`, which makes the expected scores equal.
With 2,000 shots, the diagnostic gives `p < 0.05` with probability 13.18%.
About 12.66% of that points to `A`, and 0.52% points to `B`.

These checks are stress tests with chosen forecasts.
They do not estimate how often the diagnostic is wrong on hardware.
They show why the default withholds a winner.

The paired test assumes independent shots and forecasts fixed before anyone saw the scored counts.
`nv score` compares the top model with each other model with no multiple-testing correction.
Label such comparisons exploratory, or pass only two models for a planned comparison.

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
print(f"held-out log gain {result.log.difference:+.5f} nats per shot")
print(f"approximate p = {result.log.p_value:.2g}, reason {result.log.reason}")
# held-out log gain +0.00084 nats per shot
# approximate p = 0.00022, reason diagnostic_only
```

Here `fitted` scores higher than the unscaled calibration on shots that the fit never saw.
Both halves record the split in their lineage, so NoiseVault knows that the halves share no shot.
A fitted profile scored on its own training shots gives the training improvement only, as [Is my noise model any good?](first-score.md#4-the-mistake-to-avoid) shows.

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
  log score: ibm_fez is ruled out: it gives probability 0 to 52 measured shots.
    This does not show that ibm_kingston@2026-04-15 is accurate
  quadratic score: mean difference 0.00217 per shot, ibm_kingston@2026-04-15
    scores higher; no winner, the normal approximation alone cannot decide.
    Approximate normal diagnostic
    (z = 9.00, p = 2.3e-19, standard error 0.00024)
  verdict: none, ibm_fez is ruled out
```

`ibm_fez` states `P(1|0) = 0` on qubits 148 and 150, so 52 readout errors rule it out.
The quadratic score stays finite, and its normal values appear only as a diagnostic.
In wider terminals, `nv score` also displays `fingerprint` and `noise 95%`, and `--json` emits every per-circuit and paired metric.
In each `paired` entry of the JSON, the `best` key names the model that the ranking lists first, by observed log score with ruled-out models last.
It is not a proved winner, and `better` is always `"neither"`.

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
