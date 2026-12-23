# Limitations

NoiseVault builds every noise model from calibration numbers.
Each model approximates the hardware rather than acting as a digital twin, so simulation outputs are model predictions rather than hardware guarantees.

## What the model is

Every export produces a local Markovian noise model.
Each gate gets an independent channel built from one error metric, a gate duration, T1, and T2 on the gate's qubits.
Each measurement gets an independent readout error, and nothing depends on circuit history.
Vendor numbers come from benchmark averages such as randomized benchmarking.
Circuit-dependent effects such as angle dependence, spectator operations, and calibration drift therefore stay outside the numbers.

## What every export leaves out

- **Unscheduled idle time.** Qubits relax only during Qiskit `delay`, Cirq `WaitGate`, and Stim `TICK` layers with `tick_ns`. PennyLane has no timing and never adds idle noise.
- **Mid-circuit measurement error.** Profiles store only final measurement error. When IBM publishes a separate mid-circuit error (`measure_2`), importers skip it with a provenance note.
- **Crosstalk.** Gates never disturb neighboring qubits. Always-on ZZ coupling, spectator errors, and measurement crosstalk stay omitted in every export.
- **Leakage and atom loss.** No export tracks states outside the qubit subspace. Stim and Cirq model `leakage` and `atom_loss` effects as an erasure returning the qubit immediately to `I/2`, and Quantinuum's included leakage acts as depolarizing noise.
- **Coherent errors.** Gate errors turn into stochastic channels, so systematic over-rotations do not add coherently. Google fSim coherent angles are recorded as effects but omitted by every export.
- **Initial-state preparation and correlated readout.** Circuits start in ideal `|0...0>` (preparation error applies only after explicit resets), and every qubit's readout error is independent.
- **Omitted effects.** Qiskit, PennyLane, and the reference simulator omit all `effects`, and no export models crosstalk or coherent effects. Setting `allow` on an effect raises `UnsupportedEffect` when an export cannot match it ([Profile format](profile-format.md#effects)).

## Approximations inside the exports

- **Relaxation floor and ceiling.** When thermal relaxation exceeds a gate's stated error, the gate keeps full relaxation and is noisier than stated. On bundled `ibm_fez`, this affects 82 loci (largest `cz[91, 98]` from `0.0031` to `0.0039`). Unphysically high errors clamp at the depolarizing ceiling, and `.report.clamped` lists every case.
- **T2 clamp.** Every export clamps `T2 > 2 * T1` to `2 * T1` and records the clamp in `.report`.
- **Uncalibrated gates.** Under `unknown_gates="typical"`, uncalibrated gates take the typical native gate's noise with a warning. Transpile to native gates for realistic gate counts.
- **Single-qubit dressing in 2Q benchmarks.** IBM and Quantinuum two-qubit errors include single-qubit dressing. On bundled Quantinuum sequences, this extra error equals about 3 times the stated 1Q error (1.05 to 1.09 times stated ZZ error). That difference sits within the 4 to 8% bootstrap standard error of published shots, and no export subtracts it.
- **Stim approximations.** Stim applies the Pauli twirl of each channel (dropping relaxation bias toward `|0>`), symmetrizes readout by default, and sets `approximate_disjoint_errors=True` in `detector_error_model()`. Static `detector_error_model()` also treats `HERALDED_ERASE` as unflagged flips unless a decoder reweights per shot from herald records.
- **Qiskit gate aliases.** `zz` and `ms` export under `rzz` and `rxx` and apply the native error at any angle.

## Limits of the data

- **Device medians.** IonQ and Quantinuum publish device-wide statistics, so per-qubit variation is absent.
- **Unstated metrics.** IonQ omits its fidelity definition. NoiseVault treats it as average gate fidelity in `assumption`. If IonQ reports process fidelity instead, modeled errors are `(d + 1) / d` times too high (`1.5` for 1Q, `1.25` for 2Q).
- **Fixed bundled dates.** Bundled snapshots span 2021 to 2026 and age as vendors recalibrate or retire devices. Pull current dates when needed.
- **Google `willow_pink`.** Importable but not bundled while its per-cycle versus per-gate two-qubit error labeling remains unresolved.
- **Per-metric calibration age on IBM.** IBM timestamps each metric separately from `device.calibrated_at`. In the public archive (`phanerozoic/qiskit-calibration-drift`, 2026-02-15 to 2026-11-10), median age is 14 to 17 hours for T1, `sx`, and `cz`. Readout updates roughly every 4 hours (median age 2.8 to 4.0 hours), while T1 and gate errors update about every 25 hours. Tails reach hundreds of hours (up to 336 hours on `ibm_marrakesh` on 2026-11-12). `Profile.value_ages()` and `nv show` report these ages, and `provenance.notes` flags medians over 24 hours.
- **Undocumented IBM public endpoint.** IBM can change or remove its public endpoint without notice. Use `--source ibm-account` for the documented API.

## What has been checked, and what has not

The test suite verifies that Qiskit, Cirq, and PennyLane match NoiseVault's reference simulator to `1e-9` TVD.
It also verifies that Stim matches the Pauli-twirled reference within shot noise and that Qiskit matches Aer's `NoiseModel.from_backend` on IBM fake backends.
`nv check` verifies export consistency on any profile, while `nv compare` and `nv score` measure accuracy against real hardware counts.

### Comparison with hardware

A weekly study tracks hardware accuracy in [the realism table](realism/table.md) under [study/PLAN.md](../study/PLAN.md).
Early IBM runs in November 2026 highlighted three concrete limits of calibration-based models.

- **Stated readout zeros.** In 3 of 6 runs on 2026-11-12, hardware produced bitstrings that a stated `0` readout error declared impossible.
- **Coherent single-axis buildup.** On `ibm_fez`, 256 consecutive `sx` gates on 4 qubits returned the ideal bitstring in about 1% of shots while the calibration predicted 68% and 77%.
- **Day-to-day spread on random circuits.** Deep-suite `ibm_fez` gate factors sat at `x0.94` and `x1.04`, whereas one `ibm_marrakesh` run dropped up to 29 percentage points below the calibration forecast.

Score any profile on fresh counts with [`nv score`](scoring.md) before trusting its numbers for a specific device run.

## How nv compare fits the factors

`nv compare` fits one gate factor and one readout factor over `[0.05, 20]` by multinomial maximum likelihood using NoiseVault's reference simulator.
It accepts only counts matching the profile's device name and uncorrected calibration fingerprint (`profile.calibration_fingerprint`), taken at or after `calibrated_at`, using calibrated non-disabled operations.

### Train-only fit, evidence classes, and likelihood

On deep-suite counts containing both `train` and held-out (`test_near` or `test_far`) circuits, `nv compare` fits factors, intervals, and goodness-of-fit on `train` circuits only.
It then holds those fitted factors fixed and scores held-out circuits separately (`held_out`), reporting profile TVD, fitted TVD, log loss, and Brier score.
Counts without a split (such as `plan()` runs) fit all circuits and print `split no held-out split`.

`noisevault.qualification` assigns every run an evidence class (`A`, `B`, or `C`) from count origin alone.
Hardware Class C runs (unattested probabilities, filtered results, enabled mitigation, or `"unknown"` origin) report point factors and descriptive TVDs while suppressing confidence intervals and p-values.
Simulated runs (`source: "simulated"`) always compute full intervals and p-values.

To stay fast and accurate at high shot counts, the reference evaluates 25 log-spaced gate factors plus every relaxation-floor kink.
Between those points, it interpolates probabilities linearly in log factor.
Near the peak, any gap whose midpoint differs by more than `0.04` in shot-weighted chi-square distance subdivides automatically.
This keeps interpolation bias below `0.2` standard errors.
Readout error applies exactly everywhere, and reported deviances, TVDs, and p-value draws always evaluate the exact reference at the fitted factors.
The optimizer refines peaks on a 193-by-193 grid (plus 1D ridge sweeps) down to `0.001` in log-likelihood.

### Which factors the counts identify

The gate-free `readout` circuit separates readout error from gate error.
`nv compare` marks a factor not identified if no circuit moves beyond floating-point rounding (`(n + q + 1) * 2.2e-16`).
It also marks a factor not identified when fewer than 100 shots move with it, or when its 95% interval spans all of `[0.05, 20]`.
It marks both factors not identified when the Fisher information matrix is rank-deficient (smallest eigenvalue below `4.4e-16` times the largest with both factors moving).
An interval hitting one end of `[0.05, 20]` stays valid as a one-sided bound printed with `at most` or `at least`.

### The goodness-of-fit test

The deviance equals twice the log-likelihood gap between empirical frequencies and the fitted model.
Degrees of freedom equal the count of supported outcomes minus one per circuit minus the Fisher rank.
`nv compare` draws 400 parametric bootstrap datasets from the fitted model, seeded from the counts SHA-256.
Those draws compute both the p-value (minimum `1/401`, about `0.0025`) and the `noise TVD 95%` column.
A p-value below `0.01` means two factors do not explain every circuit.
When zero degrees of freedom remain, the fit reports not testable unless a boundary clamp or deviance above `3.84` triggers the bootstrap check.

### Profile-likelihood intervals and verified coverage

Each 95% interval contains every factor not rejected at the 5% level by a profile likelihood-ratio test (refitting the other factor at each candidate).
The cutoff starts at chi-square `3.84` and scales by dispersion when deviance exceeds degrees of freedom, widening intervals when the model misfits.
Because chi-square under-covers when few error shots occur, NoiseVault recalibrates each endpoint against exact binomial probabilities (up to 4,096 combinations) or 400 bootstrap draws.
Recalibration can only move an endpoint outward, so it can widen an interval.
It does not guarantee 95% coverage, and coverage is known only for the tested conditions below.
Multi-peak likelihoods span from the lowest to highest accepted peak, checking across relaxation-floor kinks and coarse 33-point global sweeps so narrow peaks are not missed.

Coverage tests run in CI (`NOISEVAULT_SLOW=1 pytest tests/test_compare.py -k each_interval_covers`).
Across 100 simulated `ibm_kingston` plans at `x1.8` gate and `x1.3` readout error, gate intervals covered in 94 runs and readout intervals in 95.
Fast unit tests verify at least 95% exact coverage on sparse-error 1-qubit runs and 180 to 199 of 200 at one million shots.
For a bimodal `r`-gate case, intervals covered in 99 of 100 simulated runs at 1 million shots and in all 100 at 20 million shots.
For a 1,000-gate case, intervals covered in 96 of 100 simulated runs.
These results are for NoiseVault 0.6.0.
The bootstrap seed comes from the SHA-256 of the counts, and simulated counts record the version.
Another version can therefore give slightly different results.
In each of these conditions, the data come from the fitted family.
On mismatched hardware, the goodness-of-fit test and held-out scores show where the model breaks down.

### Proven-zero versus unresolved outcomes

NoiseVault separates structurally impossible outcomes from tiny positive probabilities below floating-point rounding.

- **Proven-zero outcomes (`impossible_shots`).** Outcomes with exact probability `0` under every positive `(gate, readout)` factor, such as a `0` stated readout error on a measured qubit. Observed shots there leave the conditional likelihood, count in TVDs, and force `p = 0` (`ruled out`).
- **Unresolved small probabilities (`unresolved_shots`).** Outcomes with `0 < p <= rounding`, such as a tiny `Rx(4e-8)` rotation amplitude (`p = 4e-16`). These shots stay in the likelihood and bootstrap resampling with their finite probability instead of falsely declaring the profile ruled out.

## What the unmodeled-error factors absorb

The gate factor absorbs excess hardware error that behaves like stronger gate error, including crosstalk, leakage, coherent drift, and unmodeled idle or ion-transport error.

- **One chain scales the whole device.** Fits use a small chain (`fit.qubits`), while a saved `-o` profile applies the factors to every qubit.
- **One gate factor mixes 1Q and 2Q gates.** The check circuits weight the gate factor by stated error share (63% 2Q on `ibm_kingston`, 66% on `ibm_fez`, 94% on `quantinuum_h2-1`). Circuits with a different gate mix can therefore be over- or under-scaled.
- **Stochastic scaling on short circuits.** Factors scale stochastic errors rather than coherent buildup, and predicting QEC logical error rates from short-circuit fits remains untested.
- **Unscaled parameters.** T1, T2, dephasing, preparation error, durations, effects, and unscalable errors (fully depolarized gates or readout sums `>= 1`) never scale and appear in `.report`.

## Out of scope

Analog neutral-atom Hamiltonians and continuous-variable photonics fall outside a discrete gate-on-qubit model.
Store their parameters in `extensions`, as described in [How technologies map](profile-format.md#how-technologies-map).
