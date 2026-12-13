# Score a noise model on wide circuits and on detection events

Exact scoring with the reference simulator supports at most 10 qubits.
`noisevault.events` scales to wider systems with Stim (`noisevault[stim]`) for two workloads.

- **Wide Clifford circuits.** `noisevault.suite` builds 20-, 40-, and 80-qubit Clifford mirror circuits that Stim samples under Pauli noise.
- **Detection events.** Error-correction experiments record which detectors fire on each shot, letting you score a profile's detector error model (DEM) directly against measured syndromes.

In both workloads, an **event** is a `1` bit.
It represents a wrong qubit bit in a wide circuit or a fired detector in a QEC experiment.
Stim samples the same bits from each profile and compares them against measured events using four metrics (higher scores are better).

- **Event rate.** Measured and forecast firing fraction for each bit.
- **Bit score.** Mean sum over bits of each bit's marginal log probability.
- **Count score.** Mean log probability of the total event count per shot.
- **No event.** Fraction of shots with zero events.

## Score the wide circuits of a run

`score_wide` evaluates every circuit wider than 10 qubits in a counts file.
This offline example simulates a 20-qubit circuit at twice the calibration's gate errors.

```python
from datetime import UTC, datetime

import noisevault as nv
from noisevault.events import score_wide, simulate_wide
from noisevault.suite import suite

calibration = nv.Profile.uniform(
    "line_24",
    technology="superconducting",
    num_qubits=24,
    connectivity=[(q, q + 1) for q in range(23)],
    one_qubit_error=1e-3,
    two_qubit_error=1e-2,
    readout_error=2e-2,
    t1_us=200,
    t2_us=150,
    one_qubit_ns=32,
    two_qubit_ns=68,
)
device = calibration.model_copy(update={"unmodeled_error": {"gates": {"factor": 2.0}}})
circuits = [c for c in suite(calibration) if len(c.qubits) > 10]
run_at = datetime(2026, 11, 14, tzinfo=UTC)
counts = simulate_wide(device, circuits, shots=4000, seed=1, run_at=run_at)

report = score_wide({"calibration": calibration, "device": device}, counts, samples=200_000)
print(report.summary())
# wide circuits: clifford_n20_d5, 4000 shots, forecasts from 200000 samples
# ...
# calibration: too few events, ...
# ...
#   bit score: mean difference ...
```

Sample output (exact numbers depend on Stim version and CPU SIMD width).

```text
wide circuits: clifford_n20_d5, 4000 shots, forecasts from 200000 samples
measured: 5.042 events per shot, no event in 0.045 of the shots

model        events  ratio  no event  bit score  count score
device        5.010   0.99     0.045  -11.17772     -2.43874
calibration   3.100   0.61     0.171  -11.81011     -2.69925

device: 0.99 times the measured number of events, no proved difference
calibration: too few events, 0.61 times the measured number (z = -48.3)
  largest differences, forecast against measured: q3 0.189 against 0.311, q6
    0.175 against 0.290, q12 0.140 against 0.244

calibration against device:
  bit score: mean difference 0.63239 per shot, device higher
    (approximate normal diagnostic z = 22.69, p = 6.1e-114); no winner, the
    normal approximation alone cannot decide
  count score: no verdict, because a forecast has fewer than 100 samples of a
    number of events that the measured shots show; use more samples
    (approximate normal diagnostic z = 22.77, p = 8.8e-115)
```

`score_wide` accepts one profile, a list, or a name-to-profile dict, optional `circuits=`, and `samples=` (default `1,000,000`).
On the CLI, pass `--wide` (and optional `--samples N`) to `nv score`.
Counts files containing only wide circuits require `--wide` and output the wide report under the `wide` key in `--json`.

```bash
nv score ibm_fez@2026-11-12 ibm_fez@2026-10-13 run.counts.json --wide
```

## Score the detection events of an experiment

`score_detectors` takes your profiles, a noiseless `stim.Circuit` with `DETECTOR` instructions, and measured detection events.
Pass a NumPy shots-by-detectors array or a Stim file (`.01`, `.b8`, `.r8`, `.ptb64`, `.hits`, `.dets`, or explicit `data_format=`).
Pass `layout=` for physical qubits and `tick_ns=` for idle relaxation per `TICK`.

```python
import stim

import noisevault as nv
from noisevault.events import score_detectors

calibration = nv.Profile.uniform(
    "line_9",
    technology="superconducting",
    num_qubits=9,
    connectivity=[(q, q + 1) for q in range(8)],
    one_qubit_error=1e-3,
    two_qubit_error=1e-2,
    readout_error=2e-2,
    t1_us=200,
    t2_us=150,
    one_qubit_ns=32,
    two_qubit_ns=68,
)
device = calibration.model_copy(update={"unmodeled_error": {"gates": {"factor": 2.0}}})
code = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=5)
detection_events = device.to_stim(code).compile_detector_sampler(seed=1).sample(20_000)

report = score_detectors({"calibration": calibration, "device": device}, code, detection_events)
print(report.summary())
# detection events: 24 detectors, 20000 shots, forecasts from 1000000 samples
# ...
# calibration: too few events, ...
# ...
#   bit score: mean difference ...
```

`score_detectors` labels each detector `D<index>` (with coordinates in `to_dict()`) and expects detection events without observables.
It refuses circuits without detectors, mismatched detector counts, pre-noised circuits (use `circuit.without_noise()`), or uncalibrated gates unless `unknown_gates="typical"` is set.

## Read the report

The summary ranks profiles best `bit score` first with columns `events`, `ratio` (forecast divided by measured), `no event`, `bit score`, and `count score`.
Per-model diagnostics follow the table.

- **Event-count verdict.** Reports `too few events`, `too many events`, or `no proved difference` at the 5% level using the distribution-free empirical Bernstein bound (Maurer and Pontil, 2009).
- **Largest per-bit gaps.** Lists up to three bits whose firing rate differs significantly under Fisher's exact test with Bonferroni correction across all bits.
- **Paired tests.** Compares the best profile against every other profile, adding both forecasts' sampling variance to the shot variance. Each rule gives the mean difference and an approximate normal diagnostic, and no rule names a winner. Either rule gives no verdict if a forecast has under 100 samples for an observed state or count, or if sampling variance exceeds shot variance.

`report.to_dict()` returns keys `kind`, `counts`, `circuits`, `shots`, `level`, `measured`, `models`, `paired`, and `bits`, including `events_sampled`, `events_margin`, and `events_verdict` (`"too few"`, `"too many"`, or `null`).

## Limits

- **Bit score ignores correlations, and count score sees only total spread.** Neither score identifies which specific pairs of detectors fire together.
- **Sampling floor.** Forecast sampling error does not shrink as measured shots grow. Request at least 20 times as many Stim samples as measured shots.
- **Stim Pauli approximation.** Stim applies Pauli-twirled gate noise (no bias toward `|0>`) and symmetric readout for detection events.
- **Fixed profiles and independent shots.** Fix or fit every profile on separate data before scoring.

## Samples from another simulator

Call `score_events(measured, sampled)` to build the same report from any simulator's binary sample arrays.
Pass a shots-by-bits array for `measured` and a name-to-samples dict for `sampled`.
