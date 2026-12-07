# Conventions

This page defines the error metrics, channel construction, readout matrices, and qubit ordering shared by every export.
Qiskit, Cirq, PennyLane, and the reference simulator build identical channels, and Stim receives the Pauli twirl of the same channel.

## Error metrics

For an `n`-qubit gate with Hilbert space dimension `d = 2^n`, NoiseVault supports four explicit metric keys.

| Metric | Profile key | Definition |
| --- | --- | --- |
| Average gate infidelity `r` | `avg_infidelity` | `r = 1 - F_avg`, averaged over pure input states (standard RB metric) |
| Process infidelity `e` | `process_infidelity` | `e = 1 - F_pro`, entanglement infidelity |
| Depolarizing parameter `lambda` | `depolarizing_param` | `(1 - lambda) rho + lambda I/d`, matching Qiskit `depolarizing_error(lambda, n)` |
| Pauli probabilities | `pauli` | Non-identity Pauli probabilities `p_P` summing to `e` |

Exact conversions between metrics are as follows.

- `F_avg = (d * F_pro + 1) / (d + 1)`, so `e = r * (d + 1) / d`.
- `r = lambda * (d - 1) / d`.
- For a depolarizing channel, every non-identity Pauli has probability `p_P = e / (d^2 - 1)`.
- Cirq `depolarize(p)`, Stim `DEPOLARIZE1(p)`, and PennyLane `DepolarizingChannel(p)` all take total Pauli error `p = e`.

On one qubit (`d = 2`), `r = 1e-3` gives `e = 1.5e-3`, `lambda = 2e-3`, and `p_X = p_Y = p_Z = 5e-4`.
On two qubits (`d = 4`), `r = 1e-2` gives `e = 1.25e-2`, `lambda = 1.333e-2`, and 15 Pauli terms of `8.33e-4` each.

```python
import stim

import noisevault as nv

toy = nv.Profile.uniform(
    "toy", technology="superconducting", num_qubits=2, one_qubit_error=1e-3, two_qubit_error=1e-2
)
print(toy.to_stim(stim.Circuit("CZ 0 1\nH 0")))
# CZ 0 1
# PAULI_CHANNEL_2(0.000833333, ... 15 equal terms ...) 0 1
# H 0
# PAULI_CHANNEL_1(0.0005, 0.0005, 0.0005) 0
```

Do not confuse the RB decay parameter `(d * F_avg - 1) / (d - 1)` with process fidelity `F_pro`.
Treating one as the other inflates error by `d^2 / (d^2 - 1)` (`4/3` on one qubit).
Vendor nuances stay explicit in profiles.
IBM 2Q errors include single-qubit dressing (`includes: ["1q_dressing"]`).
Google 2Q XEB cycle errors have single-qubit error subtracted and store as `process_infidelity`, and IonQ fidelities carry an `assumption` noting average gate fidelity.

## Channel construction

A gate with stated average infidelity `r`, duration `t`, and qubits with T1 and T2 applies two channels after the ideal unitary.

1. An `n`-qubit depolarizing channel with residual strength `lambda = d * (r - r_relax) / (d * F_relax - 1)`.
2. Zero-temperature thermal relaxation on each qubit for time `t`, combining amplitude damping `gamma = 1 - exp(-t / T1)` with pure dephasing rate `1/T2 - 1/(2 * T1)` (plus optional `dephasing_rate_per_s`).

Without T1 there is no amplitude damping, and without T2 NoiseVault sets `T2 = 2 * T1`.
Three edge cases clamp cleanly and appear in `.report`.

- **T2 clamp.** Values above `2 * T1` clamp to `2 * T1`.
- **Relaxation floor.** When `r_relax > r`, no depolarizing noise is added and the gate keeps full relaxation (noisier than stated).
- **Depolarizing ceiling.** Unphysically huge `r` clamps at the maximum reachable channel error.

A `pauli` spec defines the full channel directly with no added relaxation, and virtual gates add no channel.

```python
import stim

import noisevault as nv

slow = nv.Profile.uniform(
    "slow",
    technology="superconducting",
    num_qubits=2,
    one_qubit_error=1e-4,
    two_qubit_error=1e-3,
    t1_us=10,
    t2_us=8,
    one_qubit_ns=50,
    two_qubit_ns=500,
)
noisy = slow.to_stim(stim.Circuit("CZ 0 1"))
clamp = noisy.report.clamped[0]
print(
    f"{clamp.gate}{list(clamp.qubits)}: requested {clamp.requested}, achieved {clamp.achieved:.4f}"
)
# cz[0, 1]: requested 0.001, achieved 0.0665
```

## Readout

Profiles store asymmetric readout errors `a = P(1 | prepared 0)` and `b = P(0 | prepared 1)`.
NoiseVault's confusion matrix puts prepared states in columns so measured probabilities equal `M @ p`.

```
M[measured, prepared] = [[1 - a,     b],
                         [    a, 1 - b]]
```

| Framework | Readout representation |
| --- | --- |
| Qiskit Aer | `ReadoutError(M.T)` (rows are prepared states) |
| Cirq | `confusion_map` with `M.T` on mid-circuit measurements, confusion Kraus channel before terminal measurements |
| PennyLane | Confusion `QubitChannel` before terminal measurements in the measured basis |
| Stim | Symmetric `M((a + b) / 2)` by default, or exact asymmetric flips via `sample_with_readout` when `readout="exact"` |

NoiseVault uses confusion Kraus operators `K_mp = sqrt(M[m, p]) |m><p|`, which remain valid even when `a + b > 1`.
If you construct generalized amplitude damping (GAD) by hand for `a + b <= 1`, note that PennyLane (`qml.GeneralizedAmplitudeDamping(a + b, a / (a + b), wires=q)`) and Cirq (`cirq.generalized_amplitude_damp(b / (a + b), a + b)`) define the `p` parameter oppositely.

## Preparation, idle time, and qubit order

Explicit resets add a bit flip with probability `prep.error`, while initial states start in ideal `|0...0>`.
Idle relaxation applies only to explicit waits (Qiskit `delay` via `scheduling_method="alap"`, Cirq `WaitGate`, and Stim `TICK` layers with `tick_ns`).

Physical qubits run from `0` to `num_qubits - 1`, and internal Kraus operators use big-endian qubit order (first qubit most significant).

| Framework | Circuit qubits | Result bit order |
| --- | --- | --- |
| Qiskit | Transpiled circuits act on physical qubits | Little-endian (qubit 0 rightmost in counts keys) |
| Cirq | `LineQubit(i)` or `GridQubit(r, c)` via `coords` | Order listed in `cirq.measure(...)` |
| PennyLane | Integer wire `i` or `layout` | First wire most significant in `qml.probs` |
| Stim | Qubit `i` or `layout_from_coords` | Measurement record order |

## Gates the profile does not calibrate

When a circuit uses an uncalibrated gate or unallowed pair, `unknown_gates="typical"` (default) substitutes the typical native gate of the same arity.
NoiseVault chooses the native with the most calibration records (skipping `id` unless sole option, and using the reverse pair if needed) and emits a `NoiseApproximationWarning`.
Setting `unknown_gates="error"` raises `MissingCalibrationError`.

Z-family gates (`z`, `s`, `sdg`, `t`, `tdg`, `p`, `u1`, `rz`) stay ideal whenever `rz` is virtual.
Uncalibrated composite gates (`swap`, `cxswap`, `swapcx`, `czswap`, `cswap`, `ccx`) and gates on three or more qubits always raise `MissingCalibrationError`.
Decompose those gates into native gates first.
For realistic gate counts, transpile circuits to native gates before simulating.
