# Frameworks

Each export turns a profile into the framework's native type so it drops into existing code.
Every returned object attaches `.profile` and `.report`, which records what the simulator reproduces exactly, approximates, omits, or leaves unknown.
Print `.report.summary()` or save `.report.to_dict()` beside your results.

| Framework | Extra | Call | Returned type | Run with |
| --- | --- | --- | --- | --- |
| Qiskit | `qiskit` | `profile.to_qiskit()` | `NoiseVaultSimulator` (`AerSimulator`) | `sim.run(transpile(circuit, sim))` |
| Cirq | `cirq` | `profile.to_cirq()` | `NoiseVaultNoiseModel` (`cirq.NoiseModel`) | `circuit.with_noise(model)` on `cirq.DensityMatrixSimulator()` |
| PennyLane | `pennylane` | `profile.to_pennylane()` | `NoiseVaultPennyLaneModel` (`qml.NoiseModel`) | `qml.add_noise(qnode, model)` on `default.mixed` |
| Stim | `stim` | `profile.to_stim(circuit)` | `NoiseVaultStimCircuit` (`stim.Circuit`) | Samplers or `detector_error_model()` |

Install one framework with `pip install "noisevault[qiskit]"` or all four with `noisevault[all]`.
Importing `noisevault` never imports any framework.

## Shared behavior across exports

Every export takes `unknown_gates`, defaulting to `"typical"` (falls back to the typical native gate of the same arity with a warning) or `"error"` (raises `MissingCalibrationError`).
Equivalent gates inherit calibrations automatically in Cirq, PennyLane, Stim, and the reference simulator.
`sx` and `x` inherit `rx`, `zz` inherits `rzz`, `p` inherits `rz`, and fixed phase gates (`z`, `s`, `t`, `sdg`, `tdg`, `u1`) inherit `p` then `rz`.
In Qiskit, `transpile` compiles circuits to native gates first.

| Feature | Qiskit | Cirq | PennyLane | Stim |
| --- | --- | --- | --- | --- |
| Gate channels | Exact Aer `QuantumError` | Exact `KrausChannel` | Exact `QubitChannel` (differentiable) | Pauli twirl (`PAULI_CHANNEL_1/2`) |
| Readout error | Exact asymmetric `ReadoutError` | Exact (`confusion_map` or channel) | Exact terminal in measured basis | Symmetric default, or `exact` via helper |
| Idle relaxation | Explicit `delay` (`alap` scheduling) | Explicit `cirq.WaitGate` | Omitted (no timing) | `TICK` layers with `tick_ns` |
| Reset error (`prep`) | Exact after `reset` | Exact after `cirq.reset` | Exact after `qml.measure(..., reset=True)` | Exact after `R`, `RX`, `RY`, `MR` |
| Initial `\|0...0>` | Ideal | Ideal | Ideal | Ideal |
| `erasure` effects | Omitted | Exact (gates, readout, idle without T1 and T2) | Omitted | Exact (gates, readout), approximate idle |
| `atom_loss`, `leakage` | Omitted | Approximated as erasure | Omitted | Approximated as erasure |
| Crosstalk, coherent | Omitted | Omitted | Omitted | Omitted |

### Scaling unmodeled error

When a profile sets `unmodeled_error`, every export and the reference simulator apply its gate and readout factors and state them on line 2 of `.report.summary()`.

```python
import stim

import noisevault as nv

fez = nv.load("ibm_fez")
doubled = fez.model_copy(update={"unmodeled_error": {"gates": {"factor": 2.0}}})
code = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3)
noisy = doubled.to_stim(code, layout=doubled.suggest_layout(code.num_qubits))
print(noisy.report.summary().splitlines()[1])
# unmodeled error: gate errors x2; T1, T2 and preparation error are not scaled
```

T1, T2, preparation error, and unscalable errors never scale, as noted in the report.

## Choose qubits

Profiles index physical qubits from `0`.
Integer circuit qubits map to matching physical qubits unless you supply `layout`.
Call `suggest_layout(n)` to pick a connected chain of `n` complete, measurable, usable qubits with low summed error ([Qubit choice](qubit-choice.md)).

```python
import noisevault as nv

fez = nv.load("ibm_fez")
print(fez.suggest_layout(4))
# {0: 136, 1: 143, 2: 142, 3: 141}
```

Pass `usable_pair=f` to `noisevault.layout.suggest_layout(profile, n, usable_pair=f)` to forbid specific neighbor pairs.
Mapping onto a disabled or out-of-range qubit raises `LayoutError`.

## Qiskit

`to_qiskit()` builds an `AerSimulator` backed by a Qiskit `Target` containing every native gate, error, duration, and reset duration on allowed loci.
`transpile(circuit, sim)` routes around disabled qubits and gates and places circuits by noise.
`sim.run` accepts native circuits only and raises `CircuitNotNativeError` otherwise.

```python
from qiskit import QuantumCircuit, transpile

import noisevault as nv

sim = nv.load("ibm_fez").to_qiskit()
ghz = QuantumCircuit(3)
ghz.h(0)
ghz.cx(0, 1)
ghz.cx(1, 2)
ghz.measure_all()
counts = sim.run(transpile(ghz, sim, seed_transpiler=1), shots=2000).result().get_counts()
print(counts)
print(sim.report.summary())
```

Key Qiskit options and notes.

- **`readout=False`** removes measurement noise and sets `measure` error to `0` in `sim.target`.
- **Scheduling.** When every native has a duration, pass `scheduling_method="alap"` to `transpile` to insert idle `delay` instructions.
- **Gate aliases and uncalibrated loci.** `zz` exports as `rzz`, and `ms` exports as `rxx`, applying native noise at any angle. `sqrt_iswap` transpiles via `cx` (up to six `sqrt_iswap` per general two-qubit block). Custom gates Qiskit cannot target (like `sycamore`) and uncalibrated loci without typical noise stay out of `Target`.
- **Disabled elements.** Pass `initial_layout=list(profile.suggest_layout(n).values())` when a profile has disabled qubits or missing single-qubit gates. Qiskit's built-in layout passes do not check per-qubit basis completeness.
- **Aer `statevector` crash workaround.** Qiskit Aer 0.17.0 to 0.18.2 can crash in LAPACK `zheevx` when converting thermal relaxation channels under `method="statevector"`. Aer issue [#2455](https://github.com/Qiskit/qiskit-aer/issues/2455) tracks the bug, fixed after 0.18.2 in PR [#2510](https://github.com/Qiskit/qiskit-aer/pull/2510). Pass `method="density_matrix"` for circuits up to about 10 qubits (`16 MiB` at 10 qubits).

## Cirq

`to_cirq()` returns a `cirq.NoiseModel` that appends `cirq.KrausChannel` operations after each gate.
`circuit.with_noise(model)` gives the noisy circuit, which runs on a simulator without `noise`.

```python
import cirq

import noisevault as nv

model = nv.load("quantinuum_h1-1").to_cirq()
a, b = cirq.LineQubit.range(2)
circuit = cirq.Circuit(
    cirq.PhasedXPowGate(phase_exponent=-0.5, exponent=0.5).on(a),  # the native r gate
    (cirq.ZZ**0.5).on(a, b),  # the native zz gate
    cirq.measure(a, b, key="m"),
)
noisy = circuit.with_noise(model)
result = cirq.DensityMatrixSimulator(seed=1).run(noisy, repetitions=2000)
print(result.histogram(key="m"))
print(model.report.summary())
```

Key Cirq options and notes.

- **Qubit mapping.** `LineQubit(i)` maps to qubit `i`, and `GridQubit(r, c)` matches qubit `coords` (Google profiles). Other qubit types need `layout={qubit: index}`, without mixing `i` and `LineQubit(i)`.
- **Gate matching and virtual Z.** `cirq.X**0.5` maps to `sx`, `cirq.ZZ**0.5` to `zz`, and `cirq.Z**t` to `p` (or `s`, `t`, and their inverses). `cirq.PhasedXZGate` splits into `r` plus `cirq.Z**z`. When `abs(x_exponent) <= 1e-12` and `phased_xz` is not calibrated separately, the export skips `r` and emits only Z-family noise (noiseless when `rz` is virtual).
- **Cirq versions.** The `cirq` and `google` extras install Cirq before 1.8. `circuit.with_noise(model)` also works on Cirq 1.8. On Cirq before 1.5, and on Cirq 1.9 and later, `to_cirq()` raises `ImportError`, because the export is not tested there. A version text that is not complete, such as `1.7garbage`, also raises `ImportError`.
- **`noise=model` needs Cirq before 1.8.** A Cirq 1.8 simulator made with `noise=model` asks for the noise of one moment at a time. Readout flips and herald keys depend on the full circuit, so the model raises `UnsupportedEffect`.
- **Sampling limits of `noise=model`.** When `run()` reuses one state across repetitions, Cirq skips `confusion_map` on terminal measurements. NoiseVault therefore places a confusion channel before the first measurement. On `DensityMatrixSimulator`, repeated measurements of one qubit then share one flip (with a warning), and repeated measurements with a readout effect raise `UnsupportedEffect`. On `cirq.Simulator`, any readout error or readout effect raises `UnsupportedEffect`, and heralded readout effects raise on both. `circuit.with_noise(model)` has none of these limits.
- **Restrictions.** Classically controlled operations raise an error, and `readout=False` disables measurement noise when inspecting final density matrices.

## PennyLane

`to_pennylane()` returns a differentiable `qml.NoiseModel` for `qml.add_noise` on `default.mixed`.

```python
import pennylane as qml

import noisevault as nv

fez = nv.load("ibm_fez")
model = fez.to_pennylane(layout=fez.suggest_layout(2))


@qml.qnode(qml.device("default.mixed", wires=2))
def circuit(theta):
    qml.SX(0)
    qml.RZ(theta, 0)
    qml.SX(0)
    qml.CZ([0, 1])
    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))


noisy = qml.add_noise(circuit, model)
print(noisy(0.3), qml.grad(noisy)(qml.numpy.array(0.3, requires_grad=True)))
print(model.report.summary())
```

Key PennyLane options and notes.

- **Wires and readout.** Integer wires map to matching qubits while other labels need `layout`. Pass `readout=False` to disable readout error (`readout` accepts booleans only). Pass explicit `wires=` on measurements without wires so untouched wires also receive readout error.
- **Trapped-ion gates.** `qml.Rot(a, theta, -a)` maps to `r`, `qml.IsingZZ(pi/2)` to `zz`, and `qml.IsingXX(+-pi/2)` or `qml.IsingYY(+-pi/2)` to `ms` when native. Expand parameter broadcasts with `qml.transforms.broadcast_expand` if angles map to different gates.
- **Adjoints, arithmetic, and commuting shots.** Pass `level="top"` to `qml.add_noise` to noise `Adjoint(SX/S/T)` as `sxdg`, `sdg`, and `tdg`. Non-decomposable operator arithmetic (`qml.sum`), shot vectors with readout enabled, and ambiguous three-way commuting shot groups raise errors. Wrap QNodes with `qml.transforms.split_non_commuting` before `qml.add_noise` for mixed bases.
- **Omissions.** PennyLane omits idle time, mid-circuit readout error, non-product observables, and classical shadows.

## Stim

`to_stim(circuit)` returns a `stim.Circuit` with every gate followed by the Pauli twirl of its channel, preserving annotations, `REPEAT` blocks, detectors, and observables.

```python
import stim

import noisevault as nv

fez = nv.load("ibm_fez")
code = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=5)
noisy = fez.to_stim(code, layout=fez.suggest_layout(code.num_qubits))
dem = noisy.detector_error_model()
shots = noisy.compile_detector_sampler(seed=1).sample(10_000)
print(dem.num_errors, shots.mean())
print(noisy.report.summary())
```

Key Stim options and notes.

- **`readout`.** `"symmetrize"` (default) writes mean flip probability `(P(1|0) + P(0|1)) / 2`. `"exact"` keeps circuit measurements noiseless and applies asymmetric flips through `noisevault.stim.sample_with_readout(noisy, shots)`. `"none"` disables readout noise.
- **`tick_ns` and `existing_noise`.** Set `tick_ns` to apply twirled idle relaxation per `TICK`. `existing_noise` takes `"error"` (default), `"keep"`, or `"strip"`.
- **Coordinates and Pauli products.** `noisevault.stim.layout_from_coords(circuit, profile)` matches `QUBIT_COORDS` to profile `coords`. `MPP` and `SPP` reduce cancelling Pauli factors automatically, and `II` uses `ii` only when calibrated.
- **Heralded erasures and DEMs.** Heralded effects emit `HERALDED_ERASE` and rewrite downstream `rec[-k]` indices automatically. Static `noisy.detector_error_model()` sets `approximate_disjoint_errors=True` and treats `HERALDED_ERASE` as unflagged flips unless a decoder reweights per shot from herald records, which `.report` notes explicitly.
- **Clifford scope.** Stim supports Clifford circuits only.

## Check a conversion

`nv check REF` runs small native circuits on every installed export and compares them with NoiseVault's reference simulator.
Qiskit, Cirq, and PennyLane must agree within `1e-9` TVD.
Stim samples must agree with the Pauli-twirled reference within 5 standard errors plus `5 / shots`, tested with both exact readout and default symmetrized readout.

The `chain_mirror` circuit runs the 2-qubit chain and its inverse twice from different superpositions to catch 2-qubit errors that simpler circuits miss (`counts.plan()` omits it).
When a framework cannot express a gate, it drops that gate and lists the circuit as `reduced`.
Omitted gates appear under the table and under `not_run` and `ran_without` in `--json`.
`--json` also includes full per-framework `reports` and per-circuit deviations.
