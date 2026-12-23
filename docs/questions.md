# Find your question

## My device has no fake backend. How do I get its noise model?

Pull the calibration from IBM's public endpoint with no account, then load it in Python.

```bash
nv pull ibm_phoenix
```

```text
import noisevault as nv

sim = nv.load("ibm_phoenix").to_qiskit()
```

If the endpoint does not list a device, `nv pull` prints the devices it currently lists.
Run `nv list` for the 25 bundled profiles, or call `nv.from_qiskit_backend(backend)` for an unbundled fake backend.
See [Data sources](data-sources.md) for IonQ, Braket, IQM, Rigetti, and Google.

## How do I get the noise of a real device in PennyLane without the Qiskit plugin?

Install `pip install "noisevault[pennylane]"`, which pulls in no Qiskit packages.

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
print(f"noisy {noisy(0.3):.4f}, ideal {circuit(0.3):.4f}")
# noisy -0.9393, ideal -0.9553
```

Gradients flow through the exported channels, and PennyLane omits idle time because it has no timing.
See [Train a PennyLane circuit under device noise](recipes.md#train-a-pennylane-circuit-under-device-noise) and [Frameworks](frameworks.md#pennylane).

## How do I add the noise of a real device to my Stim circuit, and get a detector error model for a decoder?

```python
import stim

import noisevault as nv

fez = nv.load("ibm_fez")
code = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3)
noisy = fez.to_stim(code, layout=fez.suggest_layout(code.num_qubits), tick_ns=100)
dem = noisy.detector_error_model()
print(dem.num_detectors, dem.num_errors)
# 8 21
```

Each gate receives its Pauli-twirled channel, and idle qubits relax for `tick_ns` at each `TICK`.
Pass `layout={0: 136, 1: 143}` to target specific hardware qubits.
Non-native gates like `CX` on IBM Heron fall back to `cz` with a warning, and [QEC memory experiment](recipes.md#run-a-qec-memory-experiment-with-stim-and-pymatching) decodes the output with PyMatching.

## How do I get the noise model of a past date, and how do I cite it in a paper?

Pull by timestamp, cite the saved ref, and pin the printed fingerprint with `expect=` in your script.

```bash
nv pull ibm_fez --at 2026-11-12T14:30Z
nv cite ibm_fez@2026-11-12T14:09:05Z
nv cite ibm_fez@2026-11-12T14:09:05Z --bibtex
```

Because pulled IBM profiles lack an open license, publish the fingerprint rather than the JSON file.
See [Pin and cite a calibration for a paper](recipes.md#pin-and-cite-a-calibration-for-a-paper).

## Which error numbers go into a noise model, and what does each stated number mean?

| Stated number | Meaning | Use in the noise model |
| --- | --- | --- |
| Gate error | Average gate infidelity `r = 1 - F_avg`, usually from RB | Composed gate channel (depolarizing plus relaxation) matches `r` unless relaxation alone exceeds `r` |
| T1 | Decay time constant from `\|1>` to `\|0>` | Amplitude damping during gates and explicit waits |
| T2 | Dephasing time constant | Pure dephasing during gates and waits, clamped to `2 * T1` |
| P(1\|0), P(0\|1) | Asymmetric bit-flip probabilities during measurement | Exact per-qubit readout confusion matrix |

A gate error `r` is not a depolarizing probability.
On one qubit, `r = 1e-3` equals total Pauli error `1.5e-3` (`5e-4` each on X, Y, and Z) and Qiskit `lambda = 2e-3`.

```python
import noisevault as nv

toy = nv.Profile.uniform("toy", technology="superconducting", num_qubits=1, one_qubit_error=1e-3)
print({pauli: round(p, 6) for pauli, p in toy.pauli_error("sx", [0]).items()})
# {'X': 0.0005, 'Y': 0.0005, 'Z': 0.0005}
```

See [Conventions](conventions.md) for all metric conversions and channel formulas.

## Which gates of my circuit get noise, and what does each export leave out?

Every gate gets its channel immediately after the ideal operation, and `.report.summary()` documents every substitution, clamp, and omission.

```python
import cirq

import noisevault as nv

model = nv.load("ibm_fez").to_cirq()
a, b = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.measure(a, b, key="m"))
cirq.DensityMatrixSimulator(seed=1).run(circuit.with_noise(model), repetitions=100)
print(model.report.summary())
# NoiseVault ... -> cirq ...: ibm_fez (nv:06404cefa54f)
# ...
# approximated: gate h: noise of the typical 1-qubit native gate ...
# approximated: gate cx: noise of the typical 2-qubit native gate ...
# ...
# omitted: preparation error of the initial state ...
# used: h took the typical native gate's noise once; cx took the typical native gate's noise once
```

Use `circuit.with_noise(model)` in Cirq, because `noise=model` on a simulator needs Cirq before 1.8 ([Frameworks](frameworks.md#cirq)).
Compile to native gates for accurate gate counts, or pass `unknown_gates="error"` to forbid non-native fallbacks.
Save `model.report.to_dict()` beside your results.

## My old Qiskit noise code does not run any more. What is the present form?

Every legacy line below fails on the versions NoiseVault supports (Qiskit 2.1 to 2.6, `qiskit-aer` 0.17 to 0.18, and `qiskit-ibm-runtime` 0.40 to 0.49).

| Old code | Failure on Qiskit 2.x | Present form |
| --- | --- | --- |
| `from qiskit import IBMQ` | `ImportError` | `nv pull ibm_fez`, with no account |
| `from qiskit_ibm_provider import IBMProvider` | `ModuleNotFoundError` | `nv pull ibm_fez`, with no account |
| `from qiskit import Aer` | `ImportError` | `from qiskit_aer import AerSimulator` |
| `from qiskit.providers.aer.noise import NoiseModel` | `ModuleNotFoundError` | `from qiskit_aer.noise import NoiseModel` |
| `from qiskit.test.mock import FakeMontreal` | `ModuleNotFoundError` | `from qiskit_ibm_runtime.fake_provider import FakeFez` |
| `from qiskit.providers.fake_provider import FakeMontreal` | `ImportError` | `from qiskit_ibm_runtime.fake_provider import FakeFez` |
| `AerSimulator.from_backend(FakeMontreal())` | No `FakeMontreal` in runtime | `sim = nv.load("ibm_fez").to_qiskit()` |
| `execute(circuit, sim, noise_model=noise_model)` | `ImportError` | `sim = AerSimulator(noise_model=noise_model)`, then `sim.run(transpile(circuit, sim))` |
| `sim.run(assemble(circuit))` | `ImportError` | `sim.run(transpile(circuit, sim))` |
| `circuit.snapshot_density_matrix("rho")` | `AttributeError` | `native.save_density_matrix()` after `transpile`, then `sim.run(native, method="density_matrix")` |

Run all current forms together (requires the `ibm` extra for `FakeFez`).

```python
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeFez

import noisevault as nv

bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
measured = bell.measure_all(inplace=False)

noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
sim = nv.load("ibm_fez").to_qiskit()
for backend in (AerSimulator.from_backend(FakeFez()), sim, AerSimulator(noise_model=noise_model)):
    backend.run(transpile(measured, backend, seed_transpiler=1), shots=100).result().get_counts()

native = transpile(bell, sim, initial_layout=[0, 1], seed_transpiler=1)
native.save_density_matrix(qubits=[0, 1])
rho = sim.run(native, method="density_matrix").result().data()["density_matrix"]
print(f"purity {rho.purity().real:.3f}")
# purity 0.977
```

Add `save_density_matrix` after `transpile`, and see [Coming from fake backends](../README.md#coming-from-fake-backends) for asymmetric readout and pinning benefits.

## How do I make a noise model from my own lab's numbers?

Write your calibration dictionary, validate it with `nv.Profile.from_dict`, and check the saved JSON with `nv validate` and `nv check`.
Follow [Make a profile from your own calibration numbers](recipes.md#make-a-profile-from-your-own-calibration-numbers) for per-qubit data, or use `nv.Profile.uniform` for uniform hypothetical devices.

## I want the readout errors of my device at the time of my job for readout mitigation.

Pull the calibration with `nv pull DEVICE --at TIME` (or `--job JOB_ID`) and read each qubit's confusion matrix (`prepared` in columns, `measured` in rows).

```python
import noisevault as nv

fez = nv.load("ibm_fez@2025-02-26")
for q in (3, 4):
    print(q, fez.readout_matrix(q).round(4).tolist())
# 3 [[0.9946, 0.0264], [0.0054, 0.9736]]
# 4 [[1.0, 0.0029], [0.0, 0.9971]]
```

Readout values on IBM update roughly every 4 hours, and stated zeros (like qubit 4 above) can be replaced using `fez.floored()` ([Scoring](scoring.md#ruled-out)).
NoiseVault exports independent per-qubit readout matrices and does not run readout mitigation itself.

## Do the exports to Qiskit, Cirq, PennyLane, and Stim give the same noise?

Yes, for every feature a framework supports.
Run `nv check ibm_fez` to verify exact agreement (`1e-9` TVD) for Qiskit, Cirq, and PennyLane and twirled-noise agreement for Stim.
Framework differences (such as PennyLane omitting idle noise and Stim symmetrizing readout by default) appear in `.report` and [Frameworks](frameworks.md#check-a-conversion).

## What does the tool not model?

NoiseVault omits crosstalk, correlated readout, initial-state preparation error, unscheduled idle waits, coherent over-rotation buildup, and non-Markovian leakage dynamics.
Stim and Cirq approximate leakage and atom loss as erasures.
See [Limitations](limitations.md) for the full list and hardware checks.
