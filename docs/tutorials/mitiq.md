# ZNE and PEC with Mitiq on real device noise

This tutorial mitigates errors in a small circuit under the calibrated noise of IBM Fez using two methods from [Mitiq](https://mitiq.readthedocs.io).

- **Zero-noise extrapolation (ZNE)** runs the circuit at higher noise levels and extrapolates back to zero noise.
- **Probabilistic error cancellation (PEC)** writes each ideal gate as a linear combination (its *representation*) of noisy circuits, then samples and combines their results.

Many examples guess one global depolarizing number for every gate.
Instead, this script builds each PEC representation from the profile's calibrated error on that exact gate and qubit locus.
The complete script lives at [examples/mitiq_zne_pec.py](../../examples/mitiq_zne_pec.py), and each Python block below appears verbatim in that script.

## Install

Mitiq supports Python up to 3.12.
Because this tutorial uses Cirq, it does not need `ply`.

```bash
pip install "noisevault[cirq]" mitiq
```

## 1. Load the noise model

Pin the bundled IBM Fez calibration by fingerprint and pick two connected low-error qubits with `suggest_layout(2)`.
Pass `readout=False` because ZNE and PEC mitigate gate errors while Mitiq handles readout error separately.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
fez = nv.load("ibm_fez@2025-02-26", expect="nv:06404cefa54f")
a, b = cirq.LineQubit.range(2)
layout = dict(zip((a, b), fez.suggest_layout(2).values(), strict=True))
noise = fez.to_cirq(layout=layout, readout=False)
```

## 2. Build the circuit and the executor

Build four layers of IBM Fez native gates (`rz`, `sx`, and `cz`) and measure `<ZZ>`.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
rng = np.random.default_rng(5)
circuit = cirq.Circuit()
for _ in range(4):
    circuit += [cirq.rz(rng.uniform(0, 2 * np.pi)).on(q) for q in (a, b)]
    circuit += [(cirq.X**0.5).on(q) for q in (a, b)]
    circuit += cirq.CZ(a, b)
```

ZNE introduces the inverse of `sx`, and PEC introduces `Y`, neither of which is native on Fez.
Translate both into native gates inside the executor so the noise model applies exact native channels without falling back to typical noise.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
def native(circuit: cirq.Circuit) -> cirq.Circuit:
    """Write sxdg as Z sx Z and Y as Z then X, as a compiler does: Fez has neither gate."""

    def compiled(op: cirq.Operation) -> list[cirq.Operation]:
        q = op.qubits[0]
        if op.gate == cirq.X**-0.5:
            return [cirq.Z(q), (cirq.X**0.5).on(q), cirq.Z(q)]
        if op.gate == cirq.Y:
            return [cirq.Z(q), cirq.X(q)]
        return [op]

    return cirq.Circuit(compiled(op) for op in circuit.all_operations())
```

The executor evaluates the exact expectation value with Cirq's density-matrix simulator, so only PEC sampling adds randomness.
`with_noise` adds the noise to the circuit itself, because `noise=` on a simulator needs Cirq before 1.8.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
ZZ = np.diag([1.0, -1.0, -1.0, 1.0])


def expectation(circuit: cirq.Circuit, noise_model: cirq.NoiseModel | None = noise) -> float:
    """The exact <ZZ> of the final state of the circuit under the noise model."""
    noisy_circuit = native(circuit).with_noise(noise_model)  # None adds no noise
    simulator = cirq.DensityMatrixSimulator()
    rho = simulator.simulate(noisy_circuit, qubit_order=[a, b]).final_density_matrix
    return float(np.real(np.trace(rho @ ZZ)))
```

## 3. Get each gate's error from the profile

`fez.pauli_error(gate, qubits)` returns the Pauli-twirled gate error probabilities, with character `i` of each label acting on `qubits[i]`.

```text
>>> fez.pauli_error("sx", [96])
{'X': 6.67e-05, 'Y': 6.67e-05, 'Z': 0.000117}
```

The Z error exceeds X and Y because T2 dephasing adds Z noise during the gate.
The Pauli twirl keeps the Pauli diagonal of the depolarizing plus thermal-relaxation channel while dropping amplitude-damping bias toward `|0>`.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
def profile_gate(op: cirq.Operation) -> str:
    """The name of the profile gate that runs op."""
    return "rz" if isinstance(op.gate, cirq.Rz) else {cirq.X**0.5: "sx", cirq.CZ: "cz"}[op.gate]


def pauli_error(op: cirq.Operation) -> dict[str, float]:
    return fez.pauli_error(profile_gate(op), [layout[q] for q in op.qubits])
```

## 4. Build the PEC representations

The script compares two representations built from the same profile.

**Depolarizing.** Mitiq's `represent_operation_with_global_depolarizing_noise` expects total Pauli error (the sum of `pauli_error`), not IBM's average infidelity `r`.
On `k` qubits with `d = 2^k`, total Pauli error equals `r * (d + 1) / d` (`1.5 * r` for 1Q and `1.25 * r` for 2Q).

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
def depolarizing(op: cirq.Operation) -> pec.OperationRepresentation:
    """The representation that Mitiq builds for depolarizing noise of the total Pauli error."""
    noise_level = sum(pauli_error(op).values())
    return represent_operation_with_global_depolarizing_noise(cirq.Circuit(op), noise_level)
```

**Pauli channel.** This representation inverts each gate's exact Pauli channel, keeping the stronger Z dephasing.
A Pauli channel scales each Pauli operator `Q` by its Walsh-Hadamard eigenvalue `f_Q`, and the inverse channel transforms `1 / f_Q` back into quasiprobability coefficients `q_P`.
`inverse_coefficients` computes `q_P` using helpers `commute` and `pauli` from the full script.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
def inverse_coefficients(error: dict[str, float]) -> dict[str, float]:
    """The coefficient of each Pauli operation in the inverse of the Pauli channel error."""
    labels = ["I" * len(next(iter(error))), *error]
    p = np.array([1.0 - sum(error.values()), *error.values()])
    sign = np.array([[1.0 if commute(s, t) else -1.0 for t in labels] for s in labels])
    eigenvalues = sign @ p
    return dict(zip(labels, sign @ (1.0 / eigenvalues) / len(labels), strict=True))


def pauli_channel(op: cirq.Operation) -> pec.OperationRepresentation:
    """The representation that inverts the Pauli channel of the profile exactly."""
    quasi = inverse_coefficients(pauli_error(op))
    noisy = [pec.NoisyOperation(cirq.Circuit(op, pauli(label, op.qubits))) for label in quasi]
    return pec.OperationRepresentation(cirq.Circuit(op), noisy, list(quasi.values()))
```

Because `rz` is virtual with zero error, its representation is the ideal gate alone.

## 5. Run ZNE and PEC

ZNE folds the circuit at scale factors 1, 3, and 5 with Richardson extrapolation.
PEC draws 4,000 samples with `force_run_all=False` so duplicate circuits run only once.

<!-- not-run: a part of examples/mitiq_zne_pec.py -->
```python
def run_pec(build) -> tuple[float, float]:
    """The PEC value and its standard error, with one representation per operation."""
    representations = [build(op) for op in dict.fromkeys(circuit.all_operations())]
    value, data = pec.execute_with_pec(
        circuit,
        expectation,
        representations=representations,
        num_samples=SAMPLES,
        force_run_all=False,
        random_state=7,
        full_output=True,
    )
    return value, data["pec_error"]
```

## 6. Compare with the ideal value

Running `python examples/mitiq_zne_pec.py` prints these values.

```text
qubits 96 and 103 of ibm_fez, 12 moments
ideal  <ZZ> = +0.4604
noisy  <ZZ> = +0.4476  error 0.0128
ZNE    <ZZ> = +0.4604  error 0.0001  (Richardson, 1, 3, 5)
PEC    <ZZ> = +0.4614  error 0.0010  (depolarizing, 4000 samples, standard error 0.0015)
PEC    <ZZ> = +0.4636  error 0.0032  (Pauli channel, 4000 samples, standard error 0.0014)
noise: ibm_fez@2025-02-26 nv:06404cefa54f
```

ZNE cancels almost all error on this short circuit.
Both PEC estimates sit within about two standard errors of the ideal value, shrinking as `1 / sqrt(samples)`.
At this low noise level, the depolarizing and Pauli-channel representations agree within sampling error.

## Limits

- Pauli representations cannot invert non-unital amplitude damping, leaving a small residual bias.
- Added PEC Pauli gates incur their own gate noise in simulation, creating a second-order bias proportional to the product of error rates.
- Readout error and idle noise are off here, so real hardware runs should pair ZNE or PEC with readout mitigation.
- PEC stays unbiased only when representations match the live device. Pull fresh calibrations with `nv pull`, and see [Unmodeled error](../profile-format.md#unmodeled-error).

## Next steps

- [Mitigate errors with Mitiq](../recipes.md#mitigate-errors-with-mitiq) runs ZNE through Qiskit.
- [Frameworks](../frameworks.md#cirq) documents the Cirq noise model and its report.
