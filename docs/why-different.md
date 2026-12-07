# My device result differs from my simulation

When hardware counts disagree with a fake-backend simulation, four steps measure the gap on your exact circuit.

1. Pull the calibration active when your job ran.
2. Score your measured counts against that calibration.
3. Read whether the gap exceeds shot noise.
4. Separate calibration drift from excess hardware error.

You need your transpiled circuits on physical qubits and the counts returned by the device.

## 1. Get the calibration of the job time

Fake backends freeze an old snapshot.
Use `nv pull --job` to fetch the calibration active when your IBM Quantum job started.

```bash
nv pull ibm_kingston --job JOB_ID
```

The command prints the start timestamp and saves the profile in your vault permanently.
With a `qiskit-ibm-runtime` `SamplerV2` job object (no twirling, dynamical decoupling, or unbound parameters), `nv.from_ibm_job` loads both the profile and counts in one call.

```text
import noisevault as nv
from qiskit_ibm_runtime import QiskitRuntimeService

job = QiskitRuntimeService().job("JOB_ID")
profile, counts = nv.from_ibm_job(job)
print(profile.score(counts).summary())
```

## 2. Score your own counts

Without a job object, pass your transpiled circuits and Qiskit counts to `nv.counts_from_qiskit`.
This offline example simulates a device at 1.8 times gate error and 1.3 times readout error.

```python
from datetime import UTC, datetime
from math import pi

from qiskit import QuantumCircuit

import noisevault as nv
from noisevault.counts import simulate
from noisevault.frameworks.qiskit import planned_circuit

profile = nv.load("ibm_kingston@2026-04-15")
when = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)


def h(qc, q):  # a Hadamard gate in the native gates rz and sx
    qc.rz(pi / 2, q)
    qc.sx(q)
    qc.rz(pi / 2, q)


ghz = QuantumCircuit(156, 3, name="ghz")
h(ghz, 148)
for a, b in [(148, 149), (149, 150), (150, 151)]:
    h(ghz, b)
    ghz.cz(a, b)
    h(ghz, b)
ghz.measure([151, 148, 149], [0, 1, 2])  # the circuit does not read qubit 150

mirror = QuantumCircuit(156, 3, name="mirror")
for _ in range(4):
    mirror.sx([148, 149, 150])
    mirror.cz(148, 149)
    mirror.cz(149, 150)
for _ in range(4):
    mirror.cz(149, 150)
    mirror.cz(148, 149)
    for _ in range(3):  # three sx gates undo one sx gate
        mirror.sx([148, 149, 150])
mirror.measure([148, 149, 150], [0, 1, 2])

circuits = [ghz, mirror]

# The device. Qiskit writes classical bit 0 rightmost, so each key turns around.
device = profile.model_copy(
    update={"unmodeled_error": {"gates": {"factor": 1.8}, "readout": {"factor": 1.3}}}
)
run = simulate(device, [planned_circuit(c) for c in circuits], shots=4000, seed=1, run_at=when)
device_counts = [{key[::-1]: n for key, n in c.counts.items()} for c in run.circuits]

counts = nv.counts_from_qiskit(
    circuits, device_counts, profile=profile, run_at=when, source="simulated"
)
counts.save("my.counts.json")
print(profile.score(counts).summary())
# ibm_kingston@2026-04-15 nv:609c845ed934, calibration age 26 h
# counts sha256:..., simulated, run 2026-04-16 09:30Z on ibm_kingston
#   qubits 148-149-150-151
#
# circuit  shots  log score   excess  ruled out
# ghz       4000   -0.86807  0.00321          0
# mirror    4000   -0.59269  0.01704          0
# total     8000   -0.73038  0.01013          0
#
# quadratic score 0.62359
# fit excess 0.01013, shot noise ... at 95% (p = 0.005)
# largest excess mirror (0.01704)
```

`counts_from_qiskit` strips idle device qubits and register spaces, sums over unmeasured routed qubits like qubit 150 above, and rejects mid-circuit resets, measurements, or `if_test`.

## 3. Read the result

- **`excess`** measures how far the profile sits from the best possible forecast.
- **`shot noise`** is the 95th percentile of `excess` expected from finite shots alone, with `p` giving the probability of seeing an excess this large by chance.
- **`largest excess`** identifies the circuit with the biggest mismatch.

Here `0.01013` far exceeds shot noise (`p = 0.005`), concentrated in `mirror`.
If `excess` stays inside shot noise, the job-time calibration already explains your counts and your fake backend was stale.

## 4. Find the cause

Diff the fake backend snapshot against the job-time calibration to spot drifted qubits or pairs.

```bash
nv diff ibm_kingston ibm_kingston@2026-04-16
```

Then run `nv compare` to see how much excess gate or readout error remains beyond the job-time calibration.

```text
$ nv compare ibm_kingston@2026-04-15 my.counts.json
...
gate errors     x2.01 (95% interval 1.77 to 2.25)
readout errors  x1.19 (95% interval 0.892 to 1.51)
fit             within shot noise on every circuit (p = 0.9)
evidence        simulated
split           no held-out split
```

Both 95% intervals contain the true simulation factors (`1.8` and `1.3`).
See [Scoring](scoring.md) and [Is my noise model any good?](first-score.md) for next steps.

## Limits

- Exact scoring holds at most 10 active qubits per circuit and skips wider circuits.
- Idle error applies only to explicit `delay` instructions. Schedule with `scheduling_method="alap"` and pass `dt=backend.dt` for `dt`-unit delays.
- Pass transpiled physical circuits as executed, never pre-transpilation logical circuits.
