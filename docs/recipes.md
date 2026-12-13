# Recipes

Short, task-focused guides for everyday NoiseVault workflows.
The test suite runs every Python block on this page offline, except the Mitiq block when Mitiq is absent.
Longer scripts live in [examples](../examples).

## Pin and cite a calibration for a paper

A noisy simulation is reproducible only when readers can load the exact same calibration numbers.
Pin the profile by its fingerprint and cite it alongside your export report.

1. Pick a bundled calibration such as `ibm_fez@2025-02-26`, or run `nv pull ibm_fez` and use the saved ref and fingerprint it prints.
2. Generate the citation text or BibTeX entry.

   ```bash
   nv cite ibm_fez@2025-02-26
   nv cite ibm_fez@2025-02-26 --bibtex
   ```

3. Load the pinned profile with `expect=` and save `sim.report.to_dict()` beside your output.

```python
import json

import noisevault as nv

fez = nv.load("ibm_fez@2025-02-26", expect="nv:06404cefa54f")
sim = fez.to_qiskit()
# ... run your circuits ...
with open("noise_manifest.json", "w") as f:
    json.dump(sim.report.to_dict(), f, indent=2)
print(fez.citation())
```

Any change to the calibration raises `FingerprintMismatch` instead of running silently with different noise.
Before publishing a pulled profile file, check its license with `nv show REF`, or publish the fingerprint alone.

## Compare drift between two dates

Pull two historical calibrations from IBM's public endpoint and diff them.

```bash
nv pull ibm_fez --at 2026-07-03
nv pull ibm_fez --at 2026-10-01
nv diff ibm_fez@2026-07-02 ibm_fez@2026-09-30
```

`nv pull --at` saves the newest calibration before that timestamp, so pass the dates it prints into `nv diff`.
The diff reports device medians, the qubits and pairs that changed most, disabled or re-enabled gates, and topology changes.

```
ibm_fez 2026-07-02 -> 2026-09-30  (90 days later)
device median        before     after  change
T1 (us)               119.6       118   -1.3%
T2 (us)               89.44     92.16   +3.0%
1q avg infidelity  3.05e-04  3.16e-04   +3.6%
2q avg infidelity  2.72e-03  2.61e-03   -3.9%
readout error      8.18e-03  1.05e-02  +28.4%

largest changes by qubit
qubit  metric               before     after    change
61     T2 (us)                5.25     98.94  +1784.8%
123    readout error      6.35e-03  1.06e-01  +1565.4%
149    1q avg infidelity  1.40e-03  1.71e-02  +1121.7%
113    T1 (us)               18.95     155.4   +720.0%
30     T1 (us)               17.59     114.1   +548.6%
...
```

Even when device medians shift by a few percent, individual qubits still shift by hundreds of percent, as qubit 61 did here.
Use `nv diff --json` or `profile.diff(other)` in scripts, [examples/drift.py](../examples/drift.py) for a 90-day check, or `nv history` in [History](history.md) for many dates.

## Keep a test with noise the same on each day

Load a profile by date and pin its fingerprint.
CI tests then keep the same noise even when newer calibrations land in your vault.

```python
import noisevault as nv


def test_my_circuit_under_the_noise_of_one_day():
    fez = nv.load("ibm_fez@2025-02-26", expect="nv:06404cefa54f")
    assert fez.short_fingerprint == "nv:06404cefa54f"
    print(fez.short_fingerprint)


test_my_circuit_under_the_noise_of_one_day()
```

If any calibration number changes, `expect=` fails immediately with `FingerprintMismatch`.

## Mitigate errors with Mitiq

Pass a NoiseVault simulator as a Mitiq executor.
Transpile folded circuits at `optimization_level=0` so inverse folds do not cancel out.
Mitiq supports Python up to 3.12 and needs `ply` for Qiskit conversions.

```bash
pip install "noisevault[qiskit]" mitiq ply
```

```python
from mitiq import zne
from qiskit import QuantumCircuit, transpile

import noisevault as nv

fez = nv.load("ibm_fez")
sim = fez.to_qiskit()
layout = list(fez.suggest_layout(3).values())


def p000(circuit: QuantumCircuit) -> float:
    measured = circuit.copy()
    measured.measure_all()
    native = transpile(measured, sim, initial_layout=layout, optimization_level=0)
    counts = sim.run(native, shots=20_000, seed_simulator=7).result().get_counts()
    return counts.get("000", 0) / 20_000


half = QuantumCircuit(3)
for _ in range(6):
    for q in range(3):
        half.rz(0.7 * (q + 1), q)
        half.sx(q)
    half.cz(0, 1)
    half.cz(1, 2)
mirror = half.compose(half.inverse())  # ideally returns |000> with probability 1

factory = zne.inference.RichardsonFactory(scale_factors=[1, 2, 3])
mitigated = zne.execute_with_zne(mirror, p000, factory=factory, scale_noise=zne.scaling.fold_global)
print(f"noisy {p000(mirror):.3f}, mitigated {mitigated:.3f}")
# noisy 0.887, mitigated 0.996
```

See [examples/mitigation_zne.py](../examples/mitigation_zne.py) for random-angle ZNE and [ZNE and PEC with Mitiq](tutorials/mitiq.md) for PEC using profile Pauli channels.

## Run a QEC memory experiment with Stim and PyMatching

Attach `coords` to a grid profile so `layout_from_coords` maps Stim's `QUBIT_COORDS` directly onto device qubits, then decode with PyMatching.

```python
import numpy as np
import pymatching
import stim

import noisevault as nv

side = 7
edges = [(r * side + c, r * side + c + 1) for r in range(side) for c in range(side - 1)]
edges += [(r * side + c, (r + 1) * side + c) for r in range(side - 1) for c in range(side)]
grid = nv.Profile.uniform(
    "grid_49",
    technology="superconducting",
    num_qubits=side * side,
    one_qubit_error=2e-4,
    two_qubit_error=1.5e-3,
    readout_error=5e-3,
    t1_us=100,
    t2_us=80,
    one_qubit_ns=25,
    two_qubit_ns=40,
    connectivity=edges,
)
data = grid.to_dict()
data["qubits"] = [{"index": i, "coords": divmod(i, side)} for i in range(side * side)]
data["prep"] = {"error": 1e-3}
grid = nv.Profile.from_dict(data)

code = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
noisy = grid.to_stim(code, layout=nv.stim.layout_from_coords(code, grid), tick_ns=50)
matching = pymatching.Matching.from_stim_circuit(noisy)
detectors, observables = noisy.compile_detector_sampler(seed=1).sample(
    20_000, separate_observables=True
)
failures = np.sum(matching.decode_batch(detectors)[:, 0] != observables[:, 0])
print(f"logical error rate per 3 rounds: {failures / 20_000:.4f}")
```

`tick_ns=50` applies idle relaxation at every `TICK`.
See [examples/qec_surface_code.py](../examples/qec_surface_code.py) for distances 3 and 5 and [examples/neutral_atom_erasure.py](../examples/neutral_atom_erasure.py) for heralded erasure decoding.

## Describe a hypothetical device

`Profile.uniform` assigns one error per arity across 1- and 2-qubit registry gates and makes `rz` and Z-family gates virtual.
It leaves out composite swap gates (`swap`, `cxswap`, `swapcx`, `czswap`).

```python
import noisevault as nv

ions = nv.Profile.uniform(
    "toy-ions",
    technology="trapped_ion",
    num_qubits=12,
    one_qubit_error=3e-5,
    two_qubit_error=1e-3,
    readout_error=2e-3,
    t2_us=1e6,
    one_qubit_ns=10_000,
    two_qubit_ns=200_000,
)
ions.save("toy-ions.json")
print(nv.load("toy-ions.json").short_fingerprint == ions.short_fingerprint)
```

Add `effects` such as `atom_loss` for neutral-atom imaging losses.
Stim and Cirq model `atom_loss` as an erasure and report the approximation, while other exports omit it unless `allow` raises `UnsupportedEffect`.

```python
import stim

import noisevault as nv

atoms = nv.Profile.uniform(
    "toy-atoms",
    technology="neutral_atom",
    num_qubits=12,
    one_qubit_error=5e-4,
    two_qubit_error=5e-3,
    readout_error=1e-2,
    t1_us=4e6,
    t2_us=1.5e6,
    one_qubit_ns=500,
    two_qubit_ns=250,
)
atoms = atoms.model_copy(update={"effects": [{"type": "atom_loss", "on": "readout", "prob": 5e-3}]})
noisy = atoms.to_stim(stim.Circuit("H 0\nCX 0 1\nM 0 1"))
print([line for line in noisy.report.summary().splitlines() if "atom_loss" in line])
# ['approximated: effect atom_loss on readout: an erasure (the qubit becomes I/2) ...']
```

## Make a profile from your own calibration numbers

Build a profile dictionary from your lab's per-qubit and per-pair numbers and validate it with `nv.Profile.from_dict`.
Do not start from `Profile.uniform` here.
It defines every 2-qubit gate and can let a transpiler bypass your native `cz` records.

```python
import noisevault as nv

# qubit: T1 (us), T2 (us), P(1|0), P(0|1), sx error
qubits = {
    0: (85.0, 60.0, 0.012, 0.031, 3.1e-4),
    1: (110.0, 95.0, 0.009, 0.022, 2.4e-4),
    2: (72.0, 40.0, 0.015, 0.040, 5.0e-4),
}
# pair: cz error
pairs = {(0, 1): 8.1e-3, (1, 2): 1.2e-2}

lab = nv.Profile.from_dict(
    {
        "noisevault": "1.0",
        "device": {
            "name": "lab3",
            "vendor": "mylab",
            "technology": "superconducting",
            "num_qubits": len(qubits),
            "calibrated_at": "2026-11-14T09:00:00Z",
        },
        "connectivity": {"edges": [list(pair) for pair in pairs]},
        "gates": {
            "rz": {"virtual": True},
            "sx": {"avg_infidelity": 3e-4, "duration_ns": 32},
            "x": {"avg_infidelity": 3e-4, "duration_ns": 32},
            "cz": {"avg_infidelity": 1e-2, "duration_ns": 68},
        },
        "qubits": [
            {"index": q, "t1_us": t1, "t2_us": t2, "readout": {"p1_given_0": a, "p0_given_1": b}}
            for q, (t1, t2, a, b, _) in qubits.items()
        ],
        "calibrations": [
            *(
                {"gate": gate, "qubits": [q], "avg_infidelity": values[4]}
                for q, values in qubits.items()
                for gate in ("sx", "x")
            ),
            *({"gate": "cz", "qubits": list(p), "avg_infidelity": e} for p, e in pairs.items()),
        ],
    }
)
lab.save("lab3.json")
print(lab)
# <Profile mylab_lab3@2026-11-14 superconducting 3q nv:3fa5bf800061>
```

Check the saved profile with `nv validate lab3.json` and `nv check lab3.json`.
Give every gate error as average gate infidelity per [Conventions](conventions.md#error-metrics), and see [Profile format](profile-format.md) for all optional fields.

## Train a PennyLane circuit under device noise

Write the QNode in the device's native gates (`RZ`, `SX`, and `CZ` for IBM Heron).
Then wrap it with `qml.add_noise` on `default.mixed`.

```python
import pennylane as qml
from pennylane import numpy as pnp

import noisevault as nv

fez = nv.load("ibm_fez")
model = fez.to_pennylane(layout=fez.suggest_layout(2))


@qml.qnode(qml.device("default.mixed", wires=2), diff_method="backprop")
def cost(params):
    for wire in (0, 1):
        qml.SX(wire)
        qml.RZ(params[wire], wire)
        qml.SX(wire)
    qml.CZ([0, 1])
    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))


noisy = qml.add_noise(cost, model)
params = pnp.array([0.4, -0.2], requires_grad=True)
opt = qml.GradientDescentOptimizer(stepsize=0.3)
for _ in range(20):
    params = opt.step(noisy, params)
print(f"noisy {noisy(params):.4f}, ideal at the same angles {cost(params):.4f}")
```

Gate and readout errors keep the noisy minimum above `-1`.
See [examples/pennylane_gradient.py](../examples/pennylane_gradient.py) for a 3-qubit example.

## Measure a profile against hardware

Run `nv compare` circuits on hardware to see how far a device's errors sit from its calibration.
On deep-suite runs, `nv compare` fits gate and readout factors on training circuits only and scores held-out circuits separately.

On IBM Quantum, set `IBM_QUANTUM_TOKEN` (or save an account with `QiskitRuntimeService.save_account`) and run the IBM script with [uv](https://docs.astral.sh/uv/).

```bash
uv run https://raw.githubusercontent.com/dvgyl/noisevault/main/scripts/run_on_ibm.py ibm_kingston --shots 4000 -o kingston-0416.counts.json
```

The script checks every gate and delay against the live backend, shows IBM's estimated QPU time, and asks before submitting.
Pass `--yes` to skip the prompt.
Pressing Ctrl-C leaves the job running, and rerunning the same command collects it instead of submitting again.
The counts bind to the active calibration at execution time, saving `<stem>.profile.json` if needed and printing the `nv compare` command.

On Amazon Braket, pass an ARN or one of `iqm_garnet`, `iqm_emerald`, `rigetti_cepheus-1-108q`, `aqt_ibex-q1`, and `ionq_forte-1`.

```bash
uv run https://raw.githubusercontent.com/dvgyl/noisevault/main/scripts/run_on_braket.py iqm_garnet -o garnet-1020.counts.json
```

The first call checks that the device is `ONLINE`, writes `<stem>.manifest.json`, prints the cost and predicted standard errors, and stops without submitting.
Submit by rerunning with `--confirm-cost USD HASH12`, where `HASH12` is the 12-hex manifest hash printed in the preview.
Pass `--budget USD` with optional `--tests K` and `--max-circuits M` to optimize a deep-suite design within budget.
Pass `--single-task` to submit one task per circuit instead of a program set.
Pass `--local PROPERTIES` to test offline on Braket's free `LocalEmulator`.
See [Counts from an Amazon Braket device](counts-format.md#counts-from-an-amazon-braket-device) for safety rules and provenance details.

Build a multi-run table from a folder of counts files (and optional attempt records) with `scripts/build_realism_table.py`.

```bash
python scripts/build_realism_table.py runs/ -o docs/realism/table
```

See [the demo table](realism/demo.md) for simulated runs and [the realism table](realism/table.md) for hardware runs.

For any other device, plan circuits with `plan(profile)` and run them verbatim without twirling or dynamical decoupling.
Save a [counts file](counts-format.md) and run `nv compare`.

```bash
nv compare ibm_kingston@2026-04-15 kingston-0416.counts.json
nv compare ibm_kingston@2026-04-15 kingston-0416.counts.json -o kingston-fitted.json
nv check kingston-fitted.json
nv cite kingston-fitted.json
```

This offline snippet simulates twice the calibration gate error and runs the same fit in Python.

```python
import noisevault as nv
from noisevault.counts import load_counts, plan, simulate

kingston = nv.load("ibm_kingston@2026-04-15")
circuits = plan(kingston)
device = kingston.model_copy(update={"unmodeled_error": {"gates": {"factor": 2.0}}})
simulate(device, circuits, shots=4000, seed=1).save("kingston.counts.json")

result = kingston.compare(load_counts("kingston.counts.json"))
result.fitted_profile().save("kingston-fitted.json")
print(result)
# ibm_kingston@2026-04-15 nv:609c845ed934 on qubits 148-149-150-151
# ...
# gate errors     x2... (95% interval ...)
# readout errors  x1... (95% interval ...)
# fit             within shot noise on every circuit ...
```

A fit with `p < 0.01` means no single pair of factors explains every circuit.
A stated readout error of `0` on a qubit that errs rules the profile out (`p = 0`).
See [How nv compare fits the factors](limitations.md#how-nv-compare-fits-the-factors) and [What the unmodeled-error factors absorb](limitations.md#what-the-unmodeled-error-factors-absorb).

## Run the weekly IBM campaign

`scripts/ibm_campaign.py` runs each weekly calibration check on two chains per device, the best chain from `suggest_layout` and the median-error chain.
It checks remaining IBM QPU quota with a 20 s reserve and saves counts and calibrations under `campaign/<device>/<date>/`.
Reruns in the same ISO week avoid duplicate jobs and collect pending jobs from earlier weeks.
`scripts/drift_report.py` summarizes the campaign into `campaign/drift.json` and `campaign/drift.md`.

```bash
pip install -e '.[ibm]'
python scripts/ibm_campaign.py ibm_kingston ibm_fez --suite --shots 1250
python scripts/drift_report.py
```

Set `IBM_QUANTUM_TOKEN`, plus `IBM_QUANTUM_INSTANCE` when needed.
Pass `--no-wait` to submit without blocking, or `--trial` for an extra run in the same week.
Keep `campaign/` out of Git under IBM's terms.

Do not delete a `.job.json` or `.usage.json` file to submit a chain again.
The script deletes a job file itself after it saves the counts of that job.
A submission with no recorded job id has no known outcome, because IBM may have accepted the job.
A usage file with no counts and no job file marks such a submission too.
The script then submits nothing more for that chain.
Find the job in your IBM Quantum account, and record the outcome with `--resolve`.
The recovery depends on which files the chain still has.

When the chain still has its job file with the planned circuits, give the job id that the account shows.

```bash
python scripts/ibm_campaign.py ibm_fez --collect-only --resolve ibm_fez/2026-12-07/best-deep=JOB_ID
```

This command records the job id and collects the job.

When the account shows no job, record that outcome.

```bash
python scripts/ibm_campaign.py ibm_fez --collect-only --resolve ibm_fez/2026-12-07/best-deep=none
```

A later run can then submit the chain again.

When the chain has only a usage file and no job file, a job id cannot replace the lost planned circuits.
So `--resolve` with a job id refuses, and only `=none` clears the chain, when the account shows no job.
If the account shows a job, the campaign script cannot collect it.
Recover the planned circuits and that job separately before a later run submits the chain.
Two more options control submission.

- **`--collect-only`.** Submit nothing and collect the jobs of every device folder.
- **`--last-week DATE`.** Submit nothing after the ISO week of `DATE`. Collection continues.

### Run the deep circuit set

Short `nv compare` circuits suffer few errors, leaving wide factor intervals.
`noisevault.suite.suite(profile)` adds deep randomized mirror circuits (Proctor et al., Nature Physics 18, 75, 2022) at polarizations `0.8`, `0.6`, and `0.4`.
Random virtual Z frames keep systematic rotation errors from adding up.
The set also includes pair and single-qubit circuits, `readout_1`, 8-qubit circuits, and probe circuits (`axis_d64`, `axis_d256`, `periodic_d*`).
When Stim is installed, it adds 20-, 40-, and 80-qubit Clifford circuits.

| Role | Circuits | Use |
| --- | --- | --- |
| `train` | `readout`, `readout_1`, `deep_d*_s0`, `deep_d*_s1`, `pair*`, `qubit*` | Fit factors on these circuits only |
| `test_near` | `deep_d*_s2`, `deep_d*_f*` | Held-out deep mirror circuits from fresh seeds |
| `test_far` | `nv compare` circuits, `qubits_d*`, `wide_d*`, `clifford_n*` | Held-out circuits of different structure or width |
| `probe` | `axis_d*`, `periodic_d*` | Measure systematic gate over-rotation, excluded from fits and scores |

`noisevault.suite.role(name)` returns each circuit's role, and `nv compare` automatically fits `train` circuits and scores held-out test circuits on deep-suite files.
On IBM Heron devices, one deep-suite job holds 37 circuits and takes about 14 s of QPU time at 1,250 shots per circuit.
Score circuits wider than 10 qubits with `nv score --wide` or `noisevault.events.score_wide`, documented in [Wide circuits and detection events](wide-and-detectors.md).

### Run the campaign on GitHub

`.github/workflows/ibm-campaign.yml` runs on `main` every Monday, Tuesday, and Thursday at 07:41 UTC.
The three scheduled runs use the same default, the deep circuit set.
Each run collects pending jobs.
Each run also submits every chain of the current ISO week that has no job and no counts yet, unless a check blocks submission.
So a Tuesday or Thursday run can submit a chain that the Monday run did not submit.

1. Add repository secret `IBM_QUANTUM_TOKEN` (for example `gh secret set IBM_QUANTUM_TOKEN --repo dvgyl/noisevault`), and `IBM_QUANTUM_INSTANCE` if your key sees multiple instances.
2. Optionally set repository variable `IBM_CAMPAIGN_DEVICES` to override the default `ibm_kingston ibm_fez ibm_marrakesh`.
3. Trigger the first run from **Actions**, **IBM campaign**, **Run workflow**.

Repository variables control which code runs and which archive the run restores.

| Variable | Effect |
| --- | --- |
| `IBM_CAMPAIGN_REF` | The revision of the campaign code. The default is the tag `realism-study-v1`. Any other value must be the full 40-character SHA of a reviewed commit. |
| `IBM_CAMPAIGN_RESTORE_RUN` | The id of the run whose archive to restore. Set it only when newer runs saved no archive and you checked that they submitted no job. |
| `IBM_CAMPAIGN_START_EMPTY` | `true` to start an empty campaign folder when no archive exists. |

Each run restores the archive of the newest earlier run of this workflow on the default branch of this repository.
That run can be a failed run.
A run stops when an earlier attempt may have submitted jobs but saved no archive, because an older archive does not record those jobs.
A run also submits nothing while a submission has no known outcome, and it only collects known jobs.
After the week that starts on 2027-02-01, the workflow submits no new job and only collects.
Choose `collect` in **Run workflow** to collect without a submission.

The workflow has no input for `--resolve`, and it restores only archives that it saved itself.
So after a submission with no known outcome, every later run collects known jobs and submits nothing on any device.
A local run with `--resolve` can record the outcome on a decrypted copy of the archive, but the workflow cannot restore that copy.

The frozen tag `realism-study-v1` stays unchanged, so the workflow runs its older campaign runner.
When a submission raises an error, for example when the reply of IBM is lost, that runner deletes the pending job file of the chain (`record.drop()` in its `scripts/run_on_ibm.py`).
Only the usage file of the chain stays, with its reservation of QPU time.
IBM may still have accepted the job, but no file records a job ID for it.
Within one call, the runner then goes on to submit the next chain.
The workflow therefore calls the frozen runner for one chain at a time.
Before and after each submission, it repeats the pre-flight check on the campaign folder.
A usage file with no counts, no job file and no terminal disposition is a submission with no known outcome, so the check stops the remaining submissions of the same pass.
Two week folders of one device in one ISO week also stop every submission, because the frozen runner reads only the first of them.

Weeks 1 to 8 of the study, from 2026-11-16 to 2027-01-04, run only the frozen tag `realism-study-v1` on the three registered devices.
The workflow rejects any other commit in `IBM_CAMPAIGN_REF` before week 9.
Weeks 9 to 12, from 2027-01-11 to 2027-02-01, are follow-up weeks outside the registered study.
Before week 9, set `IBM_CAMPAIGN_REF` to the full SHA of a reviewed follow-up commit, and set `IBM_CAMPAIGN_DEVICES` to `ibm_kingston ibm_fez`.
If either setting still matches week 8 on or after 2027-01-11, the pre-flight check blocks new submissions and collects known jobs only.
A device that leaves `IBM_CAMPAIGN_DEVICES` gets no new job, and each run still collects its outstanding jobs so the last `ibm_marrakesh` jobs of week 8 still arrive.
If the follow-up commit is not ready, choose `collect` in **Run workflow** for manual collection passes.

To keep account data private on a public repository, the workflow logs only the status table.
It uploads an AES-256-CBC encrypted `ibm-campaign` artifact kept for 90 days.
Download and decrypt the newest artifact with the same token before rotating credentials.

```bash
run=$(gh api --paginate 'repos/dvgyl/noisevault/actions/artifacts?name=ibm-campaign' --jq '.artifacts[] | select((.expired | not) and .workflow_run.head_branch == "main" and .workflow_run.head_repository_id == .workflow_run.repository_id) | [.created_at, .workflow_run.id] | @tsv' | sort | tail -n 1 | cut -f 2)
gh run download "$run" --repo dvgyl/noisevault --name ibm-campaign
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:IBM_QUANTUM_TOKEN -in campaign.tar.gz.enc | tar -xz
```
