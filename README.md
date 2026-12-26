<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="NoiseVault" width="100%">
  </picture>
</p>

<div align="center">

**Use one saved calibration in several simulators. See what each simulator changes. Test its predictions against counts.**

[![CI](https://github.com/dvgyl/noisevault/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dvgyl/noisevault/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/dvgyl/noisevault?color=1f1f1f)](https://github.com/dvgyl/noisevault/releases/latest)
[![Qiskit Ecosystem](https://qisk.it/e-c982626e)](https://qisk.it/e)
[![license](https://img.shields.io/badge/license-Apache%202.0-1f1f1f.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11%20to%203.14-1f1f1f.svg)](pyproject.toml)

[Website](https://dvgyl.github.io/noisevault/) · [Install](#install) · [Quickstart](#quickstart) · [25 devices](#what-ships) · [Docs](#documentation) · [Changelog](CHANGELOG.md)

</div>

<br/>

NoiseVault saves the calibration of a quantum device on one date as a portable JSON profile.
One profile builds a noise model in Qiskit, Cirq, PennyLane, or Stim.
Every export reports what it reproduces exactly, what it approximates, and what it leaves out, so you can see what each simulator changes.
Pin the profile fingerprint so anyone can rerun your simulation from the same calibration.
`nv score` and `nv compare` then test the forecasts of a profile against measured device counts.

Try NoiseVault with [uv](https://docs.astral.sh/uv/) and no install.

```bash
uvx --from noisevault nv show ibm_fez
```

<img src="assets/cli-show.svg" alt="Terminal output of nv show ibm_fez. The output shows a 156-qubit Heron r2 device and its native gates, with the median average infidelity and duration of each gate. It also shows the median T1, T2 and readout error, how much older the values are than the calibration time, the data source, the license and the profile fingerprint." width="830">

## Install

Install NoiseVault from PyPI in a virtual environment with Python 3.11 to 3.14.
NoiseVault is tested with Qiskit 2.6 and Qiskit Aer 0.18.

```bash
pip install "noisevault[qiskit]"
```

A `uv venv` environment has no `pip`, so run `uv pip install` instead.

```bash
uv pip install "noisevault[qiskit]"
```

Install the development version directly from GitHub with this command.

```bash
pip install "noisevault[qiskit] @ git+https://github.com/dvgyl/noisevault"
```

Replace `qiskit` with `cirq`, `pennylane`, or `stim` for another framework, or name several as in `noisevault[qiskit,stim]`.
Use `all` for every framework extra.
In a uv project, pass the same quoted argument to `uv add`, and run `nv doctor` to check what is installed.

## Quickstart

Run a 3-qubit GHZ circuit offline under the bundled `ibm_fez` calibration of 2025-02-26.
The `expect` argument pins the fingerprint of that calibration.

```python
from qiskit import QuantumCircuit, transpile

import noisevault as nv

profile = nv.load("ibm_fez@2025-02-26", expect="nv:06404cefa54f")
sim = profile.to_qiskit()

ghz = QuantumCircuit(3)
ghz.h(0)
ghz.cx(0, 1)
ghz.cx(1, 2)
ghz.measure_all()

compiled = transpile(ghz, sim, seed_transpiler=1)
counts = sim.run(compiled, shots=1024, seed_simulator=1).result().get_counts()
print(counts)
# {'111': 510, '011': 8, '101': 6, '100': 4, '001': 1, '110': 6, '010': 2, '000': 487}
print(sim.report.summary())
# NoiseVault 0.6.0 -> qiskit 2.6.3 (qiskit-aer 0.18.4): ibm_fez (nv:06404cefa54f)
# options: unknown_gates='typical', readout=True
# exact: gate noise: channels per exported native and physical locus (Aer QuantumError), ...
# approximated: cz error: the stated error already includes single-qubit gate error ...
# approximated: T2 of qubit 87: clamped to 2*T1 (the stated T2 exceeds 2*T1)
# omitted: idle time outside explicit delays ...
# unknown (no noise applied): preparation (reset) error of qubits 0, 1, 2 and 153 more
# clamped: 82 gates noisier than stated because relaxation alone exceeds the stated error ...
# used: cz took the calibration recorded for the opposite qubit order once
# Calibration-derived models approximate the hardware. They are not a digital twin.
```

These counts come from Qiskit 2.6.3 and Qiskit Aer 0.18.4, and Qiskit 2.5.2 with Aer 0.17.2 gives the same counts.
Exact sampled counts can change with the simulator stack, even with the same seed.
Save `sim.report.to_dict()` next to your results to record every approximation and omission.
Because `sim` carries the device's native gates, coupling map, and errors, `transpile` compiles to native gates and places the circuit by noise.
Pass `scheduling_method="alap"` to `transpile` to add the idle delays that the report lists as omitted.

Call `to_cirq()`, `to_pennylane()`, or `to_stim(circuit)` to build the same calibration in those frameworks.
Each export returns the framework's native object type with `.report` attached, as shown in [Frameworks](docs/frameworks.md).
Compare the reports to see what each simulator changes.

## Already have counts

Score a profile as a forecast of your own counts file, with no fit and no framework extra.

```bash
nv score ibm_fez@2025-02-26 run.counts.json
```

[Counts format](docs/counts-format.md) describes the file.
[Is my noise model any good?](docs/first-score.md) tests a fitted profile on held-out shots and circuits in five steps.
The [offline workshop](docs/workshop.md) teaches the same test in 15 minutes, with two exercises.

## Coming from fake backends

The 18 bundled IBM profiles come from the `qiskit-ibm-runtime` 0.49.0 fake backends.
Replace one line to move code from a fake backend to NoiseVault.

```python
import noisevault as nv

# was: sim = AerSimulator.from_backend(FakeFez())
sim = nv.load("ibm_fez").to_qiskit()
print(sim.profile.short_fingerprint)
# nv:06404cefa54f
```

A profile adds three capabilities that a fake backend lacks.

- **Fixed numbers.** Fake backend data changes across `qiskit-ibm-runtime` releases, as in 0.38.0 when 10 fake backends changed. A profile keeps its numbers, and its fingerprint [pins them](#pin-a-calibration).
- **Asymmetric readout errors.** `from_backend` averages P(1|0) and P(0|1), whereas a profile keeps both. On qubit 0 of bundled `ibm_fez`, those errors are 0.005 and 0.018.
- **Any date and any framework.** `nv pull` fetches other calibration dates, and the same profile exports to Qiskit, Cirq, PennyLane, and Stim.

Use `nv.from_qiskit_backend(backend)` with the `ibm` extra for a fake backend that is not bundled.
When hardware results disagree with simulation, [My device result differs from my simulation](docs/why-different.md) measures the gap on your circuit.

## Pin a calibration

`nv pull` fetches live or historical calibrations from IBM's public endpoint or IonQ without an account.
It saves them in `~/.noisevault/profiles`, and `--at` fetches the calibration in effect at that time.

```bash
nv pull ibm_fez --at 2025-06-01   # saves ibm_fez@2025-05-31T22:01:04Z
nv cite ibm_fez@2025-05-31        # cite the calibration by the date that nv pull printed
nv diff ibm_fez@2025-02-26 ibm_fez@2025-05-31
```

`nv diff` compares device medians, lists the qubits and pairs that changed most, and flags disabled gates and topology changes.
For many dates at once, run `nv history ibm_fez --from 2026-11-01 --to 2026-11-30 -o fez.csv`, documented in [History](docs/history.md).

A bare id like `ibm_fez` loads the newest calibration on disk.
Add a date such as `ibm_fez@2025-02-26` to load a specific calibration, and pass `expect` to pin its SHA-256 physics fingerprint.

```python
import noisevault as nv

fez = nv.load("ibm_fez@2025-02-26", expect="nv:06404cefa54f")
print(fez)
# <Profile ibm_fez@2025-02-26 superconducting 156q nv:06404cefa54f>
```

Any change to the calibration numbers raises `FingerprintMismatch`.
See [Pin and cite a calibration for a paper](docs/recipes.md#pin-and-cite-a-calibration-for-a-paper) for the full citation workflow.

## What ships

Twenty-five openly licensed profiles ship inside the package and load offline with `nv.load(id)`.
Run `nv list` to inspect them, and read [NOTICE](NOTICE) for source files and licenses.

| Vendor | Technology | Devices | Calibrated | Source and license |
| --- | --- | --- | --- | --- |
| IBM (18) | superconducting | `ibm_aachen`, `ibm_berlin`, `ibm_boston`, `ibm_brisbane`, `ibm_brussels`, `ibm_cusco`, `ibm_fez`, `ibm_kawasaki`, `ibm_kingston`, `ibm_kyiv`, `ibm_manila`, `ibm_marrakesh`, `ibm_miami`, `ibm_pittsburgh`, `ibm_quebec`, `ibm_sherbrooke`, `ibm_strasbourg`, `ibm_torino` | 2024-05-27 to 2026-04-17 | [qiskit-ibm-runtime](https://github.com/Qiskit/qiskit-ibm-runtime) fake backends, Apache-2.0 |
| Quantinuum (5) | trapped ion | `quantinuum_h1-1`, `quantinuum_h1-2`, `quantinuum_h2-1`, `quantinuum_h2-2`, `quantinuum_reimei` | 2023-08-21 to 2025-08-28 | [hardware-specifications](https://github.com/Quantinuum/quantinuum-hardware-specifications) repository, Apache-2.0 |
| Google (2) | superconducting | `google_rainbow`, `google_weber` | 2021-11-03 to 2021-11-16 | [cirq-google](https://github.com/quantumlib/Cirq/tree/main/cirq-google) calibrations, Apache-2.0 |

You can load additional devices and dates in three ways.

- Pull from an IBM Quantum account with `nv pull --source ibm-account` using the `ibm` extra.
- Import a Qiskit backend, IBM CSV, Amazon Braket properties, IQM metrics, Rigetti ISA, or cirq-google calibration. You can also import the Hugging Face IBM archive.
- Build a hypothetical device with `nv.Profile.uniform(...)`, as in [Describe a hypothetical device](docs/recipes.md#describe-a-hypothetical-device).

[Data sources](docs/data-sources.md) lists each importer, its fields, and its license terms.

## Check a conversion

`nv check` runs small circuits through every installed export and compares them with NoiseVault's density-matrix reference.

```text
$ nv check ibm_fez
ibm_fez@2025-02-26T20:16:25Z nv:06404cefa54f on qubits 136-143-142-141
5 circuits: ghz_chain, chain_mirror, mirror, single_qubit, readout
framework  result  deviation  tolerance  circuits  method
qiskit     pass      3.6e-03    8.8e-03  5 of 5    exact + 20000 shots
cirq       pass      1.6e-15    1.0e-09  5 of 5    exact
pennylane  pass      1.6e-15    1.0e-09  5 of 5    exact
stim       pass      5.8e-04    1.3e-03  5 of 5    20000 shots, 5 sigma
```

A pass means each export implements the same noise model as the NoiseVault reference on these circuits.
A pass does not measure how well the model matches the hardware.
Calibration-derived models approximate the hardware.
They are not a digital twin, and [Limitations](docs/limitations.md) lists what no export models.

Run the check across all four frameworks with uv and no install.

```bash
uvx --from "noisevault[qiskit,cirq,pennylane,stim]" nv check ibm_fez
```

## Compare with hardware

`nv compare` measures how far a profile is from hardware counts by fitting gate and readout error factors.
On deep-suite runs, it fits only on training circuits and scores held-out circuits on the fixed forecast.
Prior work such as the Make Some Noise study (`arXiv:2506.03636`) compared calibration models against hardware on one stack.
NoiseVault pairs pinned multi-framework profiles with omission reports, evidence classes, and held-out hardware checks.

The [realism table](docs/realism/table.md) lists 8 early hardware runs on 3 IBM devices from 2026-11-09 to 2026-11-12.
These rows are descriptive, because the runs have no recorded held-out score.
The table tracks Count 1, the vendors with a hardware score, and Count 2, the vendors with an interval-qualified weekly row.
Count 1 is 1 vendor and Count 2 is 0 vendors.
A weekly row enters Count 1 or Count 2 only when a hardware run meets the rules in [study/PLAN.md](study/PLAN.md).
On 2026-11-12 on `ibm_fez`, the fitted gate factors were x0.94 and x1.04, yet both fits gave p below 0.01.
A factor near 1 therefore does not prove that a calibration is accurate.
Read [Limitations](docs/limitations.md#comparison-with-hardware) for cases a calibration model cannot forecast.

Try `nv compare` offline on the bundled Kingston profile and example counts.
A simulation with gate errors x1.8 and readout errors x1.3 made these counts.

```bash
curl -O https://raw.githubusercontent.com/dvgyl/noisevault/main/examples/kingston-simulated.counts.json
```

```text
$ nv compare ibm_kingston@2026-04-15 kingston-simulated.counts.json
ibm_kingston@2026-04-15 nv:609c845ed934 on qubits 148-149-150-151
counts kingston-simulated.counts.json, simulated, sha256:b1b70f902611
run 2026-04-16 09:30Z, 26 h after calibration

circuit       shots  profile TVD  fitted TVD  noise TVD 95%
ghz_chain      4000       0.0217      0.0215         0.0321
mirror         4000       0.0237      0.0050         0.0070
single_qubit   4000       0.0067      0.0011         0.0041
readout        4000       0.0096      0.0036         0.0048

gate errors     x2.16 (95% interval 1.74 to 2.58)
readout errors  x1.34 (95% interval 1.16 to 1.54)
fit             within shot noise on every circuit (p = 0.7)
evidence        simulated
split           no held-out split

Factors multiply the profile's error rates, so x2 means about twice the errors.
On these qubits, the factors absorb crosstalk, leakage, coherent error and idle
error beyond T1 and T2. The profile from -o applies the factors to every qubit.
```

Both intervals cover the true simulation factors.
`nv compare` needs no framework extra, and `-o fitted.json` saves a profile that every export applies.
Score a fitted profile only on shots or circuits that the fit did not see, as [Is my noise model any good?](docs/first-score.md) shows.

To measure an IBM device yourself, put your IBM Quantum API key in `IBM_QUANTUM_TOKEN` and run the script with uv.

```bash
uv run https://raw.githubusercontent.com/dvgyl/noisevault/main/scripts/run_on_ibm.py ibm_kingston -o kingston.counts.json
```

The IBM script shows the estimated QPU time and asks before submitting.
For IQM, Rigetti, AQT, and IonQ on Amazon Braket, `scripts/run_on_braket.py` writes a preview manifest and submits only with `--confirm-cost USD HASH12`.
See [Measure a profile against hardware](docs/recipes.md#measure-a-profile-against-hardware) and [Counts format](docs/counts-format.md).

## Documentation

| Page | What it covers |
| --- | --- |
| [Find your question](docs/questions.md) | Common tasks and Qiskit 2.x migration examples |
| [Is my noise model any good?](docs/first-score.md) | Held-out tests of a profile and of a fitted profile |
| [Offline workshop](docs/workshop.md) | A 15-minute workshop with two exercises, a shot split and a circuit split |
| [Frameworks](docs/frameworks.md) | Qiskit, Cirq, PennyLane, and Stim exports and reports |
| [Recipes](docs/recipes.md) | Pinning, drift, Mitiq, Stim QEC, custom devices, PennyLane, and hardware runs |
| [History](docs/history.md) | Device calibration values over a date range as one table |
| [Qubit choice](docs/qubit-choice.md) | Choosing qubit chains, spotting unusable qubits, and using multi-day medians |
| [Mitiq tutorial](docs/tutorials/mitiq.md) | ZNE and PEC on IBM Fez noise using profile error channels |
| [Data sources](docs/data-sources.md) | Bundled, pulled, and imported sources with field mappings and licenses |
| [Profile format](docs/profile-format.md) | Standalone Profile 1.x specification, vendor cross-reference, and validated examples |
| [Counts format](docs/counts-format.md) | Hardware run counts format, safety rules, and evidence provenance |
| [Scoring](docs/scoring.md) | Proper scoring rules, paired tests, held-out splits, and probe reports |
| [Wide circuits and detection events](docs/wide-and-detectors.md) | Scoring wide Clifford circuits and error-correction detector events with Stim |
| [For scripts and automation](docs/for-scripts.md) | Command contracts, exit codes, and JSON output keys |
| [Conventions](docs/conventions.md) | Error metrics, channel construction, readout matrices, and qubit order |
| [Limitations](docs/limitations.md) | Omissions, export approximations, hardware limits, and factor fitting |
| [JSON Schema](docs/schema/profile-1.0.json) | Machine-readable schema of format 1.0, also printed by `nv schema` |
| [Examples](examples) | Runnable Python scripts from quickstart to QEC memory experiments |

## Contributing

Bug reports, new data sources, and fixes are welcome.
Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, test commands, and source guidelines.

## Citing

Cite NoiseVault using [CITATION.cff](CITATION.cff) or **Cite this repository** on GitHub, and include every profile fingerprint.
Run `nv cite REF` or `nv cite REF --bibtex` to print the full citation and fingerprint.

## License

Apache License 2.0, see [LICENSE](LICENSE).
Bundled calibration data keeps its upstream license and attribution in [NOTICE](NOTICE).

## Acknowledgements

Bundled calibrations come from [qiskit-ibm-runtime](https://github.com/Qiskit/qiskit-ibm-runtime), [cirq-google](https://github.com/quantumlib/Cirq), and Quantinuum's [hardware-specifications](https://github.com/Quantinuum/quantinuum-hardware-specifications) repository.
NoiseVault integrates with [Qiskit](https://github.com/Qiskit/qiskit), [Qiskit Aer](https://github.com/Qiskit/qiskit-aer), [Cirq](https://github.com/quantumlib/Cirq), [PennyLane](https://github.com/PennyLaneAI/pennylane), [Stim](https://github.com/quantumlib/Stim), and [PyMatching](https://github.com/oscarhiggott/PyMatching).
