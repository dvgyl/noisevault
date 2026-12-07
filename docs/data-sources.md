# Data sources

NoiseVault loads calibrations in three ways.

- **Bundled.** Twenty-five openly licensed profiles ship inside the package and load offline with `nv.load`.
- **Pulled.** `nv pull` fetches live or historical calibrations from IBM or IonQ into `~/.noisevault/profiles`. Set `NOISEVAULT_HOME` to move that folder.
- **Imported.** Importers read Qiskit backends, IBM CSV files, Braket properties, IQM metrics, Rigetti ISAs, and cirq-google calibrations. An importer also reads the Hugging Face IBM archive.

`nv list` groups offline profiles by technology and sorts each id with its newest calibration first, marking vault files with `*`.
`nv list --json` sorts by id with the oldest calibration first.
When several calibrations share one date, `nv list` shows UTC times and `id@YYYY-MM-DDTHH:MM:SSZ` selects one explicitly.

## Licensing policy

NoiseVault bundles only data with an open license that permits redistribution, recorded in `provenance.redistributable` (`"yes"`, `"no"`, or `"unknown"`).
The catalog build refuses any profile that is not `"yes"`.
Pulled and imported profiles from IBM, IonQ, Braket, IQM Resonance, Rigetti QCS, and the IBM archive stay local under `"no"` or `"unknown"`.
Run `nv show REF` to check a profile's license before sharing the file.
You can always share a fingerprint from `nv cite REF`, and [NOTICE](../NOTICE) lists every bundled source and license.

## Bundled profiles

Bundled profiles total 0.24 MB and hold one historical calibration each.

| Source | Profiles | License | Dates | Stored data |
| --- | --- | --- | --- | --- |
| `qiskit-ibm-runtime` 0.49.0 fake backends | 18 IBM devices (Eagle, Heron, Nighthawk, Falcon) | Apache-2.0 | 2024-05-27 to 2026-04-17 | Per-qubit T1, T2, and asymmetric readout, plus per-gate errors and durations |
| Quantinuum `hardware-specifications`, pinned commit | `quantinuum_h1-1`, `h1-2`, `h2-1`, `h2-2`, `reimei` | Apache-2.0 | 2023-08-21 to 2025-08-28 | Device-wide gate average infidelities, readout error, and `leakage` effects (no T1 or T2) |
| `cirq-google` 1.6.1 | `google_rainbow`, `google_weber` | Apache-2.0 | 2021-11-03 to 2021-11-16 | Per-qubit T1, T2, readout, gate errors and durations, plus fSim `coherent_overrotation` effects |

## Pulled sources

Run `nv pull DEVICE [--at TIME] [--source NAME] [-o FILE]` to fetch a calibration.
Pass `--job JOB_ID` instead of `--at` to pull the calibration in effect when an IBM Quantum job started.
Downloads cap at 64 MiB and follow redirects only over HTTPS on the same host.

```bash
nv pull ibm_fez
nv pull ibm_fez --at 2026-06-01
nv pull ionq_forte-1
nv list
```

### IBM public endpoint (`--source ibm`, default for `ibm_...`)

This source reads `https://quantum.cloud.ibm.com/api/v1/public/backends/<name>/properties` with no account and supports `--at`.
In a 2026-11-12 check, calibrations appeared 5 to 15 minutes after their `last_update_date`.
Profiles are marked `redistributable: "unknown"`.
Because IBM does not document this endpoint, it may change without notice, in which case use `--source ibm-account`.

IBM assigns each individual metric its own `date`, which can be hours or days older than `last_update_date`.
Every IBM importer summarizes oldest, median, and newest dates for readout, T1, T2, 1Q errors, and 2Q errors under `provenance.extra["value_times"]`.
`Profile.value_ages()` reports these ages in hours, `nv show` prints the medians, and `provenance.notes` flags any kind older than 24 hours.

### IBM account (`--source ibm-account`)

This source requires `noisevault[ibm]` and calls `backend.properties(datetime=...)` using your saved `QiskitRuntimeService` account or `IBM_QUANTUM_TOKEN` (plus `IBM_QUANTUM_INSTANCE` if needed).
It records the same fields and `value_times` summary as the public endpoint under `redistributable: "unknown"`.

### IonQ characterizations (`--source ionq`, default for `ionq...`)

This source reads IonQ API v0.4 (`https://api.ionq.co/v0.4/backends/<backend>/characterizations`) with no account and supports `--at`.
Profiles carry IonQ EULA terms (`redistributable: "no"`) and device-wide medians for 1Q, 2Q, and SPAM fidelity.
They also store T1, T2, gate and readout durations, and `timing.reset` when present.
The importer also accepts Unix epoch numbers in `date` (converted to UTC ISO 8601) when importing saved JSON characterizations.
Because IonQ does not name its fidelity definition, the importer reads each fidelity as average gate fidelity and records that reading in `assumption`.

## Imported sources

| Importer | Input | Account | History | License |
| --- | --- | --- | --- | --- |
| `nv.from_qiskit_backend(backend)` | Any Qiskit `BackendV2` | Account backends only | Current `Target` only | Apache-2.0 for bundled fake backends, else `unknown` |
| `nv.from_ibm_csv(path, device=..., calibrated_at=...)` | IBM Quantum platform CSV (2023 to 2026 formats) | To download CSV | One file per date | `unknown` |
| `nv.from_braket(path_or_dict, device=...)` | Saved `AwsDevice(arn).properties.json()` or `standardized` v1, v2, or v3 | AWS, to save file | One file per capture | AWS Customer Agreement, `no` |
| `nv.from_iqm(metrics, architecture=..., device=...)` | Saved `iqm-client` quality metric set and optional dynamic architecture | IQM Resonance | One set per capture | IQM terms, `unknown` |
| `nv.from_rigetti(path_or_dict, device=...)` | Saved `qcs-sdk-python` instruction set architecture (ISA) | Rigetti QCS | One ISA per capture | Rigetti QCS terms, `no` |
| `nv.from_calibration_archive(path, device, at=...)` | Local copy of Hugging Face `phanerozoic/qiskit-calibration-drift` (`noisevault[hf]`) | None | Yes, per property | `unknown` (CC-BY-4.0 dataset, IBM numbers) |
| `nv.from_cirq_google(processor_id)` | Built-in `cirq-google` calibration (`rainbow`, `weber`, `willow_pink`) | None | One snapshot per device | Apache-2.0 |
| `noisevault.sources.quantinuum.from_repository(machine, date)` | Any of the 15 datasets at the pinned Quantinuum commit | None | Yes, by dataset date | Apache-2.0 |

```python
from qiskit_ibm_runtime.fake_provider import FakeTorino

import noisevault as nv

torino = nv.from_qiskit_backend(FakeTorino())
print(torino.id, torino.short_fingerprint, torino.provenance.license)
```

Imported profiles stay in memory until you call `profile.save(path)`.
`willow_pink` stays unbundled because `cirq-google` labels its two-qubit values per cycle while their magnitudes match Google's per-gate CZ errors.
The importer therefore reads them per gate and records an `assumption`.
Fake backends such as `FakeNighthawk` and `FakeFractionalBackend` are vendor models rather than calibrations.
NoiseVault marks them `data_kind: "vendor_model"` and leaves them out of the bundle.

### IBM calibration archive on Hugging Face

The dataset [phanerozoic/qiskit-calibration-drift](https://huggingface.co/datasets/phanerozoic/qiskit-calibration-drift) polls IBM backend properties every 30 minutes for `ibm_fez`, `ibm_kingston`, `ibm_marrakesh`, and `ibm_torino` (retired April 2026).
NoiseVault reads a local parquet copy and never downloads it automatically.

```bash
pip install "noisevault[hf]" huggingface_hub
hf download phanerozoic/qiskit-calibration-drift --repo-type dataset --include "data/*"
```

Avoid `git clone` without Git LFS, because the importer rejects LFS pointer files.

<!-- not-run: needs the 66 MB file that hf download writes -->
```python
import noisevault as nv

path = "<snapshot folder>/data/train-00000-of-00001.parquet"
for device, span in nv.calibration_archive_devices(path).items():
    print(device, span.first, span.last)
fez = nv.from_calibration_archive(path, "ibm_fez", at="2026-06-01")
```

`calibration_archive_devices` returns the earliest usable `first` time and newest `last` time per device.
`from_calibration_archive` picks each property's newest record at or before `at` and ignores the non-commercial sunspot column `SN`.
The importer converts pre-May-2026 T1 and T2 rows stored in seconds, including rows mislabelled `us` below `0.01`.
It disables qubits with readout error `1` and gates with error `1`, and notes any property more than 7 days older than `at`.

### Amazon Braket importer rules

`nv.from_braket` reads standardized gate-model properties (v1, v2, and v3) and optional provider properties across IQM, Rigetti, IonQ, and AQT.
For the full cross-vendor field table and vendor architecture table, see [Profile format](profile-format.md#vendor-field-cross-reference-and-ucc-mapping).

- **Time units and RB keys.** Uppercase and lowercase time units (`S`, `ms`, `us`, `ns`) normalize to microseconds, and `SIMULTANEOUS_INTERLEAVED_RANDOMIZED_BENCHMARKING` maps to `method: "irb"` and `measured: "simultaneous"`.
- **Directional readout.** When `READOUT_ERROR_0_TO_1` and `READOUT_ERROR_1_TO_0` are both present, the importer reads them directly as `p1_given_0` and `p0_given_1` error probabilities rather than subtracting from 1. Otherwise it uses `1 - READOUT`.
- **Benchmark filtering and sentinels.** Non-gate `Two_Qubit_Clifford` reference entries are skipped so native `cz` calibrations stay typical. On Rigetti devices, placeholder pairs `(fidelity 0.5, standardError 1.0)` become `disabled: true`.
- **Sparse v3 overrides.** On all-to-all v3 devices such as AQT IBEX-Q1 where `oneQubitProperties` holds sparse 0-based overrides, unnamed qubits remain active with device-wide defaults. One-based numbering still disables index `0`.
- **Vendor-specific extras.** On IonQ v3 properties, `provider.fidelity.1Q.mean` supplies a fallback 1Q error when `singleQubitFidelity` is absent, and `activeResetDuration` populates `gates["reset"]["duration_ns"]`. On IQM Braket properties, `provider.properties.one_qubit[q]["T2_echo"]` takes precedence over standardized Ramsey `T2` with `t2_kind: "echo"`.

### IQM Resonance and Rigetti QCS field mapping

#### IQM Resonance

`nv.from_iqm` reads a saved `IQMClient.get_quality_metric_set()` JSON document and an optional `IQMClient.get_dynamic_quantum_architecture()` (DQA) document.
Each observation uses a dotted `dut_field` with `__` joining locus qubits and optional suffixes after a colon.

| `dut_field` | Unit | Profile field | Qualifiers |
| --- | --- | --- | --- |
| `characterization.model.QB<n>.t1_time` | `s` | `qubits[].t1_us` | |
| `characterization.model.QB<n>.t2_echo_time` | `s` | `qubits[].t2_us` | `t2_kind: "echo"` |
| `characterization.model.QB<n>.t2_time` | `s` | `qubits[].t2_us` (fallback without echo) | `t2_kind: "ramsey"` |
| `metrics.ssro.<measure>.<impl>.QB<n>.error_0_to_1` | `""` | `qubits[].readout.p1_given_0` | |
| `metrics.ssro.<measure>.<impl>.QB<n>.error_1_to_0` | `""` | `qubits[].readout.p0_given_1` | |
| `metrics.ssro.<measure>.<impl>.QB<n>.fidelity` | `""` | `qubits[].readout.error = 1 - fidelity` (fallback) | |
| `metrics.rb.prx.<impl>.QB<n>.fidelity` | `""` | `calibrations[]` of `r`, `avg_infidelity = 1 - fidelity` | `method: "rb"`, `assumption` |
| `metrics.irb.cz.<impl>.QB<a>__QB<b>.fidelity` | `""` | `calibrations[]` of `cz`, `avg_infidelity = 1 - fidelity` | `method: "irb"`, `assumption` |
| `gates.<gate>.<impl>.<locus>.duration` | `s` | `duration_ns` of gate or readout | |
| `uncertainty` on `prx` or `cz` | `""` | `stderr` of that gate record | `assumption` |

`QB<n>` maps to qubit `n - 1`, `prx` maps to `r`, and `rz` is `virtual: true`.
With a DQA, the importer uses each locus's active implementation and disables missing qubits or pairs.
Without a DQA, it selects the alphabetically first implementation and records that choice in `provenance.notes`.
Invalid observations (`invalid: true`), fidelities of `1` or `<= 0`, and non-positive T1 or T2 values are skipped or noted.
The importer also skips Clifford benchmarks, `qndness`, `ghz_state`, `move`, and resonator loci, and marks gate fidelities `<= 1 / (d + 1)` as `disabled: true`.
When two observations differ only in their suffix, the importer keeps the first one and notes the others.

#### Rigetti QCS

`nv.from_rigetti` reads an ISA JSON saved with `qcs_sdk.qpu.isa.get_instruction_set_architecture(id).json()`.
Fidelities lie in `[0, 1]` and times are in seconds.

| Operation | Characteristic | Profile field | Qualifiers |
| --- | --- | --- | --- |
| `MEASURE` instruction | `fRO` | `qubits[].readout.error = 1 - fRO` (symmetric) | |
| `randomized_benchmark_1q` | `fRB` | `calibrations[]` of `rx`, `avg_infidelity = 1 - fRB` | `method: "rb"`, `measured: "isolated"`, `assumption` |
| `randomized_benchmark_simultaneous_1q` | `fRB` | Fallback `rx` error without isolated value | `method: "srb"`, `measured: "simultaneous"`, `assumption` |
| `CZ` or `ISWAP` instruction | `fCZ`, `fISWAP` | `calibrations[]` of `cz` or `iswap` | `method: "vendor"`, `assumption` |
| `FreeInversionRecovery` and `FreeInductionDecay` | `T1`, `T2` | `qubits[].t1_us`, `qubits[].t2_us` (`ramsey`) | |
| `fRB`, `fCZ`, `fISWAP` | `error` | `stderr` of that record | |
| `RZ` instruction | none | `rz` (`virtual: true`), disabled on live nodes without an `RZ` site | |

`node_id` maps directly to qubit index, leaving gaps disabled.
Nodes lacking `RX`, `RZ`, `MEASURE`, or `_` sites, edges lacking a gate site, dead-site sentinels `(value 0.5, error 1.0)`, and gate fidelities `<= 1 / (d + 1)` become `disabled: true`.
Fidelities of `1` or `<= 0`, T1 or T2 outside `(0, 1)` seconds, and Unix-epoch placeholder timestamps are ignored.
Non-epoch observation timestamps summarize into `provenance.extra["value_times"]` with a note if median age exceeds 24 hours.
`RESET` (`fAR`), `XY`, `CPHASE`, and `I` are skipped with provenance notes.

### Real-payload test status

`tests/test_real_payloads.py` verifies real vendor payloads against independently derived expected values.

- **Rigetti QCS.** Three Apache-2.0 ISA fixtures (`Aspen-8`, `Aspen-9`, and `Aspen-M-3` from `rigetti/qcs-sdk-rust`) run offline in CI.
- **Amazon Braket.** SHA-256-pinned Zenodo `23340620` IQM Garnet and Emerald property fragments (CC BY 4.0) validate directional readout, uppercase units, simultaneous IRB, and `Two_Qubit_Clifford` filtering.
- **IonQ direct.** SHA-256-pinned Zenodo `21775462` Forte Enterprise characterization JSON (CC BY 4.0) validates epoch date parsing and reset duration import.
- **IQM Resonance direct.** Currently tracked as pending until a real Resonance capture is verified, while SDK-derived unit tests cover the full mapping above.

## How vendor numbers are interpreted

- **IBM.** Gate errors are RB average infidelities, broken gates (`gate_error >= d / (d + 1)`) and non-operational elements become `disabled: true`, `rz` is virtual, and two-qubit errors carry `includes: ["1q_dressing"]`. Percentages in `BackendProperties` divide by 100.
- **Quantinuum.** Importer reproduces `qtm_spec` pooled RB analysis with leakage included in the gate error and recorded as `leakage` effects, ignoring emulator parameters `p1` and `p2`.
- **Google.** Single-qubit RB Pauli errors store as `process_infidelity`, and coherent fSim angles store as `coherent_overrotation` effects. Two-qubit per-cycle XEB errors have single-qubit error subtracted per Google's convention.
- **IonQ.** Published medians carry `statistic: "median"` and an `assumption` stating average gate fidelity, with SPAM mapped to symmetric readout error and preparation left unknown.

## Add a source

Add one module in `src/noisevault/sources/<name>.py` following these steps.

1. Convert vendor data into a profile dict and validate it through `Origin(name, hint).profile(data)` from `noisevault.sources`, raising `origin.refuse(problem)` on unreadable payloads. Import optional SDKs inside functions so core installs keep working.
2. Populate `provenance` completely, setting `redistributable: "yes"` only when the upstream license allows redistribution.
3. Make every metric, unit, qualifier, sentinel, and `assumption` explicit rather than guessing silently.
4. Expose `bundled_profiles() -> list[Profile]` returning `[]` unless openly licensed.
5. For live sources, expose `pull(device, *, at=None) -> Profile` and register it in `_PULL_SOURCES` in `src/noisevault/catalog.py`. Read replies with `read_reply` and raise `SourceUnavailable` with `hint=` on failures.
6. For bundled sources, register the module in `scripts/build_catalog.py`, rebuild the bundle and `NOTICE`, and add offline fixture tests in `tests/test_sources_<name>.py`.

See [CONTRIBUTING.md](../CONTRIBUTING.md) for development and test commands.
