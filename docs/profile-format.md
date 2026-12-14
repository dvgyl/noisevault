# Profile format 1.x

A profile is a single JSON file that records the calibrated noise of one quantum device at one point in time.
It stores gate errors and durations, coherence times, readout and preparation errors, qubit topology, and provenance metadata.
NoiseVault loads any profile with `nv.load(path_or_ref)` and validates it with `nv validate FILE`.

Profile 1.x is additive-only.
Future 1.x revisions will never remove a field or change the meaning of an existing field, and every new field will be optional.
The machine-readable JSON Schema lives at [`schema/profile-1.0.json`](schema/profile-1.0.json) and prints via `nv schema`.
The schema describes canonical field structure and units, while `nv validate` also enforces cross-field rules such as one metric per gate and in-range qubit indices.
Files may be gzip-compressed (`.json.gz`) up to 64 MiB after decompression.

## Top-level fields

| Field | Required | Content |
| --- | --- | --- |
| `noisevault` | yes | Format version string, currently `"1.0"`. |
| `device` | yes | Device name, vendor, technology, qubit count, optional processor family, and calibration time. |
| `connectivity` | yes | `"all_to_all"`, or an object with coupling `edges` and boolean `directed`. |
| `gates` | yes | Device-wide native gate definitions keyed by canonical gate name. |
| `readout` | no | Device-wide default readout error and optional duration. |
| `prep` | no | Device-wide default preparation error on explicit resets. |
| `idle` | no | Device-wide default `t1_us`, `t2_us`, `t2_kind`, and `dephasing_rate_per_s`. |
| `qubits` | no | Per-qubit records overriding `readout`, `prep`, and `idle`, plus optional `label`, `coords`, and `disabled`. |
| `calibrations` | no | Per-gate records overriding `gates` on specific qubits or pairs. |
| `effects` | no | Physics outside the gate-and-readout model, such as leakage, atom loss, and erasure. |
| `unmodeled_error` | no | Factors scaling calibrated gate and readout error rates to match hardware counts. |
| `benchmarks` | no | Free-form benchmark JSON included in the physics fingerprint, ignored by exports. |
| `provenance` | no | Source, license, attribution, retrieval time, source hash, notes, and `extra`. |
| `extensions` | no | Free-form vendor JSON excluded from the physics fingerprint. |

Unknown keys are rejected everywhere except inside `benchmarks`, `extensions`, and `provenance.extra`.
Those three objects accept pure JSON nested at most 64 levels deep, with level 1 being the field itself.
Types are strict, so strings, floats for integers, integer booleans, duplicate JSON keys, and numeric timestamps raise errors.
All time fields (`calibrated_at`, `retrieved_at`, `run_at`) require an ISO 8601 timestamp with a timezone and normalize to UTC.

## Missing-field behavior

NoiseVault never turns a missing calibration value into a silent zero.
Every export reports unknown or omitted inputs in `.report`.

| Missing field | Importer and validation behavior | Export behavior |
| --- | --- | --- |
| `t1_us` | Allowed as absent, non-positive values dropped with a provenance note | No amplitude damping, pure dephasing applies if `t2_us` is present |
| `t2_us` | Allowed as absent, values above `2 * t1_us` are valid in the file | Defaults to `2 * t1_us` (no extra pure dephasing), values above `2 * t1_us` clamp with a report entry |
| `duration_ns` | Optional on gates and readout | No thermal relaxation during that gate, zero-duration scheduling |
| Gate error metric | Native gate stays `uncalibrated` on that locus | Falls back to typical native error with warning (`unknown_gates="typical"`) or raises `MissingCalibrationError` (`"error"`) |
| `readout` | Remains unknown rather than zero | No measurement error applied, qubit listed under `unknown` in report |
| `prep` | Remains unknown rather than zero | No reset error applied, qubit listed under `unknown` in report |
| `connectivity` edges | Required top-level field, missing pair blocks two-qubit lookup | Pair unavailable on that device unless `"all_to_all"` is set |
| `calibrated_at` | Optional on `device` | Profile is undated, `calibration_age` returns `None` |

## Device, ids, and connectivity

| `device` field | Content |
| --- | --- |
| `name` | Device name such as `ibm_fez` or `H1-1`, with no `@`, `/`, `\`, or outer whitespace. |
| `vendor` | Optional vendor name such as `ibm`, `quantinuum`, or `google`. |
| `technology` | One of `superconducting`, `trapped_ion`, `neutral_atom`, `spin`, `photonic`, or `other`. |
| `num_qubits` | Positive integer qubit count. Indices run from `0` to `num_qubits - 1`. |
| `processor` | Optional processor family such as `Heron r2`. |
| `calibrated_at` | Optional ISO 8601 timestamp with timezone, stored in UTC. |

The profile id is `name` when `name` already begins with `vendor_`, otherwise `vendor_name`, lowercased with spaces turned into `-`.
Ids allow only `a-z`, `0-9`, `_`, `.`, and `-`, and cannot end in `.json` or `.gz`.
Load profiles with `path/to/file.json`, a bare id like `ibm_fez` for the newest copy on disk, `ibm_fez@2025-02-26`, or `ibm_fez@2025-02-26T20:16:25Z`.
Ambiguous refs raise `AmbiguousRef` listing every match.

Connectivity is either `"all_to_all"` or an edge object such as `{"edges": [[0, 1], [1, 2]], "directed": false}`.
Undirected edges allow both operand orders and canonicalize to sorted `[low, high]` pairs.
Directed edges (`"directed": true`) permit only the listed order.
Self-loops, duplicate edges, and out-of-range indices fail validation.

## Gates

Use canonical registry names in `gates` so every framework export recognizes each native operation.

- Single-qubit unitaries `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`, `rx`, `ry`, `rz`, `p`, `u1`, `u`, and `r`.
- Two-qubit unitaries `cx`, `cy`, `cz`, `ecr`, `swap`, `cxswap`, `swapcx`, `czswap`, `iswap`, `sqrt_iswap`, `rzz`, `rxx`, `ryy`, `zz`, and `ms`.
- Three-qubit unitaries `cswap` and `ccx`.
- Non-unitaries `measure`, `reset`, and `delay`.

Here `zz` is `exp(-i pi/4 ZZ)`, `ms` is IonQ's two-phase Molmer-Sorensen gate, and `r(theta, phi)` is an XY-plane rotation.
The profile gate `zz` has this one fixed angle, as in the bundled Quantinuum profiles.
IonQ and Amazon Braket use the name `zz` for a ZZ rotation with any angle, so their importers store that gate as `rzz`.
`cxswap`, `swapcx`, and `czswap` match Stim's composite gates.
Custom gate names such as `sycamore` are allowed if their definition specifies `qubits` for arity.
Qiskit omits unknown custom gates with a report note, while other exports apply them only when a circuit matches that name.

Gate definitions in `gates` and per-locus records in `calibrations` share these fields.

| Field | Content |
| --- | --- |
| `avg_infidelity` | Average gate infidelity `1 - F_avg`, at most `d / (d + 1)` where `d = 2^n`. |
| `process_infidelity` | Process infidelity `1 - F_pro`, at most `1`. |
| `depolarizing_param` | Depolarizing parameter `lambda` of Qiskit `depolarizing_error`, at most `d^2 / (d^2 - 1)`. |
| `pauli` | Non-negative Pauli error probabilities summing to at most `1`, length 3 for 1Q and length 15 for 2Q in Stim order `IX..ZZ`. |
| `duration_ns` | Non-negative gate duration in nanoseconds. |
| `virtual` | `true` for a software frame change with no error and no positive duration. |
| `disabled` | `true` when the gate cannot be used on that locus. |
| `method` | Measurement method (`rb`, `irb`, `srb`, `xeb`, `gst`, `layer`, `model`, or `vendor`). |
| `measured` | `isolated` or `simultaneous`. |
| `statistic` | `individual`, `median`, or `mean`. |
| `scope` | `gate` or `cycle`. `nv validate` warns on `cycle` records. |
| `includes` | Extra error sources included in the number (`1q_dressing`, `leakage`, or `spam`). |
| `stderr` | Standard error of the reported metric. |
| `assumption` | Plain-language note explaining how an importer interpreted a vendor value. |

A spec holds at most one metric key (`avg_infidelity`, `process_infidelity`, `depolarizing_param`, or `pauli`).
Each number is the total error of the gate, so exports add thermal relaxation over `duration_ns` and solve for residual depolarizing noise.
A `pauli` spec gives the complete channel with no added relaxation.
Qualifiers (`scope: cycle`, `includes`, `median` or `mean`, and `assumption`) do not alter the channel but appear under `approximated` in `.report`.
See [Conventions](conventions.md) for metric conversions and channel construction.

### Lookup, merging, and gate states

A `calibrations` record overrides its `gates` definition field by field and replaces the metric key as a whole.
Duplicate `(gate, qubits)` records, unknown gate names, wrong arities, repeated qubits, and out-of-range indices fail validation.
Symmetric defaults follow the registry, where `cz`, `rzz`, `rxx`, `ryy`, `zz`, `ms`, `iswap`, `swap`, `czswap`, and `sqrt_iswap` are symmetric.
Directed gates such as `cx`, `cy`, `ecr`, and custom names are non-symmetric.
A gate definition can override `symmetric`.

Lookup of gate `G` on `(a, b)` checks a record on `(a, b)` first, then a record on `(b, a)` if `G` is symmetric (swapping `pauli` labels).
When no record matches, lookup falls back to `gates` if connectivity permits `(a, b)`.
Every lookup resolves to `ideal` (`virtual: true`, plus Z-family gates when `rz` is virtual), `calibrated`, `uncalibrated`, or `disabled` (which raises `DisabledGateError`).

### Error limits of a gate

For a gate on `n` qubits, let `d = 2^n`.
Two limits of the average infidelity matter.

| Limit | Formula | 1 qubit | 2 qubits |
| --- | --- | --- | --- |
| Full depolarization | `(d - 1) / d` | `0.5` | `0.75` |
| Largest physical value | `d / (d + 1)` | `0.667` | `0.80` |

A value between the two limits is physical, but the gate is at or past full depolarization.
`unmodeled_error` cannot scale such a gate.
`Profile.unusable_qubits()` names a qubit when each of its non-virtual 1-qubit gates has `disabled: true` or an error in that range.
The Amazon Braket importer disables a gate at or past full depolarization.
The IBM importers and the upgrade of a 0.1 file disable a gate only at or above `d / (d + 1)`.
So a 2-qubit error of `0.76` stays enabled from IBM and becomes disabled from Braket.

## Qubits, readout, preparation, and idle

Device-wide defaults sit in `readout`, `prep`, and `idle`, and entries in `qubits` override them per qubit index.

- `readout` takes either both `p1_given_0` and `p0_given_1` or a single symmetric `error`, plus optional `duration_ns`.
- `prep.error` is the bit-flip probability leaving a qubit in `|1>` after an explicit reset.
- `idle` holds `t1_us`, `t2_us`, `t2_kind` (`echo`, `ramsey`, or `cpmg`), and `dephasing_rate_per_s` (giving Z error `(1 - exp(-2 * rate * t)) / 2`).
- Each `qubits` record takes a unique `index`, field-by-field idle overrides, and whole-object `readout` and `prep` replacements.
It may also carry `label`, 2D `coords` (used by Cirq `GridQubit` and Stim `layout_from_coords`), and `disabled`.

Saved files always write canonical units `duration_ns`, `t1_us`, and `t2_us`.
Hand-written input files also accept `ns`, `us`, `ms`, and `s` unit suffixes (`duration_us`, `t2_s`, and similar), provided no field specifies two units at once.

A Qiskit `Target` uses seconds.
`to_qiskit()` multiplies `t1_us` and `t2_us` by `1e-6` and `duration_ns` by `1e-9`.
On qubit 0 of `ibm_fez@2025-02-26`, a T1 of `48.8` microseconds becomes `4.88e-05` in `target.qubit_properties[0].t1`, and the `24` ns `sx` duration becomes `2.4e-08`.

A `Target` also holds one scalar error for `measure`, so it cannot keep both readout directions.
`to_qiskit()` writes the mean `(p1_given_0 + p0_given_1) / 2` there, and the Aer readout error keeps both directions.
On the same qubit, `0.00537` and `0.01758` give `0.01147`.
A tool that reads only the `Target` loses the asymmetry.
An importer that receives one symmetric readout value stores it as `error`, and no export can recover the two directions from it.

## Effects

`effects` records physics outside the Markovian gate-and-readout model using six allowed `type` values.

| `type` | Meaning | Stim and Cirq | Qiskit, PennyLane, reference |
| --- | --- | --- | --- |
| `erasure` | Error at a known location, heralded or unheralded | Exact on gates and readout, exact on idle without T1 and T2 | Omitted |
| `atom_loss` | Neutral atom leaving its trap | Approximated as erasure | Omitted |
| `leakage` | Population leaving the qubit subspace | Approximated as erasure (skipped if gate `includes` has `leakage`) | Omitted |
| `crosstalk_measurement` | Measurement disturbing other qubits | Omitted | Omitted |
| `crosstalk_zz` | Always-on ZZ coupling between qubits | Omitted | Omitted |
| `coherent_overrotation` | Systematic unitary over-rotation | Omitted | Omitted |

Each effect targets either `"gate": name` (acting after the gate with `prob`), `"on": "readout"` (before measurement with `prob`), or `"on": "idle"` (after idle relaxation with probability `1 - exp(-rate_per_s * t)`).
An effect with `qubits` overrides a device-wide effect of the same `type` and target on those qubits.
When a circuit uses an uncalibrated gate under `unknown_gates="typical"`, it inherits the typical native gate's effects unless an effect targets that gate directly.

Stim and Cirq model `erasure`, `atom_loss`, and `leakage` by replacing the qubit with `I/2` at probability `p`.
Unheralded effects emit `DEPOLARIZE1(3p/4)` in Stim and `cirq.depolarize(3p/4)` in Cirq.
Heralded effects (`"heralded": true`) emit `HERALDED_ERASE(p)` in Stim (shifting downstream `rec[-k]` indices automatically) and `noisevault.frameworks.cirq.HeraldedErasure` with key `herald_<type>_m<moment>_q<qubit>` in Cirq.
For `atom_loss` and `leakage`, this approximation returns the qubit immediately to a random qubit state instead of keeping it outside the subspace.
Every effect accepts `"allow"` set to `"omit"` (default), `"approximate"`, or `"exact"`, and exports raise `UnsupportedEffect` if they cannot meet `allow`.
Exports omit effects missing `prob` or `rate_per_s`, effects naming `measure`, `reset`, or `delay`, readout effects when readout is disabled, and Stim idle effects without `tick_ns`.

## Unmodeled error

`unmodeled_error` scales a profile's calibrated gate and readout errors with factors that absorb excess hardware error.
Hand-written blocks need only `gates`, `readout`, or both, for example `{"gates": {"factor": 2.3}}`.
Fitted blocks written by `nv compare -o` also include confidence intervals and a `fit` record binding the factors to the counts SHA-256 and calibration fingerprint.

| Field | Content |
| --- | --- |
| `gates`, `readout` | Each holds `factor >= 0`, plus `low`, `high`, and optional `bound` (`"lower"` or `"upper"`) on fitted profiles. |
| `fit` | Holds `counts` (`sha256:...`), `source`, `qubits`, `run_at`, `calibration` (64-hex uncorrected fingerprint), `p_value`, and `impossible_shots`. |

A fit record can also hold ten optional lineage fields.
A saved file leaves out each one that has no value.
`qubits` lists the qubits of the fitted circuits only.

| Field | Content |
| --- | --- |
| `root_counts` | The `sha256` of the original run when the fit used a split or a selection, or of the fitted run itself. |
| `split_id` | The `split_id` of the lineage record when the fit used one half of a split or a selection of that half. |
| `split_partition` | `first` or `second`, the half of the split that the fit used. |
| `split_counts` | The `sha256` of the split half that the fit came from, also when the fit used a selection of that half. |
| `split_other_counts` | The `sha256` of that split half with the other `partition` label. |
| `input_circuits` | The names of all circuits in the fit input file, in order (including any held-out circuits that the fitter kept out of the fit). |
| `fit_circuits` | The names of the fitted circuits, in order. |
| `fit_programs` | The physical program hash of each fitted circuit. |
| `fit_shots` | The number of shots of each fitted circuit. |
| `fit_counts_hashes` | The hash of the name, program hash, shots, and histogram of each fitted circuit. |

`split_counts` and `split_other_counts` need `split_id` and `split_partition`.
`fit_programs`, `fit_shots`, and `fit_counts_hashes` give one value for each name in `fit_circuits`.
A fit records the four split fields only when the split parameters in the lineage of the fitted counts give their `split_id`, and both split digests are valid and different.
Otherwise the fit records no split, and `nv score` withholds the test on every fitted program.
This version still reads a fit record without the newest optional fields (`split_other_counts`, `input_circuits`, `fit_shots`, and `fit_counts_hashes`).
If `input_circuits` is absent, the scorer can still verify the other half of a split; to reconstruct a selection, it can try `fit_circuits`.
If required split evidence is missing, the scorer withholds tests on linked fitted programs, while circuits of other programs keep their test.

`nv score` uses these fields to detect a score on shots that the fit saw ([Counts format](counts-format.md#lineage-of-a-split-or-a-selection)).

A factor `s` raises each Pauli fidelity `f` to `f^s` and each readout confusion matrix `M` to `M^s`.
This preserves the `p1_given_0` to `p0_given_1` ratio and keeps every channel physical at every scale.
For small errors, `factor = 2` roughly doubles the error rate.
NoiseVault never scales T1, T2, `dephasing_rate_per_s`, `prep`, durations, effects, or unscalable errors such as fully depolarized gates or readout pairs with `p1_given_0 + p0_given_1 >= 1`.

`unmodeled_error` is part of the physics fingerprint, while `profile.uncorrected()` strips it to recover `fit.calibration`.
Editing physics outside `unmodeled_error` without refitting fails validation.
On deep-suite hardware runs, `nv compare` fits these factors on training circuits only and suppresses confidence intervals on hardware Class C runs.

## Provenance and hashes

`provenance` records `data_kind`, `source_kind`, `source`, `source_url`, `license`, `attribution`, `redistributable` (`yes`, `no`, or `unknown`), `retrieved_at`, `source_hash`, `tool`, `derived_from`, `notes`, and `extra`.
IBM and Rigetti importers store per-metric timestamp summaries (`oldest`, `median`, `newest`, `values`) under `provenance.extra["value_times"]`, which `Profile.value_ages()` converts to hours.

## Fingerprint and artifact hash

Every profile has two SHA-256 hashes computed over canonical JSON with sorted keys, no whitespace, sorted edges and records, and default registry fields omitted.

- The **fingerprint** hashes everything except `provenance` and `extensions`. Two profiles with the same fingerprint yield identical noise models under the same NoiseVault version. Its short form is `nv:` plus the first 12 hex digits.
- The **artifact hash** hashes the entire profile, provenance included.

Pin the fingerprint with `expect` so silent calibration drift raises `FingerprintMismatch`.
`profile.save(path)` writes deterministic canonical JSON, using a zero gzip timestamp for `.gz` outputs.

## Vendor architecture and compiler basis gates

Each vendor's hardware maps cleanly onto Profile 1.x native gates and compiler basis targets.

| Vendor | Device family | Modality | Qubit type | Topology | Profile native gates | Compiler basis gates |
| --- | --- | --- | --- | --- | --- | --- |
| IBM | Heron, Eagle, Nighthawk | `superconducting` | Fixed and tunable transmon | Heavy-hex or square grid | `rz` (virtual), `sx`, `x`, `id`, `cz` or `ecr` | `rz`, `sx`, `x`, `cz` or `ecr` |
| IQM | Garnet, Emerald | `superconducting` | Tunable transmon | Square crystal lattice | `rz` (virtual), `r`, `cz` | `rz`, `r` (`prx`), `cz` |
| Rigetti | Aspen, Ankaa, Cepheus | `superconducting` | Tunable transmon | Octagonal or square grid | `rz` (virtual), `rx`, `cz`, `iswap` | `rz`, `rx`, `cz`, `iswap` |
| Google | Sycamore, Willow | `superconducting` | Tunable transmon | 2D grid with `coords` | `rz` (virtual), `r`, `sqrt_iswap`, `sycamore` | `rz`, `r` (`PhasedXZ`), `sqrt_iswap` |
| Quantinuum | H1, H2, Reimei | `trapped_ion` | Yb-171 QCCD ion | `all_to_all` | `rz` (virtual), `r`, `zz` | `rz`, `r` (`U1q`), `zz` (`RZZ(pi/2)`) |
| IonQ | Forte, Aria | `trapped_ion` | Yb-171 chain | `all_to_all` | `rz` (virtual), `r`, `rzz` or `ms` | `rz`, `r` (`gpi`/`gpi2`), `rzz` (IonQ `zz`) or `ms` |
| AQT | IBEX-Q1 | `trapped_ion` | Ca-40 linear trap | `all_to_all` | `rz` (virtual), `r`, `rxx` | `rz`, `r` (`prx`), `rxx` (`ms`) |

A profile native gate is an operation that the calibration describes, with an error and a duration.
A compiler basis gate is a gate that a compiler can target, such as `profile.to_qiskit().target.operation_names`.
The two lists can differ.
An export can rename a native, as when the profile gate `zz` becomes the Qiskit gate `rzz` at the angle `pi/2`.
A listed native also does not prove that a vendor compiler targets it on every locus.

## Vendor field cross-reference and UCC mapping

This table maps native calibration fields across vendors and shows how Profile 1.x satisfies UCC device target requirements through `profile.to_qiskit().target`.

| Profile 1.x field | IBM Runtime or CSV | Amazon Braket v1 to v3 | IQM Resonance | Rigetti QCS ISA | IonQ API v0.4 | AQT via Braket v3 | UCC and Qiskit `Target` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `device.num_qubits` | `len(qubits)` | `paradigm.qubitCount` or max id | DQA `qubits` or max `QB<n>` | `max(node_id) + 1` | `qubits` | `paradigm.qubitCount` | `target.num_qubits` |
| `connectivity` | `coupling_map` | `connectivityGraph` or `fullyConnected` | DQA `cz` loci | `architecture.edges` | `all_to_all` | `all_to_all` | `target.build_coupling_map()` |
| `gates` (basis) | `Target.operation_names` | `nativeGateSet` | DQA `gates` (`prx`, `cz`) | `instructions` (`RX`, `CZ`, `ISWAP`) | `r`, `ms` or `zz`, `reset` | `r`, `rxx` | `target.operation_names` |
| `qubits[].t1_us` | `T1` | `oneQubitProperties.T1` | `characterization...t1_time` | `FreeInversionRecovery.T1` | `coherence.t1` | `oneQubitProperties.T1` | `target.qubit_properties[q].t1` |
| `qubits[].t2_us` | `T2` | `T2` or IQM `T2_echo` | `t2_echo_time` then `t2_time` | `FreeInductionDecay.T2` | `coherence.t2` | `oneQubitProperties.T2` | `target.qubit_properties[q].t2` |
| `readout.p1_given_0` and `p0_given_1` | `prob_meas1_prep0` and `prob_meas0_prep1` | `READOUT_ERROR_0_TO_1` and `1_TO_0` (direct) or `1 - READOUT` | `ssro...error_0_to_1` and `1_TO_0` | `1 - MEASURE.fRO` (symmetric) | `1 - fidelity.spam.mean` (symmetric) | `1 - readoutFidelity` (symmetric) | `target["measure"][(q,)].error` |
| 1Q `avg_infidelity` | `sx`, `x` `gate_error` | `1 - singleQubitFidelity` or IonQ `provider.fidelity.1Q.mean` | `1 - metrics.rb.prx...fidelity` | `1 - randomized_benchmark_1q.fRB` | `1 - fidelity.1q.mean` | `1 - singleQubitFidelity` | `target[name][(q,)].error` |
| 2Q `avg_infidelity` | `cz`, `ecr` `gate_error` | `1 - twoQubitGateFidelity` (skipping `Two_Qubit_Clifford`) | `1 - metrics.irb.cz...fidelity` | `1 - fCZ` or `1 - fISWAP` | `1 - fidelity.2q.mean` | `1 - twoQubitGateFidelity` | `target[name][(a,b)].error` |
| `duration_ns` | `gate_length`, `readout_length` | v3 gate and `activeResetDuration` | `gates...duration` | Not in ISA | `timing.t1q`, `t2q`, `readout`, `reset` | v3 gate durations | `target[name][qargs].duration` |
| `disabled` | `operational == 0` or error `>= d/(d+1)` | Error `>= (d-1)/d` (full depolarization) or Rigetti `(0.5, stderr 1.0)` | Missing from DQA or fidelity `<= 1/(d+1)` | Missing sites or `(0.5, error 1.0)` | None | Sparse v3 keeps unnamed qubits active | Omitted from `Target` loci |

Profile 1.x also records fields that simple device TOML sketches omit, including explicit units, calibration timestamps, source hashes, licenses, and physics fingerprints.
For full importer rules, see [Data sources](data-sources.md).

## Validated vendor examples

Every JSON block below validates against Profile 1.0 and carries enough information to rebuild a noise model offline with no vendor SDK installed.

### IBM superconducting example

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_heron", "vendor": "ibm", "technology": "superconducting", "num_qubits": 3, "processor": "Heron r2", "calibrated_at": "2026-09-01T08:00:00Z"},
  "connectivity": {"edges": [[0, 1], [1, 2]], "directed": false},
  "gates": {
    "rz": {"virtual": true},
    "sx": {"avg_infidelity": 2.5e-4, "duration_ns": 32, "method": "rb", "statistic": "median"},
    "x": {"avg_infidelity": 2.5e-4, "duration_ns": 32, "method": "rb", "statistic": "median"},
    "cz": {"avg_infidelity": 3.0e-3, "duration_ns": 68, "method": "rb", "statistic": "median", "includes": ["1q_dressing"]}
  },
  "readout": {"p1_given_0": 0.008, "p0_given_1": 0.014, "duration_ns": 1560},
  "idle": {"t1_us": 150, "t2_us": 110, "t2_kind": "echo"},
  "qubits": [{"index": 2, "t1_us": 95, "t2_us": 70, "readout": {"p1_given_0": 0.012, "p0_given_1": 0.021}}],
  "calibrations": [{"gate": "cz", "qubits": [1, 2], "avg_infidelity": 4.2e-3, "statistic": "individual"}],
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

### IQM superconducting example

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_garnet", "vendor": "iqm", "technology": "superconducting", "num_qubits": 3, "calibrated_at": "2026-07-14T08:33:56Z"},
  "connectivity": {"edges": [[0, 1], [1, 2]], "directed": false},
  "gates": {
    "rz": {"virtual": true},
    "r": {"avg_infidelity": 1.1e-3, "duration_ns": 40, "method": "rb"},
    "cz": {"avg_infidelity": 9.5e-3, "duration_ns": 80, "method": "irb", "measured": "simultaneous"}
  },
  "readout": {"p1_given_0": 0.007, "p0_given_1": 0.025},
  "idle": {"t1_us": 38, "t2_us": 24, "t2_kind": "echo"},
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

### Rigetti superconducting example

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_aspen", "vendor": "rigetti", "technology": "superconducting", "num_qubits": 3},
  "connectivity": {"edges": [[0, 1], [1, 2]], "directed": false},
  "gates": {
    "rz": {"virtual": true},
    "rx": {"avg_infidelity": 2.0e-3, "method": "rb", "measured": "isolated"},
    "cz": {"avg_infidelity": 2.5e-2, "method": "vendor"}
  },
  "readout": {"error": 0.04},
  "idle": {"t1_us": 25, "t2_us": 18, "t2_kind": "ramsey"},
  "calibrations": [{"gate": "cz", "qubits": [1, 2], "disabled": true}],
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

### IonQ and AQT trapped-ion examples

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_forte", "vendor": "ionq", "technology": "trapped_ion", "num_qubits": 8, "calibrated_at": "2025-04-28T00:00:00Z"},
  "connectivity": "all_to_all",
  "gates": {
    "rz": {"virtual": true},
    "r": {"avg_infidelity": 8.0e-4, "duration_us": 130, "method": "vendor", "statistic": "mean"},
    "zz": {"avg_infidelity": 5.0e-3, "duration_us": 970, "method": "vendor", "statistic": "mean"},
    "reset": {"duration_us": 150}
  },
  "readout": {"error": 0.015, "duration_us": 200},
  "idle": {"t1_s": 100, "t2_s": 1},
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_ibex", "vendor": "aqt", "technology": "trapped_ion", "num_qubits": 6, "calibrated_at": "2026-10-01T00:00:00Z"},
  "connectivity": "all_to_all",
  "gates": {
    "rz": {"virtual": true},
    "r": {"avg_infidelity": 5.0e-4, "duration_us": 20, "method": "rb", "statistic": "mean"},
    "rxx": {"avg_infidelity": 1.2e-2, "duration_us": 200, "method": "rb", "statistic": "mean"}
  },
  "readout": {"error": 0.008},
  "idle": {"t1_s": 1.1, "t2_ms": 200},
  "qubits": [{"index": 0, "t1_s": 1.2, "t2_ms": 220}],
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

### Google and Quantinuum examples

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_grid", "vendor": "google", "technology": "superconducting", "num_qubits": 2, "calibrated_at": "2021-11-16T00:00:00Z"},
  "connectivity": {"edges": [[0, 1]], "directed": false},
  "gates": {
    "rz": {"virtual": true},
    "r": {"process_infidelity": 1.5e-3, "duration_ns": 25, "method": "rb"},
    "sqrt_iswap": {"process_infidelity": 8.0e-3, "duration_ns": 32, "method": "xeb"}
  },
  "readout": {"p1_given_0": 0.01, "p0_given_1": 0.04},
  "qubits": [
    {"index": 0, "coords": [0, 0], "t1_us": 18, "t2_us": 12},
    {"index": 1, "coords": [0, 1], "t1_us": 20, "t2_us": 14}
  ],
  "effects": [{"type": "coherent_overrotation", "gate": "sqrt_iswap", "qubits": [0, 1], "angle_rad": 0.02}],
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

```json
{
  "noisevault": "1.0",
  "device": {"name": "demo_h2", "vendor": "quantinuum", "technology": "trapped_ion", "num_qubits": 8, "calibrated_at": "2025-08-28T00:00:00Z"},
  "connectivity": "all_to_all",
  "gates": {
    "rz": {"virtual": true},
    "r": {"avg_infidelity": 3.0e-5, "method": "rb", "statistic": "mean", "includes": ["leakage"]},
    "zz": {"avg_infidelity": 1.2e-3, "method": "rb", "statistic": "mean", "includes": ["1q_dressing", "leakage"]}
  },
  "readout": {"p1_given_0": 0.001, "p0_given_1": 0.003},
  "effects": [{"type": "leakage", "gate": "zz", "prob": 2.0e-4}],
  "provenance": {"data_kind": "hypothetical", "source_kind": "hand_written"}
}
```

### Rebuild a noise model offline from a profile file

Save any profile JSON file and rebuild a framework noise model offline with no network access and no vendor SDK.

```python
import json
from pathlib import Path

import noisevault as nv

payload = {
    "noisevault": "1.0",
    "device": {
        "name": "demo_ions",
        "vendor": "example",
        "technology": "trapped_ion",
        "num_qubits": 4,
    },
    "connectivity": "all_to_all",
    "gates": {
        "rz": {"virtual": True},
        "r": {"avg_infidelity": 5e-4, "duration_us": 20},
        "zz": {"avg_infidelity": 3e-3, "duration_us": 200},
    },
    "readout": {"p1_given_0": 0.001, "p0_given_1": 0.003},
    "idle": {"t2_s": 1},
}
path = Path("demo_ions.json")
path.write_text(json.dumps(payload), encoding="utf-8")

profile = nv.load(path)
sim = profile.to_qiskit()
print(profile.id, profile.short_fingerprint, sorted(sim.target.operation_names))
# example_demo_ions nv:ea5ca88add32 ['delay', 'measure', 'r', 'reset', 'rz', 'rzz']
```

## Compatibility of versions

Backward reading means that this NoiseVault reads a file from an older writer.
Forward reading means that an older NoiseVault reads a file from this writer.
Each reader rejects unknown keys, so an additive field can still break forward reading.

| File | This NoiseVault | NoiseVault 0.5.0 | NoiseVault 0.4.0 |
| --- | --- | --- | --- |
| Profile 0.1 | Reads it and upgrades it in memory | Reads it and upgrades it in memory | Reads it and upgrades it in memory |
| Profile 1.0 without a fit record | Reads it | Reads it | Reads it |
| Profile 1.0 with a fit record of seven fields | Reads it | Reads it | Reads it |
| Profile 1.0 with lineage fields in the fit record | Reads it | Rejects it | Rejects it |
| Counts 1.0 | Reads it | Reads it | Reads it |
| Counts 1.1 (`measured`) | Reads it | Reads it | Rejects it |
| Counts with `execution.options["lineage"]` | Reads it | Reads it | Reads it |

`nv compare -o` and `fitted_profile()` in this version always write `root_counts`, `input_circuits`, `fit_circuits`, `fit_programs`, `fit_shots`, and `fit_counts_hashes`.
So NoiseVault 0.5.0 cannot load a profile that this version fits.
To share a fitted profile with an older reader, delete every lineage field from `unmodeled_error.fit`.
The fingerprint then changes.
`nv score` then detects reuse on the exact training file and on derived selections or splits whose lineage names that fit digest (without fitted names and programs, it can also suppress a disjoint selection of that file), and it warns that the overlap is unknown on other counts of the same device or calibration.

## Files in format 0.1

NoiseVault still loads legacy 0.1 profiles (`"schema_version": "0.1"`), upgrades them in memory, and emits `MigrationWarning`.
Save the upgraded profile to store it in 1.0 format.
During upgrade, `source_timestamp` maps to `device.calibrated_at`, and `captured_at` maps to `provenance.retrieved_at`.
Gates with error at or above `d / (d + 1)` become `disabled: true`, and non-positive T1 or T2 values drop with notes.
Extra metadata moves to `extensions["v01_qubit_metadata"]` and `extensions["v01_gate_metadata"]`.

## How technologies map

Profile 1.x covers gate-based qubit devices with Markovian error models.

- **Superconducting.** Natives such as `sx`, `x`, virtual `rz`, and `cz`, `ecr`, `cx`, `iswap`, or `sqrt_iswap`, with graph edges and asymmetric readout.
- **Trapped ion.** `"all_to_all"` connectivity, natives such as `r`, virtual `rz`, and `zz`, `ms`, or `rxx`, often with device-wide medians and `leakage` effects.
- **Neutral atom in gate mode.** Natives such as `rz`, `r`, and `cz`, with `atom_loss` effects on gates, readout, or idle waits.
- **Spin qubits.** Coupling edges, per-qubit T1 and T2, and `dephasing_rate_per_s` for extra dephasing.
- **Photonic dual-rail.** Mode-pair qubits with photon loss represented as a heralded `erasure` effect.

Analog neutral-atom Hamiltonians and continuous-variable photonics have no discrete qubit gate set, so store their vendor parameters in `extensions`.
