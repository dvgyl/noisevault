# Counts format 1.1

A counts file records what a quantum device or simulator measured on a set of circuits.
It binds the counts to the planning profile's calibration fingerprint, the exact physical qubits used, and the executed operations.
`nv compare` and `nv score` evaluate profiles against counts files.

Format 1.1 adds one optional circuit field, [`measured`](#measured-qubits).
Files without `measured` stay format `"1.0"` byte for byte, and NoiseVault reads both versions.
Load a file with `load_counts(path)` from `noisevault.counts` (plain `.json` or `.json.gz`, at most 64 MiB uncompressed).

## Example counts file

```json
{
  "nv_counts": "1.0",
  "source": "hardware",
  "profile": {"id": "ibm_kingston",
              "fingerprint": "609c845ed93458cb1f3999275b0925f6c2731a5fadb581c6d2adc6f2c81f13b4"},
  "backend": "ibm_kingston",
  "run_at": "2026-04-16T09:30:02Z",
  "bit_order": "qiskit",
  "execution": {
    "client": "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2",
    "transpiled": false, "gate_twirling": false, "measure_twirling": false,
    "dynamical_decoupling": false, "init_qubits": true,
    "job_ids": ["example-job-1"],
    "options": {"twirling": {"enable_gates": false, "enable_measure": false},
                "dynamical_decoupling": {"enable": false},
                "execution": {"init_qubits": true, "meas_type": "classified"}}
  },
  "circuits": [
    {"name": "ghz_chain", "qubits": [148, 149, 150],
     "ops": [["sx", [0], []], ["sx", [1], []], ["sx", [2], []], ["cz", [0, 1], []],
             ["delay", [2], [68.0]], ["cz", [1, 2], []], ["sx", [0], []], ["sx", [1], []],
             ["sx", [2], []], ["delay", [0], [68.0]]],
     "shots": 4000,
     "counts": {"000": 978, "100": 19, "010": 1028, "110": 15, "001": 11, "101": 943,
                "011": 8, "111": 998}},
    {"name": "readout", "qubits": [148, 149, 150], "ops": [], "shots": 4000,
     "counts": {"000": 3923, "100": 34, "010": 39, "001": 4}}
  ]
}
```

Circuit qubit `i` maps to physical qubit `qubits[i]`, and every wait appears explicitly as a `delay` op.
With `"bit_order": "qiskit"`, the rightmost character is classical bit `0`, whereas `"clbit0_left"` puts classical bit `0` on the left.

## Top-level and execution fields

`load_counts` requires every top-level field, rejects unknown keys outside `execution.options`, and rejects type coercions and duplicate JSON keys.

| Field | Content |
| --- | --- |
| `nv_counts` | `"1.1"` when any circuit sets `measured`, otherwise `"1.0"`. |
| `source` | `"hardware"` for real QPU runs or `"simulated"` for profile simulations. |
| `profile` | Planning profile `id` and 64-hex `fingerprint` without `unmodeled_error` (`profile.calibration_fingerprint`). |
| `backend` | Device name matching `profile.device.name`. |
| `run_at` | ISO 8601 UTC start timestamp of the run. |
| `bit_order` | `"qiskit"` (classical bit 0 rightmost) or `"clbit0_left"` (classical bit 0 leftmost). |
| `execution` | Client string, required safety flags, optional `job_ids`, and optional `options` (JSON nested at most 64 levels). |
| `circuits` | Non-empty list of circuits with operations, shots, and counts. |

To guarantee that the hardware ran the exact listed operations from fresh ground states, `execution` requires `transpiled: false`, `gate_twirling: false`, `measure_twirling: false`, `dynamical_decoupling: false`, and `init_qubits: true`.
When Qiskit Runtime `SamplerV2` options appear in `execution.options`, `load_counts` enforces `twirling.enable_gates: false`, `twirling.enable_measure: false`, `dynamical_decoupling.enable: false`, `execution.init_qubits: true`, and `execution.meas_type: "classified"`.
Because `job_ids` identify your IBM or AWS account, share raw counts files only where those IDs are safe to share.

### Evidence classes and provenance

NoiseVault classifies every run along independent dimensions in `noisevault.qualification` without conflating count origin, calibration binding, or train-test split validity.

- **Class A (`per_shot`).** Raw per-shot bitstrings or unfiltered raw counts directly from the device, such as IBM `SamplerV2` counts or Braket results confirmed from device measurements.
- **Class B (`probabilities_attested`).** Provider-supplied probabilities backed by a saved attestation confirming mitigation was off. Every outcome must pass exact integer-count checks (`p * shots` within `1e-9` of an integer and summing to `shots`).
- **Class C (descriptive only).** Unattested probabilities, filtered results, enabled mitigation, or `"unknown"` origin. On hardware Class C runs, `nv compare`, `nv score`, and the realism table keep point estimates and descriptive TVDs while suppressing confidence intervals and multinomial p-values.

Simulated runs (`source: "simulated"`) run full intervals and p-values, except that known training reuse suppresses the tests of the reused profile.

Amazon Braket hardware runs have no Class B route yet.
A Braket hardware run that rebuilds any counts from probabilities is Class C, for a single task and for a program set.
Its `ineligible_reasons` hold `class_b_unsupported_for_route` and `class_c_origin`.
On every hardware route, each circuit needs an explicit mitigation-off state, in its entry or in the run options.
Only two kinds of hardware run need no recorded state, and only when the run has no entries.
The first is a run whose client proves the IBM `SamplerV2` route.
The complete client text must be `qiskit-ibm-runtime VERSION SamplerV2`, optionally followed by `, qiskit VERSION`.
A similar client, such as `BackendSamplerV2`, does not prove this route.
The second is a run with a valid Class B attestation, because the attestation states that mitigation was off.
Its `mitigation_off` must be exactly `True`, so `"true"` and `1` do not count.
A recorded run state other than off fails the check, also for these two kinds of run.
A run that fails the check is Class C, with `missing_entry_provenance` and `class_c_origin` in its `ineligible_reasons`.
The structural route (program set, Braket ARN or client, or IBM `SamplerV2`) wins over a conflicting recorded `route` field.
A file without structural IBM or Braket evidence cannot claim an `ibm` or `braket_` route.
An entry with no `status` or a `null` status counts as an entry without a status.
Any other entry status must be on a fixed list of completed statuses, so an entry with `pending`, `error`, `canceled`, or a value that is not a string makes the run incomplete.
A recorded `histogram_shots` that disagrees with the histogram of its entry withholds interval credit.
A recorded `provider_shots` that disagrees with the histogram withholds interval credit too, unless the entry or the run records a `shot_reconciliation` explanation or marks the counts as filtered.

### Qualification fields

`qualify_run(counts)` returns a `Qualification` with these fields.

| Field | Content |
| --- | --- |
| `count_origin`, `evidence_class`, `route`, `device_type` | Where the counts come from and how far they permit inference. |
| `calibration_binding` | `bound`, `transition`, `inconclusive`, or `missing`. |
| `completion` | `complete`, `partial`, or `failed`. The most restrictive state across the counts entries and the attempt's `status` and `completion` wins. |
| `split_valid`, `interval_eligible` | Whether the held-out split is valid and whether the run can qualify for an interval. |
| `ineligible_reasons` | Every reason code that blocks a qualification. |
| `factors_identified` | `None` before a fit runs, `True` when the fit identifies both factors, `False` otherwise. |

Before a fit, `ineligible_reasons` holds `fit_not_run` and `interval_eligible` is false.
`nv compare` calls `finalize_qualification` after it scores the held-out circuits.
That function takes `factors_identified` and `held_out_scored`, the number of distinct held-out programs that the comparison scored (`HeldOutSummary.circuits_scored`).
It removes `fit_not_run` and adds `factor_not_identified`, `held_out_overlap`, `held_out_not_scored`, or `held_out_below_min` when they apply.
A qualification that a caller supplies can only make the derived qualification more restrictive.

## Circuits

| Field | Content |
| --- | --- |
| `name` | Unique circuit name. Names matching `axis_d<N>` or `periodic_d<N>` are [probe circuits](scoring.md#probe-circuits-and-what-a-score-leaves-out) skipped by default in `nv score`. |
| `qubits` | 1 to 256 distinct physical qubit indices. |
| `ops` | List of `[name, [circuit_qubits], [params_rad]]` using registry unitary gates or `["delay", [q], [ns]]`. `measure` and `reset` are not ops. |
| `measured` | Optional in format 1.1. Ordered circuit qubits measured into key bits. |
| `shots` | Integer from `1` to `10^10`. |
| `counts` | Bitstring counts summing to `shots`, normalized internally to sorted `clbit0_left` with zero counts dropped. |

A counts file accepts circuits up to 256 qubits.
Exact reference simulation (`nv compare`, `nv score`, `simulate`, and `circuit.vector()`) handles up to 10 qubits and 4,096 total outcomes.
Select narrow circuits first for `nv compare`, or pass `--wide` to `nv score` to evaluate 11-to-256-qubit Clifford circuits with Stim.

### Measured qubits

`measured` supports routed circuits that touch helper qubits without measuring them.
Bit `j` of each key corresponds to `qubits[measured[j]]`, and exact scoring sums over unmeasured circuit qubits while counting all circuit qubits toward the 10-qubit limit.
`nv.counts_from_qiskit(...)` populates `measured` automatically from Qiskit measurements, as shown in [My device result differs from my simulation](why-different.md).

## Planned circuits

`plan(profile, layout=None)` builds the short `nv compare` circuits scheduled ASAP with explicit `delay` padding so every device uses the same timeline.

```python
import noisevault as nv
from noisevault.counts import load_counts, plan, simulate

kingston = nv.load("ibm_kingston@2026-04-15")
circuits = plan(kingston)
counts = simulate(kingston, circuits, shots=4000, seed=1)
counts.save("kingston.counts.json")

print([c.name for c in circuits])
print(load_counts("kingston.counts.json") == counts)
# ['ghz_chain', 'mirror', 'single_qubit', 'readout']
# True
```

`simulate` draws counts from the reference simulator with `unmodeled_error` applied, sets `source: "simulated"`, and refuses profiles with effects requiring anything stricter than `allow: "omit"`.

## Counts from an IBM device

`scripts/run_on_ibm.py` runs `plan(profile)` or `--suite` on IBM Quantum and binds the saved counts to the calibration active when the job ran.

- **Companion files.** Alongside `<stem>.counts.json`, the script writes `<stem>.timing.json` (when `scheduler_timing` returns schedules), `<stem>.profile.json` (if the calibration is not in your catalog), and temporary `<stem>.job.json` while waiting.
- **Resuming safely.** Pressing Ctrl-C leaves the IBM job running. Rerunning the same command collects `<stem>.job.json` instead of submitting a duplicate job, and `--collect FILE` or `--job-id ID` collects explicitly.
- **Device checks.** The script stops without writing counts if the job file or IBM names a different device. It also stops before submitting if IBM cannot open the backend.

### The script never replaces a file

The IBM and Braket scripts never overwrite an existing file they did not create.
Before opening the account or submitting, they stop if the target counts, profile, timing, or job file already exists.
Before collection writes a companion file, such as a raw response, the script checks every output path, so a refusal leaves all existing files unchanged.
Before modifying or deleting `<stem>.job.json`, they verify both file identity and exact byte contents so concurrent runs cannot clobber each other.
If another process creates an output file before completion, the script keeps both the existing file and `.job.json`.
You can then run `--collect` to a fresh `-o` path.

### If the script cannot save the job id

If disk space runs out or another process alters `<stem>.job.json` while the script records the submitted IBM job id, the script stops without resubmitting.
When possible, it writes a recovery file `<stem>.<job_id>.job.json` and prints the exact `--collect` or `--job-id` command to recover the job.

## Counts from an Amazon Braket device

`scripts/run_on_braket.py` runs verbatim physical-qubit circuits on Amazon Braket (`noisevault[braket]`).

- **Native verbatim circuits with no delays.** Every gate translates to a matching native gate inside a verbatim box. Because Braket lacks gate-level `delay` ops, the script removes gate durations before planning and records that omission in `provenance.notes`.
- **Preview manifest and `--confirm-cost USD HASH12`.** Running without `--confirm-cost` writes `<stem>.manifest.json` and exits without submitting. A preview never replaces the manifest of an attempt that was submitted or collected, so give a new `-o` path for a new preview. The manifest records exact circuits, pre-run device SHA-256, predicted gate and readout standard errors, and pre-tax cost in US dollars. Submission requires `--confirm-cost USD HASH12` matching both the maximum price and the manifest's 12-hex SHA-256 prefix, and fails if either factor is unidentified.
- **`ONLINE` guard and device limits.** Submission checks that live `deviceStatus` is `"ONLINE"`, refusing `PAUSED`, `OFFLINE`, `RETIRED`, missing, or unknown states. `--local` and `--collect` skip this check. Built-in prices cover `iqm_garnet`, `iqm_emerald` (`$0.30` task, `$0.00160` shot), `rigetti_cepheus-1-108q`, `aqt_ibex-q1`, and `ionq_forte-1`. IQM Garnet and Emerald cap at 20,000 shots per task, and AQT IBEX-Q1 pins to single-task execution (2,000-shot cap). IonQ Forte-1 filters circuits above 2,000 native gates before design and refuses any serialized program over 2,000 gates.
- **Budget and split controls.** `--suite` runs the deep circuit set. `--budget USD` calls `noisevault.design.design` with `--tests K` (default 2 held-out circuits, raising if fewer exist) and optional `--max-circuits M`. When the device supports a program set and an identified design fits in one task, the script uses the program set. Pass `--single-task` to submit one task per circuit instead.
- **Scheduled and spare runs.** The default `--role` is `scheduled`. Every live `scheduled` or `spare` run needs `--slot-id` and `--tests 2` for the locked pair of tests, one fixed-stream test and one fresh-stream test, with or without `--budget`. The script refuses such a run without them. Use `--role trial` for a run outside the series. The realism table checks the series record of such a run against its design: the selection rule, the seeds, the two test circuits and their roles, the execution permutation, and the series in the attempt record.
- **Task-first `--collect` and refusal safety.** Before submitting the first task, the script writes `<stem>.attempt.json` and `<stem>.job.json`. Recovery changes `<stem>.attempt.json` only when its positive `attempt_id` and its `manifest_sha256` match the pending job file. A confirmation with `--confirm-cost` refuses to submit when an attempt already exists at the output path, also after a collection to another path. Collection checks that each provider task ID is exactly the ID that the job file recorded, and that single tasks and planned circuits match one to one. So a repeated, changed, or missing task ID, or an extra task, makes the run incomplete. A hardware task that returns no provider task ID at all, in the task, in its result metadata, or in the saved provider response, gives no measurements and no interval credit, and the script keeps its raw response. Only definitive AWS client errors (4xx excluding 408 and 409) delete `.job.json` on the first task. Timeouts, server errors, and ambiguous SDK errors preserve `.job.json` to prevent double billing. `--collect` reads saved tasks before attempting the post-run `GetDevice` capture. When that capture fails, the script saves no counts yet and keeps `.job.json`, so the same `--collect` command can read the device again within 24 hours of the end of the run. After those 24 hours, or with `--accept-inconclusive`, the script saves the counts and marks `calibration_check` inconclusive. `--partial` collects an interrupted multi-task `.job.json`.
- **Raw captures and per-entry provenance.** The script saves `<stem>.device-pre.json`, `<stem>.profile.json`, `<stem>.raw-response.json`, `<stem>.raw-results.json`, and `<stem>.device-post.json`. `<stem>.raw-response.json` keeps the verbatim bytes of each task result that the provider stored in Amazon S3, with an exact SHA-256 digest, alongside each task's first valid SDK summary. The script saves those bytes before it parses them and keeps both the first valid bytes and the first valid SDK summary across retries, also when the SDK fails to decode a result. A partial retry of a multi-task run keeps every response that an earlier collection saved. A preview checks the counts, attempt, and pending job paths before it writes the manifest. Confirmation and collection check every output path before the first write, `<stem>.device-post.json` and `<stem>.raw-results.json` included, so a refusal changes no file. `<stem>.raw-results.json` holds the full serialized SDK results written on completion. It records per-entry `count_origin` (defaulting to `"unknown"` if SDK flags are missing) and validates bitstring widths and integer counts strictly. It preserves IonQ probabilities, checks Rigetti ProgramSet executed qubits against requested qubits, and keeps working circuits on partially failed runs under `execution.options.failed`.
- **Free offline testing (`--local PROPERTIES`).** Runs the same verbatim validation and design preview on Braket's free `LocalEmulator` with `source: "simulated"` and no AWS account.

```text
$ python scripts/run_on_braket.py iqm_garnet --local tests/fixtures/braket/iqm_garnet_run.json --budget 35 -o garnet.counts.json
iqm_garnet@2026-10-20 nv:e2977716a282 on qubits 1-2-3-4

circuit       qubits   gates  role
readout       1-2-3-4      0  train
readout_1     1-2-3-4      4  train
deep_d12_s0   1-2-3-4    135  train
deep_d24_s0   1-2-3-4    267  train
deep_d12_s1   1-2-3-4    133  train
deep_d24_s1   1-2-3-4    265  train
deep_d3_s2    1-2-3-4     37  test_near
deep_d12_s2   1-2-3-4    135  test_near
pair0_d32_s0  1-2        194  train
pair1_d32_s0  2-3        193  train
pair2_d24_s0  3-4        146  train

budget          $35
shots           1818 per circuit, 11 circuits in 1 program set task
cost            none on the local emulator, about $29.30 ($0.30 a task, $0.00145 a shot) on iqm_garnet
gate factor     predicted standard error 1.6%
readout factor  predicted standard error 4.7%
manifest        7ef3c87ae2e7
counts file     garnet.counts.json
```

Braket counts files use `"bit_order": "clbit0_left"` and store task ARNs in `execution.job_ids`.
The Braket SDK writes raw AWS results to your default `amazon-braket-<region>-<account_id>` S3 bucket.

## SHA-256 and canonical form

`counts.sha256` is `sha256:` followed by the SHA-256 digest of canonical JSON (sorted keys, no whitespace, `clbit0_left` bit order, zero counts dropped).
Identical runs therefore hash identically regardless of input bit order.
`counts.save(path)` writes deterministic JSON or zero-timestamp `.json.gz`.

## Lineage of a split or a selection

`MeasuredCounts.split(fraction, seed)` and `MeasuredCounts.select(names)` record their parent in `execution.options["lineage"]`.
The original acquisition fields stay unchanged.

```json
{
  "root_counts_sha256": "sha256:b1b70f9026116b40864b8b74b97b707986c1ce9cc73523828e926e3a6e5923c5",
  "parent_counts_sha256": "sha256:b1b70f9026116b40864b8b74b97b707986c1ce9cc73523828e926e3a6e5923c5",
  "op": "split",
  "program_hashes": {"mirror": "sha256:dcb9d315880c...", "readout": "sha256:531a5d0a0db6..."},
  "split_id": "sha256:e7c113e58c487d93d5f190fcfb77f6093a2dd6f568cbab4b42653753d56dd8cd",
  "fraction": 0.5,
  "seed": 1,
  "algorithm": "multivariate_hypergeometric_v1",
  "partition": "second"
}
```

- **`root_counts_sha256`.** The first ancestor that is not a split or a selection. A chain of calls keeps the same root.
- **`program_hashes`.** The physical program hash of each kept circuit. It covers the qubits, the measured qubits, and the operations, and ignores the circuit name and the counts.
- **`split_id` and `partition`.** A split, and a selection of a split part. The two halves of one split share `split_id` and have the partitions `first` and `second`.
- **`selected_circuits`.** A selection only. The kept circuit names in order.
- **`root_programs`.** Recorded on selections and nested splits so the complete circuit map of the root run remains checkable across arbitrary chains without changing the hash of a first-level split.
- **`split_counts_sha256` and `split_other_partition_sha256`.** A selection of a split half only. The first is the `sha256` of that split half. The second is the `sha256` of the same half with the other `partition` label. Every deeper selection keeps both, and a selection of a nested split half records the nested half. A first-level split has neither key, so its hash stays unchanged.
- **`split_parent_sha256`, `split_fraction`, `split_seed`, and `split_algorithm`.** A selection of a split half only. They copy `parent_counts_sha256`, `fraction`, `seed`, and `algorithm` from that split, so a score can recompute the `split_id` at every selection depth. A selection records the split keys only when these parameters give the `split_id` of its parent, the `partition` is `first` or `second`, and both split digests are valid and different. Otherwise it records none of the split keys.
- **`suite` and `circuit_roles`.** A part of a suite run only. `suite` is `true`, and `circuit_roles` gives the role of each kept circuit, such as `{"mirror": "test_far"}`. A part of a part keeps the roles of its parent. So `nv compare` refuses a selection of test circuits from a suite run, because a fit never uses a test circuit. A part of a `plan()` run has neither key.

`is_analytical_subset(counts)` is true for any file that carries the `lineage` option, whether intact, damaged, or `null`.
A file without a `lineage` key is treated as an original run for publication and as unannotated for scoring.
The realism table never counts an analytical subset as a new acquisition or a duplicate attempt, and a hardware subset gets the reason `analytical_subset`.
A damaged lineage container (including `null`), an invalid `op`, a missing or malformed `root_counts_sha256` or `parent_counts_sha256`, or a first-level split without `root_programs` whose root and parent differ is refused before further selection, splitting, or fitting (whereas missing or invalid split parameters such as `seed` or `fraction` omit the split keys on further selection).
For restrictions, the realism table follows every valid digest in the lineage (such as `root_counts_sha256` and `parent_counts_sha256`, across subset chains) and any unique `attempt_id`, collecting restrictions from all matching sources (including separate attempts that target a subset digest).
For positive publication permission by submission ID alone (with no counts digest on the attempt), the builder walks every loaded ancestor subset (verifying each subset's lineage, non-subset declared root, optional `selected_circuits` and normalized `program_hashes`, cross-ancestor `root_programs` consistency across all loaded ancestor circuits even when the original is absent, rejection of selection-only split fields on `op: "split"`, rejection of unprefixed split parameters `fraction`, `seed`, and `algorithm` and impossible self/root/parent split identities on `op: "select"`, source consistency including saved `device_type` fallback, loaded split half, exact circuit/shot/histogram equality against loaded selection parents and split halves, inherited split metadata against loaded split and selection parents, full circuit set/program/shot/upper-bound checks against loaded split parents, and full `root_programs`/circuit evidence against loaded originals while keeping the synthetic flipped-label `split_other_partition_sha256` out of root counts) and also aggregates explicit digest claims, restriction-link digests (`linked_counts_sha256`), linked IDs (`linked_attempt_ids`), and malformed-claim markers or malformed link fields (`has_invalid_counts_claim`) per unique submission and per unnamed submission component (including loaded originals linked through `linked_attempt_ids`) across raw attempts, saved rows, and stubs. The same validated lineage check (plus source consistency and whole-submission non-conflict checks for raw claims) also gates physical submission ID assignment on saved acquisitions. An unloaded intermediate parent therefore leaves the submission ID ambiguous for an ID-only permission; include the intermediate file or record the exact original counts digest on the permission attempt.
**Input conditions for raw attempts and live counts.** Positive hardware permission requires explicit `publication_permitted: true` on the hardware counts file or on a physically linked raw attempt copy. One copy's counts digest never combines with another copy's positive permission, and an exact digest never overrides a conflicting unique `attempt_id`. Only the eight historical early IBM acquisitions (`no_counts` stubs excluded) receive default hardware permission. Publication permission changes or denials stay separate from physical identity and never add `contradictory_attempt` on their own. Conflicting device, explicit `scheduled_role` (ignoring `scheduled_role_unspecified` placeholders), UTC `run_at`, `profile_id`, `profile_fingerprint`, invalid claims, or prior submission conflicts block physical ID assignment.

**Placeholders and live merges.** Before selecting live sources or indexing claimants, the builder resolves unnamed multi-completion components and whole-submission named summaries. When an unnamed submission carries multiple distinct explicit completions alongside an unspecified placeholder copy, each surviving explicit copy receives every non-placeholder restriction before the placeholder is retired. Those transferred restrictions cover denials, linked IDs, linked and extra digests, explicit roles, explicit hardware evidence, and explicit reasons, including `contradictory_attempt` when a placeholder claims more than one direct digest. A retired placeholder never authorizes publication or creates an extra claimant. A single-completion placeholder keeps bridging its component across live and saved forms. Raw attempts with non-unique `attempt_id` values (such as legacy `sha256:` digests) hash by canonical substitute payload separately from saved stubs so raw and saved records never cross-link by legacy alias. When a live counts file matches a saved acquisition with a conflicting device or UTC `run_at`, the merge flags `contradictory_attempt` and retains the verified live identity. Unresolved secondary direct claims and un-reconcilable ID-only conflicts stay in the inventory as pending stubs with their direct claims intact (never demoted into restriction links).

**Retained fields in saved inventories.** A saved `no_counts` stub stores its primary direct digest claim in `counts_sha256`, additional direct digest claims in `extra_counts_sha256`, and restriction-only digests in `linked_counts_sha256`. Restriction links join transitive denial closure and collision checks without becoming acquisition evidence, inheriting the historical IBM exception, affecting overlap counts, or authorizing publication. Secondary direct claims on saved acquisitions stay separate from `linked_counts_sha256` so fixed-point hardware evidence survives private reloads before public scrubbing. `attempt_row()` keeps `planned_at` separate from `run_at`, derives omitted dates from UTC `planned_at` before `run_at`, and validates UTC timestamps including overflow on load. It persists normalized `profile_id` and `profile_fingerprint`, treats omitted, blank, or case-insensitive `"unknown"` device strings as non-conflicting, and retains any non-missing device and any sole valid `run_at` across merges. Saved `sha256:` substitute IDs normalize case and surrounding whitespace before matching, whereas saved `linked_attempt_ids` must contain only valid `att_<16 hex>` strings. The shared validator treats any record with explicit `no_counts` or with neither `counts` nor `run_counts` as a non-acquisition stub. Optional boolean markers (`status_unspecified`, `scheduled_role_unspecified`, `source_unspecified`, `has_invalid_counts_claim`, `ambiguous_claimants`, and `has_unresolved_id_only`) are omitted when false, and the validator accepts explicit `false` or JSON `null` as inactive while rejecting non-boolean values. Machine-managed placeholder markers (`status_unspecified`, `scheduled_role_unspecified`, `source_unspecified`) are written only by `attempt_row()` on omitted fields (do not add them by hand).

**Reconciliations and public filtering.** An anonymous saved acquisition may record a unique submission ID in `reconciled_attempt_ids` (a duplicate-free subset of `linked_attempt_ids`) only when the final post-restriction conflict state is clean and the submission unambiguously matches that single anonymous target. A recorded reconciliation confers neither physical identity nor publication permission. Any new conflict invalidates stale entries, and assigning a physical `attempt_id` retires all entries. When an anonymous acquisition has competing claimants, the builder marks that acquisition with optional `ambiguous_claimants: true` (valid only on an anonymous acquisition) and stamps the smallest applicable `run_counts` target on retained stubs after final merging. When an un-reconcilable ID-only submission conflicts with an anonymous acquisition, the builder marks the retained named stub with optional `has_unresolved_id_only: true`. That marker requires a valid unique `att_<16 hex>` `attempt_id` on a non-acquisition stub (explicit `no_counts` or neither `counts` nor `run_counts`). Pure exact-digest conflicts and compatible ID-only copies leave that marker unset so they stay deduplicated to one attempt across `rows`, `early_rows`, and split lists while genuine unresolved ID-only conflicts remain visible through reloads. Before public serialization, known private acquisition digests are stripped from secondary fields (limiting the train-split `counts` exemption to the two committed historical pairs) and from stubs (promoting any remaining non-private digest from `extra_counts_sha256` into `counts_sha256` and recomputing scrubbed public `run_counts` targets). Unpermitted or denied rows are omitted from public output; record live-run denials on the attempt record in the counts folder.

**Direct reports and website parity.** `summary_counts()`, `markdown()`, and `scripts/build_site.py` all call the shared `reconcile_direct_report_rows()` entry point (`site_hardware_rows()` wraps it for the site). They compute public totals solely from the emitted rows with no hidden inputs. When `scripts/build_site.py` loads the table JSON, it validates each row and stops with an error on an invalid field. The shared entry point does these steps in this order.

1. Reconcile the publication permissions across `rows` and `early_rows`, and propagate hardware evidence with fixed-point direct hardware closure. The closure follows direct counts digests and valid unique `attempt_id`s, and ignores `linked_attempt_ids` and `linked_counts_sha256`. If the closure changes an acquisition, reconcile the permissions again.
2. Capture the ID-only stub evidence before deduplication.
3. Validate each copy, then merge the copies of each acquisition and each stub. `_unique_rows()` calls `_saved_row_field_error()` on each copy of a group, also when the group has only one copy. This validation includes string IDs (`att_<16 hex>` in the ID lists), a `run_at` that converts to UTC, and a string in each non-missing `device`. An invalid copy gives the merged row the reason `contradictory_attempt`. The merge goes within each list first, and then across `rows` and `early_rows` with `early_rows` precedence.
4. Apply matched stub restrictions to the acquisitions, while respecting `calibration_binding == "bound"`, full reconciliation compatibility checks, and per-acquisition `ambiguous_claimants`.
5. Reconcile distinct physical acquisitions that share one unique `attempt_id`: flag `contradictory_attempt` and propagate the worst completion.
6. Repeat the hardware closure of step 1. If the closure changes an acquisition, reconcile the permissions again.

After these steps, each report filters the reconciled rows in its own way.

- `summary_counts()` calls `_without_superseded_stubs()` directly on the reconciled rows.
- `markdown()` first keeps only the permitted rows with no conflict between `source` and `device_type`. It then calls `_without_superseded_stubs()` on these rows.
- `site_hardware_rows()` keeps only the permitted QPU acquisitions that did not fail. It does not call `_without_superseded_stubs()`, because no stub is an acquisition.

`_without_superseded_stubs()` filters both lists symmetrically and keeps each surviving acquisition in its original list. The stub restrictions of step 4 come before each of these filters, so a hidden superseded stub still restricts its acquisition.

If a restricted analytical subset (whether restricted on the subset or via a separate attempt targeting its digest, and whether lineage is intact or damaged) carries a damaged lineage with no valid link at all (even when no acquisitions exist), fails to match a validated acquired or saved run when acquired or saved runs exist (a match only to a `no_counts` attempt does not clear it), conflicts with a matched run's device, calibration, parseable UTC `run_at`, or available original circuit evidence (verifying exact histograms for non-split selections and per-outcome upper bounds for verified splits), or matches multiple acquisition groups ambiguously when lineage is damaged or an intermediate file in a multi-step chain is missing, the builder raises `NoiseVaultError` before writing results.
A fitted profile keeps the root and, for a verified split, the split identity and the two digests of the fitted split half in `split_counts` and `split_other_counts` (which must differ).
It also keeps the names of all circuits in the fit input file (`input_circuits`), and the name, program hash, shots, and histogram hash of each fitted circuit ([Profile format](profile-format.md#unmodeled-error)).
`nv score` uses that record to detect a score on the training shots.
When the complete circuit map of the run is present (on the fitted counts, the unsplit root, a first-level split, or via `root_programs`), every fitted name and program must appear in that map and agree.
The other half of the fitted split keeps its test only when every check below passes, for a split half and for a selection of one at any depth.

1. The split parameters of the scored counts give their `split_id`, and that `split_id` is the `split_id` of the fit.
2. The scored counts have the other `partition`, and their split parent is neither the fitted counts nor the fitted split half.
3. The scored half differs from both digests of the fitted split half, also with the other `partition` label. A scored selection carries two different split digests, and neither of them is a digest of the fitted split half.
4. No scored circuit with a fitted name or program has the same histogram as that fitted circuit.
5. Each such circuit has a shot count consistent with a possible total that `split` could divide into the fitted shots and the scored shots. For example, a split at 0.5 of 4,000 shots gives 2,000 shots to each half, so a scored circuit with 1,000 shots fails this check, whereas an odd total such as 3,999 can divide into 2,000 and 1,999 shots.

Outside a verified opposite split half, counts with a `lineage` key (intact, damaged, or `null`) give `"reused"` on every fitted program whenever they come from the same run (time, calibration, and device), link to the fit by any lineage digest or `split_id`, or copy a fitted histogram.
When selecting the fit's recorded `input_circuits` (or `fit_circuits` on an older profile) from the scored counts reproduces `fit.counts` exactly, or when a derived fit's `root_counts` differs by one hexadecimal digit from the scored run on the same run and every fitted circuit histogram matches, overlapping programs also give `"reused"` while held-out circuits keep their test.
A partial fit record that lacks `root_counts` still gives `"reused"` when its remaining split digests, `split_id`, fitted histograms, exact input selection, or same-run lineage show overlap.
Genuine seven-field legacy fits warn `"unknown"` on same-device or same-calibration candidates without an exact or surviving link (even at another run time), and unannotated counts without a `lineage` key warn `"unknown"` on same-run candidates when reuse is not established while an unannotated run at another time gives no warning for a complete fit.
Genuine disjoint selections of held-out circuits keep their test.

The histogram check can withhold a genuine test.
Two genuine split halves can give the same histogram on one circuit by chance, most often on a circuit with few outcomes, such as a circuit whose shots all give one outcome.
The score then gives `"reused"` and no test.

These checks catch accidental reuse, a changed `partition` label, a changed `split_id` alone, a damaged lineage record on a same-run or linked file, corrupted split parameters, shot totals incompatible with any split of the fitted circuit, a changed `root_counts` on a fit whose input selection reproduces `fit.counts` (or a derived fit whose `root_counts` differs by one hexadecimal digit on the same run with all fitted histograms matching), and a copied training histogram.
A two-digit edit to `root_counts` on a deeper selection (or a single-digit edit on a split fit scored against the unsplit original), coordinated multi-field edits that leave shot counts consistent with a possible total, or arbitrary replacement histograms cannot be separated without the original split parent and a deterministic replay of the split.

## Errors

`load_counts` raises `nv.CountsError` (a `ValueError` subclass) naming the file, field, and fix hint whenever validation fails or duplicate JSON keys appear.
It raises `OSError` when a file cannot be read.
