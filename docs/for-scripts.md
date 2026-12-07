# NoiseVault for scripts and automation

This page defines the command contract, exit statuses, and JSON output keys for shell scripts, CI jobs, and other automated tools.

## Rules of each command

- **Standard output holds data only.** Progress spinners, warnings, hints, and errors go to standard error.
- **`--json` prints one JSON value** on standard output with no color and no wrapping. Human text output can change layout between releases.
- **No command prompts interactively.** Every CLI command exits without waiting for input.
- **Exit statuses follow one convention.**

  | Status | Meaning |
  | --- | --- |
  | 0 | Command succeeded. |
  | 1 | Runtime error, or a failed check (`nv check`, `nv validate --strict`). |
  | 2 | Invalid command line, such as a missing argument. |

- **Errors print on standard error** as one line starting with `error:`, followed by an optional `hint:` line and, for vendor import errors, a `report:` URL.
- **Every profile has a physics fingerprint** (`nv:` plus 12 hex digits in short form). Record it next to every automated result.
- **Only `nv pull` and `nv history` (with default `--source ibm`) use the network.** Every other command runs offline.

```text
$ nv show no_such_device --json
error: no profile with id 'no_such_device'
hint: run nv list to see every profile you can load offline
$ echo $?
1
```

## Commands and JSON output

| Command | Purpose | Top-level JSON keys |
| --- | --- | --- |
| `nv list --json` | List offline profiles | Array of objects with `ref`, `id`, `date`, `calibrated_at`, `technology`, `vendor`, `num_qubits`, `processor`, `source_kind`, `data_kind`, `license`, `redistributable`, `location`, `fingerprint` |
| `nv show REF --json` | Inspect one profile | Identity and medians `ref`, `id`, `calibrated_at`, `vendor`, `processor`, `technology`, `num_qubits`, `connectivity`, `natives`, `median_t1_us`, `median_t2_us`, `median_readout_error`, `median_p1_given_0`, `median_p0_given_1`. Diagnostics and provenance `zero_readout_qubits`, `disabled_qubits`, `unusable_qubits`, `value_ages`, `provenance`, `fingerprint`, `short_fingerprint`, `assumptions`, `notes`, `effects`, `unmodeled_error`, `unmodeled_note`. |
| `nv diff A B --json` | Diff two profiles | `before`, `after`, `before_fingerprint`, `after_fingerprint`, `identical`, `time_delta_seconds`, `medians`, `qubits`, `pairs`, `newly_disabled`, `reenabled`, `pairs_added`, `pairs_removed`, `qubits_added`, `qubits_removed`, `warnings` |
| `nv history DEVICE --from DATE --to DATE --json` | Table of calibrations over time | `device`, `source`, `from`, `to`, `step_seconds`, `calibrations`, `columns`, `rows` |
| `nv check REF --json` | Verify framework exports | `profile_id`, `fingerprint`, `passed`, `layout`, `shots`, `seed`, `circuits`, `frameworks`, `skipped`, `failed`, `note` |
| `nv compare REF COUNTS --json` | Fit error factors and score held-out circuits | Core fit keys `profile_id`, `fingerprint`, `calibration`, `counts`, `source`, `backend`, `run_at`, `calibration_age_hours`, `qubits`, `circuits`, `gates`, `readout`, `deviance`, `dof`, `dispersion`, `p_value`, `resamples`. Qualification and split keys `impossible_shots`, `unresolved_shots`, `fit_on`, `split_note`, `held_out`, `qualification`, `ruled_out`, `notes`, `note`, optional `written`. |
| `nv score REF... COUNTS --json` | Rank profiles as forecasts | `counts`, `source`, `backend`, `run_at`, `qubits`, `evidence_class`, `qualification`, `models`, `paired`, `floor`, `zero_readout_qubits`, `probes`, `wide` |
| `nv schema` | Print profile JSON Schema | The JSON Schema object itself |

`nv pull`, `nv cite`, `nv validate`, and `nv doctor` print plain text, and `nv history` prints CSV without `--json`.
Missing or non-finite values serialize as `null`, such as the log score of a ruled-out profile (`ruled_out > 0`) or suppressed p-values on hardware Class C runs.

Inside `qualification`, NoiseVault reports `count_origin`, `evidence_class`, `route`, `device_type`, `calibration_binding`, `completion`, `split_valid`, `interval_eligible`, and `ineligible_reasons`.
In `nv score --json`, each entry of `models` includes `left_out` (each skipped circuit's `name` and `reason`).
`probes` holds the [probe report](scoring.md#probe-circuits-and-what-a-score-leaves-out) for the top profile or `null`, and `wide` holds the [wide-circuit report](wide-and-detectors.md) when `--wide` is passed.

## Gate a CI job on a score

This shell snippet fails if the profile is ruled out or its excess sits above the 95% shot-noise reference.

```bash
nv score ibm_kingston@2026-04-15 run.counts.json --json > score.json || exit 1
python - <<'EOF'
import json, sys

best = json.load(open("score.json"))["models"][0]
ruled_out = best["ruled_out"] > 0
beyond_noise = not ruled_out and best["excess"] > best["excess_noise_95"]
print(best["ref"], "ruled out" if ruled_out else f"excess {best['excess']:.5f}")
sys.exit(1 if ruled_out or beyond_noise else 0)
EOF
```

`models` is ordered best first, and `excess_noise_95` is the 95th percentile of shot noise for an exact model.

## Call the same API from Python

Every CLI command mirrors a Python function whose result exposes `to_dict()` (matching `--json`) and `summary()` (matching text output).

```python
import noisevault as nv
from noisevault.counts import plan, simulate

profile = nv.load("ibm_kingston@2026-04-15", expect="nv:609c845ed934")
counts = simulate(profile, plan(profile), shots=2000, seed=1)

forecast = profile.score(counts)
print(forecast.ruled_out, forecast.to_dict()["circuits"][0]["name"])
# 0 ghz_chain
```

Pass `expect=` to `nv.load` so any fingerprint drift stops execution immediately.
