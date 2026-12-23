# The realism study

This study measures how accurately a NoiseVault profile forecasts counts from the hardware it describes.
[PLAN.md](PLAN.md) locks the questions, models, scoring rules, and primary comparisons before test scoring, with dated entries for later additions.

## Scripts

Run each script from the repository root with NoiseVault installed.

| Script | Input | Output |
| --- | --- | --- |
| `python -m study.derive FOLDER --out results` | Counts files with companion `.profile.json` files | Writes `fits.json`, `fits.md`, `table.json`, and `table.md` |
| `python -m study.analyze FOLDER --out results --cache calibrations` | Campaign counts folder | Writes `analysis.json` and `analysis.md` with model scores and paired tests |
| `python -m study.summarize results/analysis.json --out results` | `analysis.json` | Writes `summary.json` and `summary.md` with device-week estimates and careful rules |
| `python -m study.archive PARQUET --out results` | IBM calibration archive parquet file | Writes `archive.json` and `archive.md` summarizing recalibration intervals and metric ages |
| `python -m study.archive_steps PARQUET` | Same parquet file | Prints 1-, 3-, and 7-day drift, rank correlation, update gaps, and regression to the mean |
| `python -m study.archive_vendor PARQUET` | Parquet file and network access | Prints how often archive values match IBM's public endpoint at 12 random times |
| `python -m study.archive_zeros PARQUET` | Same parquet file | Prints stated `0` readout rates by device, month, and trailing 7 days |
| `python -m study.archive_tables FOLDER --out FILE` | Four-table IBM history folder | Writes one parquet table and prints dropped and kept row counts |
| `python -m study.error_rates` | None (null simulations) | Prints false-confirmation rates of the planned test and its careful rule |
| `python -m study.layout_history PARQUET --device ibm_kingston` | Same parquet file | Compares single-day and 7-day history chains on next-day errors |
| `python -m study.score_checks unseen` | None (two-circuit simulations) | Prints false normal-diagnostic alarms, descriptive winners, and plain normal-test verdicts when most jobs miss a rare outcome |
| `python -m study.score_checks hidden` | None (one-circuit simulations) | Prints the same rates when one high-impact rare outcome hides among others, with and without pooling |
| `python -m study.score_checks safe` | None | Prints the smallest mean score difference detectable via the Hoeffding bound |
| `python -m study.score_checks chain PROFILE --chain 1,2,3,4` | Profile, chain, and optional `--fresh` | Prints simulated level and power of the normal diagnostic, and descriptive winners, on the chain circuits |
| `python -m study.correlation_rules` | None (simulated studies) | Compares false confirmations, standard error, and power across five week-correlation rules |
| `python -m study.precision fisher` | Bundled profile (default `ibm_kingston`) | Compares gate-factor relative standard error for deep-fit versus short circuits |
| `python -m study.precision budget` | Bundled profile (default `quantinuum_h1-1`) | Prints budget-constrained designs and short-circuit errors at public prices |
| `python -m study.overrotation` | Bundled profile (default `ibm_kingston`) | Prints noiseless ideal probabilities under systematic `sx` and `x` over-rotation |

Each `NAME.counts.json` needs a matching `NAME.profile.json` in the same folder.
File stems identify the chain (`best-deep`, `median-deep`, `best-trial`, `median-trial`).
Passing `--rows FOLDER` to `study.derive` and `study.analyze` caches per-file results keyed by input files, code, `.github/study-constraints.txt`, and run metadata, while skipping rows with transient `pending` failures.

`study.analyze` fetches older IBM calibrations unless `--offline` is passed, and `--samples N` sets Stim stabilizer samples per Clifford circuit (default `4,000,000`).
Archive scripts require `noisevault[hf]` and `data/train-00000-of-00001.parquet` from `phanerozoic/qiskit-calibration-drift`.

## What the outputs hold

Outputs store only derived numbers (scores, fitted factors, intervals, tests, and ages) with no raw counts, calibration values, filenames, or job IDs.
Counts SHA-256 digests and calibration fingerprints identify each input, and failures record error class names only.

### Fields in `analysis.json`

| Field | Content |
| --- | --- |
| `chain`, `trial` | Chain kind (`best` or `median`) and boolean trial flag. |
| `circuits` | Circuit counts for `all4`, `test4`, `test_near`, `test_far`, and 8-qubit `wide`, excluding `probe` circuits (`axis_*`, `periodic_d*`). |
| `stated` | Stated zero readout probabilities, `zero_on_chain`, ruled-out shots, and unfloored log score. |
| `scores`, `paired` | Per-group model scores, paired tests, log-score `winner`, and any `failures` under `"model (group)"`. |
| `misfit` | Excess minus expected model excess per shot on `test_far` for `locus`, `two_factor`, and `calibration`, plus low-count tail share. |
| `probes` | Baseline `readout` error and measured versus forecast ideal probabilities and wrong-bit fractions for `axis_d64`, `axis_d256`, and `periodic_d*`. |
| `wide_chain_overlap` | Count of 8-qubit chain qubits shared with the 4-qubit chain. |
| `clifford` | Wide Clifford scores and tests including sampling variance (`sampling_ratio`) and `no_verdict` reasons (`few_samples`, `sampling_variance`, `no_variance`). |
| `twirl_check` | Exact versus Pauli-twirled stabilizer log score on each 8-qubit circuit. |
| `fits`, `before` | Fitted factors, distinct calibrations in `averaged(7)`, and prior-week (5 to 9 days earlier) factors for `two_factor_before`. |
| `ages`, `pending` | Calibration and per-metric ages along the `readout` chain, plus any transient lookup failures. |

Transient lookup entries in `pending` use `source_failed` when a historical calibration fetch fails and `no_reply` when the archive returns no calibration record.

When a stale calibration `stale(d)` equals current calibration `C`, their paired comparison reports `identical` with difference `0`.
`analysis.json` also records `shot_checks` (Pearson chi-square tests across normal runs in each device-week, pooling cells under 5 expected shots).
When Stim is missing, `skipped` lists each omitted Clifford circuit.

### The summary

Only IBM runs from the week of 2026-11-16 through the week of 2027-01-04 enter primary estimates.
`summary.md` reports device-week estimates, standard errors, t-tests, Holm corrections, and careful-rule checks (`study/estimate.py`) once a device reaches 4 complete device-weeks.
It also summarizes strata, secondary comparisons, staleness curves, misfit, Clifford metrics, twirl checks, and shot independence.
For probes, it prints `axis_*` growth ratios alongside ideal probabilities for `periodic_d*`.
Trial runs stay out of primary estimates, and verdict counts from early runs, late runs, and trial runs are exploratory.

## Models, weekly runs, and your own counts

`study/models.py` constructs each planned model as a NoiseVault profile, fitting only on `train` circuits identified by `noisevault.suite.role`.
`.github/workflows/ibm-campaign.yml` runs the weekly IBM jobs, and `.github/workflows/study.yml` publishes derived outputs as the `study-results` artifact ([Run the weekly IBM campaign](../docs/recipes.md#run-the-weekly-ibm-campaign)).

To score your own counts without the study scripts, run `nv score` directly.

```bash
nv score ibm_kingston@2026-11-09 other-profile.json kingston.counts.json
```

See [Scoring](../docs/scoring.md) for the scoring rules and paired test.
