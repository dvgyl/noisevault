# The calibration of a device over time, as one table

`nv history` collects calibrations of one device over a date range and writes every qubit and gate value into one table for plotting or analysis.

## One command

Query IBM's public endpoint for `ibm_fez` at the start of each day with no account required.

```bash
nv history ibm_fez --from 2026-11-01 --to 2026-11-03 -o fez.csv
```

```text
ibm_fez from 2026-11-01T00:00:00Z to 2026-11-03T00:00:00Z, every 1 day (ibm)
3 calibrations, 9,055 values
  2026-10-31T23:49:19Z  nv:a75951ec747b
  2026-11-01T23:54:11Z  nv:2b6419ca592e
  2026-11-02T23:26:55Z  nv:dff94053d8ae
saved: fez.csv
```

The first rows of `fez.csv` look like this.

```text
device,calibrated_at,fingerprint,kind,gate,qubit_a,qubit_b,value,unit
ibm_fez,2026-10-31T23:49:19Z,nv:a75951ec747b,t1,,0,,42.0786442417,us
ibm_fez,2026-10-31T23:49:19Z,nv:a75951ec747b,t1,,1,,215.401801498,us
ibm_fez,2026-10-31T23:49:19Z,nv:a75951ec747b,t1,,2,,147.143895332,us
```

Without `-o`, `nv history` writes CSV to standard output, and `--json` emits one JSON object (`device`, `source`, `from`, `to`, `step_seconds`, `calibrations`, `columns`, `rows`).
`--step` sets the sampling interval (`1d` default, `12h`, or `30m`), deduplicating repeated calibrations automatically.
Because each step fetches the calibration active at that timestamp, the first returned calibration can precede `--from`.

## Columns

| Column | Content |
| --- | --- |
| `device` | Profile id such as `ibm_fez`. |
| `calibrated_at` | Calibration timestamp in ISO 8601 UTC format. |
| `fingerprint` | Short fingerprint (`nv:` plus 12 hex digits) accepted by `expect=`. |
| `kind` | `t1`, `t2`, `p1_given_0`, `p0_given_1`, `gate_error` (average infidelity), or `gate_duration`. |
| `gate` | Gate name (`sx`, `cz`), blank for qubit properties. |
| `qubit_a` | Qubit index, or first qubit of a two-qubit gate. |
| `qubit_b` | Second qubit of a two-qubit gate, blank for 1-qubit entries. |
| `value` | Numeric value. |
| `unit` | `us` for T1 and T2, `ns` for durations, blank for probabilities and infidelities. |

Device-wide fallback values are omitted from the table, and per-metric timestamps stay summarized in `provenance.extra["value_times"]` rather than as an extra column.

## Sources

| `--source` | Input | Network |
| --- | --- | --- |
| `ibm` (default) | IBM's public endpoint, one pull per step | Yes |
| `offline` | Local bundled and vault profiles within the date range (`--step` ignored) | No |
| `archive` | Local parquet file of the [IBM calibration archive](data-sources.md#ibm-calibration-archive-on-hugging-face) via `--archive FILE` | No |

```text
import noisevault as nv

path = "data/train-00000-of-00001.parquet"
table = nv.history("ibm_fez", "2026-06-01", "2026-06-30", source="archive", archive=path)
print(table.summary())
```

## Load the table in pandas

This offline example exports the bundled `ibm_fez` calibration and pivots T1 across qubits.

```python
import noisevault as nv
import pandas as pd

nv.history("ibm_fez", "2025-01-01", "2025-12-31", source="offline").to_csv("fez.csv")

frame = pd.read_csv("fez.csv", parse_dates=["calibrated_at"])
t1 = frame[frame.kind == "t1"].pivot(index="calibrated_at", columns="qubit_a", values="value")
print(t1.shape)
print(round(t1[0].iloc[0], 1))
# (1, 156)
# 48.8
```

`nv.history(...)` mirrors the CLI and returns an object with `rows`, `to_csv(path=None)`, `to_dict()`, and `summary()`.

## Limits

- **Rate and step limit.** `--source ibm` waits 0.5 s between steps and allows at most 400 steps per call. Increase `--step` (such as `7d`) for longer spans.
- **Retired devices.** IBM's public endpoint drops retired devices like `ibm_torino`. Use `--source offline` or `--source archive` instead.
- **Per-metric age.** Individual IBM metrics can be days older than `calibrated_at` ([Limits of the data](limitations.md#limits-of-the-data)).
- **Atomic failure.** Any failed step stops the command and writes no partial file.
