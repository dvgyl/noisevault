# Which qubits should my circuit use?

Qubit quality varies widely across a processor.
NoiseVault offers three helpers to pick a clean chain, list qubits to avoid, and smooth rankings across multiple calibration days.

## A chain of good qubits

`suggest_layout(n)` finds a connected chain of `n` qubits minimizing the sum of typical 1Q gate errors, mean readout errors, and adjacent 2Q gate errors.

```python
import noisevault as nv

kingston = nv.load("ibm_kingston@2026-04-15")
print(kingston.suggest_layout(4))
# {0: 148, 1: 149, 2: 150, 3: 151}
```

Pass the result to your framework, for example `initial_layout=list(kingston.suggest_layout(4).values())` in Qiskit.
See [Choose qubits](frameworks.md#choose-qubits) for pair filtering and completeness rules.

## Qubits to avoid

`unusable_qubits()` returns every qubit your circuit should avoid together with the reason.

```python
import noisevault as nv

kingston = nv.load("ibm_kingston@2026-04-15")
for qubit, reason in kingston.unusable_qubits().items():
    print(qubit, reason)
# 112 each of its calibrated 1-qubit gates is disabled or at or past full depolarization
# 120 each of its 2-qubit gates is disabled or at or past full depolarization
# 132 its readout is no better than chance for a prepared 1 (P(0|1) = 0.719)
```

A qubit is marked unusable for any of five reasons.

- The profile disables the qubit.
- Either `P(1|0)` or `P(0|1)` is `0.5` or higher (no better than chance).
- All of its 2-qubit gates are disabled or at or past full depolarization.
- The device has 2-qubit gates, but this qubit has no connected neighbor.
- All of its non-virtual 1-qubit gates are disabled or at or past full depolarization while other qubits have usable ones.

`suggest_layout` skips every unusable qubit and never traverses a 2-qubit gate at or past full depolarization.

## Ranking across several days

Pass earlier calibrations of the same device via `history=` to rank qubits by multi-day medians.
Topology and disabled flags still come from the newest profile.

```text
from datetime import UTC, datetime, timedelta

import noisevault as nv

archive = "train.parquet"
today = datetime(2026, 9, 1, 12, tzinfo=UTC)
newest = nv.from_calibration_archive(archive, "ibm_kingston", at=today)
week = [
    nv.from_calibration_archive(archive, "ibm_kingston", at=today - timedelta(days=d))
    for d in range(7, 0, -1)
]
print(newest.suggest_layout(4, history=week))
```

`nv.typical(profiles)` returns the median profile directly, using the last (newest) profile for structure.

## Selection bias in stated errors

Each stated error comes from one finite-shot measurement, so the lowest values on a single day sit low partly by chance.
In the IBM calibration archive, qubits in the bottom decile of stated `P(1|0)` have next-day medians 2.4 to 3.7 times higher.
Stated `0` readout errors also look favorable, yet they cause `nv score` to rule the profile out on the first hardware flip.
Replace stated zeros with `fez.zero_readouts()` and `fez.floored()`, documented in [Scoring](scoring.md#ruled-out).

Multi-day medians reduce forecast optimism without guaranteeing lower physical error.
Across 29 dates on `ibm_kingston` (June to October 2026, `python -m study.layout_history train.parquet --device ibm_kingston`), 4-qubit chains gave these next-day medians.

| Metric | Single-day chain | 7-day history chain |
| --- | --- | --- |
| Next-day readout error divided by stated readout error | 1.14 | 1.03 |
| Next-day 2Q gate error divided by stated 2Q error | 1.03 | 1.02 |
| Next-day total chain error sum | 0.0273 | 0.0280 |

The history chain beat the single-day chain on 10 dates, trailed on 13, and tied on 6.
Use `history=` when you want the chain's stated errors to be a realistic forecast, not to guarantee lower hardware error.
