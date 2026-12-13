# Realism table

Each row scores a profile on counts from one run with `nv compare`.
A factor multiplies the error rates of the profile, so x2 means about twice the errors.
A factor of 1 leaves the calibration error rates unchanged. It does not prove that the calibration is accurate.
TVD (total variation distance) measures how far two probability distributions are apart.
The gate factor, readout factor, and fit column come from the training split.
The held-out column scores unseen test circuits on the fixed fitted forecast.
A p-value below 0.01 means two factors do not explain every circuit.
High shot counts give the fit test high statistical power, so small mismatches produce small p-values.

- **Count 1 (hardware-scored vendors)** is 1 vendor.
- **Count 2 (interval-qualified)** covers 0 vendors, 0 devices, and 0 technologies.
- **Deduplicated totals** cover 3 dates, 8 runs, 3 devices, and 1 vendor.

| Device | Attempted | Acquired | Scored | Permitted | Qualified | Two-sided | One-sided | Spare | Dates | Runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ibm_fez` | 4 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 2 | 4 |
| `ibm_kingston` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 2 |
| `ibm_marrakesh` | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 2 |

No weekly split-recorded runs qualify for the main table yet.

## Early runs (suite v1, no held-out split)

These early hardware runs used suite v1 or had no recorded held-out split.
They are descriptive rows only and stay outside Count 2.

| Device | Vendor | Technology | Date | Evidence | Split | Gate factor (95% interval) | Readout factor (95% interval) | Profile TVD -> fitted TVD | Held-out score | Fit | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ibm_fez` | ibm | superconducting | 2026-11-09 | class A (per-shot) | no held-out split | x1.75 (1.36 to 2.19) | x0.859 (0.515 to 1.3) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0) | descriptive (early run) |
| `ibm_fez` | ibm | superconducting | 2026-11-09 | class A (per-shot) | no held-out split | x2.77 (1.78 to 3.93) | x0.793 (0.583 to 1.04) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0.0025) | descriptive (early run) |
| `ibm_fez` | ibm | superconducting | 2026-11-12 | class A (per-shot) | train only | x0.936 (0.883 to 0.994) | x0.967 (0.616 to 1.41) | - | unavailable (not recorded) | two factors do not explain every circuit (p = 0.0025) | descriptive (early run) |
| `ibm_fez` | ibm | superconducting | 2026-11-12 | class A (per-shot) | train only | x1.04 (0.981 to 1.1) | x0.902 (0.68 to 1.16) | - | unavailable (not recorded) | two factors do not explain every circuit (p = 0) | descriptive (early run) |
| `ibm_kingston` | ibm | superconducting | 2026-11-09 | class A (per-shot) | no held-out split | x1.78 (1.32 to 2.36) | x1.44 (0.637 to 2.59) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0) | descriptive (early run) |
| `ibm_kingston` | ibm | superconducting | 2026-11-09 | class A (per-shot) | no held-out split | x3.24 (1.23 to 6.01) | x0.83 (0.456 to 1.33) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0) | descriptive (early run) |
| `ibm_marrakesh` | ibm | superconducting | 2026-11-10 | class A (per-shot) | no held-out split | x1.66 (1.35 to 2.02) | x1.46 (1.07 to 1.92) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0) | descriptive (early run) |
| `ibm_marrakesh` | ibm | superconducting | 2026-11-10 | class A (per-shot) | no held-out split | x2.12 (0.949 to 3.98) | x0.898 (0.525 to 1.4) | - | unavailable (no held-out split) | two factors do not explain every circuit (p = 0) | descriptive (early run) |

The JSON file beside this page holds each value with six significant digits.
