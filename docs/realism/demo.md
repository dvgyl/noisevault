# Realism table demo

Each row scores a profile on counts from one run with `nv compare`.
A factor multiplies the error rates of the profile, so x2 means about twice the errors.
A factor of 1 leaves the calibration error rates unchanged. It does not prove that the calibration is accurate.
TVD (total variation distance) measures how far two probability distributions are apart.
The gate factor, readout factor, and fit column come from the training split.
The held-out column scores unseen test circuits on the fixed fitted forecast.
A p-value below 0.01 means two factors do not explain every circuit.
High shot counts give the fit test high statistical power, so small mismatches produce small p-values.

Every row is simulated.
The counts come from a profile with known factors, not from a device.
The status column gives the factors that the simulation used.

| Device | Vendor | Technology | Date | Evidence | Split | Gate factor (95% interval) | Readout factor (95% interval) | Profile TVD -> fitted TVD | Held-out score | Fit | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `google_weber` | google | superconducting | 2021-11-04 | simulated | no held-out split | x1.14 (1.05 to 1.24) | x1.49 (1.39 to 1.59) | 0.0293 -> 0.0097 | unavailable (no held-out split) | within shot noise (p = 0.19) | simulated, x1.1 gates, x1.5 readout |
| `ibm_kingston` | ibm | superconducting | 2026-04-16 | simulated | no held-out split | x1.95 (1.58 to 2.35) | x1.22 (1.05 to 1.39) | 0.0130 -> 0.0076 | unavailable (no held-out split) | within shot noise (p = 0.51) | simulated, x1.6 gates, x1.2 readout |
| `ibm_kingston` | ibm | superconducting | 2026-04-23 | simulated | no held-out split | x2.27 (1.86 to 2.73) | x1.39 (1.2 to 1.58) | 0.0162 -> 0.0087 | unavailable (no held-out split) | within shot noise (p = 0.17) | simulated, x2.2 gates, x1.3 readout |
| `quantinuum_h1-1` | quantinuum | trapped ion | 2025-05-03 | simulated | no held-out split | x1.26 (0.832 to 1.76) | x1.11 (0.874 to 1.37) | 0.0071 -> 0.0065 | unavailable (no held-out split) | within shot noise (p = 0.065) | simulated, x1.3 gates, x1 readout |

The JSON file beside this page holds each value with six significant digits.
