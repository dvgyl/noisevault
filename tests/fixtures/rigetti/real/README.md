# Real Rigetti payloads

This folder holds three Apache-2.0 instruction set architecture (ISA) fixtures from `rigetti/qcs-sdk-rust` at commit `20154bfcc610`.
`NOTICE` at the repository root records the upstream source and license for each file.

- `qcs-isa-Aspen-8.json` describes Aspen-8 with 32 architecture nodes, 30 active qubits, and 38 edges.
- `aspen_9_isa.json` describes Aspen-9 with 32 architecture nodes, 32 active qubits, and 38 edges.
- `aspen-m-3.json` describes Aspen-M-3 with 80 architecture nodes, 79 active qubits, and 106 edges.

`expect.json` stores expected profile properties for each bundled file.
Those values come directly from the raw JSON architecture, instructions, and benchmarks rather than from `from_rigetti()`.
`tests/test_real_payloads.py` imports every bundled fixture offline, checks each expected value, and runs `nv check` when a simulator framework exists.

## Private live captures

Rigetti QCS terms of service forbid public redistribution of live service outputs, so keep live QCS captures out of this repository.
Put each live capture in a private folder under `<private>/rigetti/<device>-<date>/isa.json` and set `NOISEVAULT_REAL_PAYLOADS=<private>`.

1. Fetch and save the ISA JSON from QCS.

   ```python
   from qcs_sdk.qpu.isa import get_instruction_set_architecture

   isa = get_instruction_set_architecture("Ankaa-3")
   ```

2. Create a folder named `<device>-<date>`, such as `ankaa-3-2026-11-01`, and write `isa.json(pretty=True)` into `isa.json`.
3. Optionally add an `expect.json` file inside that folder to pin expected profile keys.

   ```json
   {"id": "rigetti_ankaa-3", "num_qubits": 84, "calibrated": ["iswap", "rx"]}
   ```

Each private payload must import with at least one calibrated gate record and one readout error.
A `fingerprint` pins the numerical physics of the profile, while an `artifact_hash` also pins `provenance` and the NoiseVault version.
