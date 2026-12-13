# /// script
# requires-python = ">=3.11"
# dependencies = ["noisevault[braket] @ git+https://github.com/dvgyl/noisevault"]
# ///
r"""Run the nv compare circuits on an Amazon Braket device and save the counts for nv compare.

    uv run \
      https://raw.githubusercontent.com/dvgyl/noisevault/main/scripts/run_on_braket.py \
      iqm_garnet -o garnet-1020.counts.json

uv installs the dependencies listed at the top of this file. In a clone with the ``braket``
extra, run ``python scripts/run_on_braket.py`` with the same arguments.

The script reads the device properties through your AWS account and plans the circuits with
``noisevault.counts.plan``. Each circuit runs in a verbatim box, so the device runs the native
gates as planned, on the planned physical qubits. The script writes a review manifest, shows
the cost in US dollars, and stops. To submit, run the same command with ``--confirm-cost``,
the dollar amount, and the 12-hex manifest hash. When the device supports a program set and the
design fits in one task, all circuits go in one task. Otherwise, or with ``--single-task``, each
circuit is one task. The script saves the task ids
before it waits. If the wait stops, run the same command again. The script then collects the
saved tasks and submits nothing.

Braket has no gate-level delay op. Thus the script plans from the calibration without its gate
durations, and the plan holds no delay. The counts bind to that calibration, which the script
saves beside the counts file. Idle error during the gates of other qubits goes into the gate
factor that ``nv compare`` fits.

``--suite`` runs the deep circuit set of ``noisevault.suite.suite`` in place of the ``nv compare``
circuits. ``--budget USD`` runs the circuits and shots that ``noisevault.design.design`` picks
for at most USD. It uses the task price of the selected submission layout.

A run of a paid series gives ``--tests 2`` and ``--slot-id``, usually with ``--budget``. Every
paid scheduled or spare run needs them, also without ``--budget``. Give ``--role trial`` for
another design. Its two test circuits are the middle fixed-stream test and the closest
fresh-stream test of ``noisevault.design.select_paid_tests``, and the circuits go in the order of
``noisevault.design.permute_circuits``. The device and the slot give the fresh-stream seed and
the order seed, so the confirmation builds the same circuits in the same order. The manifest,
the attempt record and the counts file record the seeds, the permutation and its inverse.

``--local PROPERTIES`` runs the circuits on the free Braket ``LocalEmulator`` of a saved
properties file, with no AWS account. The emulator refuses a non-native gate and an unconnected
pair, as the device would.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import sys
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noisevault as nv  # noqa: E402
from noisevault import gates  # noqa: E402
from noisevault._jobfile import BINARY, Owned, beside, create, line  # noqa: E402
from noisevault.compare import _bind  # noqa: E402
from noisevault.counts import (  # noqa: E402
    _RUN_RULES,
    COUNTS_FORMAT,
    MeasuredCounts,
    PlannedCircuit,
    plan,
    program_hash,
)
from noisevault.design import (  # noqa: E402
    MIN_SHOTS,
    Design,
    design,
    permute_circuits,
    select_paid_tests,
)
from noisevault.design import Price as DesignPrice  # noqa: E402
from noisevault.errors import (  # noqa: E402
    NoiseVaultError,
    install_hint,
    parse_json,
    plural,
    qubit_loci,
)
from noisevault.profile import Profile, file_bytes, ref_on_day, write_atomically  # noqa: E402
from noisevault.reference import MAX_QUBITS  # noqa: E402
from noisevault.suite import TEST_SEED, role, suite  # noqa: E402

DEFAULT_SHOTS = 4000
DEFAULT_TESTS = 2
LABEL = 16
PROGRAM_SET = "braket.ir.openqasm.program_set"
OPENQASM = "braket.ir.openqasm.program"
PRICING = "https://aws.amazon.com/braket/pricing/"
CONSOLE = "the Amazon Braket console"
MANIFEST_SCHEMA = "nv_braket_manifest_1"
ATTEMPT_SCHEMA = "nv_braket_attempt_1"
ROLES = ("scheduled", "spare", "trial", "early")
SERIES_RULE = "nv_paid_series_1"
SERIES_TESTS = 2
# Seconds to wait before each read of the device after the run.
CAPTURE_DELAYS: tuple[float, ...] = (0.0, 30.0, 120.0)
# How long after the end of the run a later collection may still read the device again.
RECAPTURE_WINDOW = timedelta(hours=24)
# Device parameter schemas that have no error mitigation field, so a run on them is unmitigated.
NO_MITIGATION_SCHEMAS = frozenset(
    {
        "braket.device_schema.iqm.iqm_device_parameters",
        "braket.device_schema.rigetti.rigetti_device_parameters",
        "braket.device_schema.oqc.oqc_device_parameters",
    }
)

GARNET = "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
EMERALD = "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald"
CEPHEUS = "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q"
IBEX = "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1"
FORTE = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"


@dataclass(frozen=True)
class Price:
    task: Decimal
    shot: Decimal


# Amazon Braket on-demand prices in US dollars, from PRICING.
PRICES = {
    GARNET: Price(Decimal("0.30"), Decimal("0.00145")),
    EMERALD: Price(Decimal("0.30"), Decimal("0.00160")),
    CEPHEUS: Price(Decimal("0.30"), Decimal("0.000425")),
    IBEX: Price(Decimal("0.30"), Decimal("0.0235")),
    FORTE: Price(Decimal("0.30"), Decimal("0.08")),
}

# The most shots of one task or program set, from Braket quotas, when device properties allow more.
TASK_SHOTS = {
    GARNET: 20_000,
    EMERALD: 20_000,
    IBEX: 2_000,
}

PINNED_SINGLE_TASK: frozenset[str] = frozenset({IBEX})
MAX_NATIVE_GATES: Mapping[str, int] = {FORTE: 2_000}

_MISSING = object()
_HASH12 = re.compile(r"^[0-9a-f]{12}$")
_SLOT_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MEASURE_ASSIGN = re.compile(r"=\s*measure\b")
_NON_GATE_PREFIXES = frozenset(
    {
        "openqasm",
        "include",
        "bit",
        "qubit",
        "qreg",
        "creg",
        "input",
        "output",
        "const",
        "int",
        "uint",
        "float",
        "angle",
        "bool",
        "duration",
        "stretch",
        "gate",
        "def",
        "defcal",
        "measure",
        "reset",
        "barrier",
        "delay",
        "#pragma",
        "pragma",
        "box",
    }
)

# A NoiseVault gate and the Braket gates that can run it as one native gate. Each entry gives
# the Braket gate's parameters from the NoiseVault parameters. The script checks the matrices.
NATIVE: Mapping[str, tuple[tuple[str, Callable[..., tuple[float, ...]]], ...]] = {
    "r": (
        ("prx", lambda theta, phi: (theta, phi)),
        ("gpi2", lambda theta, phi: (phi,)),
        ("gpi", lambda theta, phi: (phi,)),
    ),
    "rx": (("rx", lambda theta: (_wrap(theta),)), ("prx", lambda theta: (_wrap(theta), 0.0))),
    "ry": (
        ("ry", lambda theta: (_wrap(theta),)),
        ("prx", lambda theta: (_wrap(theta), math.pi / 2)),
    ),
    "rz": (("rz", lambda theta: (theta,)),),
    "x": (("x", lambda: ()),),
    "y": (("y", lambda: ()),),
    "z": (("z", lambda: ()),),
    "h": (("h", lambda: ()),),
    "s": (("s", lambda: ()),),
    "sdg": (("si", lambda: ()),),
    "sx": (("v", lambda: ()),),
    "sxdg": (("vi", lambda: ()),),
    "cz": (("cz", lambda: ()),),
    "cx": (("cnot", lambda: ()),),
    "iswap": (("iswap", lambda: ()),),
    "rxx": (("xx", lambda theta: (theta,)),),
    "ryy": (("yy", lambda theta: (theta,)),),
    "rzz": (("zz", lambda theta: (theta,)),),
    "ms": (("ms", lambda phi0, phi1: (phi0, phi1, math.pi / 2)),),
}


def _wrap(theta: float) -> float:
    """The angle in (-pi, pi]. Some devices refuse a larger rotation angle. The rotation by
    ``theta`` and by the wrapped angle differ only by a global phase."""
    wrapped = math.remainder(theta, 2 * math.pi)
    return math.pi if wrapped == -math.pi else wrapped


@dataclass(frozen=True)
class Target:
    """The device that runs the circuits: an AwsDevice, or a LocalEmulator for --local."""

    arn: str
    name: str
    device: Any
    properties: dict[str, Any]
    local: Path | None = None
    raw_device: Mapping[str, Any] | None = None
    retrieved_at: datetime | None = None
    raw_sha256: str | None = None
    device_status: str | None = None


@dataclass(frozen=True)
class Batch:
    profile: Profile
    planned: tuple[PlannedCircuit, ...]
    circuits: tuple[Any, ...]
    shots: int
    program_set: bool
    cost: Decimal
    price: Price
    deep: bool = False
    design: Design | None = None
    budget: Decimal | None = None
    left_out: int = 0
    tests: int = DEFAULT_TESTS
    max_circuits: int | None = None
    gate_filtered: tuple[tuple[str, int], ...] = ()
    program_sources: tuple[str, ...] = ()
    series: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Submitted:
    arn: str
    local: bool
    profile: Profile
    planned: tuple[PlannedCircuit, ...]
    shots: int
    program_set: bool
    tasks: tuple[tuple[str, tuple[str, ...]], ...]
    ended: bool = False
    unconfirmed: str | None = None
    manifest_sha256: str | None = None
    pre_capture: Mapping[str, Any] | None = None
    attempt_path: Path | None = None
    identity: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Ran:
    """Collected task counts, timings, entry provenance, and raw results.

    ``run_at`` holds the earliest task creation time. ``times`` holds each task's creation and end
    time. ``failed`` lists each circuit with no counts. ``probabilities`` stores device
    probabilities when Braket derived counts from probabilities.
    """

    source: str
    run_at: datetime
    counts: dict[str, dict[str, int]]
    task_ids: tuple[str, ...]
    times: tuple[dict[str, Any], ...] = ()
    failed: tuple[dict[str, Any], ...] = ()
    probabilities: dict[str, dict[str, float]] = field(default_factory=dict)
    entries: tuple[dict[str, Any], ...] = ()
    raw_results: tuple[dict[str, Any], ...] = ()
    mapping_mismatches: tuple[str, ...] = ()

    @property
    def ended_at(self) -> datetime | None:
        """The end of the last task, or None when a task has no end time."""
        if not self.times or any(not t["ended_at"] for t in self.times):
            return None
        return max(_utc(t["ended_at"]) for t in self.times)


def device_name(arn: str) -> str:
    """The profile name of a device, such as iqm_garnet for .../qpu/iqm/Garnet."""
    *_, provider, device = arn.split("/")
    return f"{provider}_{device}".lower()


def arn_of(device: str) -> str:
    if device.startswith("arn:aws:braket:"):
        return device
    for arn in PRICES:
        if device_name(arn) == device:
            return arn
    known = ", ".join(device_name(arn) for arn in PRICES)
    raise NoiseVaultError(
        f"{device!r} is not a device that the script knows",
        hint=f"give a device ARN or one of {known}",
    )


def calibration(properties: Mapping[str, Any], name: str) -> Profile:
    """The device's calibration without gate durations.

    Braket runs no gate-level delay, so a plan with delays cannot run as planned. With no gate
    durations, ``plan`` writes no delay.
    """
    profile = nv.from_braket(dict(properties), device=name)
    data = profile.to_dict()
    removed = False
    for record in (*data.get("gates", {}).values(), *data.get("calibrations", [])):
        if record.get("duration_ns") is not None:
            del record["duration_ns"]
            removed = True
    if not removed:
        return profile
    provenance = data["provenance"]
    provenance["notes"] = [
        *provenance.get("notes", []),
        "run_on_braket.py removed the gate durations, because Braket runs no gate-level delay."
        " The planned circuits thus hold no delay, and the gate factor of nv compare includes"
        " idle error",
    ]
    return Profile.model_validate(data)


def native_gate(op: Any, natives: Sequence[str]) -> Any:
    """The one Braket gate with the matrix of ``op``, from the device's native gates."""
    from braket.circuits import gates as braket_gates

    classes = {
        "prx": braket_gates.PRx,
        "gpi": braket_gates.GPi,
        "gpi2": braket_gates.GPi2,
        "rx": braket_gates.Rx,
        "ry": braket_gates.Ry,
        "rz": braket_gates.Rz,
        "x": braket_gates.X,
        "y": braket_gates.Y,
        "z": braket_gates.Z,
        "h": braket_gates.H,
        "s": braket_gates.S,
        "si": braket_gates.Si,
        "v": braket_gates.V,
        "vi": braket_gates.Vi,
        "cz": braket_gates.CZ,
        "cnot": braket_gates.CNot,
        "iswap": braket_gates.ISwap,
        "xx": braket_gates.XX,
        "yy": braket_gates.YY,
        "zz": braket_gates.ZZ,
        "ms": braket_gates.MS,
    }
    wanted = gates.unitary(op.name, op.params)
    for name, args in NATIVE.get(op.name, ()):
        if name in natives:
            gate = classes[name](*args(*op.params))
            if _same_up_to_phase(gate.to_matrix(), wanted):
                return gate
    return None


def braket_circuit(circuit: PlannedCircuit, natives: Sequence[str], device: str) -> Any:
    """The circuit in one verbatim box on its physical qubits, then a measurement of each qubit.

    The readout circuit has an empty verbatim box, which keeps its qubits physical too.
    """
    from braket.circuits import Circuit, Instruction
    from braket.circuits.compiler_directives import EndVerbatimBox, StartVerbatimBox

    built = Circuit().add_instruction(Instruction(StartVerbatimBox()))
    for op in circuit.ops:
        qubits = tuple(circuit.qubits[q] for q in op.qubits)
        if op.name == "delay":
            raise NoiseVaultError(
                f"circuit {circuit.name}: the plan holds a delay on {qubit_loci(qubits)}, and"
                " Braket runs no gate-level delay"
            )
        gate = native_gate(op, natives)
        if gate is None:
            params = f"({', '.join(f'{p:g}' for p in op.params)})" if op.params else ""
            raise NoiseVaultError(
                f"circuit {circuit.name}: {op.name}{params} on {qubit_loci(qubits)} is not one"
                f" native gate of {device}, whose native gates are {', '.join(natives)}",
                hint="the counts must list the gates that the device ran, so the script runs"
                " only native gates",
            )
        built.add_instruction(Instruction(gate, qubits))
    built.add_instruction(Instruction(EndVerbatimBox()))
    built.measure(list(circuit.qubits))
    source = built.to_ir("OPENQASM").source
    if "qubit[" in source:
        raise NoiseVaultError(
            f"circuit {circuit.name}: the Braket SDK did not write physical qubits",
            hint="install another amazon-braket-sdk version",
        )
    return built


def estimate(price: Price, circuits: int, shots: int, program_set: bool) -> Decimal:
    tasks = 1 if program_set else circuits
    return tasks * price.task + circuits * shots * price.shot


def _route(program_set: bool) -> str:
    return "braket_program_set" if program_set else "braket_single_task"


def _require_online(target: Target) -> None:
    """Allow live submission only when the raw device status is ONLINE."""
    if target.local is not None:
        return
    status = target.device_status
    if status != "ONLINE":
        shown = "missing" if status is None else repr(status)
        raise NoiseVaultError(
            f"{target.name} status is {shown}, not 'ONLINE'. The script submitted nothing",
            hint="wait until Amazon Braket reports the device ONLINE",
        )


def _program_set_limits(arn: str, properties: Mapping[str, Any]) -> dict[str, Any]:
    """Return program-set limits from device properties, or empty when pinned to single tasks."""
    if arn in PINNED_SINGLE_TASK:
        return {}
    action = properties.get("action") or {}
    return dict(action.get(PROGRAM_SET) or {})


def _min_optional(*values: int | None) -> int | None:
    present = [v for v in values if v is not None]
    return min(present) if present else None


def _native_gate_count(source: str) -> int:
    """Count native gate statements in a serialized OpenQASM program."""
    cleaned = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    cleaned = re.sub(r"//.*", "", cleaned)
    lines = [
        raw_line for raw_line in cleaned.splitlines() if not raw_line.lstrip().startswith("#pragma")
    ]
    body = "\n".join(lines).replace("box{", ";").replace("{", ";").replace("}", ";")
    count = 0
    for statement in body.split(";"):
        stmt = statement.strip()
        if not stmt or _MEASURE_ASSIGN.search(stmt):
            continue
        head = stmt.split(None, 1)[0].split("(")[0].split("[")[0].lower()
        if head in _NON_GATE_PREFIXES:
            continue
        count += 1
    return count


def _check_native_gate_limit(arn: str, names: Sequence[str], sources: Sequence[str]) -> None:
    """Refuse any serialized circuit whose native gate count exceeds the device limit."""
    limit = MAX_NATIVE_GATES.get(arn)
    if limit is None:
        return
    for name, source in zip(names, sources, strict=True):
        count = _native_gate_count(source)
        if count > limit:
            raise NoiseVaultError(
                f"circuit {name} has {count} native gates, above the {limit} limit."
                " The script submitted nothing",
                hint="drop circuits above the native gate limit before submission",
            )


def _check_identified(chosen: Design) -> None:
    """Refuse a design when the full training set leaves a factor unidentified."""
    missing = [
        name
        for name, error in (("gate", chosen.gate_error), ("readout", chosen.readout_error))
        if error is None
    ]
    if missing:
        joined = " and ".join(missing)
        raise NoiseVaultError(
            f"the design does not identify the {joined} factor. The script submitted nothing",
            hint="give a larger --budget or a profile with gate and readout errors",
        )


def prepare(
    target: Target,
    shots: int,
    price: Price,
    *,
    deep: bool = False,
    budget: Decimal | None = None,
    tests: int = DEFAULT_TESTS,
    max_circuits: int | None = None,
    single_task: bool = False,
    slot_id: str | None = None,
) -> Batch:
    """Plan circuits, shots, and cost for one run.

    ``deep`` runs ``suite`` in place of ``plan``. ``budget`` runs ``noisevault.design.design``
    on ``suite`` for that budget. The run drops circuits on more than ``MAX_QUBITS`` qubits,
    because ``nv compare`` cannot score them. A ``slot_id`` with ``SERIES_TESTS`` tests plans
    one run of a paid series (see ``series_seeds``), with or without a ``budget``.
    """
    _require_online(target)
    properties = target.properties
    profile = calibration(properties, target.name)
    action = properties.get("action") or {}
    pragmas = (action.get(OPENQASM) or {}).get("supportedPragmas") or []
    if "verbatim" not in pragmas:
        raise NoiseVaultError(
            f"{target.name} does not list verbatim compilation for OpenQASM programs",
            hint="run on a device that runs verbatim boxes, so the counts list the gates that ran",
        )
    natives = [g.lower() for g in (properties.get("paradigm") or {}).get("nativeGateSet") or []]
    low, high = (properties.get("service") or {}).get("shotsRange") or (1, math.inf)
    limits = {} if single_task else _program_set_limits(target.arn, properties)
    cap = TASK_SHOTS.get(target.arn)
    if cap is not None:
        high = min(high, cap)
        if limits:
            live_total = limits.get("maximumTotalShots")
            limits["maximumTotalShots"] = cap if live_total is None else min(live_total, cap)
    chosen = None
    seeds = None
    if tests == SERIES_TESTS and slot_id is not None:
        seeds = series_seeds(target.arn, slot_id)
    if seeds is not None:
        made = suite(profile, fresh=seeds[0])
    else:
        made = suite(profile) if deep or budget is not None else plan(profile)
    narrow = tuple(c for c in made if len(c.qubits) <= MAX_QUBITS)
    gate_limit = MAX_NATIVE_GATES.get(target.arn)
    built_cache: dict[str, tuple[Any, str]] = {}
    gate_filtered: list[tuple[str, int]] = []
    if gate_limit is not None:
        eligible: list[PlannedCircuit] = []
        for candidate in narrow:
            built = braket_circuit(candidate, natives, target.name)
            source = built.to_ir("OPENQASM").source
            count = _native_gate_count(source)
            if count > gate_limit:
                gate_filtered.append((candidate.name, count))
            else:
                eligible.append(candidate)
                built_cache[candidate.name] = (built, source)
        pool = tuple(eligible)
    else:
        pool = narrow
    paid_tests: tuple[PlannedCircuit, PlannedCircuit] | None = None
    if seeds is not None:
        try:
            paid_tests = select_paid_tests(pool, pool)
        except NoiseVaultError as exc:
            raise NoiseVaultError(
                f"{exc.message}. The script submitted nothing", hint=exc.hint
            ) from None
        keep = {c.name for c in paid_tests}
        pool = tuple(c for c in pool if role(c.name) not in _TEST_ROLES or c.name in keep)
    series = None
    if budget is None:
        planned = pool
    else:
        chosen = _design(
            profile,
            pool,
            budget,
            price,
            limits,
            (low, high),
            tests=tests,
            max_circuits=max_circuits,
        )
        _check_identified(chosen)
        planned, shots = chosen.circuits, chosen.shots
    if seeds is not None and paid_tests is not None:
        planned, series = _series(planned, paid_tests, seeds)
    _check_pairs(planned, properties, target.name)
    circuits_list: list[Any] = []
    sources_list: list[str] = []
    for circuit in planned:
        cached = built_cache.get(circuit.name)
        if cached is not None:
            built, source = cached
        else:
            built = braket_circuit(circuit, natives, target.name)
            source = built.to_ir("OPENQASM").source
        circuits_list.append(built)
        sources_list.append(source)
    circuits = tuple(circuits_list)
    sources = tuple(sources_list)
    _check_native_gate_limit(target.arn, [c.name for c in planned], sources)
    if not low <= shots <= high:
        raise NoiseVaultError(
            f"{target.name} runs {low} to {high} shots per task, not {shots}",
            hint="give --shots a number in that range",
        )
    program_set = _fits(limits, len(circuits), shots)
    return Batch(
        profile=profile,
        planned=planned,
        circuits=circuits,
        shots=shots,
        program_set=program_set,
        cost=estimate(price, len(circuits), shots, program_set),
        price=price,
        deep=deep or budget is not None,
        design=chosen,
        budget=budget,
        left_out=len(made) - len(narrow),
        tests=tests,
        max_circuits=max_circuits,
        gate_filtered=tuple(gate_filtered),
        program_sources=sources,
        series=series,
    )


_TEST_ROLES = ("test_near", "test_far")


def series_seeds(arn: str, slot_id: str) -> tuple[int, int]:
    """The fresh-stream seed and the order seed of one slot of a paid series on ``arn``.

    Each seed comes from its own SHA-256 domain of the device and the slot, so the two seeds are
    independent of each other and of the fixed stream. The same device and slot give the same
    seeds, so a preview and its confirmation plan the same circuits in the same order.
    """

    def derive(domain: str) -> int:
        key = {"rule": SERIES_RULE, "domain": domain, "device_arn": arn, "slot_id": slot_id}
        return int.from_bytes(hashlib.sha256(_canonical_json(key)).digest()[:4], "big")

    return derive("fresh"), derive("order")


def _series(
    logical: Sequence[PlannedCircuit],
    paid_tests: tuple[PlannedCircuit, PlannedCircuit],
    seeds: tuple[int, int],
) -> tuple[tuple[PlannedCircuit, ...], dict[str, Any]]:
    """The circuits of a paid series run in their order of submission, and the series record.

    ``permutation[i]`` is the design position of the circuit at submission position ``i``, and
    ``inverse_permutation[j]`` is the submission position of the circuit at design position
    ``j``.
    """
    names = [c.name for c in logical]
    missing = [c.name for c in paid_tests if c.name not in names]
    if missing:
        raise NoiseVaultError(
            f"the design leaves out the test circuits {', '.join(missing)}. The script submitted"
            " nothing",
            hint="give a larger --budget",
        )
    fresh_seed, order_seed = seeds
    submitted, permutation, inverse = permute_circuits(logical, order_seed)
    return submitted, {
        "rule": SERIES_RULE,
        "fixed_seed": TEST_SEED,
        "fresh_seed": fresh_seed,
        "order_seed": order_seed,
        "fixed_test": paid_tests[0].name,
        "fresh_test": paid_tests[1].name,
        "logical_circuits": names,
        "permutation": list(permutation),
        "inverse_permutation": list(inverse),
    }


def _logical_order(planned: Sequence[PlannedCircuit], series: Any) -> tuple[PlannedCircuit, ...]:
    """``planned`` in design order. Without a series record, ``planned`` stays as it is.

    Raises ValueError when the recorded permutation does not map the submitted circuits back to
    the recorded design order.
    """
    if series is None:
        return tuple(planned)
    count = len(planned)
    permutation = series.get("permutation") if isinstance(series, Mapping) else None
    inverse = series.get("inverse_permutation") if isinstance(series, Mapping) else None
    logical = series.get("logical_circuits") if isinstance(series, Mapping) else None
    valid = (
        isinstance(permutation, list | tuple)
        and isinstance(inverse, list | tuple)
        and isinstance(logical, list | tuple)
        and sorted(permutation) == list(range(count))
        and len(inverse) == count
        and all(isinstance(j, int) and 0 <= j < count for j in inverse)
        and all(permutation[inverse[j]] == j for j in range(count))
    )
    if not valid:
        raise ValueError("the series permutation does not match the planned circuits")
    ordered = tuple(planned[inverse[j]] for j in range(count))
    if [c.name for c in ordered] != list(logical):
        raise ValueError("the series permutation does not give the recorded circuit order")
    return ordered


def _check_pairs(
    planned: Sequence[PlannedCircuit], properties: Mapping[str, Any], device: str
) -> None:
    """Refuse a 2-qubit gate on a pair that the connectivity graph of the device does not list.

    The importer reads gate records from twoQubitProperties, which can name a pair that the
    graph leaves out. The device refuses such a gate in a verbatim box.
    """
    connectivity = (properties.get("paradigm") or {}).get("connectivity") or {}
    graph = connectivity.get("connectivityGraph")
    if connectivity.get("fullyConnected") or graph is None:
        return
    edges = {frozenset((int(a), int(b))) for a, targets in graph.items() for b in targets}
    for circuit in planned:
        for op in circuit.ops:
            pair = tuple(circuit.qubits[q] for q in op.qubits)
            if len(pair) == 2 and frozenset(pair) not in edges:
                raise NoiseVaultError(
                    f"circuit {circuit.name}: {op.name} on {qubit_loci(pair)} uses a pair that the"
                    f" connectivity graph of {device} does not list. The script submitted nothing",
                    hint="the device properties name the pair in twoQubitProperties but not in"
                    " the graph. Run on other qubits, or save the device properties again",
                )


def _fits(limits: Mapping[str, Any], circuits: int, shots: int) -> bool:
    """True when ``circuits`` with ``shots`` each fit in one program set task."""
    return bool(limits) and (
        circuits <= limits.get("maximumExecutables", 0)
        and circuits * shots <= limits.get("maximumTotalShots", 0)
    )


def _design(
    profile: Profile,
    circuits: Sequence[PlannedCircuit],
    budget: Decimal,
    price: Price,
    limits: Mapping[str, Any],
    shots_range: tuple[int, float],
    *,
    tests: int = DEFAULT_TESTS,
    max_circuits: int | None = None,
) -> Design:
    """Pick the design within ``budget``, preferring one program set when it fits and identifies.

    The program-set branch honors ``maximumExecutables``, ``maximumTotalShots``, and
    ``max_circuits``. The single-task branch honors ``max_circuits``. When a program-set design
    fits and identifies both factors, the script chooses it over single tasks.
    """
    low, high = shots_range
    least = max(MIN_SHOTS, int(low))
    most = None if math.isinf(high) else int(high)

    def make(one_task: bool, spend: Decimal) -> Design:
        task_price = DesignPrice(float(price.task), float(price.shot), one_task)
        ps_cap = limits.get("maximumExecutables", 0) if one_task else None
        circuit_cap = _min_optional(max_circuits, ps_cap)
        shots = most
        while True:
            found = design(
                profile,
                circuits,
                budget=float(spend),
                price=task_price,
                tests=tests,
                min_shots=least,
                max_shots=shots,
                max_circuits=circuit_cap,
                max_total_shots=limits.get("maximumTotalShots", 0) if one_task else None,
            )
            exact = estimate(price, len(found.circuits), found.shots, one_task)
            if exact <= spend:
                return found
            # The design computes in floats, and the exact cost can then be a fraction of a cent
            # above the budget.
            shots = found.shots - 1

    designs: list[Design] = []
    failure: NoiseVaultError | None = None
    if limits:
        try:
            found = make(True, budget)
        except NoiseVaultError as exc:
            failure = exc
        else:
            if _fits(limits, len(found.circuits), found.shots):
                designs.append(found)
    try:
        designs.append(make(False, budget))
    except NoiseVaultError as exc:
        failure = failure or exc
    if not designs:
        assert failure is not None
        hint = "give a larger --budget" if "budget" in failure.message else failure.hint
        raise NoiseVaultError(f"{failure.message}. The script submitted nothing", hint=hint)
    return min(designs, key=lambda d: not d.identified)


def submit(target: Target, batch: Batch, record: Callable[[Any, tuple[str, ...]], None]) -> None:
    """Create the tasks and record each task before creating the next one."""
    _require_online(target)
    if batch.design is not None:
        _check_identified(batch.design)
    sources = tuple(c.to_ir("OPENQASM").source for c in batch.circuits)
    _check_native_gate_limit(target.arn, [c.name for c in batch.planned], sources)
    if batch.program_set:
        from braket.program_sets import ProgramSet

        programs = ProgramSet(list(batch.circuits), shots_per_executable=batch.shots)
        task = target.device.run(programs, shots=programs.total_shots)
        record(task, tuple(c.name for c in batch.planned))
        return
    # Rigetti can move a circuit to other qubits. The verbatim box should prevent that, and this
    # option makes sure.
    rigetti = "/qpu/rigetti/" in target.arn and target.local is None
    options = {"disable_qubit_rewiring": True} if rigetti else {}
    for circuit, built in zip(batch.planned, batch.circuits, strict=True):
        task = target.device.run(built, shots=batch.shots, **options)
        record(task, (circuit.name,))


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _compiled_program(metadata: Any) -> str | None:
    if metadata is None:
        return None
    for key in ("rigettiMetadata", "iqmMetadata", "aqtMetadata", "oqcMetadata"):
        provider = _attr(metadata, key)
        program = _attr(provider, "compiledProgram")
        if isinstance(program, str) and program:
            return program
    return None


def _parse_compiled_qubits(compiled: str) -> tuple[tuple[int, ...] | None, set[int]]:
    """Extract ordered measured physical qubits and all physical qubits from compiled IR."""
    qasm_assign = re.findall(r"\b\w+\[(\d+)\]\s*=\s*measure\s+\$(\d+)", compiled)
    if qasm_assign:
        ordered = [int(phys) for _, phys in sorted(qasm_assign, key=lambda pair: int(pair[0]))]
        used = {int(q) for q in re.findall(r"\$(\d+)", compiled)}
        return tuple(ordered), used
    qasm_arrow = re.findall(r"measure\s+\$(\d+)\s*->\s*\w+\[(\d+)\]", compiled)
    if qasm_arrow:
        ordered = [int(phys) for phys, _ in sorted(qasm_arrow, key=lambda pair: int(pair[1]))]
        used = {int(q) for q in re.findall(r"\$(\d+)", compiled)}
        return tuple(ordered), used
    quil_meas = re.findall(r"(?im)^\s*MEASURE\s+(\d+)\s+\w+\[(\d+)\]", compiled)
    if quil_meas:
        ordered = [int(phys) for phys, _ in sorted(quil_meas, key=lambda pair: int(pair[1]))]
        used = set(ordered)
        for raw_line in compiled.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.upper().startswith(("#", "PRAGMA", "DECLARE", "MEASURE")):
                continue
            tokens = re.sub(r"\([^)]*\)", "", stripped).split()[1:]
            for token in tokens:
                if token.isdigit():
                    used.add(int(token))
        return tuple(ordered), used
    dollar = {int(q) for q in re.findall(r"\$(\d+)", compiled)}
    return None, dollar


def _executed_mapping(
    *,
    circuit: PlannedCircuit,
    metadata: Any,
    measured: Sequence[int],
    rigetti_program_set: bool,
    local: bool,
) -> tuple[list[int] | None, bool]:
    """Resolve executed physical qubits and whether they disagree with planned qubits."""
    planned = tuple(circuit.qubits)
    compiled = _compiled_program(metadata)
    rigetti_meta = _attr(metadata, "rigettiMetadata")
    nqm = _attr(rigetti_meta, "nativeQuilMetadata")
    swaps = _attr(nqm, "topologicalSwaps") or 0
    if compiled is not None:
        measured_phys, used_phys = _parse_compiled_qubits(compiled)
        if measured_phys is not None:
            extra = bool(used_phys and not used_phys <= set(planned))
            mismatch = (measured_phys != planned) or bool(swaps) or extra
            return list(measured_phys), mismatch
        if used_phys and not used_phys <= set(planned):
            return sorted(used_phys), True
    final_rewiring = _attr(nqm, "finalRewiring")
    if isinstance(final_rewiring, Sequence) and not isinstance(final_rewiring, str | bytes):
        rewired = [int(q) for q in final_rewiring]
        if len(rewired) == len(planned):
            return rewired, (tuple(rewired) != planned) or bool(swaps)
        if rewired and max(planned) < len(rewired):
            mapped = [rewired[q] for q in planned]
            return mapped, (tuple(mapped) != planned) or bool(swaps)
    if rigetti_program_set:
        return None, True
    if local:
        return [int(q) for q in measured], False
    return None, False


def _mitigation_status(task_metadata: Any, additional_metadata: Any) -> str:
    """The error mitigation of one task: "off" only when the recorded request proves it.

    The request proves it when its parameter schema has an error mitigation field that is
    empty, or when its schema has no such field.
    """
    params = _attr(task_metadata, "deviceParameters")
    error_mitigation = _attr(params, "errorMitigation")
    if error_mitigation:
        return str(error_mitigation)
    ionq_meta = _attr(additional_metadata, "ionqMetadata")
    if _attr(ionq_meta, "sharpenedProbabilities"):
        return "sharpening"
    if params is None:
        return "unknown"
    if isinstance(params, Mapping):
        has_field = "errorMitigation" in params
    else:
        model = type(params)
        fields = getattr(model, "model_fields", None) or getattr(model, "__fields__", None) or {}
        has_field = "errorMitigation" in fields or hasattr(params, "errorMitigation")
    if has_field:
        return "off"
    header = _attr(_attr(params, "braketSchemaHeader"), "name")
    return "off" if header in NO_MITIGATION_SCHEMAS else "unknown"


def _entry_provenance(
    *,
    circuit: PlannedCircuit,
    task_id: str,
    requested_shots: int,
    acquired_shots: int,
    measured: Sequence[int],
    is_program_set: bool,
    entry: Any,
    task_metadata: Any,
    additional_metadata: Any,
    rigetti_program_set: bool,
    local: bool,
) -> dict[str, Any]:
    """Classify count origin and physical mapping for one collected circuit entry."""
    if is_program_set:
        m_flag = getattr(entry, "measurements_from_device", _MISSING)
        p_flag = getattr(entry, "probabilities_from_device", _MISSING)
        if m_flag is True:
            origin = "per_shot"
        elif m_flag is False and p_flag is True:
            origin = "probabilities"
        else:
            origin = "unknown"
        flags = {
            "measurements_from_device": None if m_flag is _MISSING else m_flag,
            "probabilities_from_device": None if p_flag is _MISSING else p_flag,
        }
    else:
        m_flag = getattr(entry, "measurements_copied_from_device", _MISSING)
        c_flag = getattr(entry, "measurement_counts_copied_from_device", _MISSING)
        p_flag = getattr(entry, "measurement_probabilities_copied_from_device", _MISSING)
        if m_flag is True or c_flag is True:
            origin = "per_shot"
        elif p_flag is True and m_flag is False and c_flag is False:
            origin = "probabilities"
        else:
            origin = "unknown"
        flags = {
            "measurements_copied_from_device": None if m_flag is _MISSING else m_flag,
            "measurement_counts_copied_from_device": None if c_flag is _MISSING else c_flag,
            "measurement_probabilities_copied_from_device": None if p_flag is _MISSING else p_flag,
        }
    executed, mismatch = _executed_mapping(
        circuit=circuit,
        metadata=additional_metadata,
        measured=measured,
        rigetti_program_set=rigetti_program_set,
        local=local,
    )
    return {
        "circuit": circuit.name,
        "task": task_id,
        "count_origin": origin,
        "requested_shots": requested_shots,
        "acquired_shots": acquired_shots,
        "mitigation": _mitigation_status(task_metadata, additional_metadata),
        "measured_qubits": [int(q) for q in measured],
        "executed_qubits": executed,
        "mapping_mismatch": mismatch,
        "flags": flags,
    }


def _dump_obj(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, datetime):
        return _utc(value).isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return {"ndarray_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): _dump_obj(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_dump_obj(v) for v in value]
    if hasattr(value, "model_dump"):
        return _dump_obj(value.model_dump(mode="json"))
    if hasattr(value, "dict"):
        with contextlib.suppress(Exception):
            return _dump_obj(value.dict())
    if hasattr(value, "__dict__"):
        return {k: _dump_obj(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


def _serialize_result(
    result: Any,
    *,
    task_id: str,
    names: tuple[str, ...],
    program_set: bool,
) -> dict[str, Any]:
    """Serialize one Braket task result to a JSON-safe provenance record."""
    payload: dict[str, Any] = {
        "task": task_id,
        "circuits": list(names),
        "program_set": program_set,
        "task_metadata": _dump_obj(getattr(result, "task_metadata", None)),
    }
    if program_set:
        dumped_entries: list[dict[str, Any]] = []
        for name, composite in zip(names, result.entries, strict=True):
            sub = composite.entries[0]
            comp_meta = getattr(composite, "additional_metadata", None)
            if hasattr(sub, "counts"):
                dumped_entries.append(
                    {
                        "circuit": name,
                        "counts": _dump_obj(sub.counts),
                        "probabilities": _dump_obj(getattr(sub, "probabilities", None)),
                        "measured_qubits": _dump_obj(sub.measured_qubits),
                        "measurements_from_device": getattr(sub, "measurements_from_device", None),
                        "probabilities_from_device": getattr(
                            sub, "probabilities_from_device", None
                        ),
                        "compiled_program": _compiled_program(comp_meta),
                        "additional_metadata": _dump_obj(comp_meta),
                    }
                )
            else:
                dumped_entries.append(
                    {
                        "circuit": name,
                        "failure": _failure(sub),
                        "additional_metadata": _dump_obj(comp_meta),
                    }
                )
        payload["entries"] = dumped_entries
    else:
        add_meta = getattr(result, "additional_metadata", None)
        compiled = (
            result.get_compiled_circuit()
            if hasattr(result, "get_compiled_circuit")
            else _compiled_program(add_meta)
        )
        payload.update(
            {
                "measurement_counts": _dump_obj(result.measurement_counts),
                "measurement_probabilities": _dump_obj(
                    getattr(result, "measurement_probabilities", None)
                ),
                "measured_qubits": _dump_obj(result.measured_qubits),
                "measurements_copied_from_device": getattr(
                    result, "measurements_copied_from_device", None
                ),
                "measurement_counts_copied_from_device": getattr(
                    result, "measurement_counts_copied_from_device", None
                ),
                "measurement_probabilities_copied_from_device": getattr(
                    result, "measurement_probabilities_copied_from_device", None
                ),
                "compiled_program": compiled,
                "additional_metadata": _dump_obj(add_meta),
            }
        )
    return payload


def _provider_shots(entry: Any, task_metadata: Any, *, program_set: bool) -> int | None:
    """The shots that the provider reports for one circuit, or None when it reports none.

    The measurements of the entry give one row per executed shot. A single task also reports
    its shots in the task metadata. A program set reports only the shots of each executable,
    which is the request, so its entries use the measurements alone.
    """
    measurements = getattr(entry, "measurements", None)
    if measurements is not None:
        with contextlib.suppress(TypeError):
            return len(measurements)
    shots = None if program_set else _attr(task_metadata, "shots")
    if isinstance(shots, int) and not isinstance(shots, bool) and shots > 0:
        return shots
    return None


def _provider_response(task: Any) -> dict[str, Any]:
    """The results file that the provider wrote for ``task``, exactly as Braket stored it.

    ``raw_text`` holds the original UTF-8 text, or ``raw_base64`` the original bytes when they
    are not UTF-8. ``sha256`` is the digest of those original bytes, so the saved record
    reproduces it. ``parsed`` holds the decoded JSON for reading only. It is not the source of
    the digest.
    """
    session = getattr(task, "_aws_session", None)
    if session is None:
        return {"available": False, "reason": "the task has no AWS session"}
    try:
        metadata = task.metadata()
        body = session.retrieve_s3_object_body(
            metadata["outputS3Bucket"], metadata["outputS3Directory"] + "/results.json"
        )
    except Exception as exc:
        return {"available": False, "reason": _reason(exc)}
    raw = bytes(body) if isinstance(body, bytes | bytearray) else str(body).encode("utf-8")
    record: dict[str, Any] = {"available": True, "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        record["raw_base64"] = base64.b64encode(raw).decode("ascii")
        return record
    record["raw_text"] = text
    with contextlib.suppress(ValueError):
        record["parsed"] = json.loads(text)
    return record


def _sdk_summary(result: Any, task_id: str, names: tuple[str, ...], *, ps: bool) -> Any:
    """The SDK summary of one task result, or the error that the summary gave."""
    if result is None:
        return None
    try:
        return _serialize_result(result, task_id=task_id, names=names, program_set=ps)
    except Exception as exc:
        return {"error": _reason(exc)}


def _valid_response(response: Any) -> bool:
    """True when a saved provider response holds the bytes that reproduce its digest."""
    if not isinstance(response, Mapping) or response.get("available") is not True:
        return False
    digest = response.get("sha256")
    if not isinstance(digest, str):
        return False
    text, encoded = response.get("raw_text"), response.get("raw_base64")
    if isinstance(text, str):
        raw = text.encode("utf-8")
    elif isinstance(encoded, str):
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError:
            return False
    else:
        return False
    return hashlib.sha256(raw).hexdigest() == digest


def _kept_response(
    task: Any, task_id: str, previous: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The provider response of one task. The first valid bytes of the task always win.

    An earlier collection can have saved the response while a retry cannot read it again, for
    example after the AWS session is gone. A later read never replaces the saved bytes.
    """
    kept = previous.get(task_id)
    fresh = _provider_response(task)
    if kept is None:
        return fresh
    record = dict(kept)
    if _valid_response(fresh) and fresh["sha256"] != kept["sha256"]:
        record["later_sha256"] = fresh["sha256"]
    return record


def _previous_responses(path: Path, submitted: Submitted) -> dict[str, dict[str, Any]]:
    """The task records that an earlier collection of these tasks saved at ``path``, by task id.

    Each record keeps its provider response and its SDK summary. Of two records of one task, the
    first with a valid provider response wins.

    Raises NoiseVaultError when ``path`` holds anything else, so the script never replaces it.
    """
    if not path.exists():
        return {}
    refused = NoiseVaultError(
        f"{path} exists and holds no raw responses of these tasks. The script saved nothing",
        hint="give -o a new file name. The script never replaces a file",
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise refused from None
    ids = {task_id for task_id, _ in submitted.tasks}
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if (
        not isinstance(data, dict)
        or data.get("kind") != "raw_provider_response"
        or data.get("device") != submitted.arn
        or not isinstance(tasks, list)
        or not tasks
        or any(not isinstance(t, Mapping) or t.get("task") not in ids for t in tasks)
    ):
        raise refused
    kept: dict[str, dict[str, Any]] = {}
    for item in tasks:
        task_id = item["task"]
        earlier = kept.get(task_id)
        if earlier is None or (
            _valid_response(item.get("provider_response"))
            and not _valid_response(earlier.get("provider_response"))
        ):
            kept[task_id] = json.loads(json.dumps(item))
    return kept


def _valid_summary(summary: Any) -> bool:
    """True for an SDK summary of a result, not None and not the error of a failed decode."""
    return isinstance(summary, Mapping) and set(summary) != {"error"}


def _raw_response_bytes(records: Sequence[Mapping[str, Any]], submitted: Submitted) -> bytes:
    """The raw records of the tasks that returned so far, as one file."""
    return _canonical_json(
        {
            "kind": "raw_provider_response",
            "device": submitted.arn,
            "route": _route(submitted.program_set),
            "tasks": list(records),
        }
    )


def collect(
    tasks: Sequence[Any],
    submitted: Submitted,
    persist: Callable[[bytes], None] | None = None,
    previous: Mapping[str, Mapping[str, Any]] | None = None,
) -> Ran:
    """Collect the counts of ``tasks``.

    ``persist`` receives the raw responses of every task that returned so far. The script
    saves the provider response of a task before the SDK decodes the result, and again with the
    SDK summary after the result returns and before the script waits for the next task. So a
    decoding error, a later wait or a failure never loses a response that is already
    available. ``previous`` holds the task records that an earlier collection saved (see
    ``_previous_responses``). Every write holds each of them, in the order of the tasks, and a
    retry never replaces a valid response or a valid SDK summary. Parsing starts after the last
    task returns.

    Each task id that the provider gives (the task object, the result metadata and the saved
    results file) must be the accepted task id. A task with another id gives no counts: its
    circuits are failed, its record keeps the response and the ids it returned, and
    ``task_ids`` holds the returned id, so the counts file shows the mismatch. A hardware task
    with a result must return at least one id. A task that returns none is unidentified: it is
    failed in the same way, and ``task_ids`` holds an empty id for it.
    """
    from braket.aws import AwsQuantumTask

    hardware = all(isinstance(task, AwsQuantumTask) for task in tasks)

    known: dict[str, dict[str, Any]] = {
        task_id: dict(item) for task_id, item in (previous or {}).items()
    }
    kept = {
        task_id: item["provider_response"]
        for task_id, item in known.items()
        if _valid_response(item.get("provider_response"))
    }
    order = list(dict.fromkeys(task_id for task_id, _ in submitted.tasks))

    def save() -> None:
        assert persist is not None
        records = [known[task_id] for task_id in order if task_id in known]
        persist(_raw_response_bytes(records, submitted))

    def summarize(record: dict[str, Any], summary: Any) -> None:
        # The first valid summary stays. A retry never replaces it, also not with a valid one.
        if not _valid_summary(record.get("sdk_summary")):
            record["sdk_summary"] = summary

    fetched: list[tuple[Any, str, tuple[str, ...], Any, str | None, str | None]] = []
    for task, (task_id, names) in zip(tasks, submitted.tasks, strict=True):
        record: dict[str, Any] | None = None
        if persist is not None:
            record = {"state": None, "sdk_summary": None, **known.get(task_id, {})}
            record.update(
                task=task_id,
                circuits=list(names),
                provider_response=_kept_response(task, task_id, kept),
            )
            known[task_id] = record
            save()
        try:
            result = task.result()
        except Exception as exc:
            if persist is not None and record is not None:
                if record["provider_response"].get("available") is not True:
                    # The provider may have written the results file before decoding failed.
                    record["provider_response"] = _kept_response(task, task_id, kept)
                summarize(record, {"error": _reason(exc)})
                save()
            raise
        state = None
        if result is None:
            # result() also gives None when its wait ends before the task does.
            state = str(task.state())
            if state not in NO_RESULT:
                raise NoiseVaultError(f"task {task_id} has no result yet ({state})")
        if persist is not None and record is not None:
            if record["provider_response"].get("available") is not True:
                # The provider writes the results file when the task ends.
                record["provider_response"] = _kept_response(task, task_id, kept)
            record["state"] = state
            summarize(record, _sdk_summary(result, task_id, names, ps=submitted.program_set))
        returned = _returned_task_ids(
            task, result, None if record is None else record["provider_response"]
        )
        other = next((found for found in returned if found != task_id), None)
        if hardware and not submitted.local and result is not None and not returned:
            # No source names the task, so its measurements prove nothing of the accepted task.
            other = ""
        fetched.append((task, task_id, names, result, state, other))
        if persist is not None and record is not None:
            if other is not None:
                record["returned_task_ids"] = sorted(set(returned))
            save()

    counts: dict[str, dict[str, int]] = {}
    times: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    probabilities: dict[str, dict[str, float]] = {}
    provenance_entries: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    mapping_mismatches: list[str] = []
    planned = {c.name: c for c in submitted.planned}
    rigetti_ps = "/qpu/rigetti/" in submitted.arn and submitted.program_set and not submitted.local
    for task, task_id, names, result, state, other in fetched:
        if other is not None:
            # The provider names another task, so its measurements prove nothing of this task.
            reason = (
                f"the provider returned task {other}, not the accepted task"
                if other
                else "the provider returned no task id"
            )
            failed.extend({"circuit": name, "task": task_id, "reason": reason} for name in names)
            raw_results.append(
                {
                    "task": task_id,
                    "circuits": list(names),
                    "program_set": submitted.program_set,
                    "returned_task": other,
                }
            )
            continue
        if result is None:
            assert state is not None
            failed.extend({"circuit": name, "task": task_id, "reason": state} for name in names)
            times.append(_times(task_id, *_metadata_times(task)))
            raw_results.append(
                {
                    "task": task_id,
                    "circuits": list(names),
                    "program_set": submitted.program_set,
                    "state": state,
                }
            )
            continue
        metadata = result.task_metadata
        times.append(_times(task_id, metadata.createdAt, metadata.endedAt))
        raw_results.append(
            _serialize_result(
                result, task_id=task_id, names=names, program_set=submitted.program_set
            )
        )
        if submitted.program_set:
            found: list[tuple[Any, Any, Any, Any, Any]] = []
            for composite in result.entries:
                sub = composite.entries[0]
                comp_meta = getattr(composite, "additional_metadata", None)
                if hasattr(sub, "counts"):
                    found.append((sub.counts, sub.measured_qubits, None, sub, comp_meta))
                else:
                    found.append((None, None, sub, sub, comp_meta))
        else:
            add_meta = getattr(result, "additional_metadata", None)
            found = [(result.measurement_counts, result.measured_qubits, None, result, add_meta)]
        for name, (got, measured, failure, entry_obj, add_meta) in zip(names, found, strict=True):
            if failure is not None:
                failed.append({"circuit": name, "task": task_id, "reason": _failure(failure)})
                continue
            histogram = _clbit0_left(planned[name], got, measured)
            histogram_shots = sum(histogram.values())
            if histogram_shots == 0:
                failed.append({"circuit": name, "task": task_id, "reason": "no shots"})
                continue
            counts[name] = histogram
            # The histogram total alone cannot prove the shots that the provider executed. A
            # provider total that differs from the histogram stays visible to the qualification.
            provider_shots = _provider_shots(entry_obj, metadata, program_set=submitted.program_set)
            entry_prov = _entry_provenance(
                circuit=planned[name],
                task_id=task_id,
                requested_shots=submitted.shots,
                acquired_shots=histogram_shots if provider_shots is None else provider_shots,
                measured=measured,
                is_program_set=submitted.program_set,
                entry=entry_obj,
                task_metadata=metadata,
                additional_metadata=add_meta,
                rigetti_program_set=rigetti_ps,
                local=submitted.local,
            )
            entry_prov["histogram_shots"] = histogram_shots
            entry_prov["provider_shots"] = provider_shots
            provenance_entries.append(entry_prov)
            if entry_prov["mapping_mismatch"]:
                mapping_mismatches.append(name)
            if entry_prov["count_origin"] == "probabilities":
                raw_probs = (
                    getattr(entry_obj, "probabilities", None)
                    if submitted.program_set
                    else getattr(entry_obj, "measurement_probabilities", None)
                )
                if raw_probs:
                    probabilities[name] = {
                        _clbit0_left_key(planned[name], key, measured): float(p)
                        for key, p in raw_probs.items()
                    }
    if not counts:
        reasons = "; ".join(f"{f['circuit']}: {f['reason']}" for f in failed)
        raise NoiseVaultError(f"no circuit gave counts ({reasons})")
    # The earliest creation time bounds the start from below. With no creation time, the
    # earliest end time is the best bound that Braket gives.
    created = [_utc(t["created_at"]) for t in times if t["created_at"]]
    ended = [_utc(t["ended_at"]) for t in times if t["ended_at"]]
    if not created and not ended:
        raise NoiseVaultError("Braket gave no creation or end time for any task")
    return Ran(
        source="hardware" if hardware and not submitted.local else "simulated",
        run_at=min(created or ended),
        counts=counts,
        task_ids=tuple(
            task_id if other is None else other for _, task_id, _, _, _, other in fetched
        ),
        times=tuple(times),
        failed=tuple(failed),
        probabilities=probabilities,
        entries=tuple(provenance_entries),
        raw_results=tuple(raw_results),
        mapping_mismatches=tuple(mapping_mismatches),
    )


NO_RESULT = {"FAILED", "CANCELLED"}


def _returned_task_ids(task: Any, result: Any, response: Any) -> list[str]:
    """Every task id that the provider gives for one task, in a fixed order.

    The ids come from the task object, the metadata of its result and the ``taskMetadata`` of
    the saved results file. A source that gives no id adds nothing.
    """
    found = [getattr(task, "id", None)]
    if result is not None:
        found.append(getattr(getattr(result, "task_metadata", None), "id", None))
    parsed = response.get("parsed") if isinstance(response, Mapping) else None
    if not isinstance(parsed, Mapping) and isinstance(response, Mapping):
        raw_text = response.get("raw_text")
        if isinstance(raw_text, str):
            with contextlib.suppress(ValueError):
                parsed = json.loads(raw_text)
    metadata = parsed.get("taskMetadata") if isinstance(parsed, Mapping) else None
    if isinstance(metadata, Mapping):
        found.append(metadata.get("id"))
    return [str(value) for value in found if isinstance(value, str)]


def _times(task_id: str, created: Any, ended: Any) -> dict[str, Any]:
    return {
        "task": task_id,
        "created_at": None if created is None else _utc(created).isoformat(),
        "ended_at": None if ended is None else _utc(ended).isoformat(),
    }


def _metadata_times(task: Any) -> tuple[Any, Any]:
    """The creation and end time of a task with no result, from GetQuantumTask."""
    try:
        metadata = task.metadata()
    except Exception:
        return None, None
    return metadata.get("createdAt"), metadata.get("endedAt")


def _failure(entry: Any) -> str:
    """Why one executable of a program set gave no counts (a ProgramSetExecutableFailure)."""
    metadata = getattr(entry, "failureMetadata", None)
    reason = getattr(metadata, "failureReason", None) or metadata
    return str(reason) if reason else type(entry).__name__


def _canonical_json(data: Any) -> bytes:
    return (json.dumps(data, sort_keys=True, default=_dump_obj) + "\n").encode("utf-8")


def _stable_device_payload(target: Target) -> dict[str, Any]:
    if target.raw_device is not None:
        return {
            key: value
            for key, value in target.raw_device.items()
            if key not in ("ResponseMetadata", "deviceQueueInfo")
        }
    return {
        "deviceArn": target.arn,
        "deviceStatus": target.device_status,
        "deviceCapabilities": target.properties,
    }


def _capture_envelope(target: Target) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """Build a raw device capture envelope, its JSON bytes, and its metadata summary."""
    raw_payload = (
        dict(target.raw_device) if target.raw_device is not None else dict(target.properties)
    )
    raw_bytes = _canonical_json(raw_payload)
    raw_sha256 = target.raw_sha256 or hashlib.sha256(raw_bytes).hexdigest()
    device_sha256 = hashlib.sha256(_canonical_json(_stable_device_payload(target))).hexdigest()
    retrieved_at = (
        _utc(target.retrieved_at) if target.retrieved_at is not None else datetime.now(UTC)
    )
    envelope = {
        "retrieved_at": retrieved_at.isoformat(),
        "sha256": raw_sha256,
        "device_sha256": device_sha256,
        "device_status": target.device_status,
        "response": raw_payload,
    }
    meta = {
        "retrieved_at": retrieved_at.isoformat(),
        "sha256": raw_sha256,
        "device_sha256": device_sha256,
        "status": target.device_status,
    }
    return envelope, _canonical_json(envelope), meta


def build_manifest(batch: Batch, target: Target) -> tuple[dict[str, Any], bytes, str]:
    """Build the canonical review manifest, its JSON bytes, and its SHA-256 hex digest."""
    sources = batch.program_sources or tuple(c.to_ir("OPENQASM").source for c in batch.circuits)
    device_sha256 = hashlib.sha256(_canonical_json(_stable_device_payload(target))).hexdigest()
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "device_arn": target.arn,
        "device_name": target.name,
        "route": _route(batch.program_set),
        "program_set": batch.program_set,
        "tasks": 1 if batch.program_set else len(batch.planned),
        "shots": batch.shots,
        "total_shots": batch.shots * len(batch.planned),
        "cost_net_usd": str(batch.cost),
        "tests": batch.tests if batch.budget is not None else None,
        "max_circuits": batch.max_circuits,
        "device_capture": {
            "sha256": device_sha256,
            "status": target.device_status,
        },
        "profile": {
            "id": batch.profile.id,
            "fingerprint": batch.profile.calibration_fingerprint,
        },
        "circuits": [
            {
                "name": circuit.name,
                "role": role(circuit.name),
                "qubits": list(circuit.qubits),
                "native_gate_count": _native_gate_count(source),
                "program_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            }
            for circuit, source in zip(batch.planned, sources, strict=True)
        ],
        "predicted_se": {
            "gates": None if batch.design is None else batch.design.gate_error,
            "readout": None if batch.design is None else batch.design.readout_error,
        },
        "identifies": {
            "gates": [] if batch.design is None else list(batch.design.gate_circuits),
            "readout": [] if batch.design is None else list(batch.design.readout_circuits),
        },
        "filtered_over_gate_limit": [
            {"name": name, "native_gate_count": count} for name, count in batch.gate_filtered
        ],
    }
    if batch.series is not None:
        manifest["series"] = dict(batch.series)
    manifest_bytes = _canonical_json(manifest)
    return manifest, manifest_bytes, hashlib.sha256(manifest_bytes).hexdigest()


def _attempt_record(
    *,
    batch: Batch,
    target: Target,
    manifest_sha256: str,
    manifest_path: Path,
    pre_meta: Mapping[str, Any],
    pre_path: Path,
    planned_at: datetime,
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": ATTEMPT_SCHEMA,
        **identity,
        "device": target.name,
        "device_arn": target.arn,
        "vendor": batch.profile.device.vendor,
        "technology": batch.profile.device.technology,
        "date": planned_at.date().isoformat(),
        "planned_at": planned_at.isoformat(),
        "manifest_sha256": manifest_sha256,
        "manifest_file": manifest_path.name,
        "pre_capture_sha256": pre_meta["sha256"],
        "pre_capture_file": pre_path.name,
        "pre_capture_retrieved_at": pre_meta["retrieved_at"],
        "raw_device_sha256": pre_meta["sha256"],
        "stable_device_sha256": pre_meta["device_sha256"],
        "profile_id": batch.profile.id,
        "profile_fingerprint": batch.profile.calibration_fingerprint,
        "route": _route(batch.program_set),
        "requested_shots": batch.shots,
        "total_requested_shots": batch.shots * len(batch.planned),
        "cost_net_usd": str(batch.cost),
        "circuits": [
            {"name": c.name, "role": role(c.name), "qubits": list(c.qubits)} for c in batch.planned
        ],
        "status": "submitted",
    }


def _identity(
    batch: Batch,
    manifest_sha256: str,
    pre_meta: Mapping[str, Any],
    *,
    slot_id: str | None,
    scheduled_role: str,
    replaces_date: str | None,
) -> dict[str, Any]:
    """The fields that name one submission. Each submission gets its own ``attempt_id``.

    ``planned_circuits`` lists the circuits in their order of submission. A paid series run
    also records its ``series``: the seeds, the two test circuits, the permutation and its
    inverse.
    """
    identity: dict[str, Any] = {
        "attempt_id": "att_" + uuid.uuid4().hex[:16],
        "slot_id": slot_id,
        "scheduled_role": scheduled_role,
        "replaces_date": replaces_date,
        "manifest_sha256": manifest_sha256,
        "raw_device_sha256": pre_meta["sha256"],
        "stable_device_sha256": pre_meta["device_sha256"],
        "planned_circuits": [
            {"name": c.name, "program_hash": program_hash(c)} for c in batch.planned
        ],
    }
    if batch.series is not None:
        identity["series"] = dict(batch.series)
    return identity


def _update_attempt(path: Path | None, updates: Mapping[str, Any]) -> bool:
    """Merge ``updates`` into an existing attempt record. Never creates the record."""
    if path is None:
        return False
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(current, dict):
            raise ValueError("the record is not a JSON object")
        current.update(updates)
        write_atomically(path, _canonical_json(current))
    except (OSError, ValueError) as exc:
        print(f"warning: could not update {path} ({_reason(exc)})", file=sys.stderr)
        return False
    return True


_CREDIT_ROLES = ("scheduled", "spare")


def _require_series(*, slot_id: str | None, tests: int, role: str) -> None:
    """Refuse a paid main run that does not use the locked paired series design.

    A scheduled or spare run on a device needs a ``slot_id`` and ``SERIES_TESTS`` tests, with
    or without a budget. A trial run keeps its own design, for example one test circuit.
    """
    if slot_id is not None and tests == SERIES_TESTS:
        return
    raise NoiseVaultError(
        f"a {role} run needs the locked series design with --slot-id and"
        f" --tests {SERIES_TESTS}. The script submitted nothing",
        hint=f"give --slot-id and --tests {SERIES_TESTS}, or --role trial for a trial run",
    )


# An attempt id that ``_identity`` writes, and a manifest hash that ``build_manifest`` gives.
_ATTEMPT_ID = re.compile(r"att_[0-9a-f]{16}")
_MANIFEST_SHA256 = re.compile(r"[0-9a-f]{64}")


def _resolve_attempt(pending: Path, submitted: Submitted) -> tuple[Path | None, str | None]:
    """The attempt record of the submission that ``pending`` records, or why there is none.

    A job file names its record by file name, and the record is in the folder of the job file,
    whatever the output path of the collection is. The job file must record a valid attempt id
    (``att_`` and 16 hex digits) and a valid manifest hash (64 hex digits), and the record must
    hold the same two. Without both, the script never changes the record. Returns the path and
    None, or None and the problem. A job file that names no record gives None and None.
    """
    recorded = submitted.attempt_path
    if recorded is None:
        return None, None
    path = pending.parent / recorded.name
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"could not read the attempt record {path} ({_reason(exc)})"
    if not isinstance(current, dict):
        return None, f"the attempt record {path} is not a JSON object"
    want_id = submitted.identity.get("attempt_id")
    if not isinstance(want_id, str) or not _ATTEMPT_ID.fullmatch(want_id):
        return None, (
            f"{pending} records no attempt id to verify against the attempt record {path}"
        )
    if current.get("attempt_id") != want_id:
        return None, (
            f"the attempt record {path} names attempt {current.get('attempt_id')!r}, not the"
            f" {want_id!r} of {pending}"
        )
    want_manifest = submitted.manifest_sha256
    if not isinstance(want_manifest, str) or not _MANIFEST_SHA256.fullmatch(want_manifest):
        return None, (
            f"{pending} records no manifest hash to verify against the attempt record {path}"
        )
    if current.get("manifest_sha256") != want_manifest:
        return None, f"the attempt record {path} names another manifest than {pending}"
    return path, None


def _attempt_history(path: Path | None) -> list[Any]:
    if path is None:
        return []
    try:
        found = json.loads(path.read_text(encoding="utf-8")).get("post_capture_history")
    except (OSError, ValueError, AttributeError):
        return []
    return list(found) if isinstance(found, list) else []


def _overall_origin(entries: Sequence[Mapping[str, Any]]) -> str:
    if not entries:
        return "unknown"
    origins = {entry.get("count_origin", "unknown") for entry in entries}
    if origins == {"per_shot"}:
        return "per_shot"
    if origins <= {"per_shot", "probabilities"}:
        return "probabilities"
    return "unknown"


def _overall_mitigation(entries: Sequence[Mapping[str, Any]]) -> str:
    if not entries:
        return "unknown"
    states = {str(entry.get("mitigation", "unknown")) for entry in entries}
    if states == {"off"}:
        return "off"
    return ", ".join(sorted(states))


def counts_file(
    profile: Profile,
    submitted: Submitted,
    ran: Ran,
    client: str,
    check: str | None = None,
    *,
    calibration_binding: str | None = None,
    raw_results: Mapping[str, Any] | None = None,
    device_capture: Mapping[str, Any] | None = None,
    raw_response: Mapping[str, Any] | None = None,
) -> MeasuredCounts:
    """``check`` says why the binding to the planned calibration is inconclusive, or is None.

    The circuits of a paid series run go in their design order. Braket reports no order of
    execution, so the series record gives ``execution_order`` "unknown".

    ``planned_circuits`` always lists every planned circuit, also for an old job file with no
    identity. A planned circuit that no accepted task holds, or that gave no counts, makes the
    completion "partial". So does a task list that is not exactly the accepted tasks, in order
    and with each task once, and an accepted task with a circuit that is not planned or that
    another accepted task also holds. On the single-task route each accepted task must hold
    exactly one circuit, and in a program set each accepted task must hold at least one.
    Raises ValueError when the identity lists other planned circuits than the job file plans.
    """
    series = submitted.identity.get("series")
    logical = _logical_order(submitted.planned, series)
    circuits = [c for c in logical if c.name in ran.counts]
    planned_circuits = [{"name": c.name, "program_hash": program_hash(c)} for c in logical]
    given = submitted.identity.get("planned_circuits")
    if given is not None and not _same_plan(given, planned_circuits):
        raise ValueError("the identity lists other planned circuits than the job file plans")
    recorded: dict[str, Any] = {}
    if ran.times:
        recorded["tasks"] = list(ran.times)
    if ran.failed:
        recorded["failed"] = list(ran.failed)
    if ran.probabilities:
        recorded["probabilities"] = {
            "source": "the device gave probabilities, and Braket computed the counts from them",
            "circuits": ran.probabilities,
        }
    if ran.entries:
        recorded["entries"] = list(ran.entries)
        recorded["count_origin"] = _overall_origin(ran.entries)
        recorded["mitigation"] = _overall_mitigation(ran.entries)
    if "/qpu/rigetti/" in submitted.arn and submitted.program_set and not submitted.local:
        recorded["mapping_check"] = {
            "checked": True,
            "ok": not ran.mapping_mismatches,
            "mismatched": list(ran.mapping_mismatches),
        }
    if submitted.manifest_sha256 is not None:
        recorded["manifest_sha256"] = submitted.manifest_sha256
    recorded.update(submitted.identity)
    if given is None:
        recorded["planned_circuits"] = planned_circuits
    accepted = {name for _, names in submitted.tasks for name in names}
    if any(c.name not in ran.counts for c in logical):
        recorded["completion"] = "partial"
        not_submitted = [c.name for c in logical if c.name not in accepted]
        if not_submitted:
            recorded["not_submitted"] = not_submitted
    # The counts must come from the accepted tasks of the planned circuits, and the returned
    # tasks must be the accepted tasks.
    planned_names = {c.name for c in logical}
    unexpected = sorted(n for n in ran.counts if n not in planned_names or n not in accepted)
    problems: list[str] = []
    if unexpected:
        recorded["unexpected_circuits"] = unexpected
        problems.append("the counts do not match the accepted tasks")
    submitted_ids = [task_id for task_id, _ in submitted.tasks]
    if submitted.tasks and (
        list(ran.task_ids) != submitted_ids or len(set(submitted_ids)) != len(submitted_ids)
    ):
        problems.append("the returned task ids do not match the submitted tasks")
    assigned = [name for _, names in submitted.tasks for name in names]
    sizes = [len(names) for _, names in submitted.tasks]
    # A single-task route runs one circuit in each task. A program set runs at least one.
    shape_ok = all(size >= 1 if submitted.program_set else size == 1 for size in sizes)
    if (
        any(name not in planned_names for name in assigned)
        or len(set(assigned)) != len(assigned)
        or not shape_ok
    ):
        problems.append("the accepted tasks do not assign each planned circuit to one task")
    if problems:
        recorded["completion"] = "partial"
    if series is not None:
        recorded["series"] = {**series, "execution_order": "unknown"}
    if raw_response is not None:
        recorded["raw_response"] = dict(raw_response)
    if raw_results is not None:
        recorded["raw_results"] = dict(raw_results)
    if device_capture is not None:
        recorded["device_capture"] = dict(device_capture)
    if calibration_binding is not None:
        recorded["calibration_binding"] = calibration_binding
    if check is not None:
        info: dict[str, Any] = {"inconclusive": True, "reason": check}
        if calibration_binding == "transition":
            info["changed"] = True
        recorded["calibration_check"] = info
    if submitted.unconfirmed is not None:
        problems.insert(
            0,
            f"Braket did not answer the request after the last task ({submitted.unconfirmed}),"
            " so Braket may have created one more task. The counts leave it out",
        )
    if problems:
        recorded["unconfirmed"] = ". ".join(problems)
    return MeasuredCounts.model_validate(
        {
            "nv_counts": COUNTS_FORMAT,
            "source": ran.source,
            "profile": {"id": profile.id, "fingerprint": profile.calibration_fingerprint},
            "backend": profile.device.name,
            "run_at": ran.run_at,
            "bit_order": "clbit0_left",
            "execution": {
                "client": client,
                **{rule.flag: rule.required for rule in _RUN_RULES if rule.flag},
                "job_ids": list(ran.task_ids),
                "options": {
                    "device": submitted.arn,
                    "route": _route(submitted.program_set),
                    "emulator": "LocalEmulator" if submitted.local else None,
                    "shots": submitted.shots,
                    "verbatim": True,
                    "program_set": submitted.program_set,
                    **recorded,
                },
            },
            "circuits": [
                {
                    "name": c.name,
                    "qubits": c.qubits,
                    "ops": c.ops,
                    "shots": sum(ran.counts[c.name].values()),
                    "counts": ran.counts[c.name],
                }
                for c in circuits
            ],
        }
    )


def _same_plan(given: Any, planned: Sequence[Mapping[str, Any]]) -> bool:
    """True when ``given`` lists the same names and program hashes as ``planned``, in any order."""
    if not isinstance(given, list | tuple) or not all(isinstance(g, Mapping) for g in given):
        return False

    def key(item: Mapping[str, Any]) -> tuple[str, str]:
        return str(item.get("name")), str(item.get("program_hash"))

    return sorted(map(key, given)) == sorted(map(key, planned))


def recalibrated(target: Target, submitted: Submitted, ended_at: datetime | None) -> str | None:
    """Why the binding to the planned calibration is inconclusive, or None.

    ``target`` holds the device properties read after the run. Braket gives no calibration
    history, so the counts always bind to the planned calibration. When the device now has
    another calibration, from before the end of the run or with no date, some circuits may have
    run on it.
    """
    if submitted.local:
        return None
    try:
        latest = calibration(target.properties, target.name)
    except NoiseVaultError as exc:
        return f"the script could not read the calibration of {target.name} after the run ({exc})"
    planned = submitted.profile
    if latest.calibration_fingerprint == planned.calibration_fingerprint:
        return None
    when = latest.device.calibrated_at
    if when is not None and ended_at is not None and when > ended_at:
        return None
    date = "with no date" if when is None else f"from {when:%Y-%m-%d %H:%MZ}"
    before = (
        "before the end of the run"
        if ended_at is not None
        else "and the end of the run is not known"
    )
    return (
        f"{target.name} has a calibration {date}, {before}, that is not the"
        f" planned calibration {planned.short_fingerprint}. Braket gives no calibration history,"
        " so the counts bind to the planned calibration, and some circuits may have run on the"
        " new one"
    )


def _check_after(
    open_target: Callable[[], Target],
    submitted: Submitted,
    ran: Ran,
    pending: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str | None, str | None, Target | None, list[dict[str, Any]]]:
    """Read the device after collection without gating on ONLINE status.

    A failed read waits and reads again, once for each delay in ``CAPTURE_DELAYS``. The last
    item is the history of the reads, each with its time.
    """
    if submitted.local:
        return None, None, None, []
    history: list[dict[str, Any]] = []
    reason = "inconclusive (device read failed)"
    for delay in CAPTURE_DELAYS:
        if delay:
            sleep(delay)
        at = datetime.now(UTC).isoformat()
        try:
            latest = open_target()
        except Exception as exc:
            reason = f"inconclusive (device read failed): {_reason(exc)}"
            history.append({"at": at, "ok": False, "error": _reason(exc)})
            continue
        if latest.arn != submitted.arn:
            raise NoiseVaultError(
                f"{pending} records tasks on {submitted.arn}, not on {latest.arn}",
                hint=f"run the command with {device_name(submitted.arn)} to collect them",
            )
        history.append({"at": at, "ok": True, "error": None})
        found = recalibrated(latest, submitted, ran.ended_at)
        if found is None:
            return None, "bound", latest, history
        if "could not read the calibration" in found:
            return found, "inconclusive", latest, history
        return found, "transition", latest, history
    return reason, "inconclusive", None, history


def run(
    *,
    shots: int,
    output: Path,
    pending: Path,
    open_target: Callable[[], Target],
    open_task: Callable[[str], Any],
    price: Price | None,
    confirm_cost: Decimal | None,
    confirm_hash: str | None = None,
    device_arn: str | None = None,
    collect_only: bool = False,
    partial: bool = False,
    deep: bool = False,
    budget: Decimal | None = None,
    tests: int = DEFAULT_TESTS,
    max_circuits: int | None = None,
    single_task: bool = False,
    slot_id: str | None = None,
    scheduled_role: str = "scheduled",
    replaces_date: str | None = None,
    accept_inconclusive: bool = False,
) -> MeasuredCounts | None:
    """Plan, write a manifest, submit, and collect. Returns None when nothing submits.

    ``deep``, ``budget``, ``tests``, ``max_circuits``, and ``single_task`` choose the circuits
    and submission layout as ``prepare`` does. A submission to a device, not to the local
    emulator, needs ``confirm_cost`` and the ``confirm_hash`` of the manifest.

    When the device read after the run fails, the script saves no counts and keeps the job
    file, so a later collection reads the device again. After ``RECAPTURE_WINDOW`` from the
    end of the run, or with ``accept_inconclusive``, it saves the counts with an inconclusive
    binding.
    """
    if scheduled_role not in ROLES:
        raise NoiseVaultError(f"role {scheduled_role!r} is not one of {', '.join(ROLES)}")
    if slot_id is not None and not _SLOT_ID.fullmatch(slot_id):
        raise NoiseVaultError(
            f"slot id {slot_id!r} is not 1 to 64 letters, digits, dots, dashes or underscores"
        )
    if replaces_date is not None and not _DAY.fullmatch(replaces_date):
        raise NoiseVaultError(f"replaces date {replaces_date!r} is not a YYYY-MM-DD date")
    tasks: list[Any]
    manifest_path = beside(output, ".manifest.json")
    pre_path = beside(output, ".device-pre.json")
    attempt_path = beside(output, ".attempt.json")
    unresolved: str | None = None
    if collect_only or pending.exists():
        record, submitted = _resume(pending, partial)
        attempt_found, unresolved = _resolve_attempt(pending, submitted)
        submitted = replace(submitted, attempt_path=attempt_found)
        if unresolved is not None:
            print(
                f"warning: {unresolved}. The script leaves every attempt record unchanged",
                file=sys.stderr,
            )
        if device_arn is not None and device_arn != submitted.arn:
            os.close(record.fd)
            raise NoiseVaultError(
                f"{pending} records tasks on {submitted.arn}, not on {device_arn}",
                hint=f"run the command with {device_name(submitted.arn)} to collect them",
            )
        try:
            tasks = [open_task(task_id) for task_id, _ in submitted.tasks]
        except Exception as exc:
            os.close(record.fd)
            raise NoiseVaultError(
                f"could not open the tasks of {pending} ({_reason(exc)})",
                hint=f"run the same command again. {_new_run(pending)}",
            ) from None
        print(f"collecting {_tasks(submitted.tasks)} that {pending} records")
    else:
        target = open_target()
        if scheduled_role in _CREDIT_ROLES and target.local is None:
            _require_series(slot_id=slot_id, tests=tests, role=scheduled_role)
        if price is None:
            price = _price(target.arn)
        batch = prepare(
            target,
            shots,
            price,
            deep=deep,
            budget=budget,
            tests=tests,
            max_circuits=max_circuits,
            single_task=single_task,
            slot_id=slot_id,
        )
        _, manifest_bytes, manifest_sha256 = build_manifest(batch, target)
        hash12 = manifest_sha256[:12]
        _, pre_bytes, pre_meta = _capture_envelope(target)
        if target.local is None and confirm_cost is None:
            # A preview never replaces the design of a run that already submitted or collected.
            taken = [path for path in (output, attempt_path, pending) if path.exists()]
            if taken:
                raise NoiseVaultError(
                    f"{taken[0]} exists, so another run uses this file name. The script saved"
                    " nothing and submitted nothing",
                    hint="choose a new -o output path for a new preview",
                )
            # A preview saves the design that a person reviews before it shows that design.
            write_atomically(manifest_path, manifest_bytes)
            write_atomically(pre_path, pre_bytes)
        print(summary(batch, target, output, manifest_hash=hash12))
        print()
        if target.local is None:
            if confirm_cost is None:
                print(
                    f"nothing submitted. To submit, run the same command with --confirm-cost"
                    f" {_cents(batch.cost)} {hash12}"
                )
                return None
            if confirm_cost < batch.cost:
                raise NoiseVaultError(
                    f"the run costs about ${_cents(batch.cost)}, more than --confirm-cost"
                    f" {confirm_cost}. The script submitted nothing",
                    hint=f"give --confirm-cost {_cents(batch.cost)} {hash12} to accept the cost",
                )
            given = None if confirm_hash is None else confirm_hash.lower()
            if given != hash12:
                shown = "none" if given is None else given
                raise NoiseVaultError(
                    f"manifest hash {shown} does not match recomputed {hash12}."
                    " The script submitted nothing",
                    hint="run a fresh preview and confirm with the new manifest hash",
                )
            # A confirmation never submits a second task for an attempt that already exists,
            # also when that attempt saved its counts under another output name.
            if attempt_path.exists():
                raise NoiseVaultError(
                    f"{attempt_path} exists, so another run uses this file name. The script"
                    " submitted nothing",
                    hint="choose a new -o output path for a new run",
                )
            pre_profile_path = beside(output, ".profile.json")
            pre_profile_sha = hashlib.sha256(
                file_bytes(batch.profile, pre_profile_path)
            ).hexdigest()
            pre_record: dict[str, Any] | None = {
                "file": pre_path.name,
                **pre_meta,
                "profile_file": pre_profile_path.name,
                "profile_sha256": pre_profile_sha,
                "profile_fingerprint": batch.profile.calibration_fingerprint,
            }
        else:
            pre_record = None
        identity = _identity(
            batch,
            manifest_sha256,
            pre_meta,
            slot_id=slot_id,
            scheduled_role=scheduled_role,
            replaces_date=replaces_date,
        )
        sources = batch.program_sources or tuple(c.to_ir("OPENQASM").source for c in batch.circuits)
        plan_line = line(
            {
                "device": target.arn,
                "local": None if target.local is None else str(target.local),
                "profile": batch.profile.to_dict(),
                "planned": [c.model_dump(mode="json") for c in batch.planned],
                "shots": batch.shots,
                "program_set": batch.program_set,
                "programs": list(sources),
                "manifest_sha256": manifest_sha256,
                "pre_capture": pre_record,
                "attempt_file": None if target.local is not None else attempt_path.name,
                "identity": identity,
            }
        )
        try:
            record = create({pending: plan_line})[pending]
        except FileExistsError:
            raise NoiseVaultError(
                f"{pending} exists, so the script submitted nothing",
                hint="run the same command again to collect the tasks that it records."
                f" {_new_run(pending)}",
            ) from None
        except OSError as exc:
            raise NoiseVaultError(
                f"could not save {pending} ({_reason(exc)})",
                hint="run the same command again. The script submitted nothing",
            ) from None
        # Another run can have saved its counts and deleted its job file after the first check.
        written = [
            path
            for path in (*_collection_files(output), beside(output, ".raw-response.json"))
            if path.exists()
        ]
        if written:
            with contextlib.suppress(OSError):
                record.drop()
            raise NoiseVaultError(
                f"{written[0]} exists, so another run saved its counts. The script submitted"
                " nothing",
                hint="give -o a new file name. The script never replaces a file",
            )
        write_atomically(manifest_path, manifest_bytes)
        active_attempt: Path | None = None
        if target.local is None:
            write_atomically(pre_path, pre_bytes)
            active_attempt = attempt_path
            write_atomically(
                attempt_path,
                _canonical_json(
                    _attempt_record(
                        batch=batch,
                        target=target,
                        manifest_sha256=manifest_sha256,
                        manifest_path=manifest_path,
                        pre_meta=pre_meta,
                        pre_path=pre_path,
                        planned_at=datetime.now(UTC),
                        identity=identity,
                    )
                ),
            )
        created: list[tuple[str, tuple[str, ...]]] = []
        tasks = []

        def keep(task: Any, names: tuple[str, ...]) -> None:
            created.append((task.id, names))
            tasks.append(task)
            try:
                record.append(line({"task": task.id, "circuits": list(names)}))
            except BaseException as exc:
                _keep_elsewhere(output, record, created, exc)

        try:
            submit(target, batch, keep)
        except NoiseVaultError:
            if not created:
                with contextlib.suppress(OSError):
                    record.drop()
                _update_attempt(
                    active_attempt,
                    {
                        "status": "failed",
                        "completion": "failed",
                        "failure_code": "pre_submit_guard",
                    },
                )
            raise
        except BaseException as exc:
            refused = _refused(exc)
            if target.local is not None or (refused and not created):
                with contextlib.suppress(OSError):
                    record.drop()
                _update_attempt(
                    active_attempt,
                    {
                        "status": "failed",
                        "completion": "failed",
                        "failure_code": "submission_refused",
                    },
                )
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise NoiseVaultError(
                    f"Braket refused the task ({_reason(exc)})",
                    hint=(
                        "the script submitted nothing. Run the same command again"
                        if active_attempt is None
                        else "the script submitted nothing. The attempt record keeps the"
                        " refusal, so run the command again with a new -o output path"
                    ),
                ) from None
            _end(record, created, None if refused else _reason(exc))
            os.close(record.fd)
            _update_attempt(
                active_attempt,
                {
                    "status": "failed" if not created else "partial",
                    "completion": "failed" if not created else "partial",
                    "failure_code": (
                        "submission_unconfirmed" if not refused else "partial_submission_refused"
                    ),
                },
            )
            maybe = "" if refused else ". Braket may also have accepted the next task"
            if not created:
                raise NoiseVaultError(
                    f"Braket did not confirm the task ({_reason(exc)}). Braket may have accepted"
                    " it",
                    hint=f"look for a new task in {CONSOLE}. If there is none, delete {pending}"
                    " and run the command again. The script submits nothing while the job file"
                    " exists",
                ) from None
            raise NoiseVaultError(
                f"Braket accepted {_tasks(created)}, and then the submission stopped"
                f" ({_reason(exc)}){maybe}",
                hint="run the same command again to collect the counts of the accepted tasks."
                f" {_new_run(pending)}",
            ) from None
        _end(record, created)
        submitted = Submitted(
            target.arn,
            target.local is not None,
            batch.profile,
            batch.planned,
            batch.shots,
            batch.program_set,
            tuple(created),
            manifest_sha256=manifest_sha256,
            pre_capture=pre_record,
            attempt_path=active_attempt,
            identity=identity,
        )
        where = target.name if target.local is None else "the local emulator"
        print(f"submitted {_tasks(created)} to {where}")
    if not submitted.local:
        print("waiting for the tasks to run")
        print("Ctrl-C stops waiting. Run the same command again to collect the tasks")
    again = f"run the same command again to collect them. {_new_run(pending)}"
    raw_response_path = beside(output, ".raw-response.json")
    raw_response_meta: dict[str, Any] = {}
    # The script checks every output path before it writes any file or changes the attempt
    # record. A raw response file of these tasks can stay, so a retry keeps its responses.
    existing = [path for path in _collection_files(output) if path.exists()]
    try:
        if existing:
            raise NoiseVaultError(
                f"{existing[0]} exists, so the script collected nothing",
                hint=f"run the same command with --collect={shlex.quote(str(pending))} and a"
                " new -o file name. The script never replaces a file",
            )
        previous = {} if submitted.local else _previous_responses(raw_response_path, submitted)
    except NoiseVaultError:
        with contextlib.suppress(OSError):
            if submitted.local:
                record.drop()
            else:
                os.close(record.fd)
        raise

    def persist(data: bytes) -> None:
        try:
            write_atomically(raw_response_path, data)
        except OSError as exc:
            raise NoiseVaultError(
                f"could not save the raw responses to {raw_response_path} ({_reason(exc)})."
                " The script saved no counts",
                hint=again,
            ) from None
        raw_response_meta.update(
            file=raw_response_path.name, sha256=hashlib.sha256(data).hexdigest()
        )
        _update_attempt(
            submitted.attempt_path,
            {
                "raw_response_file": raw_response_path.name,
                "raw_response_sha256": raw_response_meta["sha256"],
            },
        )

    try:
        try:
            ran = collect(tasks, submitted, None if submitted.local else persist, previous)
        except NoiseVaultError as exc:
            if exc.message.startswith("no circuit gave counts"):
                _update_attempt(
                    submitted.attempt_path,
                    {"status": "failed", "completion": "failed", "failure_code": "no_counts"},
                )
            raise NoiseVaultError(exc.message, hint=again) from None
        except Exception as exc:
            raise NoiseVaultError(
                f"could not collect the counts of {_tasks(submitted.tasks)} ({_reason(exc)})",
                hint=again,
            ) from None
        profile = submitted.profile
        check, binding, latest, reads = _check_after(open_target, submitted, ran, pending)
        history = [*_attempt_history(submitted.attempt_path), *reads]
        if latest is None and not submitted.local:
            ended = ran.ended_at or ran.run_at
            deadline = ended + RECAPTURE_WINDOW
            _update_attempt(
                submitted.attempt_path,
                {"post_capture_history": history, "post_capture_deadline": deadline.isoformat()},
            )
            if not accept_inconclusive and datetime.now(UTC) < deadline:
                raise NoiseVaultError(
                    f"could not read {device_name(submitted.arn)} after the run ({check}), so"
                    " the calibration binding is not known. The script saved no counts",
                    hint=f"run the same command again before {deadline:%Y-%m-%d %H:%MZ} to read"
                    " the device again. To save the counts now with an inconclusive binding,"
                    " add --accept-inconclusive",
                )
        _, profile_path, raw_results_path = _files(output)
        raw_results_bytes = _canonical_json(
            {
                "kind": "sdk_summary",
                "device": submitted.arn,
                "route": _route(submitted.program_set),
                "tasks": list(ran.raw_results),
            }
        )
        raw_results_meta = {
            "file": raw_results_path.name,
            "sha256": hashlib.sha256(raw_results_bytes).hexdigest(),
        }
        post_path = beside(output, ".device-post.json")
        post_bytes: bytes | None = None
        post_record: dict[str, Any] | None = None
        if latest is not None and not submitted.local:
            _, post_bytes, post_meta = _capture_envelope(latest)
            post_record = {"file": post_path.name, **post_meta}
            with contextlib.suppress(NoiseVaultError):
                post_profile = calibration(latest.properties, latest.name)
                post_record["profile_sha256"] = hashlib.sha256(
                    file_bytes(post_profile, profile_path)
                ).hexdigest()
                post_record["profile_fingerprint"] = post_profile.calibration_fingerprint
        device_capture = (
            None
            if submitted.local
            else {
                "pre": None if submitted.pre_capture is None else dict(submitted.pre_capture),
                "post": post_record,
                "post_history": history,
            }
        )
        measured = counts_file(
            profile,
            submitted,
            ran,
            _client(submitted.local),
            check,
            calibration_binding=binding,
            raw_results=raw_results_meta,
            device_capture=device_capture,
            raw_response=raw_response_meta or None,
        )
        files: dict[Path, bytes] = {
            output: measured.file_bytes(output),
            profile_path: file_bytes(profile, profile_path),
            raw_results_path: raw_results_bytes,
        }
        if post_bytes is not None:
            files[post_path] = post_bytes
        try:
            for owned in create(files).values():
                os.close(owned.fd)
        except FileExistsError as exc:
            raise NoiseVaultError(
                f"could not save the counts, because {exc.filename} exists",
                hint=f"run the same command with --collect={shlex.quote(str(pending))} and a new"
                " -o file name. The script never replaces a file",
            ) from None
        except OSError as exc:
            raise NoiseVaultError(
                f"could not save the counts ({_reason(exc)})", hint=again
            ) from None
    except BaseException as exc:
        with contextlib.suppress(OSError):
            if submitted.local:
                record.drop()
            else:
                os.close(record.fd)
        if isinstance(exc, KeyboardInterrupt):
            raise NoiseVaultError(
                "stopped before the script saved the counts", hint=again
            ) from None
        raise
    updated = _update_attempt(
        submitted.attempt_path,
        {
            "status": "collected" if len(ran.counts) == len(submitted.planned) else "partial",
            "completion": "complete" if len(ran.counts) == len(submitted.planned) else "partial",
            "collected_at": datetime.now(UTC).isoformat(),
            "counts_file": output.name,
            "counts_sha256": measured.sha256,
            "raw_results_file": raw_results_path.name,
            "raw_results_sha256": raw_results_meta["sha256"],
            "post_capture_file": None if post_record is None else post_record["file"],
            "post_capture_sha256": None if post_record is None else post_record["sha256"],
            "calibration_binding": binding,
            "post_capture_history": history,
            "failed_circuits": [f["circuit"] for f in ran.failed],
            "mapping_mismatches": list(ran.mapping_mismatches),
            "task_count": len(submitted.tasks),
            **(
                {"execution_order": "unknown"}
                if submitted.identity.get("series") is not None
                else {}
            ),
        },
    )
    if unresolved is None and submitted.attempt_path is not None and not updated:
        unresolved = f"could not record the counts in the attempt record {submitted.attempt_path}"
    if unresolved is not None:
        os.close(record.fd)
        print(
            f"error: {unresolved}. The script saved the counts in {output} and kept {pending},"
            " so the attempt stays unresolved. Find the attempt record of these tasks and"
            " record the counts in it before you delete the job file",
            file=sys.stderr,
        )
    else:
        try:
            record.drop()
        except OSError as exc:
            print(
                f"warning: could not delete {pending} ({_reason(exc)}). The script saved the"
                " counts, so you can delete the job file",
                file=sys.stderr,
            )
    if check:
        print(
            f"warning: {check}. The counts file marks the calibration check inconclusive",
            file=sys.stderr,
        )
    for name in ran.mapping_mismatches:
        print(
            f"warning: circuit {name} did not verify the planned physical qubit mapping",
            file=sys.stderr,
        )
    for failure in ran.failed:
        print(
            f"warning: circuit {failure['circuit']} gave no counts ({failure['reason']}). The"
            " counts file records it under execution.options.failed",
            file=sys.stderr,
        )
    if submitted.unconfirmed is not None:
        print(
            f"warning: Braket did not answer the request after {_tasks(submitted.tasks)}"
            f" ({submitted.unconfirmed}), so Braket may have accepted one more task. Look for it in"
            f" {CONSOLE}. The counts leave it out",
            file=sys.stderr,
        )
    gave_none = {f["circuit"] for f in ran.failed}
    missing = [
        c.name for c in submitted.planned if c.name not in ran.counts and c.name not in gave_none
    ]
    if missing:
        print(
            f"warning: the counts leave out {', '.join(missing)}, because Braket did not accept"
            " a task for each circuit",
            file=sys.stderr,
        )
    lines = [
        ("run", f"{ran.run_at:%Y-%m-%d %H:%MZ}, {_tasks(submitted.tasks)}"),
        ("counts file", str(output)),
        ("calibration", f"{profile_path} {profile.short_fingerprint}"),
        ("next", shlex.join(["nv", "compare", str(profile_path), str(output)])),
    ]
    print()
    print("\n".join(f"{label:<{LABEL}}{value}" for label, value in lines))
    return measured


def summary(batch: Batch, target: Target, output: Path, *, manifest_hash: str | None = None) -> str:
    profile = batch.profile
    chain = tuple(dict.fromkeys(q for c in batch.planned for q in c.qubits))
    rows = [("circuit", "qubits", "gates", "role")] + [
        (c.name, "-".join(map(str, c.qubits)), str(len(c.ops)), role(c.name)) for c in batch.planned
    ]
    if not batch.deep:
        rows = [row[:3] for row in rows]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    table = [
        "  ".join(
            f"{cell:>{width}}" if i == 2 else f"{cell:<{width}}"
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    ]
    n = len(batch.planned)
    tasks = "1 program set task" if batch.program_set else f"{n} tasks, one per circuit"
    cost = f"about ${_cents(batch.cost)} (${batch.price.task} a task, ${batch.price.shot} a shot)"
    if target.local is not None:
        cost = f"none on the local emulator, {cost} on {target.name}"
    when = profile.device.calibrated_at
    calibrated = "no date" if when is None else ref_on_day(profile.id, when)
    labels = [
        ("shots", f"{batch.shots} per circuit, {n} circuits in {tasks}"),
        ("cost", cost),
    ]
    if batch.design is not None:
        labels.insert(0, ("budget", f"${batch.budget}"))
        for axis, error in (
            ("gate factor", batch.design.gate_error),
            ("readout factor", batch.design.readout_error),
        ):
            found = "not identified" if error is None else f"{100 * error:.1f}%"
            labels.append((axis, f"predicted standard error {found}"))
    if batch.left_out:
        labels.append(
            (
                "left out",
                f"{plural(batch.left_out, 'circuit')} on more than {MAX_QUBITS} qubits, which"
                " nv compare cannot score",
            )
        )
    if batch.gate_filtered:
        limit = MAX_NATIVE_GATES.get(target.arn)
        names = ", ".join(name for name, _ in batch.gate_filtered)
        labels.append(
            (
                "gate limit",
                f"dropped {plural(len(batch.gate_filtered), 'circuit')} above {limit} native gates"
                f" ({names})",
            )
        )
    if batch.series is not None:
        labels.append(
            (
                "series",
                f"tests {batch.series['fixed_test']} and {batch.series['fresh_test']}, order seed"
                f" {batch.series['order_seed']}",
            )
        )
    if manifest_hash is not None:
        labels.append(("manifest", manifest_hash))
    labels.append(("counts file", str(output)))
    return "\n".join(
        [
            f"{calibrated} {profile.short_fingerprint} on {qubit_loci(chain)}",
            "",
            *table,
            "",
            *(f"{label:<{LABEL}}{value}" for label, value in labels),
        ]
    )


def _keep_elsewhere(
    output: Path, record: Owned, created: list[tuple[str, tuple[str, ...]]], exc: BaseException
) -> NoReturn:
    first = record.data.split(b"\n", 1)[0] + b"\n"
    data = first + b"".join(
        line({"task": task_id, "circuits": list(names)}) for task_id, names in created
    )
    data += line({"end": len(created)})
    kept = beside(output, f".{created[-1][0].rsplit('/', 1)[-1]}.job.json")
    problem = f"could not save task {created[-1][0]} to {record.path} ({_reason(exc)})"
    with contextlib.suppress(OSError):
        os.close(record.fd)
    try:
        os.close(create({kept: data})[kept].fd)
    except OSError as again:
        ids = ", ".join(task_id for task_id, _ in created)
        raise NoiseVaultError(
            f"{problem}, and the script could not save the tasks to {kept} ({_reason(again)})",
            hint=f"find the tasks {ids} in {CONSOLE}",
        ) from None
    raise NoiseVaultError(
        f"{problem}. The script saved the tasks to {kept} and submitted no more tasks",
        hint=f"run the same command with --collect={shlex.quote(str(kept))} to collect them",
    )


def _end(
    record: Owned, created: Sequence[tuple[str, tuple[str, ...]]], unconfirmed: str | None = None
) -> None:
    """Mark the end of the submission, so a collector knows that no task follows.

    ``unconfirmed`` is why Braket did not answer the last request, which can have created a
    task that the job file does not record.
    """
    size = len(record.data)
    end: dict[str, Any] = {"end": len(created)}
    if unconfirmed is not None:
        end["unconfirmed"] = unconfirmed
    try:
        record.append(line(end))
    except OSError as exc:
        with contextlib.suppress(OSError):
            record.cut(size)
        print(
            f"warning: could not mark the end of the submission in {record.path}"
            f" ({_reason(exc)}). To collect the tasks, add --partial",
            file=sys.stderr,
        )


def _refused(exc: BaseException) -> bool:
    """True only when AWS Braket answered with a definitive 4xx client refusal.

    Timeouts, connection drops, server errors, HTTP 408 or 409, and local Python errors are not
    refusals. Braket may still have accepted the task, so the script keeps the job file.
    """
    try:
        from botocore.exceptions import ClientError
    except ImportError:
        return False
    if not isinstance(exc, ClientError):
        return False
    status = (exc.response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 409)


def _resume(pending: Path, partial: bool = False) -> tuple[Owned, Submitted]:
    try:
        fd = os.open(pending, os.O_RDONLY | BINARY)
    except FileNotFoundError:
        raise NoiseVaultError(
            f"no job file {pending}",
            hint="another run collected the tasks or deleted the job file. The script submitted"
            " nothing",
        ) from None
    except OSError as exc:
        raise NoiseVaultError(f"could not read {pending} ({_reason(exc)})") from None
    try:
        with open(fd, "rb", closefd=False) as handle:
            lines = handle.readlines()
        try:
            submitted = _submitted(lines, partial)
        except Exception as exc:
            ids = _task_ids_in(lines)
            raise NoiseVaultError(
                f"{pending} is damaged ({_reason(exc)})",
                hint=f"find the tasks {', '.join(ids)} in {CONSOLE}. {_new_run(pending)}"
                if ids
                else f"look for the tasks in {CONSOLE}. {_new_run(pending)}",
            ) from None
        if submitted.local:
            raise NoiseVaultError(
                f"{pending} records a run on the local emulator, which the script cannot collect"
                " later",
                hint=f"delete {pending}. Then run the same command again",
            )
        if not submitted.tasks:
            raise NoiseVaultError(
                f"{pending} records no task",
                hint=f"look for a new task in {CONSOLE}. {_new_run(pending)}",
            )
        expected = 1 if submitted.program_set else len(submitted.planned)
        if len(submitted.tasks) < expected and not submitted.ended and not partial:
            raise NoiseVaultError(
                f"{pending} records {len(submitted.tasks)} of {expected} tasks and no end of the"
                " submission, so another run may still submit tasks",
                hint="wait until that run ends. If no run submits tasks now, run the same command"
                f" with --partial to collect the tasks that {pending} records",
            )
    except BaseException:
        os.close(fd)
        raise
    return Owned(pending, fd, b"".join(lines)), submitted


def _submitted(lines: list[bytes], partial: bool = False) -> Submitted:
    """The submission that a job file records. With ``partial``, a last line that a failed write
    cut off is left out."""
    if partial and len(lines) > 1 and not lines[-1].endswith(b"\n"):
        lines = lines[:-1]
    first = parse_json(lines[0])
    profile = Profile.model_validate(first["profile"])
    planned = tuple(PlannedCircuit.model_validate(c) for c in first["planned"])
    names = {c.name for c in planned}
    tasks: list[tuple[str, tuple[str, ...]]] = []
    ended = False
    unconfirmed = None
    for raw in lines[1:]:
        entry = parse_json(raw)
        if ended:
            raise ValueError("a line follows the end of the submission")
        if "end" in entry and set(entry) <= {"end", "unconfirmed"}:
            if entry["end"] != len(tasks):
                raise ValueError(f"the end line counts {entry['end']!r} tasks, not {len(tasks)}")
            unconfirmed = entry.get("unconfirmed")
            if unconfirmed is not None and not isinstance(unconfirmed, str):
                raise ValueError(f"unconfirmed is {unconfirmed!r}")
            ended = True
            continue
        task_id, circuits = entry["task"], tuple(entry["circuits"])
        if not isinstance(task_id, str) or not task_id or not set(circuits) <= names:
            raise ValueError(f"the task line {raw.decode('utf-8', 'replace').strip()} is not valid")
        tasks.append((task_id, circuits))
    shots = first["shots"]
    if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
        raise ValueError(f"shots is {shots!r}")
    probe = Ran(
        "hardware", datetime.now(UTC), {c.name: {"0" * len(c.qubits): 1} for c in planned}, ()
    )
    raw_manifest = first.get("manifest_sha256")
    raw_pre = first.get("pre_capture")
    raw_attempt = first.get("attempt_file")
    raw_identity = first.get("identity")
    submitted = Submitted(
        first["device"],
        first["local"] is not None,
        profile,
        planned,
        shots,
        bool(first["program_set"]),
        tuple(tasks),
        ended,
        unconfirmed,
        manifest_sha256=raw_manifest if isinstance(raw_manifest, str) else None,
        pre_capture=raw_pre if isinstance(raw_pre, Mapping) else None,
        attempt_path=Path(raw_attempt) if isinstance(raw_attempt, str) and raw_attempt else None,
        identity=dict(raw_identity) if isinstance(raw_identity, Mapping) else {},
    )
    _bind(profile, counts_file(profile, submitted, probe, "check"))
    return submitted


def _task_ids_in(lines: list[bytes]) -> list[str]:
    found = []
    for raw in lines[1:]:
        with contextlib.suppress(ValueError):
            entry = parse_json(raw)
            if isinstance(entry, dict) and isinstance(entry.get("task"), str):
                found.append(entry["task"])
    return found


def _clbit0_left(
    circuit: PlannedCircuit, found: Mapping[str, Any], measured: Sequence[int]
) -> dict[str, int]:
    """Reorder Braket bitstrings into circuit qubit order after checking keys and counts."""
    if sorted(measured) != sorted(circuit.qubits):
        raise NoiseVaultError(
            f"circuit {circuit.name}: Braket measured {qubit_loci(tuple(measured))}, not the"
            f" planned {qubit_loci(circuit.qubits)}"
        )
    counts: dict[str, int] = {}
    for key, n in found.items():
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 0:
            raise NoiseVaultError(
                f"circuit {circuit.name}: count for {key!r} is {n!r}, not a non-negative integer"
            )
        reordered = _clbit0_left_key(circuit, key, measured)
        counts[reordered] = counts.get(reordered, 0) + int(n)
    return counts


def _clbit0_left_key(circuit: PlannedCircuit, key: Any, measured: Sequence[int]) -> str:
    width = len(measured)
    if not isinstance(key, str) or len(key) != width or any(bit not in "01" for bit in key):
        raise NoiseVaultError(
            f"circuit {circuit.name}: bitstring {key!r} is not {width} bits of 0 and 1"
        )
    position = {q: i for i, q in enumerate(measured)}
    return "".join(key[position[q]] for q in circuit.qubits)


def _cents(amount: Decimal) -> Decimal:
    """``amount`` rounded up to the cent, so that the amount shown passes --confirm-cost."""
    return amount.quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def _same_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and abs(abs(np.vdot(a, b)) - len(a)) < 1e-9


def _utc(stamp: str | datetime) -> datetime:
    when = stamp if isinstance(stamp, datetime) else datetime.fromisoformat(stamp)
    return (when if when.tzinfo else when.replace(tzinfo=UTC)).astimezone(UTC)


def _client(local: bool) -> str:
    from braket._sdk import __version__

    return f"amazon-braket-sdk {__version__}" + (" LocalEmulator" if local else "")


def _price(arn: str) -> Price:
    try:
        return PRICES[arn]
    except KeyError:
        raise NoiseVaultError(
            f"the script has no price for {arn}",
            hint=f"give --task-price and --shot-price in US dollars from {PRICING}",
        ) from None


def _tasks(tasks: Sequence[tuple[str, tuple[str, ...]]]) -> str:
    ids = [task_id for task_id, _ in tasks]
    return f"task {ids[0]}" if len(ids) == 1 else f"{len(ids)} tasks ({', '.join(ids)})"


def _new_run(pending: Path) -> str:
    return f"To submit a new run, delete {pending}. Then run the command without --collect"


def _files(output: Path) -> tuple[Path, Path, Path]:
    return output, beside(output, ".profile.json"), beside(output, ".raw-results.json")


def _collection_files(output: Path) -> tuple[Path, ...]:
    """Every file that a collection creates beside ``output``, except the raw responses."""
    return (*_files(output), beside(output, ".device-post.json"))


def _reason(exc: BaseException) -> str:
    return exc.message if isinstance(exc, NoiseVaultError) else str(exc) or type(exc).__name__


def region(arn: str) -> str:
    """The AWS region of a device or task ARN, such as eu-north-1."""
    parts = arn.split(":")
    if len(parts) < 4 or not parts[3]:
        raise NoiseVaultError(f"{arn} names no AWS region")
    return parts[3]


def _session(arn: str) -> Any:
    import boto3
    from braket.aws import AwsSession

    return AwsSession(boto_session=boto3.Session(region_name=region(arn)))


def open_aws(arn: str) -> Target:
    from braket.aws import AwsDevice

    try:
        session = _session(arn)
        captured: dict[str, Any] = {}
        original_get_device = session.get_device

        def capturing_get_device(arn: str, *, _target: str = arn) -> dict[str, Any]:
            response = original_get_device(arn)
            if arn == _target:
                captured["raw"] = response
                captured["at"] = datetime.now(UTC)
            return response

        session.get_device = capturing_get_device
        try:
            device = AwsDevice(arn, aws_session=session)
        finally:
            session.get_device = original_get_device
        raw_device = captured.get("raw")
        retrieved_at = captured.get("at") or datetime.now(UTC)
        if isinstance(raw_device, Mapping) and isinstance(
            raw_device.get("deviceCapabilities"), str
        ):
            properties = json.loads(raw_device["deviceCapabilities"])
        else:
            properties = json.loads(device.properties.json())
    except Exception as exc:
        raise NoiseVaultError(
            f"could not open {arn} through your AWS account ({_reason(exc)})",
            hint="set up AWS credentials for Amazon Braket. The script submitted nothing",
        ) from None
    raw_status = (
        raw_device.get("deviceStatus")
        if isinstance(raw_device, Mapping)
        else getattr(device, "status", None)
    )
    status = raw_status if isinstance(raw_status, str) else None
    raw_payload = (
        dict(raw_device) if isinstance(raw_device, Mapping) else {"deviceCapabilities": properties}
    )
    raw_sha256 = hashlib.sha256(_canonical_json(raw_payload)).hexdigest()
    return Target(
        arn=arn,
        name=device_name(arn),
        device=device,
        properties=properties,
        raw_device=raw_payload,
        retrieved_at=retrieved_at,
        raw_sha256=raw_sha256,
        device_status=status,
    )


def open_local(arn: str, path: Path) -> Target:
    """A LocalEmulator of saved device properties.

    ``path`` holds plain device properties, or a saved ``.device-pre.json`` capture, whose
    GetDevice response must name ``arn`` and match its SHA-256.
    """
    from braket.emulation.local_emulator import LocalEmulator

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise NoiseVaultError(f"could not read {path} ({_reason(exc)})") from None
    except ValueError as exc:
        raise NoiseVaultError(f"{path} is not JSON ({_reason(exc)})") from None
    response, envelope = _local_response(arn, path, data)
    capabilities = response.get("deviceCapabilities") if response is not None else data
    try:
        properties = (
            json.loads(capabilities) if isinstance(capabilities, str) else dict(capabilities)
        )
        device = LocalEmulator.from_json(json.dumps(properties))
    except Exception as exc:
        raise NoiseVaultError(
            f"{path} is not a Braket device properties file ({_reason(exc)})",
            hint="save the file with AwsDevice(arn).properties.json(), or give the"
            " .device-pre.json file that the script saved",
        ) from None
    raw = response if response is not None else properties
    retrieved_at = datetime.now(UTC)
    if envelope is not None and isinstance(envelope.get("retrieved_at"), str):
        with contextlib.suppress(ValueError):
            retrieved_at = _utc(envelope["retrieved_at"])
    status = response.get("deviceStatus") if response is not None else None
    return Target(
        arn=arn,
        name=device_name(arn),
        device=device,
        properties=properties,
        local=path,
        raw_device=raw,
        retrieved_at=retrieved_at,
        raw_sha256=hashlib.sha256(_canonical_json(raw)).hexdigest(),
        device_status=status if isinstance(status, str) else None,
    )


def _local_response(
    arn: str, path: Path, data: Any
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """The GetDevice response and its capture envelope in ``data``, or None for properties."""
    if not isinstance(data, Mapping):
        raise NoiseVaultError(f"{path} is not a Braket device properties file")
    envelope = data if isinstance(data.get("response"), Mapping) else None
    response = envelope["response"] if envelope is not None else data
    if "deviceCapabilities" not in response:
        if envelope is not None:
            raise NoiseVaultError(f"{path} holds a capture with no deviceCapabilities")
        return None, None
    found = response.get("deviceArn")
    if found != arn:
        raise NoiseVaultError(
            f"{path} is a capture of {found}, not of {arn}",
            hint=f"give the capture of {device_name(arn)}",
        )
    if envelope is not None:
        digest = hashlib.sha256(_canonical_json(dict(response))).hexdigest()
        if envelope.get("sha256") != digest:
            raise NoiseVaultError(
                f"{path} records the SHA-256 {envelope.get('sha256')}, but its response has"
                f" {digest}",
                hint="give the capture file as the script saved it",
            )
    return response, envelope


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        import braket.aws  # noqa: F401
    except ImportError:
        return _fail("run_on_braket.py needs amazon-braket-sdk", install_hint("braket"))
    pending = args.collect or beside(args.output, ".job.json")
    collect_only = args.collect is not None or pending.exists()
    if (args.task_price is None) != (args.shot_price is None):
        return _fail("give --task-price and --shot-price together")
    if args.budget is not None and args.shots is not None:
        return _fail(
            "give --budget or --shots, not both",
            "--budget chooses the shots of each circuit",
        )
    if args.max_circuits is not None and args.budget is None:
        return _fail("--max-circuits needs --budget")
    price = None if args.task_price is None else Price(args.task_price, args.shot_price)
    try:
        arn = arn_of(args.device)
        known = PRICES.get(arn)
        if (
            price is not None
            and known is not None
            and (price.task < known.task or price.shot < known.shot)
        ):
            raise NoiseVaultError(
                f"--task-price {price.task} and --shot-price {price.shot} are below the price of"
                f" {device_name(arn)} (${known.task} a task, ${known.shot} a shot)",
                hint="a lower price would show a cost below the bill. Leave out --task-price and"
                f" --shot-price, or give the prices of {PRICING} if they rose",
            )
        if collect_only and not pending.exists():
            raise NoiseVaultError(
                f"no job file {pending}",
                hint="give --collect the .job.json file that the script saved beside the counts"
                " file",
            )
        for path in _files(args.output):
            if path.exists():
                raise NoiseVaultError(
                    f"{path} exists",
                    hint="give -o a new file name. The script never replaces a file",
                )
        folder = args.output.parent
        if not folder.is_dir() or not os.access(folder, os.W_OK):
            raise NoiseVaultError(
                f"cannot write to {folder}", hint="give -o a folder you can write to"
            )
        measured = run(
            shots=DEFAULT_SHOTS if args.shots is None else args.shots,
            output=args.output,
            pending=pending,
            open_target=(
                (lambda: open_aws(arn))
                if args.local is None
                else (lambda: open_local(arn, args.local))
            ),
            open_task=_open_task,
            price=price,
            confirm_cost=args.confirm_cost,
            confirm_hash=args.confirm_hash,
            device_arn=arn,
            collect_only=collect_only,
            partial=args.partial,
            deep=args.suite,
            budget=args.budget,
            tests=args.tests,
            max_circuits=args.max_circuits,
            single_task=args.single_task,
            slot_id=args.slot_id,
            scheduled_role=args.role,
            replaces_date=args.replaces_date,
            accept_inconclusive=args.accept_inconclusive,
        )
    except NoiseVaultError as exc:
        return _fail(exc.message, exc.hint)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
    del measured
    return 0


def _open_task(task_id: str) -> Any:
    from braket.aws import AwsQuantumTask

    return AwsQuantumTask(task_id, aws_session=_session(task_id))


class _ConfirmCostAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        amount_text, hash_text = values
        try:
            amount = _dollars(amount_text)
            digest = _manifest_hash(hash_text)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        namespace.confirm_cost = amount
        namespace.confirm_hash = digest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_on_braket.py",
        description="Run the nv compare circuits on an Amazon Braket device and save the counts.",
    )
    known = ", ".join(device_name(arn) for arn in PRICES)
    parser.add_argument("device", metavar="DEVICE", help=f"a device ARN, or one of {known}")
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        type=Path,
        required=True,
        help="the counts file to write, which must not exist yet",
    )
    parser.add_argument(
        "--shots",
        metavar="N",
        type=_positive,
        help=f"shots per circuit (default {DEFAULT_SHOTS})",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="run the deep circuit set of noisevault.suite, which holds the nv compare circuits"
        " and deep mirror circuits",
    )
    parser.add_argument(
        "--budget",
        metavar="USD",
        type=_dollars,
        help="choose circuits and shots from noisevault.suite for at most USD. Implies --suite",
    )
    parser.add_argument(
        "--tests",
        metavar="K",
        type=_non_negative,
        default=DEFAULT_TESTS,
        help=f"number of held-out test circuits for --budget (default {DEFAULT_TESTS})",
    )
    parser.add_argument(
        "--max-circuits",
        metavar="M",
        type=_positive,
        default=None,
        help="maximum number of circuits in a --budget design",
    )
    parser.add_argument(
        "--single-task",
        action="store_true",
        help="submit one task per circuit, also on a device that supports a program set",
    )
    parser.add_argument(
        "--confirm-cost",
        nargs=2,
        metavar=("USD", "HASH12"),
        action=_ConfirmCostAction,
        default=None,
        help="submit if cost is at most USD and manifest hash matches HASH12",
    )
    parser.set_defaults(confirm_hash=None)
    parser.add_argument(
        "--local",
        metavar="PROPERTIES",
        type=Path,
        help="run on the free Braket LocalEmulator of a saved device properties file",
    )
    parser.add_argument(
        "--collect",
        metavar="JOB_FILE",
        type=Path,
        help="collect the tasks that JOB_FILE records instead of submitting new tasks",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="collect the tasks of a job file whose submission stopped before its end",
    )
    parser.add_argument(
        "--accept-inconclusive",
        action="store_true",
        help="save the counts with an inconclusive binding when the device read after the run"
        " fails, without waiting for a later collection",
    )
    parser.add_argument(
        "--slot-id",
        metavar="ID",
        help="the schedule slot of this submission. With --tests 2, the slot also chooses the"
        " fresh test circuit and the order of the circuits",
    )
    parser.add_argument(
        "--role",
        choices=ROLES,
        default="scheduled",
        help="the role of this submission in the schedule (default scheduled). A paid scheduled"
        " or spare run needs --slot-id and --tests 2",
    )
    parser.add_argument(
        "--replaces-date",
        metavar="YYYY-MM-DD",
        help="the date of the scheduled run that this spare replaces",
    )
    parser.add_argument("--task-price", metavar="USD", type=_dollars, help="the price per task")
    parser.add_argument("--shot-price", metavar="USD", type=_dollars, help="the price per shot")
    return parser


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive whole number")
    return value


def _non_negative(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a non-negative whole number")
    return value


def _manifest_hash(text: str) -> str:
    lower = text.lower()
    if not _HASH12.fullmatch(lower):
        raise argparse.ArgumentTypeError(f"{text!r} is not a 12-character hex manifest hash")
    return lower


def _dollars(text: str) -> Decimal:
    try:
        value = Decimal(text.removeprefix("$"))
    except InvalidOperation:
        value = Decimal("NaN")
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not an amount in US dollars, such as 23.50")
    return value


def _fail(message: str, hint: str | None = None) -> int:
    print(f"error: {message}", file=sys.stderr)
    if hint:
        print(f"hint: {hint}", file=sys.stderr)
    return 1


def _warning_line(message: Warning | str, *_: Any, **__: Any) -> None:
    print(f"warning: {message}", file=sys.stderr)


if __name__ == "__main__":
    warnings.showwarning = _warning_line
    sys.exit(main())
