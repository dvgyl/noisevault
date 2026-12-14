"""The counts file: one run on a device, bound to one profile, its qubits and the exact ops.

:func:`plan` gives the circuits to run, :func:`simulate` draws counts for them from a profile,
and :func:`load_counts` reads a counts file. ``nv compare`` scores a profile on the result.
The models define the file, as :class:`~noisevault.Profile` does. The models are frozen, refuse
extra keys and are canonical after validation. Validation writes each counts key with
classical bit 0 on the left and drops zero entries. Thus the same run gives the same bytes and
the same ``sha256`` in either bit order.
"""

from __future__ import annotations

import json
import math
import operator
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, NamedTuple

import numpy as np
from pydantic import (
    BeforeValidator,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    Strict,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from . import __version__, check, gates
from .conversion import UnknownGates
from .errors import (
    CountsError,
    LayoutError,
    NoiseVaultError,
    did_you_mean,
    json_path,
    plural,
    qubit_loci,
)
from .profile import (
    Count,
    CountsSource,
    Fingerprint,
    FrozenDict,
    JsonObject,
    Profile,
    QubitIndex,
    Text,
    UtcDatetime,
    _Model,
    _readable_json,
    _sha256,
    _string_keys,
    gzip_reproducibly,
    read_json_file,
    write_atomically,
)
from .reference import MAX_QUBITS, Op, charged_as, outcome_bits, probabilities
from .report import Report
from .table import GateNoise

COUNTS_FORMAT = "1.0"
MEASURED_FORMAT = "1.1"
COUNTS_FORMATS = (COUNTS_FORMAT, MEASURED_FORMAT)
# A circuit can be wider than the exact simulator holds. Only the stabilizer forecast scores it.
MAX_CIRCUIT_QUBITS = 256
WIDE_HINT = (
    f"select the circuits of {MAX_QUBITS} qubits or fewer, or score the wider circuits with"
    " noisevault.events.score_wide"
)
_MAX_OUTCOMES = 4096
_MAX_SHOTS = 10_000_000_000
# numpy's multivariate hypergeometric sampler takes fewer than 10**9 items.
_MAX_SPLIT_SHOTS = 10**9 - 1
SPLIT_ALGORITHM = "multivariate_hypergeometric_v1"
_LINEAGE_OPS = frozenset({"select", "split"})
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
BitOrder = Literal["clbit0_left", "qiskit"]


_OP_EXAMPLE = '["rz", [0], [1.5708]]'
_KEY_HINT = "write each key in 0 and 1, one bit per circuit qubit"
_DELAY_HINT = 'give the idle time in nanoseconds, 0 or more, such as ["delay", [0], [68.0]]'
_NOT_OPS = {
    "measure": "the device measures each measured circuit qubit once, after the last op",
    "reset": "every shot starts with each qubit in 0",
}
_OP_NAMES = sorted(["delay", *(n for n, g in gates.GATES.items() if g.unitary is not None)])


def _op_from_wire(value: Any) -> Op:
    if isinstance(value, Op):
        value = (value.name, value.qubits, value.params)
    shaped = isinstance(value, list | tuple) and len(value) == 3
    name, qubits, params = value if shaped else (None, None, None)
    if not (
        isinstance(name, str)
        and isinstance(qubits, list | tuple)
        and all(isinstance(q, int) and not isinstance(q, bool) and q >= 0 for q in qubits)
        and isinstance(params, list | tuple)
        and all(isinstance(p, int | float) and not isinstance(p, bool) for p in params)
    ):
        raise CountsError(
            f"{_shown(value)} is not an op",
            hint=f"write an op as [name, [circuit qubits], [parameters]], such as {_OP_EXAMPLE}",
        )
    op = Op(name, tuple(qubits), tuple(_real(p) for p in params))
    if op.name == "delay":
        _check_delay(op)
    else:
        _check_gate(op)
    return op


def _op_to_wire(op: Op) -> list[Any]:
    return [op.name, list(op.qubits), list(op.params)]


def _check_delay(op: Op) -> None:
    if len(op.qubits) != 1:
        raise CountsError(
            f"a delay idles one qubit, not {len(op.qubits)}", hint="write one delay for each qubit"
        )
    if len(op.params) != 1:
        raise CountsError(f"a delay takes one duration, not {len(op.params)}", hint=_DELAY_HINT)
    (duration,) = op.params
    if not math.isfinite(duration):
        raise CountsError(f"delay duration {duration} is not a finite number", hint=_DELAY_HINT)
    if duration < 0:
        raise CountsError(f"delay duration {duration:g} ns is negative", hint=_DELAY_HINT)


def _check_gate(op: Op) -> None:
    if op.name in _NOT_OPS:
        raise CountsError(
            f"ops cannot hold {op.name}, because {_NOT_OPS[op.name]}", hint=f"remove the {op.name}"
        )
    info = gates.lookup(op.name)
    if info is None or info.unitary is None:
        raise CountsError(
            f"{_shown(op.name)} is not a gate NoiseVault can simulate",
            hint=f"{did_you_mean(op.name, _OP_NAMES)}use a gate name from the registry, such as"
            " sx, cz or rz, or delay",
        )
    if len(op.qubits) != info.arity:
        raise CountsError(f"{op.name} acts on {plural(info.arity, 'qubit')}, not {len(op.qubits)}")
    if len(set(op.qubits)) != len(op.qubits):
        raise CountsError(
            f"{op.name} acts on {qubit_loci(op.qubits)}, but its qubits must be distinct"
        )
    if len(op.params) != len(info.params):
        names = f" ({', '.join(info.params)})" if info.params else ""
        raise CountsError(
            f"{op.name} takes {plural(len(info.params), 'parameter')}{names}, not {len(op.params)}"
        )
    bad = next((p for p in op.params if not math.isfinite(p)), None)
    if bad is not None:
        raise CountsError(f"{op.name} parameter {bad} is not a finite number")


WireOp = Annotated[Op, BeforeValidator(_op_from_wire), PlainSerializer(_op_to_wire)]


@dataclass(frozen=True)
class _RunRule:
    flag: str | None
    option: str | None
    required: bool | str
    consequence: str
    remedy: str


_RUN_RULES = (
    _RunRule(
        "transpiled",
        None,
        False,
        "the device may have run ops other than the listed ones",
        "as planned, without transpiling them",
    ),
    _RunRule(
        "gate_twirling",
        "twirling.enable_gates",
        False,
        "the device ran random Pauli gates that the ops do not list",
        "without gate twirling",
    ),
    _RunRule(
        "measure_twirling",
        "twirling.enable_measure",
        False,
        "the device flipped qubits at random before measuring them, which changes readout error",
        "without measurement twirling",
    ),
    _RunRule(
        "dynamical_decoupling",
        "dynamical_decoupling.enable",
        False,
        "the device added pulses to idle qubits that the ops do not list",
        "without dynamical decoupling",
    ),
    _RunRule(
        "init_qubits",
        "execution.init_qubits",
        True,
        "a shot may start where the previous one ended, not from 0",
        "with every qubit reset before each shot",
    ),
    _RunRule(
        None,
        "execution.meas_type",
        "classified",
        "the job returned IQ data, not bitstrings",
        "with classified measurements",
    ),
)

SAMPLER_V2_OPTIONS: Mapping[str, Any] = MappingProxyType(
    {rule.option: rule.required for rule in _RUN_RULES if rule.option}
)


class ProfileBinding(_Model):
    """The profile a run was planned from: its id and its fingerprint without unmodeled_error."""

    id: Text
    fingerprint: Fingerprint


class Execution(_Model):
    """How the device ran the circuits. Format 1.0 admits only runs of exactly the listed ops,
    each shot from a fresh ground state, with no twirling, decoupling or mitigation.

    ``client`` is free text, such as "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2", and
    ``options`` holds the options as submitted.
    """

    client: Text
    transpiled: Literal[False]
    gate_twirling: Literal[False]
    measure_twirling: Literal[False]
    dynamical_decoupling: Literal[False]
    init_qubits: Literal[True]
    job_ids: tuple[Text, ...] = ()
    options: JsonObject = Field(default_factory=FrozenDict)

    @model_validator(mode="before")
    @classmethod
    def _flags(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        for rule in _RUN_RULES:
            if rule.flag is None or rule.flag not in data:
                continue
            value = data[rule.flag]
            if not isinstance(value, bool):
                raise CountsError(f"{rule.flag} is {_shown(value)}. Give true or false")
            if value != rule.required:
                raise CountsError(
                    f"{rule.flag} is {_shown(value)}, so {rule.consequence}",
                    hint=f"run the circuits again {rule.remedy}",
                )
        return data

    @model_validator(mode="after")
    def _no_contradiction(self) -> Execution:
        for rule in _RUN_RULES:
            found = _option(self.options, rule.option) if rule.option else None
            # The type counts too, because 0 == False and 1 == True in Python.
            if found is not None and (
                type(found[1]) is not type(rule.required) or found[1] != rule.required
            ):
                path, value = found
                required = (
                    _shown(rule.required) if isinstance(rule.required, str) else rule.required
                )
                raise CountsError(
                    f"options.{path} is {_shown(value)}, so {rule.consequence}",
                    hint=f"run the circuits again with the SamplerV2 option {rule.option}"
                    f" set to {required}",
                )
        return self


def _option(options: Mapping[str, Any], path: str) -> tuple[str, Any] | None:
    parts = path.split(".")
    value: Any = options
    for depth, part in enumerate(parts):
        if not isinstance(value, Mapping):
            stands_for_the_whole_path = ".".join(parts[:depth])
            return stands_for_the_whole_path, value
        if part not in value:
            return None
        value = value[part]
    return path, value


class PlannedCircuit(_Model):
    """A circuit on physical qubits. Circuit qubit i is ``qubits[i]``.

    After every op, the device measures the circuit qubits of ``measured`` together. Bit j of a
    counts key is circuit qubit ``measured[j]``. With ``measured`` None, the device measures all
    qubits, circuit qubit i into bit i.
    """

    name: Text
    qubits: Annotated[tuple[QubitIndex, ...], Field(min_length=1, max_length=MAX_CIRCUIT_QUBITS)]
    ops: tuple[WireOp, ...]
    measured: tuple[QubitIndex, ...] | None = None

    @field_validator("measured")
    @classmethod
    def _measured_fits(
        cls, measured: tuple[int, ...] | None, info: ValidationInfo
    ) -> tuple[int, ...] | None:
        qubits = info.data.get("qubits")
        if measured is None or qubits is None:
            return measured
        if not measured:
            raise CountsError(
                "measured lists no circuit qubit",
                hint="list the measured circuit qubits, or remove measured to measure every qubit",
            )
        repeated = next((q for q, times in Counter(measured).items() if times > 1), None)
        if repeated is not None:
            raise CountsError(
                f"measured lists circuit qubit {repeated} twice",
                hint="the device measures each circuit qubit at most once",
            )
        outside = next((q for q in measured if q >= len(qubits)), None)
        if outside is not None:
            raise CountsError(
                f"measured lists circuit qubit {outside}, but the circuit has"
                f" {plural(len(qubits), 'qubit')}",
                hint="measured lists circuit qubits, which are indices into qubits",
            )
        return None if measured == tuple(range(len(qubits))) else measured

    @model_serializer(mode="wrap")
    def _no_measured_field(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.measured is None:
            data.pop("measured", None)
        return data

    @property
    def width(self) -> int:
        """The number of bits in a counts key, which is the number of measured qubits."""
        return len(self.qubits) if self.measured is None else len(self.measured)

    @property
    def measured_qubits(self) -> tuple[int, ...]:
        """The physical qubits that the device measures, in the order of the key bits."""
        if self.measured is None:
            return self.qubits
        return tuple(self.qubits[i] for i in self.measured)

    @model_validator(mode="after")
    def _ops_fit(self) -> PlannedCircuit:
        repeated = next((q for q, times in Counter(self.qubits).items() if times > 1), None)
        if repeated is not None:
            raise CountsError(f"qubits lists qubit {repeated} twice")
        n = len(self.qubits)
        for i, op in enumerate(self.ops):
            outside = next((q for q in op.qubits if q >= n), None)
            if outside is not None:
                measured = {1: "circuit qubit 0", 2: "circuit qubits 0 and 1"}.get(
                    n, f"circuit qubits 0 to {n - 1}"
                )
                raise CountsError(
                    f"ops[{i}] acts on circuit qubit {_shown(outside)}, but the circuit measures"
                    f" only {measured}",
                    hint="circuit qubit i is qubits[i], so list the qubit in qubits or fix the op",
                )
        return self


class MeasuredCircuit(PlannedCircuit):
    shots: Count
    counts: Annotated[
        dict[str, Annotated[int, Strict(), Field(ge=0)]], BeforeValidator(_string_keys)
    ]

    @field_validator("shots")
    @classmethod
    def _shots_fit(cls, shots: int) -> int:
        if shots > _MAX_SHOTS:
            raise CountsError(
                f"{shots} is more than {_MAX_SHOTS}, the most shots that a counts file accepts for"
                " one circuit",
                hint="split the shots over several circuits with the same qubits and ops",
            )
        return shots

    @field_validator("counts")
    @classmethod
    def _canonical_counts(cls, counts: dict[str, int], info: ValidationInfo) -> FrozenDict:
        measured = info.data.get("measured")
        width = len(measured) if measured else len(info.data.get("qubits", ()))
        for key in counts:
            if not set(key) <= {"0", "1"}:
                raise CountsError(
                    f"key {_shown(key)} holds characters other than 0 and 1", hint=_KEY_HINT
                )
            if width and len(key) != width:
                raise CountsError(
                    f"key {_shown(key)} has {plural(len(key), 'bit')}, but the circuit"
                    f" measures {plural(width, 'qubit')}",
                    hint=_KEY_HINT,
                )
        return FrozenDict({key: counts[key] for key in sorted(counts) if counts[key]})

    @model_validator(mode="after")
    def _counts_fit(self) -> MeasuredCircuit:
        total = sum(self.counts.values())
        if total != self.shots:
            raise CountsError(
                f"counts sum to {total}, but shots is {self.shots}",
                hint="give the count of every outcome, so they add up to shots",
            )
        return self

    def vector(self) -> np.ndarray:
        """A new int64 array of 2**width counts, in the order of :func:`outcome_probabilities`.

        The first bit of a key is the most significant bit. Each call makes a new array, so the
        model stays immutable and its ``sha256`` stays correct. Raises CountsError for a circuit
        on more than ``MAX_QUBITS`` qubits, whose counts stay a dict of bit strings.
        """
        refuse_wide([self], "a vector of all outcomes can hold")
        width = self.width
        keys = (outcome_bits(index, width) for index in range(2**width))
        return np.array([self.counts.get(key, 0) for key in keys], dtype=np.int64)


class MeasuredCounts(_Model):
    """A counts file. ``run_at`` is when the device started the first circuit. ``bit_order``
    "qiskit" puts classical bit 0 rightmost in a key. After validation, ``bit_order`` is
    "clbit0_left".
    """

    nv_counts: Literal["1.0", "1.1"]
    source: CountsSource
    profile: ProfileBinding
    backend: Text
    run_at: UtcDatetime
    bit_order: BitOrder
    execution: Execution
    circuits: Annotated[tuple[MeasuredCircuit, ...], Field(min_length=1)]

    @model_validator(mode="before")
    @classmethod
    def _version(cls, data: Any) -> Any:
        """Format 1.1 when a circuit has ``measured``, else format 1.0."""
        if not isinstance(data, Mapping) or data.get("nv_counts") not in COUNTS_FORMATS:
            return data
        circuits = data.get("circuits")
        if not isinstance(circuits, list | tuple):
            return data
        given = [
            c.measured if isinstance(c, PlannedCircuit) else c.get("measured")
            for c in circuits
            if isinstance(c, PlannedCircuit | Mapping)
        ]
        if data["nv_counts"] == COUNTS_FORMAT and any(m is not None for m in given):
            raise CountsError(
                f'a circuit has measured, which counts format "{COUNTS_FORMAT}" does not have',
                hint=f'set "nv_counts" to "{MEASURED_FORMAT}"',
            )
        uses = any(_sets_measured(c) for c in circuits)
        return {**data, "nv_counts": MEASURED_FORMAT if uses else COUNTS_FORMAT}

    @model_validator(mode="before")
    @classmethod
    def _canonical_bits(cls, data: Any) -> Any:
        if not isinstance(data, Mapping) or data.get("bit_order") != "qiskit":
            return data
        circuits = data.get("circuits")
        if not isinstance(circuits, list | tuple):
            return data
        flipped = []
        for circuit in circuits:
            if isinstance(circuit, MeasuredCircuit):
                circuit = circuit.model_dump()
            counts = circuit.get("counts") if isinstance(circuit, Mapping) else None
            # With a refused count, no key turns, so the error names the key as the file has it.
            if isinstance(counts, Mapping) and all(map(_is_count, counts.values())):
                qubits = circuit.get("measured") or circuit.get("qubits")
                width = len(qubits) if isinstance(qubits, list | tuple) else None
                # A refused key keeps its order, so the error names the key as the file has it.
                reverse = {(k[::-1] if _is_key(k, width) else k): v for k, v in counts.items()}
                circuit = {**circuit, "counts": reverse}
            flipped.append(circuit)
        return {**data, "bit_order": "clbit0_left", "circuits": flipped}

    @model_validator(mode="after")
    def _distinct(self) -> MeasuredCounts:
        names: set[str] = set()
        for i, circuit in enumerate(self.circuits):
            if circuit.name in names:
                raise CountsError(
                    f"circuits[{i}] repeats the name {_shown(circuit.name)}",
                    hint="give each circuit its own name",
                )
            names.add(circuit.name)
        outcomes = sum(2**c.width for c in self.circuits if len(c.qubits) <= MAX_QUBITS)
        if outcomes > _MAX_OUTCOMES:
            raise CountsError(
                f"the circuits have {outcomes} outcomes in all, more than the {_MAX_OUTCOMES}"
                " nv compare holds in memory",
                hint="split the circuits over several counts files",
            )
        return self

    @property
    def sha256(self) -> str:
        """``sha256:`` and the hex SHA-256 of the canonical JSON of :meth:`to_dict`."""
        return "sha256:" + _sha256(self.to_dict())

    @property
    def qubits(self) -> tuple[int, ...]:
        """Every physical qubit measured, in first-seen order."""
        return tuple(dict.fromkeys(q for c in self.circuits for q in c.measured_qubits))

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> MeasuredCounts:
        """A copy. With ``update``, NoiseVault validates and hashes the result like a new file."""
        if update:
            return type(self).model_validate({**self.to_dict(), **update})
        return super().model_copy(deep=deep)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def save(self, path: str | Path) -> Path:
        """Write readable canonical JSON and replace ``path``. A ``.gz`` suffix writes
        reproducible gzip."""
        path = Path(path)
        write_atomically(path, self.file_bytes(path))
        return path

    def select(self, names: Sequence[str]) -> MeasuredCounts:
        """The same run with only the named circuits, in the order of the run.

        The result is a new counts file with its own ``sha256``, bound to the same calibration.
        It records its lineage in ``execution.options["lineage"]``. The lineage of a part of a
        suite run also records ``"suite": true`` and the role of each kept circuit in
        ``"circuit_roles"``. Names of every circuit give these counts unchanged.
        """
        names = [names] if isinstance(names, str) else list(names)
        if has_lineage_record(self) and counts_lineage(self) is None:
            raise CountsError(
                "the counts hold a damaged lineage record",
                hint="derive selections and splits from the original counts file",
            )
        wanted = set(names)
        known = [c.name for c in self.circuits]
        unknown = next((name for name in names if name not in known), None)
        if unknown is not None:
            raise CountsError(
                f"the counts have no circuit {_shown(unknown)}",
                hint=f"{did_you_mean(unknown, known)}give circuit names from {', '.join(known)}",
            )
        if not wanted:
            raise CountsError("select needs at least one circuit name")
        chosen = [c for c in self.circuits if c.name in wanted]
        if len(chosen) == len(self.circuits):
            return self
        lineage: dict[str, Any] = {
            **self._lineage_base("select", chosen),
            "selected_circuits": [c.name for c in chosen],
        }
        parent = counts_lineage(self)
        params = None if parent is None else split_params(parent)
        if params is not None:
            # A selection of a split half keeps the split parameters, so a score can recompute
            # the split_id, and the digests of the half, so a score can compare them with the fit.
            if parent["op"] == "split":
                half, other = self.sha256, _flipped_partition_sha256(self)
            else:
                half = parent.get("split_counts_sha256")
                other = parent.get("split_other_partition_sha256")
            if is_sha256(half) and is_sha256(other) and half != other:
                lineage.update(
                    {
                        "split_id": parent["split_id"],
                        "partition": parent["partition"],
                        "split_parent_sha256": params.parent,
                        "split_fraction": params.fraction,
                        "split_seed": params.seed,
                        "split_algorithm": params.algorithm,
                        "split_counts_sha256": half,
                        "split_other_partition_sha256": other,
                    }
                )
        return self._derived([c.model_dump(mode="json") for c in chosen], lineage)

    def split(self, fraction: float, seed: int) -> tuple[MeasuredCounts, MeasuredCounts]:
        """Each circuit's shots divided at random into two parts, without replacement.

        The first part gets ``round(fraction * shots)`` shots of each circuit, and the second
        part gets the other shots. The same ``seed`` gives the same parts. Each part is a new
        counts file with its own ``sha256``, bound to the same calibration. Each circuit must
        have fewer than 10^9 shots, the most that the sampler divides.

        Each part records its lineage in ``execution.options["lineage"]``: the root and parent
        ``sha256``, the ``split_id`` that both parts share, and which part it is.
        """
        if has_lineage_record(self) and counts_lineage(self) is None:
            raise CountsError(
                "the counts hold a damaged lineage record",
                hint="derive selections and splits from the original counts file",
            )
        seed = operator.index(seed)
        if not 0 < fraction < 1:
            raise CountsError(f"fraction {fraction!r} is not between 0 and 1")
        large = next((c for c in self.circuits if c.shots > _MAX_SPLIT_SHOTS), None)
        if large is not None:
            raise CountsError(
                f"circuit {_shown(large.name)} has {large.shots} shots, and split divides at"
                f" most {_MAX_SPLIT_SHOTS} shots of one circuit",
                hint="divide the shots over several circuits with the same qubits and ops",
            )
        rng = np.random.default_rng(seed)
        first, second = [], []
        for c in self.circuits:
            taken = round(fraction * c.shots)
            if not 0 < taken < c.shots:
                part = "second" if taken else "first"
                raise CountsError(
                    f"fraction {fraction:g} gives the {part} part of circuit {_shown(c.name)}"
                    f" 0 of its {c.shots} shots",
                    hint="give a fraction that leaves shots of each circuit in both parts",
                )
            keys = list(c.counts)
            colors = np.array([c.counts[k] for k in keys], dtype=np.int64)
            drawn = rng.multivariate_hypergeometric(colors, taken)
            base = c.model_dump(mode="json")
            for part, values in ((first, drawn), (second, colors - drawn)):
                counts = {k: int(v) for k, v in zip(keys, values, strict=True)}
                part.append({**base, "shots": int(values.sum()), "counts": counts})
        split_id = "sha256:" + _sha256([self.sha256, float(fraction), seed, SPLIT_ALGORITHM])
        common = {
            **self._lineage_base("split", self.circuits),
            "split_id": split_id,
            "fraction": float(fraction),
            "seed": seed,
            "algorithm": SPLIT_ALGORITHM,
        }
        return (
            self._derived(first, {**common, "partition": "first"}),
            self._derived(second, {**common, "partition": "second"}),
        )

    def _lineage_base(self, op: str, kept: Sequence[PlannedCircuit]) -> dict[str, Any]:
        # suite imports this module, so the import waits until a call.
        from .suite import circuit_roles

        parent = counts_lineage(self)
        lineage: dict[str, Any] = {
            "root_counts_sha256": self.sha256 if parent is None else parent["root_counts_sha256"],
            "parent_counts_sha256": self.sha256,
            "op": op,
            "program_hashes": {c.name: program_hash(c) for c in kept},
        }
        # Record the complete root circuit map on selections and nested splits so fit-membership
        # checks work to any depth without changing the hash of a first-level split of a root run.
        if op == "select" or parent is not None:
            root_programs = (
                {c.name: program_hash(c) for c in self.circuits}
                if parent is None
                else parent.get("root_programs") or parent.get("program_hashes")
            )
            if isinstance(root_programs, Mapping):
                lineage["root_programs"] = dict(root_programs)
        # A part of a suite run keeps the role of each circuit, so a fit on a part never uses
        # a test circuit. A part of a plan run records no role, and its lineage stays as before.
        roles = circuit_roles(self)
        if roles is not None:
            lineage["suite"] = True
            lineage["circuit_roles"] = {c.name: roles[c.name] for c in kept}
        return lineage

    def _derived(self, circuits: list[dict[str, Any]], lineage: dict[str, Any]) -> MeasuredCounts:
        execution = self.execution.model_dump(mode="json")
        execution["options"] = {**execution["options"], "lineage": lineage}
        return self.model_copy(update={"circuits": circuits, "execution": execution})

    def file_bytes(self, path: Path) -> bytes:
        """The bytes that :meth:`save` writes to ``path``."""
        if path.suffix == ".gz":
            text = json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False)
            return gzip_reproducibly(text.encode("utf-8"))
        return (_readable_json(self.to_dict()) + "\n").encode("utf-8")


def program_hash(circuit: PlannedCircuit) -> str:
    """``sha256:`` and the hex SHA-256 of the physical program of ``circuit``.

    The hash covers the physical qubits, the measured physical qubits in key-bit order and the
    ops. It ignores the circuit name, the shots and the counts, and reads -0.0 as 0.0.
    """
    ops = [[op.name, list(op.qubits), [_real(p) for p in op.params]] for op in circuit.ops]
    return "sha256:" + _sha256(
        {
            "qubits": list(circuit.qubits),
            "measured_qubits": list(circuit.measured_qubits),
            "ops": ops,
        }
    )


class SplitParams(NamedTuple):
    """The parameters of :meth:`MeasuredCounts.split` that give a ``split_id``."""

    parent: str
    fraction: float
    seed: int
    algorithm: str


def split_params(lineage: Mapping[str, Any]) -> SplitParams | None:
    """The split parameters that a split half or a selection of one records, or None.

    A split half records them as ``parent_counts_sha256``, ``fraction``, ``seed`` and
    ``algorithm``. A selection records them as ``split_parent_sha256``, ``split_fraction``,
    ``split_seed`` and ``split_algorithm``. None when a parameter is missing or has the wrong
    type, when ``partition`` is not "first" or "second", or when ``split_id`` is not the
    ``split_id`` of these parameters.
    """
    op = lineage.get("op")
    if op == "split":
        keys = ("parent_counts_sha256", "fraction", "seed", "algorithm")
    elif op == "select":
        keys = ("split_parent_sha256", "split_fraction", "split_seed", "split_algorithm")
    else:
        return None
    parent, fraction, seed, algorithm = (lineage.get(k) for k in keys)
    if not (
        is_sha256(parent)
        and isinstance(fraction, int | float)
        and not isinstance(fraction, bool)
        and 0 < fraction < 1
        and type(seed) is int
        and isinstance(algorithm, str)
        and algorithm
        and isinstance(lineage.get("partition"), str)
        and lineage["partition"] in ("first", "second")
    ):
        return None
    params = SplitParams(parent, float(fraction), seed, algorithm)
    if lineage.get("split_id") != "sha256:" + _sha256(list(params)):
        return None
    return params


def circuit_counts_hash(circuit: MeasuredCircuit) -> str:
    """``sha256:`` and the hex SHA-256 of the name, program, shots and histogram of
    ``circuit``. Two circuits with the same value hold the same measurements."""
    return _counts_digest(circuit.name, program_hash(circuit), circuit.shots, circuit.counts)


def _counts_digest(name: str, program: str, shots: int, counts: Mapping[str, int]) -> str:
    """The value of :func:`circuit_counts_hash` for a circuit with these fields."""
    return "sha256:" + _sha256([name, program, shots, sorted(counts.items())])


def _flipped_partition_sha256(counts: MeasuredCounts) -> str:
    """The ``sha256`` of ``counts`` with only the ``partition`` of its lineage changed from
    ``"first"`` to ``"second"`` or from ``"second"`` to ``"first"``."""
    lineage = dict(counts.execution.options["lineage"])
    lineage["partition"] = "second" if lineage["partition"] == "first" else "first"
    execution = counts.execution.model_copy(
        update={"options": {**counts.execution.options, "lineage": lineage}}
    )
    return counts.model_copy(update={"execution": execution}).sha256


_LINEAGE_DIGEST_KEYS = (
    "root_counts_sha256",
    "parent_counts_sha256",
    "split_parent_sha256",
    "split_counts_sha256",
    "split_other_partition_sha256",
)


def has_lineage_record(counts: MeasuredCounts) -> bool:
    """True when ``counts`` carry a lineage field, intact or damaged (including JSON null)."""
    return "lineage" in counts.execution.options


def lineage_digests(counts: MeasuredCounts) -> list[str]:
    """Every valid ``sha256:`` digest recorded in a lineage field, even when damaged."""
    raw = counts.execution.options.get("lineage")
    if not isinstance(raw, Mapping):
        return []
    found: list[str] = []
    for key in _LINEAGE_DIGEST_KEYS:
        value = raw.get(key)
        if is_sha256(value) and value not in found:
            found.append(value)
    return found


def lineage_root(counts: MeasuredCounts) -> str | None:
    """The ``root_counts_sha256`` recorded in a lineage field (even when damaged), or None."""
    raw = counts.execution.options.get("lineage")
    if not isinstance(raw, Mapping):
        return None
    root = raw.get("root_counts_sha256")
    return root if is_sha256(root) else None


def counts_lineage(counts: MeasuredCounts) -> dict[str, Any] | None:
    """The lineage that :meth:`MeasuredCounts.select` or :meth:`MeasuredCounts.split` recorded,
    or None for counts that a device or a simulation gave directly."""
    lineage = counts.execution.options.get("lineage")
    if not isinstance(lineage, Mapping):
        return None
    op = lineage.get("op")
    if not isinstance(op, str) or op not in _LINEAGE_OPS:
        return None
    root, parent = lineage.get("root_counts_sha256"), lineage.get("parent_counts_sha256")
    if not (is_sha256(root) and is_sha256(parent)):
        return None
    if op == "split" and "root_programs" not in lineage and root != parent:
        return None
    return json.loads(json.dumps(lineage))


def is_sha256(value: Any) -> bool:
    """True for ``sha256:`` and 64 lowercase hex digits."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def is_analytical_subset(counts: MeasuredCounts) -> bool:
    """True for counts that carry a lineage record, intact or damaged."""
    return has_lineage_record(counts)


_PLAIN_ERRORS = {
    "missing": "missing; format 1.0 requires it",
    "extra_forbidden": "not a counts format 1.0 key",
    "string_pattern_mismatch": "not a full fingerprint. Give all 64 hex digits",
}


def load_counts(path: str | Path) -> MeasuredCounts:
    """Read a counts file (``.json`` or gzip-compressed JSON).

    Every refusal is a :class:`~noisevault.CountsError` with a one-line message that starts with
    the path and a ``hint`` that says what to do. A file that NoiseVault cannot read raises OSError.
    """
    path = Path(path)
    data = read_json_file(path, "counts", CountsError)
    if not isinstance(data, dict) or "nv_counts" not in data:
        if isinstance(data, dict) and "noisevault" in data:
            raise CountsError(
                f"{path} is a profile, not a counts file",
                hint="nv compare takes the profile first and the counts file second",
            )
        raise CountsError(
            f"{path} is not a counts file (it has no nv_counts key)",
            hint=f'give a counts file, which holds "nv_counts": "{COUNTS_FORMAT}"',
        )
    if data["nv_counts"] not in COUNTS_FORMATS:
        raise CountsError(
            f"{path} is counts format {_shown(data['nv_counts'])}, and this NoiseVault reads"
            f' only "{COUNTS_FORMAT}" and "{MEASURED_FORMAT}"',
            hint="upgrade NoiseVault to read a newer format",
        )
    try:
        return MeasuredCounts.model_validate(data)
    except ValidationError as exc:
        message, hint = _first_issue(exc)
        raise CountsError(f"{path}: {message}", hint=hint) from None


def _first_issue(exc: ValidationError) -> tuple[str, str | None]:
    error = exc.errors()[0]
    # A key in the file can hold a line break, so json_path quotes each key that is not a name.
    where = json_path(error["loc"])
    cause = error.get("ctx", {}).get("error")
    if isinstance(cause, NoiseVaultError):
        text, hint = cause.message, cause.hint
    else:
        text = _PLAIN_ERRORS.get(error["type"]) or error["msg"].removeprefix("Value error, ")
        hint = None
    text = f"{where}: {text}" if where else text
    total = exc.error_count()
    return (f"{text} (1 of {total} problems)" if total > 1 else text), hint


def plan(
    profile: Profile, layout: Mapping[Any, int] | Sequence[int] | None = None
) -> tuple[PlannedCircuit, ...]:
    """The circuits that a hardware run executes.

    These are the ``nv check`` circuits on the ``nv check`` chain, except ``chain_mirror``,
    scheduled as soon as possible.
    An explicit delay holds every wait. A delay pads each qubit to the end of the circuit, so no
    gap stays empty and every backend scheduling policy gives the same timeline. Durations come
    from the calibration as stated. A virtual gate or a missing duration takes 0 ns.
    A profile with unmodeled-error factors plans the run of its calibration. A wait on a qubit
    where the profile disables ``delay`` raises LayoutError.
    """
    base = profile.uncorrected()
    chain, circuits = check.plan_circuits(base, layout, purpose="run")
    return tuple(_scheduled(base, c.name, tuple(chain[: c.num_qubits]), c.ops) for c in circuits)


def _scheduled(
    profile: Profile, name: str, qubits: tuple[int, ...], ops: Sequence[Op]
) -> PlannedCircuit:
    free = [Fraction(0)] * len(qubits)
    timed = []
    for op in ops:
        start = max(free[q] for q in op.qubits)
        timed += [
            Op("delay", (q,), (float(start - free[q]),)) for q in op.qubits if free[q] < start
        ]
        timed.append(op)
        end = start + _duration(profile, op, qubits)
        for q in op.qubits:
            free[q] = end
    finish = max(free)
    timed += [Op("delay", (q,), (float(finish - t),)) for q, t in enumerate(free) if t < finish]
    for op in timed:
        if op.name == "delay" and _delay_disabled(profile, qubits[op.qubits[0]]):
            raise LayoutError(
                f"circuit {name!r}: qubit {qubits[op.qubits[0]]} waits {op.params[0]:g} ns,"
                f" but {profile.id} disables delay on that qubit",
                hint="pass layout= with qubits that allow delay",
            )
    return PlannedCircuit(name=name, qubits=qubits, ops=tuple(timed))


def _delay_disabled(profile: Profile, qubit: int) -> bool:
    found = profile.table.gate("delay", (qubit,))
    return isinstance(found, GateNoise) and found.state == "disabled"


def _duration(profile: Profile, op: Op, qubits: tuple[int, ...]) -> Fraction:
    unitary = gates.unitary(op.name, op.params)
    found = profile.table.gate(
        charged_as(profile, op.name, unitary), [qubits[q] for q in op.qubits]
    )
    if not isinstance(found, GateNoise) or found.state == "ideal" or found.duration_ns is None:
        return Fraction(0)
    return Fraction(found.duration_ns)


def simulate(
    truth: Profile,
    circuits: Sequence[PlannedCircuit],
    *,
    shots: int,
    seed: int,
    run_at: datetime | None = None,
) -> MeasuredCounts:
    """Counts sampled from ``truth``, its unmodeled-error factors included, and bound to its
    calibration, as a run of ``circuits`` would record them.

    ``run_at`` defaults to the current UTC time. The same ``seed`` and ``run_at`` give the same
    counts and the same ``sha256``.
    """
    check.validate_shots(shots)
    refuse_wide(circuits, "simulate can sample")
    if shots > _MAX_SHOTS:
        raise ValueError(
            f"shots={shots!r}: give at most {_MAX_SHOTS} shots, the most that a counts file"
            " accepts for one circuit"
        )
    rng = np.random.default_rng(seed)
    measured = []
    for circuit in circuits:
        try:
            probs = outcome_probabilities(truth, circuit)
        except NoiseVaultError as exc:
            raise type(exc)(f"circuit {circuit.name!r}: {exc.message}", hint=exc.hint) from None
        draws = rng.multinomial(shots, probs)
        counts = {outcome_bits(i, circuit.width): int(k) for i, k in enumerate(draws)}
        measured.append(
            {
                "name": circuit.name,
                "qubits": circuit.qubits,
                "ops": circuit.ops,
                "measured": circuit.measured,
                "shots": shots,
                "counts": counts,
            }
        )
    uses_measured = any(c.measured is not None for c in circuits)
    return MeasuredCounts.model_validate(
        {
            "nv_counts": MEASURED_FORMAT if uses_measured else COUNTS_FORMAT,
            "source": "simulated",
            "profile": ProfileBinding(id=truth.id, fingerprint=truth.calibration_fingerprint),
            "backend": truth.device.name,
            "run_at": datetime.now(UTC) if run_at is None else run_at,
            "bit_order": "clbit0_left",
            "execution": Execution(
                client=f"noisevault {__version__} simulate",
                transpiled=False,
                gate_twirling=False,
                measure_twirling=False,
                dynamical_decoupling=False,
                init_qubits=True,
                options={"seed": seed, "unmodeled_error": truth.to_dict().get("unmodeled_error")},
            ),
            "circuits": measured,
        }
    )


def outcome_probabilities(
    profile: Profile,
    circuit: PlannedCircuit,
    *,
    readout: bool = True,
    unknown_gates: UnknownGates = "error",
    report: Report | None = None,
) -> np.ndarray:
    """The probability of each counts key of ``circuit``, in the order of ``vector()``.

    The reference simulator runs all circuit qubits. The result sums over the qubits that the
    circuit does not measure, and puts the other qubits in the order of ``measured``. Readout
    error acts on each qubit alone, so the sum is the same before and after readout.
    """
    n = len(circuit.qubits)
    probs = probabilities(
        profile,
        circuit.ops,
        n,
        layout=circuit.qubits,
        readout=readout,
        unknown_gates=unknown_gates,
        report=report,
        measured=circuit.measured,
    )
    if circuit.measured is None:
        return probs
    kept = sorted(circuit.measured)
    dropped = tuple(i for i in range(n) if i not in circuit.measured)
    grid = probs.reshape((2,) * n).sum(axis=dropped)
    order = [kept.index(i) for i in circuit.measured]
    return np.ascontiguousarray(np.transpose(grid, order)).reshape(-1)


def refuse_wide(circuits: Iterable[PlannedCircuit], task: str) -> None:
    """Raise CountsError for the first circuit on more qubits than the exact simulator holds.

    ``task`` completes the message "more than the 10 that ...", such as "score can simulate".
    """
    wide = next((c for c in circuits if len(c.qubits) > MAX_QUBITS), None)
    if wide is not None:
        raise CountsError(
            f"circuit {wide.name} has {len(wide.qubits)} qubits, more than the {MAX_QUBITS}"
            f" that {task}",
            hint=WIDE_HINT,
        )


def _sets_measured(circuit: Any) -> bool:
    """True when a circuit keeps a ``measured`` field after validation."""
    if isinstance(circuit, PlannedCircuit):
        return circuit.measured is not None
    if not isinstance(circuit, Mapping) or circuit.get("measured") is None:
        return False
    measured, qubits = circuit["measured"], circuit.get("qubits")
    return not (
        isinstance(measured, list | tuple)
        and isinstance(qubits, list | tuple)
        and list(measured) == list(range(len(qubits)))
    )


def _is_key(key: Any, width: int | None) -> bool:
    return isinstance(key, str) and len(key) == width and set(key) <= {"0", "1"}


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _real(value: int | float) -> float:
    # JSON -0 reads as the int 0, so -0.0 becomes 0.0. Equal runs then give one sha256.
    try:
        return float(value) + 0.0
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _shown(value: Any, limit: int = 40) -> str:
    # json.loads can read nesting that json.dumps cannot write from deeper in the stack.
    try:
        text = json.dumps(value, ensure_ascii=False, default=repr)
    except RecursionError:
        return "an array or object nested too deep to show"
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text if len(text) <= limit else text[: limit - 3] + "..."
