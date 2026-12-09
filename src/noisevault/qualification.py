"""Shared evidence-class and run-qualification rules.

Every vendor follows one set of rules for count origin, calibration binding,
completion, held-out split validity, and interval eligibility. Hardware Class C
runs keep descriptive metrics only and suppress inferential intervals and
multinomial p-values. Simulated runs keep normal inference.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

from .counts import MeasuredCircuit, MeasuredCounts
from .suite import role, train_names

EvidenceClass = Literal["A", "B", "C"]
CountOrigin = Literal[
    "per_shot",
    "probabilities_attested",
    "probabilities_unattested",
    "filtered",
    "unknown",
]
DeviceType = Literal["qpu", "simulator"]
CalibrationBinding = Literal["bound", "transition", "inconclusive", "missing"]
CompletionStatus = Literal["complete", "partial", "failed"]

IneligibleReason = Literal[
    "class_c_origin",
    "unattested_probabilities",
    "probability_validation_failed",
    "mitigation_enabled",
    "missing_entry_provenance",
    "unknown_origin",
    "incomplete_run",
    "shot_shortfall",
    "missing_executed_mapping",
    "calibration_transition",
    "calibration_inconclusive",
    "calibration_missing",
    "no_held_out_split",
    "held_out_below_min",
    "factor_not_identified",
    "no_counts",
]

_VALID_BINDINGS: frozenset[str] = frozenset(get_args(CalibrationBinding))
_VALID_COMPLETIONS: frozenset[str] = frozenset(get_args(CompletionStatus))
_VALID_REASONS: frozenset[str] = frozenset(get_args(IneligibleReason))
_MITIGATION_OFF = frozenset({"off", "none", "disabled", "false"})
_PROBABILITY_ORIGINS = frozenset(
    {"probabilities", "probabilities_attested", "probabilities_unattested"}
)
_PER_SHOT_ORIGINS = frozenset({"per_shot", "raw_histogram", "measurements"})
_HELD_OUT_ROLES = frozenset({"test_near", "test_far"})


@dataclass(frozen=True)
class ClassBAttestation:
    """Written attestation that unmitigated provider probabilities equal counts / shots."""

    device_arn: str
    result_schema: str
    mitigation_off: bool
    task_type: Literal["single_task", "program_set"]
    source_ref: str
    bill_confirmed: bool | None = None


@dataclass(frozen=True)
class Qualification:
    """Independent dimensions of one run's evidentiary status."""

    count_origin: CountOrigin
    evidence_class: EvidenceClass
    route: str
    device_type: DeviceType
    calibration_binding: CalibrationBinding
    completion: CompletionStatus
    split_valid: bool
    interval_eligible: bool
    ineligible_reasons: tuple[IneligibleReason, ...] = ()

    @property
    def suppress_inference(self) -> bool:
        """True on hardware Class C: suppress inferential intervals and multinomial p-values."""
        return self.device_type == "qpu" and self.evidence_class == "C"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for table.json and structured CLI output."""
        return {
            "count_origin": self.count_origin,
            "evidence_class": self.evidence_class,
            "route": self.route,
            "device_type": self.device_type,
            "calibration_binding": self.calibration_binding,
            "completion": self.completion,
            "split_valid": self.split_valid,
            "interval_eligible": self.interval_eligible,
            "ineligible_reasons": list(self.ineligible_reasons),
        }


def validate_class_b_probabilities(
    probabilities: Mapping[str, float],
    shots: int,
    *,
    tol: float = 1e-9,
) -> bool:
    """Check numeric Class B invariants against ``shots``.

    ``shots`` must be positive, and every probability must be finite in ``[0, 1]``.
    Every ``p * shots`` must sit within ``tol`` of an integer, and the rounded counts must sum to
    ``shots``.
    """
    if not isinstance(shots, int) or isinstance(shots, bool) or shots <= 0:
        return False
    if not isinstance(probabilities, Mapping) or not probabilities:
        return False
    total = 0
    for value in probabilities.values():
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        prob = float(value)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            return False
        scaled = prob * shots
        rounded = round(scaled)
        if abs(scaled - rounded) > tol:
            return False
        total += rounded
    return total == shots


def classify_counts(
    counts: MeasuredCounts,
    *,
    attestation: ClassBAttestation | None = None,
) -> tuple[CountOrigin, EvidenceClass, tuple[IneligibleReason, ...]]:
    """Determine ``count_origin`` and ``evidence_class`` from execution provenance only."""
    options = counts.execution.options
    is_program_set = options.get("program_set") is True
    reasons: list[IneligibleReason] = []

    if counts.source == "simulated":
        if _is_filtered(options):
            return "filtered", "C", ("class_c_origin",)
        return "per_shot", "A", ()

    if _mitigation_enabled(options):
        _add(reasons, "mitigation_enabled")

    if _is_filtered(options):
        _add(reasons, "class_c_origin")
        return "filtered", "C", tuple(reasons)

    entries = options.get("entries")
    if entries is not None:
        return _classify_entries(
            counts,
            entries,
            options=options,
            is_program_set=is_program_set,
            attestation=attestation,
            base_reasons=reasons,
        )

    if is_program_set:
        _add(reasons, "missing_entry_provenance")
        _add(reasons, "class_c_origin")
        return "unknown", "C", tuple(reasons)

    if "probabilities" in options and options["probabilities"] is not None:
        return _classify_run_probabilities(
            counts,
            options=options,
            attestation=attestation,
            base_reasons=reasons,
        )

    explicit = options.get("count_origin")
    if explicit is not None:
        return _classify_explicit_origin(
            counts,
            explicit,
            options=options,
            attestation=attestation,
            base_reasons=reasons,
        )

    if _is_ibm_sampler_v2(counts.execution.client):
        if reasons:
            _add(reasons, "class_c_origin")
            return "per_shot", "C", tuple(reasons)
        return "per_shot", "A", ()

    _add(reasons, "unknown_origin")
    _add(reasons, "class_c_origin")
    return "unknown", "C", tuple(reasons)


def qualify_run(
    counts: MeasuredCounts,
    *,
    attestation: ClassBAttestation | None = None,
    min_held_out: int = 2,
    min_shot_fraction: float = 0.95,
    factors_identified: bool = True,
) -> Qualification:
    """Evaluate all independent dimensions and compute ``interval_eligible``."""
    count_origin, evidence_class, origin_reasons = classify_counts(counts, attestation=attestation)
    device_type: DeviceType = "simulator" if counts.source == "simulated" else "qpu"
    options = counts.execution.options
    route = _route(counts, device_type)
    reasons: list[IneligibleReason] = list(origin_reasons)

    binding = _calibration_binding(counts, device_type)
    if binding == "transition":
        _add(reasons, "calibration_transition")
    elif binding == "inconclusive":
        _add(reasons, "calibration_inconclusive")
    elif binding == "missing":
        _add(reasons, "calibration_missing")

    completion = _completion(counts)
    if completion != "complete":
        _add(reasons, "incomplete_run")

    if _has_shot_shortfall(counts, min_shot_fraction):
        _add(reasons, "shot_shortfall")

    if _missing_executed_mapping(counts, options, route=route, device_type=device_type):
        _add(reasons, "missing_executed_mapping")

    split_valid, split_reason = _split_status(counts, min_held_out)
    if split_reason is not None:
        _add(reasons, split_reason)

    if not factors_identified:
        _add(reasons, "factor_not_identified")

    interval_eligible = (
        evidence_class in ("A", "B")
        and binding == "bound"
        and completion == "complete"
        and split_valid
        and factors_identified
        and not reasons
    )
    return Qualification(
        count_origin=count_origin,
        evidence_class=evidence_class,
        route=route,
        device_type=device_type,
        calibration_binding=binding,
        completion=completion,
        split_valid=split_valid,
        interval_eligible=interval_eligible,
        ineligible_reasons=tuple(reasons),
    )


def qualify_attempt(attempt: Mapping[str, Any]) -> Qualification:
    """Build a descriptive Qualification for an attempt record without a counts file."""
    device_type: DeviceType = (
        "simulator"
        if attempt.get("device_type") == "simulator" or attempt.get("source") == "simulated"
        else "qpu"
    )
    route_raw = attempt.get("route")
    route = route_raw.strip() if isinstance(route_raw, str) and route_raw.strip() else "unknown"

    binding_raw = attempt.get("calibration_binding")
    if isinstance(binding_raw, str) and binding_raw in _VALID_BINDINGS:
        binding = cast(CalibrationBinding, binding_raw)
    elif attempt.get("pre_capture_sha256"):
        binding = "inconclusive"
    else:
        binding = "missing"

    completion_raw = attempt.get("completion")
    if isinstance(completion_raw, str) and completion_raw in _VALID_COMPLETIONS:
        completion = cast(CompletionStatus, completion_raw)
    else:
        status_raw = str(attempt.get("status") or "").lower()
        completion = "partial" if status_raw == "partial" else "failed"

    reasons: list[IneligibleReason] = []
    raw_reasons = attempt.get("ineligible_reasons")
    if isinstance(raw_reasons, Sequence) and not isinstance(raw_reasons, str | bytes):
        for item in raw_reasons:
            if isinstance(item, str) and item in _VALID_REASONS:
                _add(reasons, cast(IneligibleReason, item))
    single_reason = attempt.get("ineligible_reason")
    if isinstance(single_reason, str) and single_reason in _VALID_REASONS:
        _add(reasons, cast(IneligibleReason, single_reason))

    _add(reasons, "no_counts")
    if completion != "complete":
        _add(reasons, "incomplete_run")
    if binding == "transition":
        _add(reasons, "calibration_transition")
    elif binding == "inconclusive":
        _add(reasons, "calibration_inconclusive")
    elif binding == "missing":
        _add(reasons, "calibration_missing")

    return Qualification(
        count_origin="unknown",
        evidence_class="C",
        route=route,
        device_type=device_type,
        calibration_binding=binding,
        completion=completion,
        split_valid=False,
        interval_eligible=False,
        ineligible_reasons=tuple(reasons),
    )


def _add(reasons: list[IneligibleReason], reason: IneligibleReason) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _is_ibm_sampler_v2(client: str) -> bool:
    return client.startswith("qiskit-ibm-runtime") and "SamplerV2" in client


def _is_filtered(mapping: Mapping[str, Any]) -> bool:
    if mapping.get("filtered") is True:
        return True
    origin = mapping.get("count_origin")
    return isinstance(origin, str) and origin.lower() == "filtered"


def _mitigation_enabled(mapping: Mapping[str, Any]) -> bool:
    for flag in ("debiasing", "sharpening"):
        value = mapping.get(flag)
        if value is True or (isinstance(value, str) and value.lower() not in _MITIGATION_OFF):
            return True
    for key in ("mitigation", "mitigation_status", "error_mitigation"):
        if key not in mapping or mapping[key] is None:
            continue
        value = mapping[key]
        if isinstance(value, bool):
            if value:
                return True
        elif isinstance(value, str):
            if value.strip().lower() not in _MITIGATION_OFF:
                return True
        elif isinstance(value, Mapping):
            if _mitigation_enabled(value):
                return True
        else:
            return True
    return False


def _is_qpu_arn(value: Any) -> bool:
    return isinstance(value, str) and ":device/qpu/" in value and ":quantum-task/" not in value


def _bill_confirmed(options: Mapping[str, Any], attestation: ClassBAttestation) -> bool:
    opt_flag = options.get("bill_confirmed")
    bill_block = options.get("bill")
    block_flag = bill_block.get("qpu_shots_confirmed") if isinstance(bill_block, Mapping) else None
    if opt_flag is False or block_flag is False or attestation.bill_confirmed is False:
        return False
    return bool(opt_flag is True or block_flag is True or attestation.bill_confirmed is True)


def _attestation_matches(
    attestation: ClassBAttestation | None,
    *,
    options: Mapping[str, Any],
    result_schema: Any,
    is_program_set: bool,
) -> bool:
    if attestation is None or not attestation.mitigation_off:
        return False
    if not attestation.source_ref or not attestation.source_ref.strip():
        return False
    if ":quantum-task/" in attestation.source_ref.lower():
        return False
    if not _is_qpu_arn(attestation.device_arn):
        return False
    device_arn = options.get("device")
    if not _is_qpu_arn(device_arn) or device_arn != attestation.device_arn:
        return False
    if options.get("emulator"):
        return False
    expected_task_type = "program_set" if is_program_set else "single_task"
    if attestation.task_type != expected_task_type:
        return False
    if not attestation.result_schema or not attestation.result_schema.strip():
        return False
    if not isinstance(result_schema, str) or result_schema != attestation.result_schema:
        return False
    return _bill_confirmed(options, attestation)


def _probabilities_match_counts(
    probabilities: Any,
    circuit: MeasuredCircuit,
    recorded_shots: Any,
) -> bool:
    shots = circuit.shots if recorded_shots is None else recorded_shots
    if not isinstance(shots, int) or isinstance(shots, bool) or shots != circuit.shots:
        return False
    if not isinstance(probabilities, Mapping):
        return False
    if not validate_class_b_probabilities(probabilities, shots):
        return False
    reconstructed = {
        key: round(float(prob) * shots)
        for key, prob in probabilities.items()
        if round(float(prob) * shots) > 0
    }
    return reconstructed == dict(circuit.counts)


def _entry_raw_origin(entry: Mapping[str, Any]) -> str:
    if _is_filtered(entry):
        return "filtered"
    raw = entry.get("count_origin")
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in _PER_SHOT_ORIGINS:
            return "per_shot"
        if lowered in _PROBABILITY_ORIGINS:
            return "probabilities"
        if lowered == "filtered":
            return "filtered"
        return "unknown"
    if (
        entry.get("measurements_from_device") is True
        or entry.get("measurements_copied_from_device") is True
        or entry.get("measurement_counts_copied_from_device") is True
    ):
        return "per_shot"
    if (
        entry.get("probabilities_from_device") is True
        or entry.get("measurement_probabilities_copied_from_device") is True
    ):
        return "probabilities"
    return "unknown"


def _match_entries(
    circuits: Sequence[MeasuredCircuit], entries: Any
) -> list[tuple[MeasuredCircuit, Mapping[str, Any]]] | None:
    if not isinstance(entries, Sequence) or isinstance(entries, str | bytes):
        return None
    if not entries or not all(isinstance(item, Mapping) for item in entries):
        return None
    for key in ("name", "circuit"):
        if all(key in item for item in entries):
            by_name = {item[key]: item for item in entries}
            if len(by_name) != len(entries) or any(c.name not in by_name for c in circuits):
                return None
            return [(c, by_name[c.name]) for c in circuits]
    if len(entries) != len(circuits):
        return None
    return list(zip(circuits, entries, strict=True))


def _classify_entries(
    counts: MeasuredCounts,
    entries: Any,
    *,
    options: Mapping[str, Any],
    is_program_set: bool,
    attestation: ClassBAttestation | None,
    base_reasons: list[IneligibleReason],
) -> tuple[CountOrigin, EvidenceClass, tuple[IneligibleReason, ...]]:
    reasons = list(base_reasons)
    matched = _match_entries(counts.circuits, entries)
    if matched is None:
        _add(reasons, "missing_entry_provenance")
        _add(reasons, "class_c_origin")
        return "unknown", "C", tuple(reasons)

    saw_prob = False
    saw_filtered = False
    saw_unknown = False
    saw_unattested_prob = False

    for circuit, entry in matched:
        if _mitigation_enabled(entry):
            _add(reasons, "mitigation_enabled")
        origin = _entry_raw_origin(entry)
        if origin == "per_shot":
            continue
        if origin == "filtered":
            saw_filtered = True
            _add(reasons, "class_c_origin")
            continue
        if origin == "probabilities":
            saw_prob = True
            schema = entry.get("result_schema") or options.get("result_schema")
            attested = _attestation_matches(
                attestation,
                options=options,
                result_schema=schema,
                is_program_set=is_program_set,
            )
            if not attested:
                saw_unattested_prob = True
                _add(reasons, "unattested_probabilities")
            recorded_shots = entry.get("acquired_shots", entry.get("shots"))
            if not _probabilities_match_counts(entry.get("probabilities"), circuit, recorded_shots):
                saw_unattested_prob = True
                _add(reasons, "probability_validation_failed")
            continue
        saw_unknown = True
        _add(reasons, "unknown_origin")
        if is_program_set:
            _add(reasons, "missing_entry_provenance")

    if reasons:
        _add(reasons, "class_c_origin")
        if saw_filtered:
            return "filtered", "C", tuple(reasons)
        if saw_unknown:
            return "unknown", "C", tuple(reasons)
        if saw_unattested_prob or saw_prob:
            return "probabilities_unattested", "C", tuple(reasons)
        return "per_shot", "C", tuple(reasons)

    if saw_prob:
        return "probabilities_attested", "B", ()
    return "per_shot", "A", ()


def _classify_run_probabilities(
    counts: MeasuredCounts,
    *,
    options: Mapping[str, Any],
    attestation: ClassBAttestation | None,
    base_reasons: list[IneligibleReason],
) -> tuple[CountOrigin, EvidenceClass, tuple[IneligibleReason, ...]]:
    reasons = list(base_reasons)
    prob_block = options.get("probabilities")
    schema = options.get("result_schema")
    if isinstance(prob_block, Mapping) and "result_schema" in prob_block:
        schema = prob_block["result_schema"]
    if not _attestation_matches(
        attestation, options=options, result_schema=schema, is_program_set=False
    ):
        _add(reasons, "unattested_probabilities")

    by_circuit = prob_block.get("by_circuit") if isinstance(prob_block, Mapping) else None
    if not isinstance(by_circuit, Mapping):
        _add(reasons, "probability_validation_failed")
    else:
        for circuit in counts.circuits:
            if not _probabilities_match_counts(by_circuit.get(circuit.name), circuit, None):
                _add(reasons, "probability_validation_failed")
                break

    if reasons:
        _add(reasons, "class_c_origin")
        return "probabilities_unattested", "C", tuple(reasons)
    return "probabilities_attested", "B", ()


def _classify_explicit_origin(
    counts: MeasuredCounts,
    explicit: Any,
    *,
    options: Mapping[str, Any],
    attestation: ClassBAttestation | None,
    base_reasons: list[IneligibleReason],
) -> tuple[CountOrigin, EvidenceClass, tuple[IneligibleReason, ...]]:
    reasons = list(base_reasons)
    if not isinstance(explicit, str):
        _add(reasons, "unknown_origin")
        _add(reasons, "class_c_origin")
        return "unknown", "C", tuple(reasons)
    lowered = explicit.strip().lower()
    if lowered in _PER_SHOT_ORIGINS:
        if reasons:
            _add(reasons, "class_c_origin")
            return "per_shot", "C", tuple(reasons)
        return "per_shot", "A", ()
    if lowered in _PROBABILITY_ORIGINS:
        return _classify_run_probabilities(
            counts, options=options, attestation=attestation, base_reasons=reasons
        )
    if lowered == "filtered":
        _add(reasons, "class_c_origin")
        return "filtered", "C", tuple(reasons)
    _add(reasons, "unknown_origin")
    _add(reasons, "class_c_origin")
    return "unknown", "C", tuple(reasons)


def _route(counts: MeasuredCounts, device_type: DeviceType) -> str:
    options = counts.execution.options
    explicit = options.get("route")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if device_type == "simulator":
        if options.get("emulator"):
            return "braket_local_emulator"
        return "local_simulator"
    if options.get("program_set") is True:
        return "braket_program_set"
    device = options.get("device")
    if (isinstance(device, str) and device.startswith("arn:aws:braket")) or (
        "braket" in counts.execution.client.lower()
    ):
        return "braket_single_task"
    if _is_ibm_sampler_v2(counts.execution.client):
        return "ibm_open"
    return "unknown"


def _calibration_binding(counts: MeasuredCounts, device_type: DeviceType) -> CalibrationBinding:
    options = counts.execution.options
    explicit = options.get("calibration_binding")
    if isinstance(explicit, str) and explicit in _VALID_BINDINGS:
        return cast(CalibrationBinding, explicit)
    check = options.get("calibration_check")
    if isinstance(check, Mapping):
        if check.get("changed") or check.get("recalibrated") or check.get("status") == "transition":
            return "transition"
        if check.get("missing") or check.get("status") == "missing":
            return "missing"
        if check.get("inconclusive") is True:
            return "inconclusive"
        if check.get("bound") is True or check.get("status") == "bound":
            return "bound"
        return "inconclusive"
    if "pre_capture_sha256" in options:
        pre = options.get("pre_capture_sha256")
        if not pre:
            return "missing"
        post = options.get("post_capture_sha256")
        if not post:
            return "inconclusive"
        return "bound" if pre == post else "transition"
    if device_type == "simulator":
        return "bound"
    if _is_ibm_sampler_v2(counts.execution.client):
        return "bound"
    return "missing"


def _completion(counts: MeasuredCounts) -> CompletionStatus:
    options = counts.execution.options
    explicit = options.get("completion")
    if isinstance(explicit, str) and explicit in _VALID_COMPLETIONS:
        return cast(CompletionStatus, explicit)
    if options.get("failed") or options.get("unconfirmed"):
        return "partial"
    entries = options.get("entries")
    if isinstance(entries, Sequence) and not isinstance(entries, str | bytes):
        for entry in entries:
            if isinstance(entry, Mapping):
                status = str(entry.get("status") or "").lower()
                if status in ("failed", "cancelled", "partial"):
                    return "partial"
    return "complete"


def _has_shot_shortfall(counts: MeasuredCounts, min_shot_fraction: float) -> bool:
    options = counts.execution.options
    entries = options.get("entries")
    if isinstance(entries, Sequence) and not isinstance(entries, str | bytes):
        matched = _match_entries(counts.circuits, entries)
        if matched is not None:
            for circuit, entry in matched:
                requested = entry.get("requested_shots")
                acquired = entry.get("acquired_shots", circuit.shots)
                if (
                    isinstance(requested, int)
                    and not isinstance(requested, bool)
                    and requested > 0
                    and isinstance(acquired, int)
                    and not isinstance(acquired, bool)
                    and acquired < min_shot_fraction * requested
                ):
                    return True
    requested_default = options.get("requested_shots", options.get("shots"))
    if (
        isinstance(requested_default, int)
        and not isinstance(requested_default, bool)
        and requested_default > 0
    ):
        for circuit in counts.circuits:
            if circuit.shots < min_shot_fraction * requested_default:
                return True
    return False


def _missing_executed_mapping(
    counts: MeasuredCounts,
    options: Mapping[str, Any],
    *,
    route: str,
    device_type: DeviceType,
) -> bool:
    if options.get("mapping_mismatch") is True or options.get("executed_mapping_verified") is False:
        return True
    entries = options.get("entries")
    if isinstance(entries, Sequence) and not isinstance(entries, str | bytes):
        matched = _match_entries(counts.circuits, entries)
        if matched is not None:
            require_key = device_type == "qpu" and route.startswith("braket_")
            for circuit, entry in matched:
                if entry.get("mapping_mismatch") is True:
                    return True
                if "executed_qubits" in entry:
                    executed = entry["executed_qubits"]
                    if (
                        not isinstance(executed, Sequence)
                        or isinstance(executed, str | bytes)
                        or tuple(executed) != circuit.qubits
                    ):
                        return True
                elif require_key:
                    return True
    elif device_type == "qpu" and route.startswith("braket_"):
        return True
    return False


def _split_status(
    counts: MeasuredCounts, min_held_out: int
) -> tuple[bool, IneligibleReason | None]:
    names = [c.name for c in counts.circuits]
    train = train_names(names)
    if train is None or not train:
        return False, "no_held_out_split"
    held_out = [name for name in names if role(name) in _HELD_OUT_ROLES]
    if not held_out:
        return False, "no_held_out_split"
    if len(held_out) < min_held_out:
        return False, "held_out_below_min"
    return True, None
