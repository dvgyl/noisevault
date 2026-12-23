"""Shared evidence-class and run-qualification rules.

Every vendor follows one set of rules for count origin, calibration binding,
completion, held-out split validity, and interval eligibility. Hardware Class C
runs keep descriptive metrics only and suppress inferential intervals and
multinomial p-values. Simulated runs keep normal inference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast, get_args

from .compat import VERSION
from .counts import (
    MeasuredCircuit,
    MeasuredCounts,
    counts_lineage,
    is_analytical_subset,
    lineage_root,
    program_hash,
)
from .suite import circuit_roles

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
    "class_b_unsupported_for_route",
    "missing_planned_circuit",
    "duplicate_circuit",
    "unexpected_circuit",
    "unreconciled_attempt",
    "contradictory_attempt",
    "unknown_cohort",
    "analytical_subset",
    "held_out_not_scored",
    "held_out_overlap",
    "fit_not_run",
    "missing_calibration_evidence",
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
_SHOT_KEYS = ("requested_shots", "shots", "default_shots")
# Each scale orders values from the least to the most restrictive.
_EVIDENCE_ORDER: tuple[EvidenceClass, ...] = ("A", "B", "C")
_DEVICE_ORDER: tuple[DeviceType, ...] = ("simulator", "qpu")
_BINDING_ORDER: tuple[CalibrationBinding, ...] = ("bound", "transition", "inconclusive", "missing")
_COMPLETION_ORDER: tuple[CompletionStatus, ...] = ("complete", "partial", "failed")
_ATTEMPT_STATUS: Mapping[str, CompletionStatus] = {
    "complete": "complete",
    "completed": "complete",
    "collected": "complete",
    "partial": "partial",
    "failed": "failed",
    "cancelled": "failed",
    # An attempt that never reached a final state proves no complete run.
    "submitted": "partial",
    "created": "partial",
    "queued": "partial",
    "running": "partial",
    "pending": "partial",
}
# Entry states that prove a complete result for the circuit of the entry. Any other recorded
# state, such as "pending", "error" or "canceled", proves no complete result.
_COMPLETE_ENTRY_STATES = frozenset({"complete", "completed", "ok", "succeeded", "success"})
# The run_counts digests of the eight early IBM rows that the committed table showed before
# runs recorded a permission. Only these rows need no recorded permission.
HISTORICAL_EARLY_IBM_COUNTS = frozenset(
    {
        "sha256:1cf320f02abc86c95c98d14fcb899df5e4b2156a3e1dd541948a9ef02738b751",
        "sha256:7e8d5c7db67d3461912174bed7f44a2bdfe59df71aa89c841cf6de37f264ef3c",
        "sha256:f66051bfe2e9b5c5af007b3617bcb2c454c47a227929810ba759a97d70d85200",
        "sha256:739f8aeb99e8c4bb4c11c971e58af0940bd47bd372aa5012212316fc0210866d",
        "sha256:6d3375ad01749d5d14356b8c663b6668f32ba3b354cc07401b366002541670f9",
        "sha256:e53fa6bdd2c18fc8ade7bbafa15c7effa2688ddc87c95f22f908d761fa68dff9",
        "sha256:27f2a0a2e3ccace54e4e5db8517eb2486b70657f1a94d57c152087689d54778b",
        "sha256:2bdf8523deede69e59cfaafce2f3aeef1e03eb1072f1d8c558d5d4748299446f",
    }
)
_MITIGATION_KEYS = ("mitigation", "mitigation_status", "error_mitigation")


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
    factors_identified: bool | None = None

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
            "factors_identified": self.factors_identified,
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
    factors_identified: bool | None = None,
    planned_circuits: Sequence[Any] | None = None,
    attempt: Mapping[str, Any] | None = None,
) -> Qualification:
    """Evaluate all independent dimensions and compute ``interval_eligible``.

    ``factors_identified`` None means that no fit ran yet, which adds ``fit_not_run``.
    ``planned_circuits`` and ``attempt`` reconcile the counts with the submission.
    """
    count_origin, evidence_class, origin_reasons = classify_counts(counts, attestation=attestation)
    device_type: DeviceType = "simulator" if counts.source == "simulated" else "qpu"
    options = counts.execution.options
    route, route_conflict = _route_and_conflict(counts, device_type)
    reasons: list[IneligibleReason] = list(origin_reasons)
    subset = is_analytical_subset(counts)
    if route_conflict:
        _add(reasons, "contradictory_attempt")

    qpu = device_type == "qpu"
    if qpu and (
        (route.startswith("braket_") and _relies_on_probabilities(counts, options))
        or _flags_contradict_per_shot(options)
    ):
        evidence_class = "C"
        if count_origin not in ("filtered", "unknown"):
            count_origin = "probabilities_unattested"
        _add(reasons, "class_b_unsupported_for_route")
        _add(reasons, "class_c_origin")

    if qpu and not _mitigation_proved_off(
        counts, options, route=route, attested=evidence_class == "B"
    ):
        evidence_class = "C"
        _add(reasons, "missing_entry_provenance")
        _add(reasons, "class_c_origin")

    binding = _calibration_binding(counts, device_type)
    if attempt is not None:
        binding = _worst(_BINDING_ORDER, binding, *_attempt_bindings(attempt))
    if binding == "transition":
        _add(reasons, "calibration_transition")
    elif binding == "inconclusive":
        _add(reasons, "calibration_inconclusive")
    elif binding == "missing":
        _add(reasons, "calibration_missing")

    completion = _completion(counts)
    for reason in _planned_issues(counts, planned_circuits, attempt, subset=subset):
        _add(reasons, reason)
        completion = _worst(_COMPLETION_ORDER, completion, "partial")
    if attempt is not None:
        completion = _reconcile_attempt(
            counts,
            attempt,
            completion,
            reasons,
            route=route,
            planned_circuits=planned_circuits,
        )
    if completion != "complete":
        _add(reasons, "incomplete_run")

    if subset:
        if device_type == "qpu":
            _add(reasons, "analytical_subset")
    else:
        for reason in _shot_issues(counts, min_shot_fraction, device_type=device_type):
            _add(reasons, reason)

    if _missing_executed_mapping(counts, options, route=route, device_type=device_type):
        _add(reasons, "missing_executed_mapping")

    split_valid, split_reason = _split_status(counts, min_held_out)
    if split_reason is not None:
        _add(reasons, split_reason)

    if factors_identified is None:
        _add(reasons, "fit_not_run")
    elif not factors_identified:
        _add(reasons, "factor_not_identified")

    return _qualification(
        count_origin=count_origin,
        evidence_class=evidence_class,
        route=route,
        device_type=device_type,
        calibration_binding=binding,
        completion=completion,
        split_valid=split_valid,
        reasons=reasons,
        factors_identified=factors_identified,
    )


def finalize_qualification(
    qual: Qualification,
    *,
    factors_identified: bool,
    held_out_scored: int,
    held_out_overlap: bool = False,
    min_held_out: int = 2,
) -> Qualification:
    """The qualification after the fit and the held-out scoring ran.

    It removes ``fit_not_run`` and adds the reasons that the fit and the held-out scores give.
    It never removes another reason, so a finalized qualification never qualifies more than
    ``qual`` permits.
    """
    reasons = [r for r in qual.ineligible_reasons if r != "fit_not_run"]
    if not factors_identified:
        _add(reasons, "factor_not_identified")
    split_claimed = "no_held_out_split" not in reasons
    split_valid = qual.split_valid
    if split_claimed:
        if held_out_overlap:
            _add(reasons, "held_out_overlap")
            split_valid = False
        if held_out_scored <= 0:
            _add(reasons, "held_out_not_scored")
            split_valid = False
        elif held_out_scored < min_held_out:
            _add(reasons, "held_out_below_min")
            split_valid = False
    identified = factors_identified and qual.factors_identified is not False
    return _qualification(
        count_origin=qual.count_origin,
        evidence_class=qual.evidence_class,
        route=qual.route,
        device_type=qual.device_type,
        calibration_binding=qual.calibration_binding,
        completion=qual.completion,
        split_valid=split_valid,
        reasons=reasons,
        factors_identified=identified,
        permitted=qual.interval_eligible or "fit_not_run" in qual.ineligible_reasons,
    )


def more_restrictive(derived: Qualification, supplied: Qualification | None) -> Qualification:
    """``derived``, made stricter where ``supplied`` is stricter, and never less strict.

    A caller can pass a qualification to a scoring function. This keeps a supplied
    qualification from upgrading the one that NoiseVault derives from the counts.
    """
    if supplied is None:
        return derived
    evidence = _worst(_EVIDENCE_ORDER, derived.evidence_class, supplied.evidence_class)
    reasons = list(derived.ineligible_reasons)
    for reason in supplied.ineligible_reasons:
        _add(reasons, reason)
    if derived.factors_identified is False or supplied.factors_identified is False:
        identified: bool | None = False
    elif derived.factors_identified is None or supplied.factors_identified is None:
        identified = None
    else:
        identified = True
    return Qualification(
        count_origin=(
            supplied.count_origin if evidence != derived.evidence_class else derived.count_origin
        ),
        evidence_class=evidence,
        route=derived.route,
        device_type=_worst(_DEVICE_ORDER, derived.device_type, supplied.device_type),
        calibration_binding=_worst(
            _BINDING_ORDER, derived.calibration_binding, supplied.calibration_binding
        ),
        completion=_worst(_COMPLETION_ORDER, derived.completion, supplied.completion),
        split_valid=derived.split_valid and supplied.split_valid,
        interval_eligible=(
            derived.interval_eligible and supplied.interval_eligible and evidence != "C"
        ),
        ineligible_reasons=tuple(reasons),
        factors_identified=identified,
    )


def _qualification(
    *,
    count_origin: CountOrigin,
    evidence_class: EvidenceClass,
    route: str,
    device_type: DeviceType,
    calibration_binding: CalibrationBinding,
    completion: CompletionStatus,
    split_valid: bool,
    reasons: Sequence[IneligibleReason],
    factors_identified: bool | None,
    permitted: bool = True,
) -> Qualification:
    interval_eligible = (
        permitted
        and evidence_class in ("A", "B")
        and calibration_binding == "bound"
        and completion == "complete"
        and split_valid
        and factors_identified is True
        and not reasons
    )
    return Qualification(
        count_origin=count_origin,
        evidence_class=evidence_class,
        route=route,
        device_type=device_type,
        calibration_binding=calibration_binding,
        completion=completion,
        split_valid=split_valid,
        interval_eligible=interval_eligible,
        ineligible_reasons=tuple(reasons),
        factors_identified=factors_identified,
    )


def parse_utc_timestamp(value: Any) -> datetime | None:
    """Parse a timezone-aware ISO-8601 timestamp into UTC, returning None on error or overflow."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except (ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        return None
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        return None


_parse_utc = parse_utc_timestamp


def is_missing_device(value: Any) -> bool:
    """True when ``value`` is omitted, blank, or case-insensitive ``unknown``.

    Malformed non-string non-null values return False so identity checks treat them as invalid.
    """
    return value is None or (
        isinstance(value, str) and (not value.strip() or value.strip().lower() == "unknown")
    )


def _contradictory_source_type(record: Mapping[str, Any]) -> bool:
    source = record.get("source")
    device_type = record.get("device_type")
    return (source == "hardware" and device_type == "simulator") or (
        source == "simulated" and device_type == "qpu"
    )


def _explicit_attempt_reasons(attempt: Mapping[str, Any]) -> list[IneligibleReason]:
    """Every valid reason explicitly recorded in ``ineligible_reasons`` or ``ineligible_reason``."""
    found: list[IneligibleReason] = []
    raw_reasons = attempt.get("ineligible_reasons")
    if isinstance(raw_reasons, Sequence) and not isinstance(raw_reasons, str | bytes):
        for item in raw_reasons:
            if isinstance(item, str) and item in _VALID_REASONS:
                _add(found, cast(IneligibleReason, item))
    single_reason = attempt.get("ineligible_reason")
    if isinstance(single_reason, str) and single_reason in _VALID_REASONS:
        _add(found, cast(IneligibleReason, single_reason))
    return found


def qualify_attempt(attempt: Mapping[str, Any]) -> Qualification:
    """Build a descriptive Qualification for an attempt record without a counts file."""
    contradictory_type = _contradictory_source_type(attempt)
    if contradictory_type:
        device_type: DeviceType = "qpu"
    elif attempt.get("source") == "simulated":
        device_type = "simulator"
    elif attempt.get("source") is None and attempt.get("device_type") == "simulator":
        device_type = "simulator"
    else:
        device_type = "qpu"
    route_raw = attempt.get("route")
    route = route_raw.strip() if isinstance(route_raw, str) and route_raw.strip() else "unknown"

    binding_raw = attempt.get("calibration_binding")
    if isinstance(binding_raw, str) and binding_raw in _VALID_BINDINGS:
        binding = cast(CalibrationBinding, binding_raw)
    elif attempt.get("pre_capture_sha256"):
        binding = "inconclusive"
    else:
        binding = "missing"

    parsed_status, invalid_status = _parse_attempt_status(attempt)
    if parsed_status is not None:
        completion = parsed_status
    else:
        status_raw = str(attempt.get("status") or "").strip().lower()
        completion = "partial" if status_raw == "partial" else "failed"

    reasons: list[IneligibleReason] = []
    if contradictory_type:
        _add(reasons, "contradictory_attempt")
    if invalid_status:
        _add(reasons, "unreconciled_attempt")
    for item in _explicit_attempt_reasons(attempt):
        _add(reasons, item)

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


def _worst(order: Sequence[Any], *values: Any) -> Any:
    return max(values, key=order.index)


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _relies_on_probabilities(counts: MeasuredCounts, options: Mapping[str, Any]) -> bool:
    """True when the counts of a circuit possibly came from probabilities that the device reported.

    A probability vector kept beside raw per-shot measurements is secondary data. It does not
    make the counts a reconstruction when every circuit has a matched entry with corroborated
    per-shot measurements. A per-shot label without the device flags that confirm it is not proof.
    """
    explicit = options.get("count_origin")
    if isinstance(explicit, str) and explicit.strip().lower() in _PROBABILITY_ORIGINS:
        return True
    is_program_set = options.get("program_set") is True
    raw = options.get("entries")
    entries = [e for e in raw if isinstance(e, Mapping)] if _is_list(raw) else []
    matched = _match_entries(counts.circuits, raw)
    corroborated = (
        matched is not None
        and len(matched) == len(counts.circuits)
        and all(_corroborated_per_shot(e, is_program_set) for _, e in matched)
    )
    block = options.get("probabilities")
    if block is not None and (not corroborated or _states_reconstruction(block)):
        return True
    return any(
        _entry_raw_origin(entry) == "probabilities"
        or (
            entry.get("probabilities") is not None
            and not _corroborated_per_shot(entry, is_program_set)
        )
        for entry in entries
    )


def _corroborated_per_shot(entry: Mapping[str, Any], is_program_set: bool) -> bool:
    """True when the device flags of an entry confirm raw per-shot measurements.

    The flags can be in the ``flags`` mapping of the entry or at the top level of the entry.
    """
    if _entry_raw_origin(entry) != "per_shot":
        return False
    nested = entry.get("flags")
    flags = nested if isinstance(nested, Mapping) else {}

    def confirmed(key: str) -> bool:
        return flags.get(key) is True or entry.get(key) is True

    if is_program_set:
        return confirmed("measurements_from_device")
    return confirmed("measurements_copied_from_device") or confirmed(
        "measurement_counts_copied_from_device"
    )


def _flags_contradict_per_shot(options: Mapping[str, Any]) -> bool:
    """True when the device flags of an entry say that its counts did not come from shots.

    Flags that deny measurements from the device, or that report probabilities that no
    measurement flag corroborates, mark the counts as computed from probabilities. A saved
    probability vector is not needed. The flags can be in the ``flags`` mapping of the entry or
    at its top level, and a denial in either place counts.
    """
    raw = options.get("entries")
    if not _is_list(raw):
        return False
    is_program_set = options.get("program_set") is True
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        corroborated = _corroborated_per_shot(entry, is_program_set)
        nested = entry.get("flags")
        for flags in (nested if isinstance(nested, Mapping) else {}, entry):
            if flags.get("measurements_from_device") is False:
                return True
            if (
                flags.get("measurements_copied_from_device") is False
                and flags.get("measurement_counts_copied_from_device") is False
            ):
                return True
            if not corroborated and (
                flags.get("probabilities_from_device") is True
                or flags.get("measurement_probabilities_copied_from_device") is True
            ):
                return True
    return False


def _off(value: Any) -> bool | None:
    """True for a recorded mitigation state that is off, False for any other state, and None
    when nothing is recorded."""
    if value is None:
        return None
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value.strip().lower() in _MITIGATION_OFF
    return False


def _recorded_mitigation(mapping: Mapping[str, Any]) -> bool | None:
    states = [_off(mapping.get(key)) for key in _MITIGATION_KEYS]
    found = [state for state in states if state is not None]
    return None if not found else all(found)


def _mitigation_proved_off(
    counts: MeasuredCounts, options: Mapping[str, Any], *, route: str, attested: bool
) -> bool:
    """True when a hardware run proves that mitigation was off for every circuit.

    Each circuit needs an explicit off state in its entry or in the run options. A missing or
    null state on both proves nothing. A run without entries needs no recorded state when its
    client proves the IBM SamplerV2 route or when a Class B attestation covers it. A recorded
    run state other than off always fails.
    """
    run_level = _recorded_mitigation(options)
    if run_level is False:
        return False
    entries = options.get("entries")
    if entries is None and (route == "ibm_open" or attested):
        return True
    matched = _match_entries(counts.circuits, entries) or []
    by_name = {circuit.name: entry for circuit, entry in matched}
    for circuit in counts.circuits:
        entry = by_name.get(circuit.name)
        state = None if entry is None else _recorded_mitigation(entry)
        if state is None:
            state = run_level
        if state is not True:
            return False
    return True


def _states_reconstruction(block: Any) -> bool:
    """True when a run-level probability block states that the counts came from probabilities."""
    if not isinstance(block, Mapping):
        return True
    if block.get("reconstructed") is True:
        return True
    source = block.get("source")
    return isinstance(source, str) and "computed the counts" in source.lower()


def parse_planned_circuits(raw: Any) -> list[tuple[str, str | None]] | None:
    """Names and lowercase 64-hex program hashes of a planned-circuit list, or None if malformed."""
    if not _is_list(raw):
        return None
    items: list[tuple[str, str | None]] = []
    for item in raw:
        if isinstance(item, str) and item:
            items.append((item, None))
        elif isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"]:
            if "program_hash" in item and item["program_hash"] is not None:
                raw_digest = item["program_hash"]
                if not isinstance(raw_digest, str):
                    return None
                hex_digest = _hex_digest(raw_digest)
                if hex_digest is None or _HEX64.fullmatch(hex_digest) is None:
                    return None
                items.append((item["name"], hex_digest))
            else:
                items.append((item["name"], None))
        else:
            return None
    return items


def parse_legacy_circuits(raw: Any) -> list[tuple[str, str | None]] | None:
    """Names of a legacy attempt ``circuits`` list, or None when empty or malformed."""
    if not _is_list(raw) or not raw:
        return None
    items: list[tuple[str, str | None]] = []
    for item in raw:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"]:
            items.append((item["name"], None))
        else:
            return None
    return items


_planned_items = parse_planned_circuits
_legacy_circuit_items = parse_legacy_circuits


def _check_plan_items(
    items: Sequence[tuple[str, str | None]],
    by_name: Mapping[str, MeasuredCircuit],
    *,
    subset: bool,
    found: list[IneligibleReason],
) -> None:
    names = [name for name, _ in items]
    if len(set(names)) != len(names):
        _add(found, "duplicate_circuit")
    if not subset and any(name not in by_name for name in names):
        _add(found, "missing_planned_circuit")
    if any(name not in names for name in by_name):
        _add(found, "unexpected_circuit")
    for name, digest in items:
        circuit = by_name.get(name)
        if (
            circuit is not None
            and digest is not None
            and digest != _hex_digest(program_hash(circuit))
        ):
            _add(found, "unexpected_circuit")


def _planned_issues(
    counts: MeasuredCounts,
    planned_circuits: Sequence[Any] | None,
    attempt: Mapping[str, Any] | None,
    *,
    subset: bool,
) -> list[IneligibleReason]:
    """Reconcile every recorded list of planned circuits with the circuits of the counts.

    A select or split subset leaves out circuits on purpose, so it reports no missing circuit.
    Checks legacy attempt ``circuits`` lists through the same rules when ``planned_circuits`` is
    absent, and flags contradictions when both lists are present and disagree.
    """
    sources = [
        planned_circuits,
        counts.execution.options.get("planned_circuits"),
        None if attempt is None else attempt.get("planned_circuits"),
    ]
    found: list[IneligibleReason] = []
    by_name = {c.name: c for c in counts.circuits}
    modern_items: list[tuple[str, str | None]] | None = None
    modern_orders: list[list[str]] = []
    for idx, raw in enumerate(sources):
        if raw is None:
            continue
        items = parse_planned_circuits(raw)
        if items is None:
            _add(found, "unreconciled_attempt")
            continue
        modern_orders.append([name for name, _ in items])
        if idx == 2:
            modern_items = items
        _check_plan_items(items, by_name, subset=subset, found=found)
    if len(modern_orders) > 1 and any(order != modern_orders[0] for order in modern_orders[1:]):
        _add(found, "contradictory_attempt")
    if attempt is not None and attempt.get("circuits") is not None:
        leg_items = parse_legacy_circuits(attempt["circuits"])
        if attempt.get("planned_circuits") is not None:
            if leg_items is None:
                _add(found, "contradictory_attempt")
            elif modern_items is not None and sorted(n for n, _ in leg_items) != sorted(
                n for n, _ in modern_items
            ):
                _add(found, "contradictory_attempt")
        else:
            if leg_items is None:
                _add(found, "unreconciled_attempt")
            else:
                _check_plan_items(leg_items, by_name, subset=subset, found=found)
    return found


def _parse_attempt_status(attempt: Mapping[str, Any]) -> tuple[CompletionStatus | None, bool]:
    """The most restrictive completion that an attempt records, and whether a status is invalid."""
    found: list[CompletionStatus] = []
    invalid = False
    for key in ("completion", "status"):
        raw = attempt.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and raw.strip().lower() in _ATTEMPT_STATUS:
            found.append(_ATTEMPT_STATUS[raw.strip().lower()])
        else:
            invalid = True
    return (_worst(_COMPLETION_ORDER, *found) if found else None), invalid


def parse_attempt_status(attempt: Mapping[str, Any]) -> tuple[CompletionStatus | None, bool]:
    """The most restrictive completion that an attempt records, and whether a status is invalid."""
    return _parse_attempt_status(attempt)


def _attempt_status(attempt: Mapping[str, Any]) -> CompletionStatus | None:
    """The most restrictive completion that an attempt records, or None when it records none."""
    return _parse_attempt_status(attempt)[0]


def _attempt_bindings(attempt: Mapping[str, Any]) -> list[CalibrationBinding]:
    """The calibration restrictions that an attempt record carries, for the counts it names."""
    found: list[CalibrationBinding] = []
    raw = attempt.get("calibration_binding")
    if isinstance(raw, str) and raw in _VALID_BINDINGS and raw != "bound":
        found.append(cast(CalibrationBinding, raw))
    elif raw is not None and raw != "bound":
        found.append("inconclusive")
    if attempt.get("calibration_transition") is True:
        found.append("transition")
    if attempt.get("marked") is True or attempt.get("calibration_fallback") is True:
        found.append("inconclusive")
    return found


# A reason that only describes the state before the counts or the fit existed.
_PRE_COUNTS_REASONS = frozenset({"no_counts", "fit_not_run"})


def _reconcile_attempt(
    counts: MeasuredCounts,
    attempt: Mapping[str, Any],
    completion: CompletionStatus,
    reasons: list[IneligibleReason],
    *,
    route: str,
    planned_circuits: Sequence[Any] | None = None,
) -> CompletionStatus:
    """Reconcile every field of an attempt record with the counts that it names."""
    status, invalid_status = _parse_attempt_status(attempt)
    if status is None or invalid_status:
        _add(reasons, "unreconciled_attempt")
    if status is not None:
        completion = _worst(_COMPLETION_ORDER, completion, status)
    failed = attempt.get("failed_circuits")
    if _is_list(failed) and failed:
        completion = _worst(_COMPLETION_ORDER, completion, "partial")
    lineage = counts_lineage(counts)
    root = lineage["root_counts_sha256"] if lineage else lineage_root(counts)
    known = {_hex_digest(counts.sha256)} | ({_hex_digest(root)} if root else set())
    for key in ("counts_sha256", "run_counts", "counts"):
        if key in attempt and attempt[key] is not None:
            found = _hex_digest(attempt[key])
            if found is None or _HEX64.fullmatch(found) is None or found not in known:
                _add(reasons, "contradictory_attempt")
    mismatches = attempt.get("mapping_mismatches")
    if (
        (_is_list(mismatches) and mismatches)
        or attempt.get("mapping_mismatch") is True
        or attempt.get("executed_mapping_verified") is False
    ):
        _add(reasons, "missing_executed_mapping")
    options = counts.execution.options
    for key in ("attempt_id", "slot_id", "scheduled_role"):
        mine, theirs = options.get(key), attempt.get(key)
        if mine is not None and theirs is not None and mine != theirs:
            _add(reasons, "contradictory_attempt")
    mine_m, theirs_m = options.get("manifest_sha256"), attempt.get("manifest_sha256")
    if theirs_m is not None:
        h_theirs = _hex_digest(theirs_m)
        if h_theirs is None or _HEX64.fullmatch(h_theirs) is None:
            _add(reasons, "contradictory_attempt")
        elif mine_m is not None:
            h_mine = _hex_digest(mine_m)
            if h_mine is None or _HEX64.fullmatch(h_mine) is None or h_mine != h_theirs:
                _add(reasons, "contradictory_attempt")
    if _execution_conflicts(counts, attempt, route=route, planned_circuits=planned_circuits):
        _add(reasons, "contradictory_attempt")
    explicit_carried = _explicit_attempt_reasons(attempt)
    for item in explicit_carried:
        if item not in _PRE_COUNTS_REASONS:
            _add(reasons, item)
    if status is None and "incomplete_run" in explicit_carried:
        completion = _worst(_COMPLETION_ORDER, completion, "failed")
    return completion


def attempt_contradicts(
    counts: MeasuredCounts,
    attempt: Mapping[str, Any],
    *,
    planned_circuits: Sequence[Any] | None = None,
) -> bool:
    """True when an attempt record and the counts that it names disagree on an execution field.

    The fields are the device and its ARN, the profile fingerprint, the device capture before
    the run, the route, the requested shots and the series design. A field that only one side
    records is no contradiction unless its supplied value is malformed.
    """
    device_type: DeviceType = "simulator" if counts.source == "simulated" else "qpu"
    route, _ = _route_and_conflict(counts, device_type)
    return _execution_conflicts(counts, attempt, route=route, planned_circuits=planned_circuits)


def _device_key(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower().replace("-", "_").replace(" ", "_")


_HEX64 = re.compile(r"[0-9a-f]{64}")


def _hex_digest(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower().removeprefix("sha256:")


def _fingerprint_hex(value: Any) -> str | None:
    """64 lowercase hex digits of a profile fingerprint (bare or ``nv:`` prefixed), or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    cleaned = value.strip().lower().removeprefix("nv:")
    return cleaned if _HEX64.fullmatch(cleaned) is not None else None


def _capture_digests(options: Mapping[str, Any]) -> set[str]:
    """The digests of the device capture before the run that the counts record."""
    found = {_hex_digest(options.get(key)) for key in ("pre_capture_sha256", "raw_device_sha256")}
    capture = options.get("device_capture")
    pre = capture.get("pre") if isinstance(capture, Mapping) else None
    if isinstance(pre, Mapping):
        found.add(_hex_digest(pre.get("sha256")))
    return {digest for digest in found if digest is not None}


def _stable_digests(options: Mapping[str, Any]) -> set[str]:
    """The stable device digests of the pre-run capture that the counts record."""
    found = {_hex_digest(options.get("stable_device_sha256"))}
    capture = options.get("device_capture")
    pre = capture.get("pre") if isinstance(capture, Mapping) else None
    if isinstance(pre, Mapping):
        found.add(_hex_digest(pre.get("device_sha256")))
    return {
        digest for digest in found if digest is not None and _HEX64.fullmatch(digest) is not None
    }


def _execution_conflicts(
    counts: MeasuredCounts,
    attempt: Mapping[str, Any],
    *,
    route: str,
    planned_circuits: Sequence[Any] | None = None,
) -> bool:
    options = counts.execution.options
    raw_device = attempt.get("device")
    if not is_missing_device(raw_device):
        device = _device_key(raw_device)
        if device is None or device not in {
            _device_key(counts.profile.id),
            _device_key(counts.backend),
        }:
            return True
    raw_profile_id = attempt.get("profile_id")
    if raw_profile_id is not None and (
        not isinstance(raw_profile_id, str)
        or _device_key(raw_profile_id) != _device_key(counts.profile.id)
    ):
        return True
    arn, recorded_arn = attempt.get("device_arn"), options.get("device")
    if arn is not None and recorded_arn is not None and arn != recorded_arn:
        return True
    fingerprint = attempt.get("profile_fingerprint")
    if fingerprint is not None:
        claimed_fp = _fingerprint_hex(fingerprint)
        actual_fp = _fingerprint_hex(counts.profile.fingerprint)
        if claimed_fp is None or actual_fp is None or claimed_fp != actual_fp:
            return True
    recorded = _capture_digests(options)
    claimed_digests: set[str] = set()
    for key in ("raw_device_sha256", "pre_capture_sha256"):
        raw_digest = attempt.get(key)
        if raw_digest is None:
            continue
        claimed = _hex_digest(raw_digest)
        if claimed is None or _HEX64.fullmatch(claimed) is None:
            return True
        claimed_digests.add(claimed)
    if len(claimed_digests) > 1 or (claimed_digests and recorded and recorded != claimed_digests):
        return True
    raw_stable = attempt.get("stable_device_sha256")
    if raw_stable is not None:
        claimed_stable = _hex_digest(raw_stable)
        if claimed_stable is None or _HEX64.fullmatch(claimed_stable) is None:
            return True
        recorded_stable = _stable_digests(options)
        if recorded_stable and recorded_stable != {claimed_stable}:
            return True
    claimed_route = attempt.get("route")
    if claimed_route is not None and (
        not isinstance(claimed_route, str) or claimed_route.strip() != route
    ):
        return True
    expected_source = counts.source
    expected_device_type = "simulator" if counts.source == "simulated" else "qpu"
    raw_source = attempt.get("source")
    if raw_source is not None and raw_source != expected_source:
        return True
    raw_device_type = attempt.get("device_type")
    if raw_device_type is not None and raw_device_type != expected_device_type:
        return True
    raw_run_at = attempt.get("run_at")
    if raw_run_at is not None:
        parsed_run_at = _parse_utc(raw_run_at)
        if parsed_run_at is None or parsed_run_at != counts.run_at.astimezone(UTC):
            return True
    mine, theirs = options.get("series"), attempt.get("series")
    if theirs is not None:
        if not isinstance(theirs, Mapping):
            return True
        if mine is not None and (not isinstance(mine, Mapping) or series_conflict(mine, theirs)):
            return True
    return _requests_conflict(counts, attempt, planned_circuits=planned_circuits)


# The fields of the locked paired-test design of a paid series run.
SERIES_FIELDS = (
    "rule",
    "fixed_seed",
    "fresh_seed",
    "order_seed",
    "fixed_test",
    "fresh_test",
    "logical_circuits",
    "permutation",
    "inverse_permutation",
)


def series_conflict(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """True when two series records disagree on a field of ``SERIES_FIELDS``.

    A field that only one record holds is a disagreement.
    """

    def canonical(value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str)

    return any(canonical(left.get(key)) != canonical(right.get(key)) for key in SERIES_FIELDS)


def _resolve_attempt_shot_claim(
    claimed: Any, circuit_names: set[str], known_names: set[str]
) -> dict[str, int] | None:
    """Resolve a scalar or per-circuit shot request into ``{name: positive_int}``, or None."""
    if isinstance(claimed, Mapping):
        if not claimed:
            return None
        resolved: dict[str, int] = {}
        for name, value in claimed.items():
            if not isinstance(name, str) or name not in known_names or not _is_request(value):
                return None
            resolved[name] = value
        return resolved
    if _is_request(claimed):
        return dict.fromkeys(circuit_names, claimed)
    return None


def _requests_conflict(
    counts: MeasuredCounts,
    attempt: Mapping[str, Any],
    *,
    planned_circuits: Sequence[Any] | None = None,
) -> bool:
    """True when any shot request of the attempt differs from what the counts record."""
    options = counts.execution.options
    circuit_names = {c.name for c in counts.circuits}
    plan_lists = [
        parse_planned_circuits(planned_circuits),
        parse_planned_circuits(attempt.get("planned_circuits")),
        parse_legacy_circuits(attempt.get("circuits")),
        parse_planned_circuits(options.get("planned_circuits")),
    ]
    known_names = set(circuit_names)
    for items in plan_lists:
        if items is not None:
            known_names.update(name for name, _ in items)
    matched = _match_entries(counts.circuits, options.get("entries")) or []
    by_name = {circuit.name: entry for circuit, entry in matched}

    resolved_claims: list[dict[str, int]] = []
    for key in ("requested_shots", "shots"):
        raw = attempt.get(key)
        if raw is None:
            continue
        resolved = _resolve_attempt_shot_claim(raw, circuit_names, known_names)
        if resolved is None:
            return True
        resolved_claims.append(resolved)
    if len(resolved_claims) > 1:
        all_keys = {name for claim in resolved_claims for name in claim}
        for name in all_keys:
            vals = {claim[name] for claim in resolved_claims if name in claim}
            if len(vals) > 1:
                return True
    for claim in resolved_claims:
        for circuit in counts.circuits:
            want = claim.get(circuit.name)
            if want is None:
                continue
            recorded = _requested_shots(options, by_name.get(circuit.name), circuit.name)
            if recorded is not None and recorded != want:
                return True
    total = attempt.get("total_requested_shots")
    if total is not None:
        if not _is_request(total):
            return True
        recorded_list = [
            _requested_shots(options, by_name.get(c.name), c.name) for c in counts.circuits
        ]
        if any(r is not None and not _is_request(r) for r in recorded_list):
            return True
        if recorded_list and all(_is_request(r) for r in recorded_list):
            recorded_sum = sum(recorded_list)
            complete_plan = any(
                items is not None
                and len(items) == len(circuit_names)
                and {n for n, _ in items} == circuit_names
                for items in plan_lists
            )
            if complete_plan:
                if total != recorded_sum:
                    return True
            elif total < recorded_sum:
                return True
    return False


def publication_permitted(row: Mapping[str, Any]) -> bool:
    """True when a table row may appear in public output and earn public credit.

    A row with ``publication_permitted`` true is permitted. Any other recorded value blocks
    it. Without a recorded value, only a simulated row and one of the eight historical early IBM
    rows of ``HISTORICAL_EARLY_IBM_COUNTS`` are permitted. Every other hardware row needs
    explicit permission.
    """
    value = row.get("publication_permitted")
    if value is not None:
        return value is True
    source = row.get("source")
    device_type = row.get("device_type")
    if source == "simulated":
        return device_type in (None, "simulator")
    if source is None and device_type == "simulator":
        return True
    raw_counts = row["run_counts"] if row.get("run_counts") is not None else row.get("counts")
    hex_counts = _hex_digest(raw_counts)
    if hex_counts is None or _HEX64.fullmatch(hex_counts) is None:
        return False
    if "no_counts" in _explicit_attempt_reasons(row):
        return False
    canonical_counts = f"sha256:{hex_counts}"
    return (
        device_type in (None, "qpu")
        and row.get("scheduled_role") == "early"
        and row.get("route") == "ibm_open"
        and canonical_counts in HISTORICAL_EARLY_IBM_COUNTS
    )


def run_groups(records: Sequence[Mapping[str, Any]]) -> list[int]:
    """The group of each record: records that name one run share a group number.

    Two records name one run when they share a counts digest (``run_counts``, ``counts``,
    ``counts_sha256``, ``extra_counts_sha256``, or ``linked_counts_sha256``) or a unique attempt
    id (``attempt_id`` or ``linked_attempt_ids``), directly or through other records. A record
    with no digest and no unique attempt id is a group of its own.
    """
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        for key in _run_keys(record):
            other = owner.setdefault(key, index)
            parent[find(index)] = find(other)
    return [find(i) for i in range(len(records))]


def reconcile_publication(
    records: Sequence[Mapping[str, Any]], sources: Sequence[Mapping[str, Any]] = ()
) -> list[dict[str, Any]]:
    """Copies of ``records`` in which every record of one run keeps its most restrictive permission.

    ``run_groups`` decides which records name one run. ``sources``, such as attempt records,
    add restrictions and links, but the result holds only ``records``. Any recorded
    ``publication_permitted`` other than true is a restriction, so one denial blocks every copy
    of the run. A record of a run without a restriction stays as it is.
    """
    everything = [*records, *sources]
    groups = run_groups(everything)
    restrictions: dict[int, list[Any]] = {}
    for group, record in zip(groups, everything, strict=True):
        value = record.get("publication_permitted")
        if value is not None and value is not True:
            restrictions.setdefault(group, []).append(value)

    def _perm_rank(val: Any) -> tuple[int, str]:
        return (0 if val is False else 1, json.dumps(val, sort_keys=True, default=str))

    reconciled: list[dict[str, Any]] = []
    for group, record in zip(groups[: len(records)], records, strict=True):
        copy = dict(record)
        own = copy.get("publication_permitted")
        found = restrictions.get(group)
        if found:
            best = min(found, key=_perm_rank)
            if own is None or own is True or _perm_rank(best) < _perm_rank(own):
                copy["publication_permitted"] = best
        reconciled.append(copy)
    return reconciled


_UNIQUE_ATTEMPT_ID = re.compile(r"^att_[0-9a-f]{16}$")


def is_unique_attempt_id(value: Any) -> bool:
    """True when ``value`` is a canonical unique submission ID (``att_`` + 16 lowercase hex)."""
    return isinstance(value, str) and _UNIQUE_ATTEMPT_ID.fullmatch(value) is not None


def _run_keys(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    """The counts digests and the unique attempt id that name the run of ``record``.

    Old records reused the manifest hash as the attempt id, and one design can have several
    submissions, so only an id of the form ``att_`` and 16 hex digits names one run.
    """
    keys: set[tuple[str, str]] = set()
    for field in ("run_counts", "counts", "counts_sha256"):
        digest = _hex_digest(record.get(field))
        if digest is not None and _HEX64.fullmatch(digest) is not None:
            keys.add(("counts", digest))
    for list_field in ("extra_counts_sha256", "linked_counts_sha256"):
        digest_list = record.get(list_field)
        if _is_list(digest_list):
            for item in digest_list:
                digest = _hex_digest(item)
                if digest is not None and _HEX64.fullmatch(digest) is not None:
                    keys.add(("counts", digest))
    attempt_id = record.get("attempt_id")
    if isinstance(attempt_id, str) and _UNIQUE_ATTEMPT_ID.fullmatch(attempt_id):
        keys.add(("attempt", attempt_id))
    linked_ids = record.get("linked_attempt_ids")
    if _is_list(linked_ids):
        for item in linked_ids:
            if isinstance(item, str) and _UNIQUE_ATTEMPT_ID.fullmatch(item):
                keys.add(("attempt", item))
    return keys


def _canonical_digest(value: Any) -> str | None:
    hex_digest = _hex_digest(value)
    if hex_digest is None or _HEX64.fullmatch(hex_digest) is None:
        return None
    return f"sha256:{hex_digest}"


def _unnamed_substitute_id(record: Mapping[str, Any], *, is_raw: bool = False) -> str:
    """Canonical substitute ID for an unnamed non-acquisition record across raw and saved copies.

    When ``is_raw`` is True, always hashes the raw slot payload even if the record carries an
    explicit ``no_counts`` reason or a legacy digest ``attempt_id``, matching ``attempt_row()``.
    On saved stubs, normalizes valid 64-hex SHA-256 ``attempt_id`` spellings via
    ``_canonical_digest()`` before comparing.
    """
    if not is_raw and "no_counts" in _explicit_attempt_reasons(record):
        raw_aid = record.get("attempt_id")
        if raw_aid:
            if (canon := _canonical_digest(raw_aid)) is not None:
                return canon
            if isinstance(raw_aid, str):
                stripped = raw_aid.strip()
                if stripped.lower().startswith("sha256:"):
                    return "sha256:" + stripped[7:].lower()
                return stripped
            if isinstance(raw_aid, int | float | bool):
                return str(raw_aid)
            return json.dumps(raw_aid, sort_keys=True, separators=(",", ":"), default=str)
        return "meta:" + json.dumps(
            (record.get("device"), record.get("date"), record.get("run_at")),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    payload: dict[str, Any] = {
        "device": record.get("device"),
        "date": record.get("date"),
        "planned_at": record.get("planned_at") or record.get("run_at"),
        "route": record.get("route"),
        "manifest": _canonical_digest(record.get("manifest_sha256")),
        "attempt": _canonical_digest(record.get("attempt_id")),
    }
    slot_id = record.get("slot_id")
    if slot_id is not None and (not isinstance(slot_id, str) or bool(slot_id.strip())):
        payload["slot_id"] = slot_id
    raw = json.dumps(payload, sort_keys=True)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _row_restriction_keys(
    record: Mapping[str, Any], *, is_raw: bool = False
) -> set[tuple[str, str]]:
    """Keys that link table rows and restriction sources into one transitive closure.

    Combines ``_run_keys`` (64-hex counts digests and unique ``att_...`` IDs) with row-identity
    keys for acquisitions (including synthetic test digests) and empty-direct-digest unnamed
    stubs/attempts sharing the same canonical substitute ID, so a denial on one unnamed copy
    transitively reaches any run linked by another copy of that unnamed submission.
    """
    keys = _run_keys(record)
    explicit_reasons = _explicit_attempt_reasons(record)
    is_no_counts = "no_counts" in explicit_reasons
    run_c = record.get("run_counts")
    cnt_c = record.get("counts")
    is_acq = (not is_raw) and (not is_no_counts) and (run_c is not None or cnt_c is not None)
    if is_acq:
        primary = run_c if run_c is not None else cnt_c
        if isinstance(primary, str) and primary.strip():
            keys.add(("acq_id", _canonical_digest(primary) or primary.strip().lower()))
        else:
            keys.add(
                (
                    "acq_meta",
                    json.dumps(
                        (record.get("device"), record.get("date"), record.get("run_at")),
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    ),
                )
            )
        return keys
    attempt_id = record.get("attempt_id")
    has_unique_id = (
        isinstance(attempt_id, str) and _UNIQUE_ATTEMPT_ID.fullmatch(attempt_id) is not None
    )
    if not has_unique_id:
        has_direct_digest = any(
            _canonical_digest(record.get(f)) is not None
            for f in ("run_counts", "counts", "counts_sha256")
        )
        if not has_direct_digest:
            raw_extra = record.get("extra_counts_sha256")
            if _is_list(raw_extra):
                has_direct_digest = any(_canonical_digest(item) is not None for item in raw_extra)
        if not has_direct_digest:
            keys.add(("unnamed_stub_empty", _unnamed_substitute_id(record, is_raw=is_raw)))
    return keys


def row_restriction_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    raw_indices: set[int] | frozenset[int] = frozenset(),
) -> list[int]:
    """Transitive restriction group index for each table row or restriction source."""
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        for key in _row_restriction_keys(record, is_raw=(index in raw_indices)):
            other = owner.setdefault(key, index)
            parent[find(index)] = find(other)
    return [find(i) for i in range(len(records))]


def reconcile_publication_rows(
    records: Sequence[Mapping[str, Any]],
    sources: Sequence[Mapping[str, Any]] = (),
    *,
    raw_sources: bool = False,
) -> list[dict[str, Any]]:
    """Copies of ``records`` with complete transitive publication-restriction closure.

    Applies one union-find over ``_row_restriction_keys`` across ``records`` and ``sources`` so
    restrictions propagate through counts digests, linked digests, unique attempt IDs, linked
    attempt IDs, acquisition row keys, and empty-direct-digest unnamed submission copies in one
    complete closure without ever transferring positive permission. Pass ``raw_sources=True`` when
    ``sources`` contains raw attempt records so their substitute IDs hash from raw slot fields.
    """
    everything = [*records, *sources]
    raw_indices = (
        frozenset(range(len(records), len(everything))) if raw_sources and sources else frozenset()
    )
    groups = row_restriction_groups(everything, raw_indices=raw_indices)
    restrictions: dict[int, list[Any]] = {}
    for group, record in zip(groups, everything, strict=True):
        value = record.get("publication_permitted")
        if value is not None and value is not True:
            restrictions.setdefault(group, []).append(value)

    def _perm_rank(val: Any) -> tuple[int, str]:
        return (0 if val is False else 1, json.dumps(val, sort_keys=True, default=str))

    reconciled: list[dict[str, Any]] = []
    for group, record in zip(groups[: len(records)], records, strict=True):
        copy = dict(record)
        own = copy.get("publication_permitted")
        found = restrictions.get(group)
        if found:
            best = min(found, key=_perm_rank)
            if own is None or own is True or _perm_rank(best) < _perm_rank(own):
                copy["publication_permitted"] = best
        reconciled.append(copy)
    return reconciled


# The client text that from_ibm_job() and scripts/run_on_ibm.py write. The Qiskit part is optional.
_IBM_SAMPLER_V2 = re.compile(rf"qiskit-ibm-runtime {VERSION} SamplerV2(?:, qiskit {VERSION})?")


def _is_ibm_sampler_v2(client: str) -> bool:
    """True only when the complete client text names the IBM SamplerV2, so ``BackendSamplerV2``
    and other clients with a similar name prove nothing."""
    return _IBM_SAMPLER_V2.fullmatch(client) is not None


def _is_filtered(mapping: Mapping[str, Any]) -> bool:
    if mapping.get("filtered") is True:
        return True
    origin = mapping.get("count_origin")
    return isinstance(origin, str) and origin.lower() == "filtered"


def _mitigation_enabled(mapping: Mapping[str, Any]) -> bool:
    if any(_off(mapping.get(flag)) is False for flag in ("debiasing", "sharpening")):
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
    if attestation is None or attestation.mitigation_off is not True:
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


def _run_probabilities(options: Mapping[str, Any], name: str) -> Any:
    """The run-level copy of one circuit's probabilities, or None when the run has none."""
    block = options.get("probabilities")
    if not isinstance(block, Mapping):
        return None
    for key in ("by_circuit", "circuits"):
        table = block.get(key)
        if isinstance(table, Mapping) and name in table:
            return table[name]
    return None


def _same_probabilities(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        return False
    try:
        left = {str(k): float(v) for k, v in a.items() if float(v) != 0.0}
        right = {str(k): float(v) for k, v in b.items() if float(v) != 0.0}
    except (TypeError, ValueError):
        return False
    return left.keys() == right.keys() and all(abs(left[k] - right[k]) <= tol for k in left)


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
            given = entry.get("probabilities")
            copy = _run_probabilities(options, circuit.name)
            if not _probabilities_match_counts(given, circuit, recorded_shots) or (
                copy is not None and not _same_probabilities(given, copy)
            ):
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


def _structural_route(counts: MeasuredCounts) -> str | None:
    """The hardware route that the device ARN, the program set flag and the client prove."""
    options = counts.execution.options
    if options.get("program_set") is True:
        return "braket_program_set"
    device = options.get("device")
    if (isinstance(device, str) and device.startswith("arn:aws:braket")) or (
        "braket" in counts.execution.client.lower()
    ):
        return "braket_single_task"
    if _is_ibm_sampler_v2(counts.execution.client):
        return "ibm_open"
    return None


def _route_and_conflict(counts: MeasuredCounts, device_type: DeviceType) -> tuple[str, bool]:
    """The route of the counts, and whether a recorded route contradicts the structural route.

    On hardware the structural route wins over a recorded ``route``, so a recorded route can
    never hide a Braket ARN, a program set or a Braket client.
    """
    options = counts.execution.options
    raw = options.get("route")
    explicit = raw.strip() if isinstance(raw, str) and raw.strip() else None
    if device_type == "simulator":
        if explicit is not None:
            return explicit, False
        return ("braket_local_emulator" if options.get("emulator") else "local_simulator"), False
    structural = _structural_route(counts)
    if structural is None:
        if explicit is not None and (explicit.startswith("braket_") or explicit.startswith("ibm")):
            return "unknown", True
        return explicit or "unknown", False
    return structural, explicit is not None and explicit != structural


def _calibration_binding(counts: MeasuredCounts, device_type: DeviceType) -> CalibrationBinding:
    """The most restrictive binding over every calibration signal of the counts.

    An explicit ``bound`` never hides a signal that contradicts it, for example a marked
    fallback, a changed calibration check or two different captures.
    """
    options = counts.execution.options
    found: list[CalibrationBinding] = []
    explicit = options.get("calibration_binding")
    if explicit is not None:
        valid = isinstance(explicit, str) and explicit in _VALID_BINDINGS
        found.append(cast(CalibrationBinding, explicit) if valid else "inconclusive")
    check = options.get("calibration_check")
    if check is not None:
        found.append(_check_binding(check))
    if "pre_capture_sha256" in options:
        pre = options.get("pre_capture_sha256")
        post = options.get("post_capture_sha256")
        if not pre:
            found.append("missing")
        elif not post:
            found.append("inconclusive")
        else:
            found.append("bound" if pre == post else "transition")
    if "execution_calibration_bound" in options:
        found.append("bound" if options["execution_calibration_bound"] is True else "inconclusive")
    if not found:
        found.append("bound" if device_type == "simulator" else "missing")
    if options.get("calibration_fallback") or options.get("marked"):
        found.append("inconclusive")
    return cast(CalibrationBinding, _worst(_BINDING_ORDER, *found))


def _check_binding(check: Any) -> CalibrationBinding:
    if not isinstance(check, Mapping):
        return "inconclusive"
    if check.get("changed") or check.get("recalibrated") or check.get("status") == "transition":
        return "transition"
    if check.get("missing") or check.get("status") == "missing":
        return "missing"
    if check.get("inconclusive") is True:
        return "inconclusive"
    if check.get("bound") is True or check.get("status") == "bound":
        return "bound"
    return "inconclusive"


def _completion(counts: MeasuredCounts) -> CompletionStatus:
    """The most restrictive completion over every completion signal of the counts.

    An explicit ``complete`` never hides a failed or unconfirmed circuit.
    """
    options = counts.execution.options
    found: list[CompletionStatus] = ["complete"]
    explicit = options.get("completion")
    if explicit is not None:
        valid = isinstance(explicit, str) and explicit in _VALID_COMPLETIONS
        found.append(cast(CompletionStatus, explicit) if valid else "partial")
    if options.get("failed") or options.get("unconfirmed"):
        found.append("partial")
    entries = options.get("entries")
    if _is_list(entries):
        for entry in entries:
            if isinstance(entry, Mapping) and entry.get("status") is not None:
                status = entry["status"]
                if not isinstance(status, str) or (
                    status.strip().lower() not in _COMPLETE_ENTRY_STATES
                ):
                    found.append("partial")
    return cast(CompletionStatus, _worst(_COMPLETION_ORDER, *found))


_ABSENT: Any = object()


def _is_request(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _requested_shots(options: Mapping[str, Any], entry: Mapping[str, Any] | None, name: str) -> Any:
    """The shot request of one circuit, by precedence, or None when no request is recorded.

    The precedence is: the ``requested_shots`` of the matched entry, then a per-circuit mapping
    in the options, then the first scalar request in the options. So a 400-shot override of
    one circuit replaces a 1,250-shot default.
    """
    if entry is not None and "requested_shots" in entry:
        return entry["requested_shots"]
    for key in _SHOT_KEYS:
        value = options.get(key)
        if isinstance(value, Mapping) and name in value:
            return value[name]
    for key in _SHOT_KEYS:
        if key in options and not isinstance(options[key], Mapping):
            return options[key]
    return None


def _acquired_reports(
    options: Mapping[str, Any], entry: Mapping[str, Any] | None, name: str
) -> list[Any]:
    """Every provider report of the shots of one circuit: the entry first, then the run.

    The entry reports ``acquired_shots`` and ``provider_shots``. A ``provider_shots`` of None
    records that the provider reported no total, so it is no report.
    """
    found: list[Any] = []
    if entry is not None and "acquired_shots" in entry:
        found.append(entry["acquired_shots"])
    if entry is not None and entry.get("provider_shots") is not None:
        found.append(entry["provider_shots"])
    if "acquired_shots" in options:
        value = options["acquired_shots"]
        if not isinstance(value, Mapping):
            found.append(value)
        elif name in value:
            found.append(value[name])
    return found


def _has_reconciliation(mapping: Mapping[str, Any]) -> bool:
    note = mapping.get("shot_reconciliation")
    return (isinstance(note, str) and bool(note.strip())) or (
        isinstance(note, Mapping) and bool(note)
    )


def _shot_issues(
    counts: MeasuredCounts, min_shot_fraction: float, *, device_type: DeviceType
) -> list[IneligibleReason]:
    """Compare the executed shots of each circuit with its resolved request.

    The shortfall test is exact in integers: ``100 * executed >= round(100 *
    min_shot_fraction) * requested`` passes. The executed shots are the histogram total, or
    the smallest provider total (``acquired_shots`` or ``provider_shots``) when that is smaller.
    On hardware, a circuit with no usable positive integer request, a malformed provider or
    histogram total, or unexplained extra shots fails closed with ``unreconciled_attempt``.
    Provider totals that disagree add ``contradictory_attempt``. So do an entry
    ``histogram_shots`` other than the histogram total, and an unfiltered ``provider_shots`` other
    than the histogram total without a ``shot_reconciliation`` note. A ``shot_reconciliation``
    note explains extra shots. Filtered counts are Class C, so their histogram total is not
    compared with a provider total.
    """
    percent = round(100 * min_shot_fraction)
    options = counts.execution.options
    qpu = device_type == "qpu"
    matched = _match_entries(counts.circuits, options.get("entries")) or []
    by_name = {circuit.name: entry for circuit, entry in matched}
    found: list[IneligibleReason] = []
    for circuit in counts.circuits:
        entry = by_name.get(circuit.name)
        requested = _requested_shots(options, entry, circuit.name)
        if not _is_request(requested):
            if qpu:
                _add(found, "unreconciled_attempt")
            continue
        filtered = _is_filtered(options) or (entry is not None and _is_filtered(entry))
        explained = _has_reconciliation(options) or (
            entry is not None and _has_reconciliation(entry)
        )
        histogram = None if entry is None else entry.get("histogram_shots")
        if histogram is not None:
            if not _is_count(histogram):
                if qpu:
                    _add(found, "unreconciled_attempt")
            elif histogram != circuit.shots:
                _add(found, "contradictory_attempt")
        provider = None if entry is None else entry.get("provider_shots")
        if _is_count(provider) and not filtered and provider != circuit.shots and not explained:
            _add(found, "contradictory_attempt")
        reports = _acquired_reports(options, entry, circuit.name)
        valid = [value for value in reports if _is_count(value)]
        if len(valid) != len(reports) and qpu:
            _add(found, "unreconciled_attempt")
        if len(set(valid)) > 1:
            _add(found, "contradictory_attempt")
        acquired = min(valid) if valid else _ABSENT
        provided = acquired is not _ABSENT
        if provided:
            executed: int | None = acquired if filtered else min(circuit.shots, acquired)
        else:
            executed = None if filtered else circuit.shots
        if executed is not None and 100 * executed < percent * requested:
            _add(found, "shot_shortfall")
        if not qpu:
            continue
        excess = (not filtered and circuit.shots > requested) or (provided and acquired > requested)
        mismatch = provided and not filtered and circuit.shots != acquired
        if (excess or mismatch) and not explained:
            _add(found, "unreconciled_attempt")
    return found


def _missing_executed_mapping(
    counts: MeasuredCounts,
    options: Mapping[str, Any],
    *,
    route: str,
    device_type: DeviceType,
) -> bool:
    """True when the counts do not prove that each circuit ran on its planned qubits.

    Every hardware route needs executed qubits for each circuit. Only an IBM route also
    accepts ``executed_mapping_verified`` true in place of executed qubits.
    """
    if options.get("mapping_mismatch") is True or options.get("executed_mapping_verified") is False:
        return True
    qpu = device_type == "qpu"
    ibm = qpu and route.startswith("ibm")
    by_name = options.get("executed_qubits")
    if by_name is not None:
        if not isinstance(by_name, Mapping):
            return True
        if any(not _same_qubits(by_name.get(c.name), c) for c in counts.circuits):
            return True
    covered = by_name is not None or (ibm and options.get("executed_mapping_verified") is True)
    matched = _match_entries(counts.circuits, options.get("entries"))
    if matched is not None:
        for circuit, entry in matched:
            if entry.get("mapping_mismatch") is True:
                return True
            if "executed_qubits" in entry:
                if not _same_qubits(entry["executed_qubits"], circuit):
                    return True
            elif qpu and not covered:
                return True
        return False
    return qpu and not covered


def _same_qubits(executed: Any, circuit: MeasuredCircuit) -> bool:
    return _is_list(executed) and tuple(executed) == circuit.qubits


def _split_status(
    counts: MeasuredCounts, min_held_out: int
) -> tuple[bool, IneligibleReason | None]:
    roles = circuit_roles(counts)
    if roles is None:
        return False, "no_held_out_split"
    names = [c.name for c in counts.circuits]
    train = [name for name in names if roles[name] == "train"]
    if not train:
        return False, "no_held_out_split"
    held_out = [name for name in names if roles[name] in _HELD_OUT_ROLES]
    if not held_out:
        return False, "no_held_out_split"
    if len(held_out) < min_held_out:
        return False, "held_out_below_min"
    return True, None


def _is_valid_sha256_digest(value: Any) -> bool:
    hex_part = _hex_digest(value)
    return hex_part is not None and _HEX64.fullmatch(hex_part) is not None


def _check_saved_finite_number(val: Any, label: str, *, allow_none: bool = True) -> str | None:
    if val is None:
        return None if allow_none else f"saved row field {label!r} must be a finite number"
    if isinstance(val, bool) or not isinstance(val, int | float):
        return f"saved row field {label!r} must be a finite number, not {type(val).__name__}"
    try:
        finite = math.isfinite(val)
    except OverflowError:
        finite = False
    if not finite:
        return f"saved row field {label!r} must be a finite number"
    return None


def validate_saved_row_fields(
    row: Mapping[str, Any],
    *,
    strict_primary: bool = False,
    reject_contradictory_source: bool = False,
) -> str | None:
    """Validate every digest, list, marker, reason, and numeric field of a saved realism-table row.

    Returns an error description string on the first invalid field, or ``None`` when valid.
    Shared by ``scripts/build_realism_table.py`` and ``scripts/build_site.py`` so strict builders,
    direct summary/Markdown renderers, and the website CLI enforce the same field rules.
    """
    if not isinstance(row, Mapping):
        return f"saved row must be a JSON object, not {type(row).__name__}"
    for key in (
        "counts",
        "run_counts",
        "counts_sha256",
        "attempt_id",
        "device",
        "profile_id",
        "profile_fingerprint",
        "vendor",
        "technology",
        "route",
        "scheduled_role",
        "date",
        "run_at",
        "planned_at",
        "source",
        "device_type",
    ):
        val = row.get(key)
        if val is not None and not isinstance(val, str):
            return f"saved row field {key!r} must be a string, not {type(val).__name__}"
    raw_pfp = row.get("profile_fingerprint")
    if raw_pfp is not None and _fingerprint_hex(raw_pfp) is None:
        return f"saved row field 'profile_fingerprint' must be a 64-hex digest: {raw_pfp!r}"
    for ts_key in ("run_at", "planned_at"):
        ts_val = row.get(ts_key)
        if ts_val is not None and parse_utc_timestamp(ts_val) is None:
            return (
                f"saved row field {ts_key!r} must be a valid timezone-aware"
                f" ISO-8601 timestamp: {ts_val!r}"
            )
    if reject_contradictory_source and _contradictory_source_type(row):
        return (
            f"saved row has conflicting source {row.get('source')!r}"
            f" and device_type {row.get('device_type')!r}"
        )

    raw_reasons = row.get("ineligible_reasons")
    if raw_reasons is not None:
        valid_seq = (
            isinstance(raw_reasons, list)
            if strict_primary
            else isinstance(raw_reasons, list | tuple)
        )
        if not valid_seq or not all(isinstance(x, str) for x in raw_reasons):
            return "saved row field 'ineligible_reasons' must be a list of strings"
    single_reason = row.get("ineligible_reason")
    if single_reason is not None and not isinstance(single_reason, str):
        return (
            "saved row field 'ineligible_reason' must be a string,"
            f" not {type(single_reason).__name__}"
        )

    linked_raw = row.get("linked_attempt_ids")
    if linked_raw is not None and (
        not isinstance(linked_raw, list) or not all(is_unique_attempt_id(x) for x in linked_raw)
    ):
        return "saved row field 'linked_attempt_ids' must be a list of unique attempt IDs"

    reconciled_raw = row.get("reconciled_attempt_ids")
    if reconciled_raw is not None:
        if not isinstance(reconciled_raw, list) or not all(
            isinstance(x, str) and _UNIQUE_ATTEMPT_ID.fullmatch(x) for x in reconciled_raw
        ):
            return "saved row field 'reconciled_attempt_ids' must be a list of unique attempt IDs"
        if len(set(reconciled_raw)) != len(reconciled_raw):
            return "saved row field 'reconciled_attempt_ids' must not contain duplicate IDs"
        linked_set = set(linked_raw) if isinstance(linked_raw, list) else set()
        if any(uid not in linked_set for uid in reconciled_raw):
            return (
                "saved row field 'reconciled_attempt_ids' entries must also appear in"
                " 'linked_attempt_ids'"
            )

    for list_field in ("extra_counts_sha256", "linked_counts_sha256"):
        raw_list = row.get(list_field)
        if raw_list is not None:
            if not isinstance(raw_list, list):
                return f"saved row field {list_field!r} must be a list of SHA-256 digests"
            for item in raw_list:
                if not _is_valid_sha256_digest(item):
                    return (
                        f"saved row field {list_field!r} holds an invalid SHA-256 digest: {item!r}"
                    )

    cs = row.get("counts_sha256")
    if cs is not None and not _is_valid_sha256_digest(cs):
        return f"saved row field 'counts_sha256' is not a valid SHA-256 digest: {cs!r}"

    run_c = row.get("run_counts")
    cnt_c = row.get("counts")
    if strict_primary:
        for key, val in (("counts", cnt_c), ("run_counts", run_c)):
            if val is not None and not _is_valid_sha256_digest(val):
                return f"saved row field {key!r} is not a valid SHA-256 digest: {val!r}"
    else:
        for key, val in (("counts", cnt_c), ("run_counts", run_c)):
            if val is not None and (
                not val.strip().lower().startswith("sha256:") or len(val.strip()) <= 7
            ):
                return f"saved row field {key!r} is not a valid SHA-256 digest: {val!r}"
        if (
            run_c is not None
            and cnt_c is not None
            and cnt_c.strip().lower() != run_c.strip().lower()
            and not _is_valid_sha256_digest(cnt_c)
        ):
            return f"saved row field 'counts' is not a valid SHA-256 digest: {cnt_c!r}"

    for marker in (
        "status_unspecified",
        "scheduled_role_unspecified",
        "source_unspecified",
        "has_invalid_counts_claim",
        "ambiguous_claimants",
        "has_unresolved_id_only",
    ):
        val = row.get(marker)
        if val is not None and not isinstance(val, bool):
            return f"saved row field {marker!r} must be a boolean, not {type(val).__name__}"

    explicit_reasons: set[str] = set()
    if isinstance(raw_reasons, list | tuple):
        explicit_reasons.update(x for x in raw_reasons if x)
    if isinstance(single_reason, str) and single_reason:
        explicit_reasons.add(single_reason)
    is_acq = ("no_counts" not in explicit_reasons) and (run_c is not None or cnt_c is not None)
    if row.get("ambiguous_claimants") is True and (
        not is_acq or is_unique_attempt_id(row.get("attempt_id"))
    ):
        return "saved row field 'ambiguous_claimants' may be true only on an anonymous acquisition"
    if row.get("has_unresolved_id_only") is True and (
        is_acq or not is_unique_attempt_id(row.get("attempt_id"))
    ):
        return "saved row field 'has_unresolved_id_only' may be true only on a named no_counts stub"
    if row.get("status_unspecified") is True and (is_acq or row.get("completion") != "failed"):
        return "saved row field 'status_unspecified' may be true only on a failed no_counts stub"
    if row.get("scheduled_role_unspecified") is True and (
        is_acq or row.get("scheduled_role") != "unknown"
    ):
        return (
            "saved row field 'scheduled_role_unspecified' may be true only on an unknown-role"
            " no_counts stub"
        )
    if row.get("source_unspecified") is True and (
        is_acq or row.get("source") != "hardware" or row.get("device_type") != "qpu"
    ):
        return (
            "saved row field 'source_unspecified' may be true only on a default hardware"
            " no_counts stub"
        )

    for key in (
        "p_value",
        "dispersion",
        "tvd_profile",
        "tvd_fitted",
        "deviance",
        "dof",
        "shots",
        "impossible_shots",
        "unresolved_shots",
    ):
        if key in row:
            if (err := _check_saved_finite_number(row.get(key), key, allow_none=True)) is not None:
                return err

    from pydantic import ValidationError

    from .profile import ErrorFactor

    for axis in ("gates", "readout"):
        factor = row.get(axis)
        if factor is None:
            continue
        if not isinstance(factor, Mapping):
            return f"saved row field {axis!r} must be a JSON object, not {type(factor).__name__}"
        if "not_identified" in factor:
            reason = factor["not_identified"]
            if not isinstance(reason, str) or not reason.strip():
                return f"saved row field '{axis}.not_identified' must be a non-empty string"
            if set(factor) != {"not_identified"}:
                return (
                    f"saved row field {axis!r} must not mix 'not_identified' with estimate fields"
                )
            continue
        if "factor" in factor:
            if (
                err := _check_saved_finite_number(
                    factor.get("factor"), f"{axis}.factor", allow_none=False
                )
            ) is not None:
                return err
        for bound_key in ("low", "high"):
            if bound_key in factor:
                if (
                    err := _check_saved_finite_number(
                        factor.get(bound_key), f"{axis}.{bound_key}", allow_none=True
                    )
                ) is not None:
                    return err
        try:
            ErrorFactor.model_validate(factor)
        except (ValidationError, OverflowError):
            return f"saved row field {axis!r} is not a valid error factor"

    held = row.get("held_out")
    if held is not None:
        if not isinstance(held, Mapping):
            return f"saved row field 'held_out' must be a JSON object, not {type(held).__name__}"
        for key in (
            "circuits",
            "circuits_scored",
            "mean_tvd_profile",
            "mean_tvd_fitted",
            "mean_brier_profile",
            "mean_brier_fitted",
            "mean_log_loss_profile",
            "mean_log_loss_fitted",
            "log_gain",
            "quadratic_gain",
            "worst_ideal_error",
        ):
            if key in held:
                if (
                    err := _check_saved_finite_number(
                        held.get(key), f"held_out.{key}", allow_none=True
                    )
                ) is not None:
                    return err

    sim_with = row.get("simulated_with")
    if sim_with is not None:
        if not isinstance(sim_with, Mapping):
            return (
                "saved row field 'simulated_with' must be a JSON object,"
                f" not {type(sim_with).__name__}"
            )
        for axis in ("gates", "readout"):
            if (
                err := _check_saved_finite_number(
                    sim_with.get(axis), f"simulated_with.{axis}", allow_none=False
                )
            ) is not None:
                return err

    return None
