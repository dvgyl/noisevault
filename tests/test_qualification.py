"""Shared evidence-class and run-qualification rules."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from noisevault.counts import MeasuredCounts, load_counts, plan, simulate
from noisevault.profile import Profile
from noisevault.qualification import (
    ClassBAttestation,
    classify_counts,
    qualify_attempt,
    qualify_run,
    validate_class_b_probabilities,
)
from noisevault.suite import role, suite

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "kingston-simulated.counts.json"
RUN_AT = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
FORTE_ARN = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"
SIM_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"


def _toy_profile() -> Profile:
    return Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1)],
    )


def _hardware_counts(
    *,
    use_suite: bool = False,
    client: str = "amazon-braket-sdk 1.100.0",
    options: dict[str, Any] | None = None,
    shots: int = 200,
    keep_held_out: int | None = None,
) -> MeasuredCounts:
    profile = _toy_profile()
    circuits = list(suite(profile) if use_suite else plan(profile))
    if use_suite:
        train = [c for c in circuits if role(c.name) == "train"]
        held = [c for c in circuits if role(c.name) in ("test_near", "test_far")]
        if keep_held_out is not None:
            held = held[:keep_held_out]
        circuits = train + held
    sim = simulate(profile, circuits, shots=shots, seed=3, run_at=RUN_AT)
    data = sim.to_dict()
    data["source"] = "hardware"
    data["execution"]["client"] = client
    data["execution"]["options"] = {} if options is None else options
    return MeasuredCounts.model_validate(data)


def _valid_attestation(**overrides: Any) -> ClassBAttestation:
    base: dict[str, Any] = {
        "device_arn": FORTE_ARN,
        "result_schema": "braket.task_result.gate_model_task_result.1",
        "mitigation_off": True,
        "task_type": "single_task",
        "source_ref": "aws-support-case-2026-12-10",
    }
    return ClassBAttestation(**(base | overrides))


def _class_b_counts(
    *,
    program_set: bool = False,
    entry_overrides: dict[str, Any] | None = None,
    option_overrides: dict[str, Any] | None = None,
    use_suite: bool = False,
) -> MeasuredCounts:
    base = _hardware_counts(use_suite=use_suite, shots=200)
    entries = []
    for c in base.circuits:
        entry: dict[str, Any] = {
            "name": c.name,
            "count_origin": "probabilities",
            "probabilities": {k: v / c.shots for k, v in c.counts.items()},
            "requested_shots": c.shots,
            "acquired_shots": c.shots,
            "executed_qubits": list(c.qubits),
            "result_schema": "braket.task_result.gate_model_task_result.1",
            "mitigation": "off",
        }
        if entry_overrides:
            entry.update(entry_overrides)
        entries.append(entry)
    options: dict[str, Any] = {
        "device": FORTE_ARN,
        "program_set": program_set,
        "bill_confirmed": True,
        "mitigation": "off",
        "pre_capture_sha256": "aaa",
        "post_capture_sha256": "aaa",
        "entries": entries,
    }
    if option_overrides:
        options.update(option_overrides)
    data = base.to_dict()
    data["execution"]["options"] = options
    return MeasuredCounts.model_validate(data)


@pytest.mark.parametrize(
    ("probs", "shots", "expected"),
    [
        ({"0": 0.75, "1": 0.25}, 100, True),
        ({"0": 1 / 3, "1": 2 / 3}, 3, True),
        ({"0": 0.75 + 1e-12, "1": 0.25 - 1e-12}, 100, True),
        ({"0": 0.755, "1": 0.245}, 100, False),
        ({"0": math.nan, "1": 1.0}, 10, False),
        ({"0": math.inf, "1": 0.0}, 10, False),
        ({"0": -0.1, "1": 1.1}, 10, False),
        ({"0": 1.2}, 10, False),
        ({"0": 0.5, "1": 0.4}, 10, False),
        ({}, 10, False),
        ({"0": 1.0}, 0, False),
        ({"0": 1.0}, -5, False),
        ({"0": 1.0}, True, False),
        ({"0": True}, 1, False),
    ],
)
def test_validate_class_b_probabilities_checks_finite_range_integrality_and_sum(
    probs: dict[str, Any], shots: Any, expected: bool
) -> None:
    assert validate_class_b_probabilities(probs, shots) is expected


def test_simulator_example_runs_normally_and_never_suppresses_inference() -> None:
    counts = load_counts(EXAMPLE)
    qual = qualify_run(counts)
    assert qual.device_type == "simulator"
    assert qual.count_origin == "per_shot"
    assert qual.evidence_class == "A"
    assert qual.route == "local_simulator"
    assert qual.calibration_binding == "bound"
    assert qual.completion == "complete"
    assert qual.split_valid is False
    assert qual.suppress_inference is False
    assert qual.ineligible_reasons == ("no_held_out_split",)


def test_unknown_hardware_origin_fails_closed_to_class_c() -> None:
    counts = _hardware_counts(client="custom-runner 0.1", options={})
    origin, ev_class, reasons = classify_counts(counts)
    assert (origin, ev_class) == ("unknown", "C")
    assert "unknown_origin" in reasons and "class_c_origin" in reasons
    qual = qualify_run(counts)
    assert qual.device_type == "qpu"
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


def test_ibm_sampler_v2_hardware_run_classifies_as_class_a() -> None:
    counts = _hardware_counts(
        use_suite=True,
        client="qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2",
        options={},
    )
    qual = qualify_run(counts)
    assert qual.count_origin == "per_shot"
    assert qual.evidence_class == "A"
    assert qual.route == "ibm_open"
    assert qual.calibration_binding == "bound"
    assert qual.split_valid is True
    assert qual.suppress_inference is False
    assert qual.interval_eligible is True
    assert qual.ineligible_reasons == ()


def test_program_set_without_entry_provenance_is_class_c() -> None:
    counts = _hardware_counts(
        use_suite=True,
        options={"device": FORTE_ARN, "program_set": True, "count_origin": "per_shot"},
    )
    origin, ev_class, reasons = classify_counts(counts)
    assert (origin, ev_class) == ("unknown", "C")
    assert "missing_entry_provenance" in reasons and "class_c_origin" in reasons
    assert qualify_run(counts).suppress_inference is True


def test_program_set_with_per_entry_sdk_flags_qualifies_as_class_a() -> None:
    base = _hardware_counts(use_suite=True, shots=200)
    entries = [
        {
            "name": c.name,
            "measurements_from_device": True,
            "requested_shots": c.shots,
            "acquired_shots": c.shots,
            "executed_qubits": list(c.qubits),
        }
        for c in base.circuits
    ]
    data = base.to_dict()
    data["execution"]["options"] = {
        "device": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "program_set": True,
        "pre_capture_sha256": "abc",
        "post_capture_sha256": "abc",
        "entries": entries,
    }
    counts = MeasuredCounts.model_validate(data)
    qual = qualify_run(counts)
    assert qual.evidence_class == "A"
    assert qual.route == "braket_program_set"
    assert qual.interval_eligible is True
    assert qual.suppress_inference is False


def test_class_b_passes_only_when_every_condition_holds() -> None:
    counts = _class_b_counts(use_suite=True)
    attestation = _valid_attestation()
    qual = qualify_run(counts, attestation=attestation)
    assert qual.count_origin == "probabilities_attested"
    assert qual.evidence_class == "B"
    assert qual.interval_eligible is True
    assert qual.suppress_inference is False
    assert qual.ineligible_reasons == ()


@pytest.mark.parametrize(
    ("name", "attestation", "entry_over", "opt_over", "expected_reason"),
    [
        ("no_attestation", None, None, None, "unattested_probabilities"),
        (
            "mitigation_att_false",
            _valid_attestation(mitigation_off=False),
            None,
            None,
            "unattested_probabilities",
        ),
        ("debiasing_on", _valid_attestation(), None, {"debiasing": True}, "mitigation_enabled"),
        ("sharpening_on", _valid_attestation(), {"sharpening": True}, None, "mitigation_enabled"),
        (
            "mitigation_on",
            _valid_attestation(),
            None,
            {"mitigation": "debias"},
            "mitigation_enabled",
        ),
        (
            "bill_unconfirmed",
            _valid_attestation(),
            None,
            {"bill_confirmed": False},
            "unattested_probabilities",
        ),
        (
            "bill_missing",
            _valid_attestation(),
            None,
            {"bill_confirmed": None},
            "unattested_probabilities",
        ),
        (
            "simulator_arn",
            _valid_attestation(device_arn=SIM_ARN),
            None,
            {"device": SIM_ARN},
            "unattested_probabilities",
        ),
        (
            "arn_mismatch",
            _valid_attestation(device_arn="arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"),
            None,
            None,
            "unattested_probabilities",
        ),
        (
            "task_type_mismatch",
            _valid_attestation(task_type="program_set"),
            None,
            None,
            "unattested_probabilities",
        ),
        (
            "schema_mismatch",
            _valid_attestation(result_schema="other.schema"),
            None,
            None,
            "unattested_probabilities",
        ),
        (
            "raw_task_id_in_ref",
            _valid_attestation(source_ref="arn:aws:braket:us-east-1:123456789012:quantum-task/abc"),
            None,
            None,
            "unattested_probabilities",
        ),
        (
            "bad_probability_sum",
            _valid_attestation(),
            {"probabilities": {"0": 0.5, "1": 0.4}},
            None,
            "probability_validation_failed",
        ),
        (
            "non_integer_probability",
            _valid_attestation(),
            {"probabilities": {"0": 0.501234, "1": 0.498766}},
            None,
            "probability_validation_failed",
        ),
    ],
)
def test_class_b_rejections_fail_closed_to_class_c(
    name: str,
    attestation: ClassBAttestation | None,
    entry_over: dict[str, Any] | None,
    opt_over: dict[str, Any] | None,
    expected_reason: str,
) -> None:
    counts = _class_b_counts(entry_overrides=entry_over, option_overrides=opt_over)
    origin, ev_class, reasons = classify_counts(counts, attestation=attestation)
    assert ev_class == "C", name
    assert expected_reason in reasons, (name, reasons)
    assert "class_c_origin" in reasons
    assert origin == "probabilities_unattested"


def test_independent_dimensions_do_not_conflate_evidence_class_with_binding_or_split() -> None:
    counts = _hardware_counts(
        use_suite=True,
        keep_held_out=1,
        client="qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2",
        options={"calibration_check": {"recalibrated": True}},
    )
    qual = qualify_run(counts, min_held_out=2, factors_identified=False)
    assert qual.evidence_class == "A"
    assert qual.suppress_inference is False
    assert qual.calibration_binding == "transition"
    assert qual.split_valid is False
    assert qual.interval_eligible is False
    assert set(qual.ineligible_reasons) == {
        "calibration_transition",
        "held_out_below_min",
        "factor_not_identified",
    }


def test_shot_shortfall_and_mapping_mismatch_mark_run_ineligible() -> None:
    base = _hardware_counts(use_suite=True, shots=100)
    entries = [
        {
            "name": c.name,
            "count_origin": "per_shot",
            "requested_shots": 200,
            "acquired_shots": 100,
            "executed_qubits": list(reversed(c.qubits)) if len(c.qubits) > 1 else list(c.qubits),
        }
        for c in base.circuits
    ]
    data = base.to_dict()
    data["execution"]["options"] = {
        "device": FORTE_ARN,
        "pre_capture_sha256": "x",
        "post_capture_sha256": "x",
        "entries": entries,
    }
    qual = qualify_run(MeasuredCounts.model_validate(data))
    assert qual.evidence_class == "A"
    assert qual.interval_eligible is False
    assert "shot_shortfall" in qual.ineligible_reasons
    assert "missing_executed_mapping" in qual.ineligible_reasons


def test_qualify_attempt_strips_free_text_and_never_leaks_task_ids() -> None:
    attempt = {
        "route": "braket_single_task",
        "status": "failed",
        "calibration_binding": "missing",
        "ineligible_reasons": [
            "incomplete_run",
            "arn:aws:braket:us-west-1:111122223333:quantum-task/secret-id",
            "arbitrary error message",
        ],
    }
    qual = qualify_attempt(attempt)
    assert qual.evidence_class == "C"
    assert qual.device_type == "qpu"
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False
    assert qual.completion == "failed"
    assert qual.calibration_binding == "missing"
    assert "no_counts" in qual.ineligible_reasons
    assert "incomplete_run" in qual.ineligible_reasons
    serialized = str(qual.to_dict())
    assert "secret-id" not in serialized and "arbitrary" not in serialized


def test_entries_keyed_by_circuit_match_by_name_even_out_of_order() -> None:
    base = _hardware_counts(use_suite=True, shots=200)
    entries = [
        {
            "circuit": c.name,
            "count_origin": "per_shot",
            "requested_shots": c.shots,
            "acquired_shots": c.shots,
            "executed_qubits": list(c.qubits),
        }
        for c in reversed(base.circuits)
    ]
    data = base.to_dict()
    data["execution"]["options"] = {
        "device": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "program_set": True,
        "pre_capture_sha256": "abc",
        "post_capture_sha256": "abc",
        "entries": entries,
    }
    qual = qualify_run(MeasuredCounts.model_validate(data))
    assert qual.evidence_class == "A"
    assert qual.interval_eligible is True
    assert qual.ineligible_reasons == ()


def test_braket_hardware_entries_missing_executed_qubits_key_fail_closed() -> None:
    base = _hardware_counts(use_suite=True, shots=200)
    entries = [
        {
            "circuit": c.name,
            "count_origin": "per_shot",
            "requested_shots": c.shots,
            "acquired_shots": c.shots,
        }
        for c in base.circuits
    ]
    data = base.to_dict()
    data["execution"]["options"] = {
        "device": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "program_set": True,
        "pre_capture_sha256": "abc",
        "post_capture_sha256": "abc",
        "entries": entries,
    }
    qual = qualify_run(MeasuredCounts.model_validate(data))
    assert qual.evidence_class == "A"
    assert qual.interval_eligible is False
    assert "missing_executed_mapping" in qual.ineligible_reasons
