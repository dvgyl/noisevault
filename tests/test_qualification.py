"""Shared evidence-class and run-qualification rules."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from noisevault.counts import MeasuredCounts, load_counts, plan, program_hash, simulate
from noisevault.profile import Profile
from noisevault.qualification import (
    ClassBAttestation,
    classify_counts,
    finalize_qualification,
    more_restrictive,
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
    assert qual.factors_identified is None
    assert qual.ineligible_reasons == ("no_held_out_split", "fit_not_run")


def test_unknown_hardware_origin_fails_closed_to_class_c() -> None:
    counts = _hardware_counts(client="custom-runner 0.1", options={})
    origin, ev_class, reasons = classify_counts(counts)
    assert (origin, ev_class) == ("unknown", "C")
    assert "unknown_origin" in reasons and "class_c_origin" in reasons
    qual = qualify_run(counts)
    assert qual.device_type == "qpu"
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


IBM = "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2"


def test_ibm_sampler_v2_client_name_alone_proves_no_binding_or_layout() -> None:
    counts = _hardware_counts(use_suite=True, client=IBM, options={})
    qual = qualify_run(counts, factors_identified=True)
    assert qual.count_origin == "per_shot"
    assert qual.evidence_class == "A"
    assert qual.route == "ibm_open"
    assert qual.calibration_binding == "missing"
    assert qual.split_valid is True
    assert qual.suppress_inference is False
    assert qual.interval_eligible is False
    assert qual.ineligible_reasons == ("calibration_missing", "missing_executed_mapping")


@pytest.mark.parametrize(
    "evidence",
    [
        {"calibration_binding": "bound"},
        {"calibration_check": {"bound": True}},
        {"pre_capture_sha256": "abc", "post_capture_sha256": "abc"},
        {"execution_calibration_bound": True},
    ],
    ids=["binding", "check", "captures", "execution_bound"],
)
@pytest.mark.parametrize(
    "layout",
    [{"executed_mapping_verified": True}, "executed_qubits"],
    ids=["verified", "executed_qubits"],
)
def test_ibm_sampler_v2_with_explicit_binding_and_layout_evidence_qualifies(
    evidence: dict[str, Any], layout: dict[str, Any] | str
) -> None:
    base = _hardware_counts(use_suite=True, client=IBM)
    if layout == "executed_qubits":
        layout = {"executed_qubits": {c.name: list(c.qubits) for c in base.circuits}}
    assert isinstance(layout, dict)
    counts = _hardware_counts(use_suite=True, client=IBM, options=evidence | layout)
    qual = qualify_run(counts, factors_identified=True)
    assert qual.calibration_binding == "bound"
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True


@pytest.mark.parametrize(
    ("options", "binding"),
    [
        ({"execution_calibration_bound": True, "calibration_fallback": True}, "inconclusive"),
        ({"execution_calibration_bound": True, "marked": True}, "inconclusive"),
        ({"execution_calibration_bound": False}, "inconclusive"),
        ({"pre_capture_sha256": "abc"}, "inconclusive"),
        ({}, "missing"),
    ],
    ids=["fallback", "marked", "false", "pre_only", "nothing"],
)
def test_ibm_binding_without_complete_evidence_is_never_bound(
    options: dict[str, Any], binding: str
) -> None:
    counts = _hardware_counts(
        use_suite=True, client=IBM, options=options | {"executed_mapping_verified": True}
    )
    qual = qualify_run(counts, factors_identified=True)
    assert qual.calibration_binding == binding
    assert f"calibration_{binding}" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_ibm_executed_qubits_that_differ_from_the_plan_mark_the_mapping_missing() -> None:
    base = _hardware_counts(use_suite=True, client=IBM)
    executed = {c.name: [q + 1 for q in c.qubits] for c in base.circuits}
    counts = _hardware_counts(
        use_suite=True,
        client=IBM,
        options={"calibration_binding": "bound", "executed_qubits": executed},
    )
    assert "missing_executed_mapping" in qualify_run(counts).ineligible_reasons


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
    qual = qualify_run(counts, factors_identified=True)
    assert qual.evidence_class == "A"
    assert qual.route == "braket_program_set"
    assert qual.interval_eligible is True
    assert qual.suppress_inference is False


def test_class_b_passes_only_when_every_condition_holds() -> None:
    counts = _class_b_counts(use_suite=True, option_overrides={"route": "ionq_direct"})
    attestation = _valid_attestation()
    qual = qualify_run(counts, attestation=attestation, factors_identified=True)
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
        client=IBM,
        options={"calibration_check": {"recalibrated": True}, "executed_mapping_verified": True},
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
    qual = qualify_run(MeasuredCounts.model_validate(data), factors_identified=True)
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


def _with_options(counts: MeasuredCounts, options: dict[str, Any]) -> MeasuredCounts:
    data = counts.to_dict()
    data["execution"]["options"] = options
    return MeasuredCounts.model_validate(data)


def _braket_class_b(
    *, program_set: bool, mixed: bool = False, entry_overrides: dict[str, Any] | None = None
) -> MeasuredCounts:
    counts = _class_b_counts(
        use_suite=True,
        program_set=program_set,
        entry_overrides=entry_overrides,
    )
    if not mixed:
        return counts
    options = dict(counts.execution.options)
    entries = [dict(e) for e in options["entries"]]
    for entry in entries[::2]:
        entry.pop("probabilities")
        entry["count_origin"] = "per_shot"
    return _with_options(counts, options | {"entries": entries})


@pytest.mark.parametrize(
    ("program_set", "mixed"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["single_task", "program_set", "single_task_mixed", "program_set_mixed"],
)
def test_braket_hardware_with_reconstructed_probabilities_is_class_c(
    program_set: bool, mixed: bool
) -> None:
    counts = _braket_class_b(program_set=program_set, mixed=mixed)
    task_type = "program_set" if program_set else "single_task"
    attestation = _valid_attestation(task_type=task_type)
    assert classify_counts(counts, attestation=attestation)[1] == "B"
    qual = qualify_run(counts, attestation=attestation, factors_identified=True)
    assert qual.route.startswith("braket_")
    assert qual.evidence_class == "C"
    assert qual.count_origin == "probabilities_unattested"
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False
    assert qual.ineligible_reasons == ("class_b_unsupported_for_route", "class_c_origin")


def test_braket_class_b_refusal_keeps_malformed_data_reasons() -> None:
    counts = _braket_class_b(
        program_set=False, entry_overrides={"probabilities": {"0": 0.5, "1": 0.4}}
    )
    qual = qualify_run(counts, attestation=_valid_attestation(), factors_identified=True)
    assert qual.evidence_class == "C"
    assert {
        "probability_validation_failed",
        "class_b_unsupported_for_route",
        "class_c_origin",
    } <= set(qual.ineligible_reasons)


def test_braket_run_probabilities_block_is_class_c() -> None:
    base = _hardware_counts(use_suite=True)
    by_circuit = {c.name: {k: v / c.shots for k, v in c.counts.items()} for c in base.circuits}
    counts = _with_options(
        base,
        {
            "device": FORTE_ARN,
            "bill_confirmed": True,
            "result_schema": "braket.task_result.gate_model_task_result.1",
            "probabilities": {"by_circuit": by_circuit},
        },
    )
    qual = qualify_run(counts, attestation=_valid_attestation(), factors_identified=True)
    assert qual.evidence_class == "C"
    assert "class_b_unsupported_for_route" in qual.ineligible_reasons


def test_generic_class_b_run_path_still_validates_off_braket() -> None:
    base = _hardware_counts(use_suite=True)
    by_circuit = {c.name: {k: v / c.shots for k, v in c.counts.items()} for c in base.circuits}
    options = {
        "device": FORTE_ARN,
        "route": "ionq_direct",
        "bill_confirmed": True,
        "result_schema": "braket.task_result.gate_model_task_result.1",
        "calibration_binding": "bound",
        "probabilities": {"by_circuit": by_circuit},
    }
    counts = _with_options(base, options)
    qual = qualify_run(counts, attestation=_valid_attestation(), factors_identified=True)
    assert (qual.evidence_class, qual.interval_eligible) == ("B", True)

    first = base.circuits[0]
    wrong = dict(by_circuit) | {first.name: {"0" * first.width: 1.0}}
    bad = _with_options(base, options | {"probabilities": {"by_circuit": wrong}})
    qual = qualify_run(bad, attestation=_valid_attestation(), factors_identified=True)
    assert qual.evidence_class == "C"
    assert "probability_validation_failed" in qual.ineligible_reasons


def test_entry_probabilities_that_contradict_the_run_copy_fail_validation() -> None:
    counts = _class_b_counts(use_suite=True, option_overrides={"route": "ionq_direct"})
    options = dict(counts.execution.options)
    first = counts.circuits[0]
    by_circuit = {e["name"]: e["probabilities"] for e in options["entries"]}
    assert (
        classify_counts(
            _with_options(counts, options | {"probabilities": {"by_circuit": by_circuit}}),
            attestation=_valid_attestation(),
        )[1]
        == "B"
    )
    by_circuit[first.name] = {"0" * first.width: 1.0}
    contradicted = _with_options(counts, options | {"probabilities": {"by_circuit": by_circuit}})
    origin, ev_class, reasons = classify_counts(contradicted, attestation=_valid_attestation())
    assert (origin, ev_class) == ("probabilities_unattested", "C")
    assert "probability_validation_failed" in reasons


def _eligible_ibm(**kwargs: Any) -> MeasuredCounts:
    options = {"calibration_binding": "bound", "executed_mapping_verified": True}
    return _hardware_counts(use_suite=True, client=IBM, options=options | kwargs)


def test_partial_submission_of_19_of_20_planned_circuits_is_partial() -> None:
    full = _eligible_ibm()
    planned = [c.name for c in full.circuits]
    kept = full.select(planned[:-1])
    nineteen = _with_options(
        _hardware_counts(use_suite=True, client=IBM),
        dict(full.execution.options),
    ).model_copy(update={"circuits": [c.model_dump(mode="json") for c in kept.circuits]})
    assert len(nineteen.circuits) == len(planned) - 1
    assert qualify_run(nineteen, factors_identified=True).completion == "complete"

    for kwargs in (
        {"planned_circuits": planned},
        {"attempt": {"status": "collected", "planned_circuits": planned}},
    ):
        qual = qualify_run(nineteen, factors_identified=True, **kwargs)
        assert qual.completion == "partial", kwargs
        assert {"missing_planned_circuit", "incomplete_run"} <= set(qual.ineligible_reasons)
        assert qual.interval_eligible is False

    in_options = _with_options(
        nineteen, dict(nineteen.execution.options) | {"planned_circuits": planned}
    )
    assert qualify_run(in_options, factors_identified=True).completion == "partial"


def test_planned_circuits_flag_unexpected_duplicate_and_changed_programs() -> None:
    counts = _eligible_ibm()
    names = [c.name for c in counts.circuits]
    assert qualify_run(counts, factors_identified=True, planned_circuits=names).interval_eligible

    qual = qualify_run(counts, factors_identified=True, planned_circuits=names[1:])
    assert "unexpected_circuit" in qual.ineligible_reasons
    assert qual.completion == "partial"

    qual = qualify_run(counts, factors_identified=True, planned_circuits=[*names, names[0]])
    assert "duplicate_circuit" in qual.ineligible_reasons

    with_hashes = [{"name": c.name, "program_hash": program_hash(c)} for c in counts.circuits]
    assert (
        qualify_run(
            counts, factors_identified=True, planned_circuits=with_hashes
        ).ineligible_reasons
        == ()
    )
    changed = [dict(item) for item in with_hashes]
    changed[0]["program_hash"] = program_hash(counts.circuits[1])
    qual = qualify_run(counts, factors_identified=True, planned_circuits=changed)
    assert "unexpected_circuit" in qual.ineligible_reasons


@pytest.mark.parametrize(
    ("attempt", "completion", "reason"),
    [
        ({"status": "collected", "completion": "complete"}, "complete", None),
        ({"status": "partial", "completion": "partial"}, "partial", "incomplete_run"),
        ({"status": "collected", "completion": "partial"}, "partial", "incomplete_run"),
        ({"status": "failed"}, "failed", "incomplete_run"),
        ({"status": "collected", "failed_circuits": ["x"]}, "partial", "incomplete_run"),
        ({"status": "submitted"}, "complete", "unreconciled_attempt"),
        (
            {"status": "collected", "counts_sha256": "sha256:" + "0" * 64},
            "complete",
            "contradictory_attempt",
        ),
    ],
    ids=["complete", "partial", "mixed", "failed", "failed_circuits", "submitted", "other_sha"],
)
def test_the_most_restrictive_attempt_status_wins(
    attempt: dict[str, Any], completion: str, reason: str | None
) -> None:
    counts = _eligible_ibm()
    qual = qualify_run(counts, factors_identified=True, attempt=attempt)
    assert qual.completion == completion
    if reason is None:
        assert qual.interval_eligible is True
    else:
        assert reason in qual.ineligible_reasons
        assert qual.interval_eligible is False


def test_attempt_that_names_these_counts_reconciles() -> None:
    counts = _eligible_ibm()
    attempt = {"status": "collected", "counts_sha256": counts.sha256}
    assert qualify_run(counts, factors_identified=True, attempt=attempt).interval_eligible


@pytest.mark.parametrize(
    ("shots", "options", "short"),
    [
        (400, {"default_shots": 1250}, True),
        (1187, {"default_shots": 1250}, True),
        (1188, {"default_shots": 1250}, False),
        (189, {"shots": 200}, True),
        (190, {"shots": 200}, False),
        (190, {"requested_shots": 200, "shots": 190}, False),
        (190, {"requested_shots": 190, "default_shots": 201}, True),
    ],
    ids=["400_of_1250", "1187_of_1250", "1188_of_1250", "189_of_200", "190_of_200", "both", "any"],
)
def test_shot_compliance_is_exact_over_every_recorded_request(
    shots: int, options: dict[str, Any], short: bool
) -> None:
    counts = _hardware_counts(use_suite=True, client=IBM, shots=shots, options=options)
    assert ("shot_shortfall" in qualify_run(counts).ineligible_reasons) is short


def test_shot_compliance_reads_per_circuit_requests() -> None:
    base = _hardware_counts(use_suite=True, client=IBM, shots=190)
    first = base.circuits[0].name
    counts = _with_options(base, {"requested_shots": {first: 201}})
    assert "shot_shortfall" in qualify_run(counts).ineligible_reasons
    counts = _with_options(base, {"requested_shots": {first: 200}})
    assert "shot_shortfall" not in qualify_run(counts).ineligible_reasons


def test_entry_shot_compliance_uses_the_exact_integer_threshold() -> None:
    base = _hardware_counts(use_suite=True, client=IBM, shots=95)
    entries = [
        {"name": c.name, "count_origin": "per_shot", "requested_shots": 100, "acquired_shots": 95}
        for c in base.circuits
    ]
    assert (
        "shot_shortfall"
        not in qualify_run(_with_options(base, {"entries": entries})).ineligible_reasons
    )
    entries[0]["requested_shots"] = 101
    assert (
        "shot_shortfall"
        in qualify_run(_with_options(base, {"entries": entries})).ineligible_reasons
    )


def test_an_analytical_subset_skips_the_parent_quota_and_never_qualifies_on_hardware() -> None:
    parent = _eligible_ibm(default_shots=200)
    assert qualify_run(parent, factors_identified=True).interval_eligible
    for child in (*parent.split(0.5, seed=1), parent.select([parent.circuits[0].name])):
        qual = qualify_run(child, factors_identified=True)
        assert "shot_shortfall" not in qual.ineligible_reasons
        assert "analytical_subset" in qual.ineligible_reasons
        assert qual.interval_eligible is False

    simulated = simulate(_toy_profile(), suite(_toy_profile()), shots=200, seed=3, run_at=RUN_AT)
    first, _ = simulated.split(0.5, seed=1)
    qual = qualify_run(first, factors_identified=True)
    assert "analytical_subset" not in qual.ineligible_reasons
    assert qual.interval_eligible is True


def test_no_fit_marks_fit_not_run_and_keeps_inference_rules() -> None:
    counts = _eligible_ibm()
    qual = qualify_run(counts)
    assert qual.factors_identified is None
    assert qual.ineligible_reasons == ("fit_not_run",)
    assert qual.split_valid is True
    assert qual.interval_eligible is False
    assert qual.suppress_inference is False
    assert qual.to_dict()["factors_identified"] is None


def test_finalize_qualification_after_the_fit_and_held_out_scores() -> None:
    qual = qualify_run(_eligible_ibm())
    final = finalize_qualification(qual, factors_identified=True, held_out_scored=2)
    assert final.ineligible_reasons == ()
    assert final.factors_identified is True
    assert final.interval_eligible is True

    cases = [
        ({"factors_identified": False, "held_out_scored": 2}, "factor_not_identified"),
        ({"factors_identified": True, "held_out_scored": 0}, "held_out_not_scored"),
        ({"factors_identified": True, "held_out_scored": 1}, "held_out_below_min"),
        (
            {"factors_identified": True, "held_out_scored": 2, "held_out_overlap": True},
            "held_out_overlap",
        ),
    ]
    for kwargs, reason in cases:
        final = finalize_qualification(qual, **kwargs)
        assert reason in final.ineligible_reasons, kwargs
        assert "fit_not_run" not in final.ineligible_reasons
        assert final.interval_eligible is False

    plain = qualify_run(_hardware_counts(client=IBM, options={"calibration_binding": "bound"}))
    final = finalize_qualification(plain, factors_identified=True, held_out_scored=0)
    assert "held_out_not_scored" not in final.ineligible_reasons
    assert "no_held_out_split" in final.ineligible_reasons


def test_finalize_never_upgrades_a_restricted_qualification() -> None:
    qual = qualify_run(_eligible_ibm(), factors_identified=False)
    final = finalize_qualification(qual, factors_identified=True, held_out_scored=3)
    assert final.factors_identified is False
    assert "factor_not_identified" in final.ineligible_reasons
    assert final.interval_eligible is False

    blocked = replace(
        qualify_run(_eligible_ibm(), factors_identified=True), interval_eligible=False
    )
    final = finalize_qualification(blocked, factors_identified=True, held_out_scored=3)
    assert final.interval_eligible is False


def test_more_restrictive_never_lets_a_supplied_qualification_upgrade() -> None:
    derived = qualify_run(_hardware_counts(client="custom 0.1", options={}))
    assert derived.evidence_class == "C"
    supplied = replace(
        qualify_run(_eligible_ibm(), factors_identified=True), route="supplied_route"
    )
    assert supplied.interval_eligible is True
    merged = more_restrictive(derived, supplied)
    assert merged.evidence_class == "C"
    assert merged.count_origin == derived.count_origin
    assert merged.interval_eligible is False
    assert merged.suppress_inference is True
    assert set(derived.ineligible_reasons) <= set(merged.ineligible_reasons)
    assert merged.route == derived.route
    assert more_restrictive(derived, None) is derived

    good = qualify_run(_eligible_ibm(), factors_identified=True)
    worse = replace(
        good,
        evidence_class="C",
        count_origin="unknown",
        calibration_binding="transition",
        completion="failed",
        split_valid=False,
        ineligible_reasons=("unknown_origin",),
        factors_identified=None,
    )
    merged = more_restrictive(good, worse)
    assert (merged.evidence_class, merged.count_origin) == ("C", "unknown")
    assert merged.calibration_binding == "transition"
    assert merged.completion == "failed"
    assert merged.split_valid is False
    assert merged.interval_eligible is False
    assert merged.ineligible_reasons == ("unknown_origin",)
    assert merged.factors_identified is None

    simulated = replace(good, device_type="simulator")
    assert more_restrictive(simulated, good).device_type == "qpu"
