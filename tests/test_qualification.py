"""Shared evidence-class and run-qualification rules."""

from __future__ import annotations

import functools
import itertools
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from noisevault.compare import compare
from noisevault.counts import MeasuredCounts, load_counts, plan, program_hash, simulate
from noisevault.profile import Profile
from noisevault.qualification import (
    HISTORICAL_EARLY_IBM_COUNTS,
    ClassBAttestation,
    attempt_contradicts,
    classify_counts,
    finalize_qualification,
    more_restrictive,
    publication_permitted,
    qualify_attempt,
    qualify_run,
    reconcile_publication,
    run_groups,
    series_conflict,
    validate_class_b_probabilities,
)
from noisevault.suite import role, suite

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "kingston-simulated.counts.json"
RUN_AT = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
FORTE_ARN = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"
SIM_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
# A device and a client outside Amazon Braket: the only route on which Class B can qualify.
DIRECT_ARN = "arn:ionq:us-east-1::device/qpu/ionq/forte-1"
DIRECT_CLIENT = "ionq-direct 1.0"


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
    client: str = "amazon-braket-sdk 1.100.0",
) -> MeasuredCounts:
    base = _hardware_counts(use_suite=use_suite, shots=200, client=client)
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
    assert qual.ineligible_reasons == (
        "calibration_missing",
        "unreconciled_attempt",
        "missing_executed_mapping",
    )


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
    options = evidence | layout | {"default_shots": 200}
    counts = _hardware_counts(use_suite=True, client=IBM, options=options)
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
        "mitigation": "off",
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
    counts = _class_b_counts(
        use_suite=True,
        option_overrides={"route": "ionq_direct", "device": DIRECT_ARN},
        client=DIRECT_CLIENT,
    )
    attestation = _valid_attestation(device_arn=DIRECT_ARN)
    qual = qualify_run(counts, attestation=attestation, factors_identified=True)
    assert qual.count_origin == "probabilities_attested"
    assert qual.evidence_class == "B"
    assert qual.interval_eligible is True
    assert qual.suppress_inference is False
    assert qual.ineligible_reasons == ()


@pytest.mark.parametrize(
    "value",
    ["false", "true", "off", 1, {"x": 1}, {"off": False}, [True], None, False],
    ids=repr,
)
def test_an_attestation_gives_class_b_only_when_mitigation_off_is_exactly_true(value: Any) -> None:
    counts = _class_b_counts(
        use_suite=True,
        option_overrides={"route": "ionq_direct", "device": DIRECT_ARN},
        client=DIRECT_CLIENT,
    )
    attestation = _valid_attestation(device_arn=DIRECT_ARN, mitigation_off=value)
    qual = qualify_run(counts, attestation=attestation, factors_identified=True)
    assert qual.count_origin == "probabilities_unattested"
    assert qual.evidence_class == "C"
    assert {"unattested_probabilities", "class_c_origin"} <= set(qual.ineligible_reasons)
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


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
        options={
            "calibration_check": {"recalibrated": True},
            "executed_mapping_verified": True,
            "default_shots": 200,
        },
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
        "mitigation": "off",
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
        "mitigation": "off",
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
        "mitigation": "off",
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
    base = _hardware_counts(use_suite=True, client=DIRECT_CLIENT)
    by_circuit = {c.name: {k: v / c.shots for k, v in c.counts.items()} for c in base.circuits}
    attestation = _valid_attestation(device_arn=DIRECT_ARN)
    options = {
        "device": DIRECT_ARN,
        "route": "ionq_direct",
        "bill_confirmed": True,
        "result_schema": "braket.task_result.gate_model_task_result.1",
        "calibration_binding": "bound",
        "probabilities": {"by_circuit": by_circuit},
        "requested_shots": 200,
        "executed_qubits": {c.name: list(c.qubits) for c in base.circuits},
    }
    counts = _with_options(base, options)
    qual = qualify_run(counts, attestation=attestation, factors_identified=True)
    assert (qual.evidence_class, qual.interval_eligible) == ("B", True)

    # The attestation proves mitigation off only when no recorded state contradicts it.
    for state in ("unknown", "on", {"level": 2}):
        contrary = _with_options(base, options | {"mitigation": state})
        qual = qualify_run(contrary, attestation=attestation, factors_identified=True)
        assert (qual.evidence_class, qual.interval_eligible) == ("C", False), state
    denied = replace(attestation, mitigation_off=False)
    for refused in (denied, None):
        qual = qualify_run(counts, attestation=refused, factors_identified=True)
        assert (qual.evidence_class, qual.interval_eligible) == ("C", False)
        assert "missing_entry_provenance" in qual.ineligible_reasons

    first = base.circuits[0]
    wrong = dict(by_circuit) | {first.name: {"0" * first.width: 1.0}}
    bad = _with_options(base, options | {"probabilities": {"by_circuit": wrong}})
    qual = qualify_run(bad, attestation=attestation, factors_identified=True)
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
    options = {
        "calibration_binding": "bound",
        "executed_mapping_verified": True,
        "default_shots": 200,
    }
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
        ({"status": "submitted"}, "partial", "incomplete_run"),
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
        (190, {"requested_shots": 190, "default_shots": 201}, False),
        (190, {"default_shots": 201}, True),
    ],
    ids=[
        "400_of_1250",
        "1187_of_1250",
        "1188_of_1250",
        "189_of_200",
        "190_of_200",
        "both",
        "requested_shots_first",
        "default_only",
    ],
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


def _ibm_with(options: dict[str, Any], *, shots: int = 200) -> MeasuredCounts:
    evidence = {"calibration_binding": "bound", "executed_mapping_verified": True}
    return _hardware_counts(use_suite=True, client=IBM, shots=shots, options=evidence | options)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"default_shots": None},
        {"default_shots": 0},
        {"default_shots": -200},
        {"default_shots": 200.0},
        {"default_shots": "200"},
        {"default_shots": True},
        {"requested_shots": {"not_a_suite_circuit": 200}},
    ],
    ids=["missing", "null", "zero", "negative", "float", "string", "bool", "unrelated_map"],
)
def test_hardware_without_a_usable_positive_integer_request_is_unreconciled(
    options: dict[str, Any],
) -> None:
    qual = qualify_run(_ibm_with(options), factors_identified=True)
    assert "unreconciled_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_a_request_for_some_circuits_only_leaves_the_others_unreconciled() -> None:
    base = _ibm_with({"default_shots": 200})
    first = base.circuits[0].name
    qual = qualify_run(_ibm_with({"requested_shots": {first: 200}}), factors_identified=True)
    assert "unreconciled_attempt" in qual.ineligible_reasons


def test_unexplained_extra_shots_are_unreconciled_unless_a_note_explains_them() -> None:
    qual = qualify_run(_ibm_with({"default_shots": 200}, shots=400), factors_identified=True)
    assert "unreconciled_attempt" in qual.ineligible_reasons
    assert "shot_shortfall" not in qual.ineligible_reasons
    assert qual.interval_eligible is False

    note = {"default_shots": 200, "shot_reconciliation": "provider ran a second batch"}
    qual = qualify_run(_ibm_with(note, shots=400), factors_identified=True)
    assert qual.ineligible_reasons == ()


def test_a_valid_per_circuit_override_replaces_the_default_request() -> None:
    names = [c.name for c in _ibm_with({}).circuits]
    override = {"default_shots": 1250, "requested_shots": dict.fromkeys(names, 400)}
    qual = qualify_run(_ibm_with(override, shots=400), factors_identified=True)
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True

    qual = qualify_run(_ibm_with({"default_shots": 1250}, shots=400), factors_identified=True)
    assert "shot_shortfall" in qual.ineligible_reasons


def test_an_entry_request_has_precedence_over_the_run_request() -> None:
    base = _ibm_with({"default_shots": 200})
    entries = [{"name": c.name, "requested_shots": 200} for c in base.circuits]
    options = dict(base.execution.options) | {"default_shots": 1250, "entries": entries}
    qual = qualify_run(_with_options(base, options), factors_identified=True)
    assert "shot_shortfall" not in qual.ineligible_reasons
    assert "unreconciled_attempt" not in qual.ineligible_reasons


def _garnet_program_set(
    options: dict[str, Any] | None = None,
    entry: dict[str, Any] | None = None,
) -> MeasuredCounts:
    base = _hardware_counts(use_suite=True, shots=200)
    entries = [
        {
            "name": c.name,
            "count_origin": "per_shot",
            "flags": {"measurements_from_device": True},
            "executed_qubits": list(c.qubits),
            "mitigation": "off",
        }
        | (entry or {})
        for c in base.circuits
    ]
    data = base.to_dict()
    data["execution"]["options"] = {
        "device": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "program_set": True,
        "mitigation": "off",
        "pre_capture_sha256": "abc",
        "post_capture_sha256": "abc",
        "entries": entries,
    } | (options or {})
    return MeasuredCounts.model_validate(data)


def test_the_provider_total_counts_when_it_is_below_the_histogram_total() -> None:
    control = qualify_run(
        _garnet_program_set({"shots": 200, "acquired_shots": 200}), factors_identified=True
    )
    assert control.ineligible_reasons == ()
    assert control.interval_eligible is True

    qual = qualify_run(
        _garnet_program_set({"shots": 200, "acquired_shots": 100}), factors_identified=True
    )
    assert "shot_shortfall" in qual.ineligible_reasons
    assert qual.interval_eligible is False


@pytest.mark.parametrize("acquired", [None, -1, 200.0, "200"], ids=["null", "neg", "float", "str"])
def test_a_malformed_provider_total_is_unreconciled(acquired: Any) -> None:
    qual = qualify_run(
        _garnet_program_set({"shots": 200, "acquired_shots": acquired}), factors_identified=True
    )
    assert "unreconciled_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_a_provider_total_above_the_request_is_unreconciled() -> None:
    qual = qualify_run(
        _garnet_program_set({"shots": 200}, entry={"acquired_shots": 250}),
        factors_identified=True,
    )
    assert "unreconciled_attempt" in qual.ineligible_reasons


@pytest.mark.parametrize(
    ("signals", "binding"),
    [
        ({"marked": True}, "inconclusive"),
        ({"calibration_fallback": True}, "inconclusive"),
        ({"marked": True, "calibration_fallback": True}, "inconclusive"),
        ({"calibration_check": {"changed": True}}, "transition"),
        ({"calibration_check": {"recalibrated": True}}, "transition"),
        ({"calibration_check": {"status": "transition"}}, "transition"),
        ({"pre_capture_sha256": "abc", "post_capture_sha256": "def"}, "transition"),
        ({"pre_capture_sha256": "abc"}, "inconclusive"),
        ({"pre_capture_sha256": ""}, "missing"),
        ({"execution_calibration_bound": False}, "inconclusive"),
    ],
    ids=[
        "marked",
        "fallback",
        "marked_fallback",
        "changed",
        "recalibrated",
        "status_transition",
        "captures_differ",
        "pre_only",
        "pre_empty",
        "execution_unbound",
    ],
)
def test_explicit_bound_never_hides_a_contradicting_calibration_signal(
    signals: dict[str, Any], binding: str
) -> None:
    qual = qualify_run(_ibm_with({"default_shots": 200} | signals), factors_identified=True)
    assert qual.calibration_binding == binding
    assert f"calibration_{binding}" in qual.ineligible_reasons
    assert qual.interval_eligible is False


@pytest.mark.parametrize(
    "signals",
    [
        {"unconfirmed": ["readout"]},
        {"failed": ["readout"]},
        {"entries": [{"status": "cancelled"}]},
        {"entries": [{"status": "failed"}]},
        {"entries": [{"status": "partial"}]},
    ],
    ids=["unconfirmed", "failed", "cancelled_entry", "failed_entry", "partial_entry"],
)
def test_explicit_complete_never_hides_a_contradicting_completion_signal(
    signals: dict[str, Any],
) -> None:
    base = _ibm_with({"default_shots": 200, "completion": "complete"})
    options = dict(base.execution.options) | signals
    if "entries" in signals:
        status = signals["entries"][0]["status"]
        options["entries"] = [{"name": c.name} for c in base.circuits]
        options["entries"][0]["status"] = status
    qual = qualify_run(_with_options(base, options), factors_identified=True)
    assert qual.completion == "partial"
    assert "incomplete_run" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_an_unknown_hardware_route_needs_verified_executed_qubits() -> None:
    evidence = {
        "count_origin": "per_shot",
        "calibration_binding": "bound",
        "default_shots": 200,
        "mitigation": "off",
    }
    base = _hardware_counts(use_suite=True, client="custom-runner 0.1", options=evidence)
    qual = qualify_run(base, factors_identified=True)
    assert qual.route == "unknown"
    assert "missing_executed_mapping" in qual.ineligible_reasons
    assert qual.interval_eligible is False

    verified = _with_options(base, evidence | {"executed_mapping_verified": True})
    assert "missing_executed_mapping" in qualify_run(verified).ineligible_reasons

    executed = {c.name: list(c.qubits) for c in base.circuits}
    mapped = _with_options(base, evidence | {"executed_qubits": executed})
    qual = qualify_run(mapped, factors_identified=True)
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True


@pytest.mark.parametrize(
    ("attempt", "reason", "binding"),
    [
        ({"mapping_mismatches": ["readout"]}, "missing_executed_mapping", "bound"),
        ({"mapping_mismatch": True}, "missing_executed_mapping", "bound"),
        ({"executed_mapping_verified": False}, "missing_executed_mapping", "bound"),
        ({"calibration_binding": "transition"}, "calibration_transition", "transition"),
        ({"calibration_binding": "inconclusive"}, "calibration_inconclusive", "inconclusive"),
        ({"calibration_binding": "missing"}, "calibration_missing", "missing"),
        ({"calibration_transition": True}, "calibration_transition", "transition"),
        ({"marked": True}, "calibration_inconclusive", "inconclusive"),
        ({"manifest_sha256": "b" * 64}, "contradictory_attempt", "bound"),
        ({"slot_id": "slot-b"}, "contradictory_attempt", "bound"),
        ({"scheduled_role": "scheduled"}, "contradictory_attempt", "bound"),
        ({"ineligible_reasons": ["contradictory_attempt"]}, "contradictory_attempt", "bound"),
        ({"ineligible_reasons": ["shot_shortfall"]}, "shot_shortfall", "bound"),
    ],
    ids=[
        "mapping_mismatches",
        "mapping_mismatch",
        "mapping_unverified",
        "transition",
        "inconclusive",
        "missing",
        "calibration_transition",
        "marked",
        "manifest",
        "slot",
        "role",
        "carried_contradiction",
        "carried_reason",
    ],
)
def test_every_attempt_field_is_reconciled_with_the_counts(
    attempt: dict[str, Any], reason: str, binding: str
) -> None:
    counts = _ibm_with(
        {
            "default_shots": 200,
            "manifest_sha256": "a" * 64,
            "slot_id": "slot-a",
            "scheduled_role": "trial",
        }
    )
    control = {"status": "collected", "manifest_sha256": "a" * 64, "slot_id": "slot-a"}
    assert qualify_run(counts, factors_identified=True, attempt=control).interval_eligible
    qual = qualify_run(counts, factors_identified=True, attempt=control | attempt)
    assert reason in qual.ineligible_reasons
    assert qual.calibration_binding == binding
    assert qual.interval_eligible is False


def test_reasons_from_before_the_counts_existed_do_not_carry_over() -> None:
    counts = _ibm_with({"default_shots": 200})
    attempt = {"status": "collected", "ineligible_reasons": ["no_counts", "fit_not_run", "x"]}
    assert qualify_run(counts, factors_identified=True, attempt=attempt).ineligible_reasons == ()


def _with_secondary_vectors(counts: MeasuredCounts, **entry: Any) -> MeasuredCounts:
    options = dict(counts.execution.options)
    by_name = {c.name: c for c in counts.circuits}
    entries = []
    for item in options["entries"]:
        c = by_name[item["name"]]
        entries.append(
            dict(item) | {"probabilities": {k: v / c.shots for k, v in c.counts.items()}} | entry
        )
    return _with_options(counts, options | {"entries": entries, "shots": 200})


@pytest.mark.parametrize(
    ("program_set", "flags"),
    [
        (True, {"measurements_from_device": True}),
        (False, {"measurements_copied_from_device": True}),
        (False, {"measurement_counts_copied_from_device": True}),
    ],
    ids=["program_set", "single_task_measurements", "single_task_counts"],
)
def test_corroborated_per_shot_measurements_keep_class_a_beside_secondary_vectors(
    program_set: bool, flags: dict[str, Any]
) -> None:
    base = _garnet_program_set({"program_set": program_set}, entry={"flags": flags})
    counts = _with_secondary_vectors(base)
    qual = qualify_run(counts, factors_identified=True)
    assert qual.route == ("braket_program_set" if program_set else "braket_single_task")
    assert qual.evidence_class == "A"
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"measurements_from_device": None},
        {"measurements_copied_from_device": True},
    ],
    ids=["no_flags", "null_flag", "single_task_flag_on_program_set"],
)
def test_a_bare_per_shot_label_beside_a_probability_vector_stays_class_c(
    flags: dict[str, Any],
) -> None:
    counts = _with_secondary_vectors(_garnet_program_set(entry={"flags": flags}))
    qual = qualify_run(counts, factors_identified=True)
    assert qual.evidence_class == "C"
    assert "class_b_unsupported_for_route" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_any_reconstructed_entry_or_reconstruction_block_stays_class_c() -> None:
    counts = _with_secondary_vectors(_garnet_program_set())
    options = dict(counts.execution.options)
    entries = [dict(e) for e in options["entries"]]
    entries[0]["count_origin"] = "probabilities"
    mixed = qualify_run(_with_options(counts, options | {"entries": entries}))
    assert mixed.evidence_class == "C"
    assert "class_b_unsupported_for_route" in mixed.ineligible_reasons

    block = {"source": "the device gave probabilities, and Braket computed the counts from them"}
    stated = qualify_run(_with_options(counts, options | {"probabilities": block}))
    assert stated.evidence_class == "C"
    assert "class_b_unsupported_for_route" in stated.ineligible_reasons

    secondary = qualify_run(
        _with_options(counts, options | {"probabilities": {"retained": True}}),
        factors_identified=True,
    )
    assert secondary.evidence_class == "A"
    assert secondary.interval_eligible is True


def test_partial_corroborated_entries_with_run_level_probabilities_stay_class_c() -> None:
    counts = _with_secondary_vectors(_garnet_program_set())
    options = dict(counts.execution.options)
    partial = _with_options(
        counts,
        options | {"entries": [options["entries"][0]], "probabilities": {"retained": True}},
    )
    qual = qualify_run(partial, factors_identified=True)
    assert qual.evidence_class == "C"
    assert "class_b_unsupported_for_route" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_unexplained_deficit_between_provider_acquired_shots_and_histogram_is_unreconciled() -> (
    None
):
    counts = _garnet_program_set()
    options = dict(counts.execution.options)
    # Histogram has 200 shots while provider reports 205 acquired shots (mismatched).
    entries = [
        dict(e) | {"requested_shots": 205, "acquired_shots": 205} for e in options["entries"]
    ]
    mismatched = _with_options(counts, options | {"entries": entries, "shots": 205})
    qual = qualify_run(mismatched, factors_identified=True)
    assert "unreconciled_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


# Round 2: execution fields of the attempt, entry flags, route, completion, shots, mitigation ---

GARNET_ARN = "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
CAPTURE = "a1" * 32


def _captured_garnet() -> MeasuredCounts:
    """A Garnet program set that records its request and the device capture before the run."""
    return _garnet_program_set(
        {
            "shots": 200,
            "pre_capture_sha256": CAPTURE,
            "post_capture_sha256": CAPTURE,
            "raw_device_sha256": CAPTURE,
            "device_capture": {"pre": {"sha256": CAPTURE}},
        }
    )


def _matching_attempt(counts: MeasuredCounts) -> dict[str, Any]:
    return {
        "status": "collected",
        "completion": "complete",
        "device": counts.profile.id,
        "device_arn": GARNET_ARN,
        "profile_fingerprint": counts.profile.fingerprint,
        "raw_device_sha256": CAPTURE,
        "pre_capture_sha256": CAPTURE,
        "route": "braket_program_set",
        "requested_shots": 200,
    }


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"device": "other_device"}, "contradictory_attempt"),
        (
            {"device_arn": "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1"},
            "contradictory_attempt",
        ),
        ({"profile_fingerprint": "0" * 64}, "contradictory_attempt"),
        ({"raw_device_sha256": "0" * 64}, "contradictory_attempt"),
        ({"pre_capture_sha256": "0" * 64}, "contradictory_attempt"),
        ({"route": "braket_single_task"}, "contradictory_attempt"),
        ({"requested_shots": 2000}, "contradictory_attempt"),
        ({"requested_shots": None, "shots": 2000}, "contradictory_attempt"),
        ({"status": "submitted"}, "incomplete_run"),
        ({"status": "queued"}, "incomplete_run"),
    ],
    ids=[
        "device",
        "device_arn",
        "fingerprint",
        "raw_device",
        "pre_capture",
        "route",
        "requested_shots",
        "shots",
        "submitted",
        "queued",
    ],
)
def test_every_execution_field_of_the_attempt_reconciles_with_the_counts(
    change: dict[str, Any], reason: str
) -> None:
    counts = _captured_garnet()
    control = _matching_attempt(counts)
    qual = qualify_run(counts, factors_identified=True, attempt=control)
    assert qual.interval_eligible is True, qual.ineligible_reasons
    assert not attempt_contradicts(counts, control)
    changed = control | change
    qual = qualify_run(counts, factors_identified=True, attempt=changed)
    assert reason in qual.ineligible_reasons
    assert qual.interval_eligible is False
    if reason == "incomplete_run":
        assert qual.completion == "partial"
    else:
        assert attempt_contradicts(counts, changed)


@pytest.mark.parametrize(
    ("program_set", "flags"),
    [
        (True, {"measurements_from_device": False, "probabilities_from_device": True}),
        (True, {"measurements_from_device": False}),
        (True, {"probabilities_from_device": True}),
        (
            False,
            {
                "measurements_copied_from_device": False,
                "measurement_counts_copied_from_device": False,
            },
        ),
        (False, {"measurement_probabilities_copied_from_device": True}),
    ],
    ids=["denied_and_probabilities", "denied", "probabilities", "single_denied", "single_prob"],
)
def test_entry_flags_that_deny_per_shot_counts_give_class_c_without_a_vector(
    program_set: bool, flags: dict[str, Any]
) -> None:
    counts = _garnet_program_set({"program_set": program_set, "shots": 200}, entry={"flags": flags})
    assert all("probabilities" not in e for e in counts.execution.options["entries"])
    qual = qualify_run(counts, factors_identified=True)
    assert qual.evidence_class == "C"
    assert {"class_b_unsupported_for_route", "class_c_origin"} <= set(qual.ineligible_reasons)
    assert qual.interval_eligible is False


def test_a_top_level_denial_counts_beside_a_confirming_flags_mapping() -> None:
    counts = _garnet_program_set({"shots": 200}, entry={"measurements_from_device": False})
    assert counts.execution.options["entries"][0]["flags"] == {"measurements_from_device": True}
    qual = qualify_run(counts, factors_identified=True)
    assert qual.evidence_class == "C"
    assert "class_b_unsupported_for_route" in qual.ineligible_reasons


def test_a_recorded_route_never_hides_the_braket_structure() -> None:
    spoofed = _garnet_program_set(
        {"shots": 200, "route": "ibm_open", "executed_mapping_verified": True}
    )
    qual = qualify_run(spoofed, factors_identified=True)
    assert qual.route == "braket_program_set"
    assert "contradictory_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False

    vectors = _with_secondary_vectors(
        _garnet_program_set({"route": "ibm_open"}, entry={"flags": {}})
    )
    qual = qualify_run(vectors, factors_identified=True)
    assert qual.route == "braket_program_set"
    assert qual.evidence_class == "C"
    assert {"class_b_unsupported_for_route", "contradictory_attempt"} <= set(
        qual.ineligible_reasons
    )

    agreed = _garnet_program_set({"shots": 200, "route": "braket_program_set"})
    assert qualify_run(agreed, factors_identified=True).interval_eligible is True


@pytest.mark.parametrize("claimed", ["ibm_open", "braket_single_task"])
def test_a_non_matching_client_cannot_claim_a_provider_route(claimed: str) -> None:
    counts = _hardware_counts(
        options={"route": claimed, "executed_mapping_verified": True, "default_shots": 200},
        client="test-runner 1",
    )
    qual = qualify_run(counts, factors_identified=True)
    assert qual.route == "unknown"
    assert {"contradictory_attempt", "missing_executed_mapping"} <= set(qual.ineligible_reasons)
    assert qual.interval_eligible is False


@pytest.mark.parametrize("status", ["unconfirmed", "unknown", "running", "submitted"])
def test_an_entry_that_never_confirmed_its_result_makes_the_run_partial(status: str) -> None:
    counts = _garnet_program_set({"shots": 200}, entry={"status": status})
    qual = qualify_run(counts, factors_identified=True)
    assert qual.completion == "partial"
    assert "incomplete_run" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_an_entry_total_and_a_run_total_that_disagree_are_contradictory() -> None:
    counts = _garnet_program_set(
        {"shots": 200, "acquired_shots": 100}, entry={"acquired_shots": 200}
    )
    qual = qualify_run(counts, factors_identified=True)
    assert {"shot_shortfall", "contradictory_attempt"} <= set(qual.ineligible_reasons)
    assert qual.interval_eligible is False

    agreed = _garnet_program_set(
        {"shots": 200, "acquired_shots": 200}, entry={"acquired_shots": 200}
    )
    assert qualify_run(agreed, factors_identified=True).ineligible_reasons == ()


def _without_mitigation(counts: MeasuredCounts, *, null: bool) -> MeasuredCounts:
    options = dict(counts.execution.options)
    entries = [dict(e) for e in options["entries"]]
    for item in (options, *entries):
        if null:
            item["mitigation"] = None
        else:
            item.pop("mitigation", None)
    return _with_options(counts, options | {"entries": entries})


@pytest.mark.parametrize("null", [False, True], ids=["omitted", "null"])
def test_a_braket_run_without_a_recorded_mitigation_state_is_class_c(null: bool) -> None:
    counts = _without_mitigation(_garnet_program_set({"shots": 200}), null=null)
    qual = qualify_run(counts, factors_identified=True)
    assert qual.evidence_class == "C"
    assert {"missing_entry_provenance", "class_c_origin"} <= set(qual.ineligible_reasons)
    assert qual.suppress_inference and qual.interval_eligible is False

    run_level = _with_options(counts, dict(counts.execution.options) | {"mitigation": "off"})
    assert qualify_run(run_level, factors_identified=True).interval_eligible is True

    # Run-level unknown mitigation is never masked by entry-level mitigation="off".
    conflicting = _garnet_program_set({"shots": 200, "mitigation": "unknown"})
    qual = qualify_run(conflicting, factors_identified=True)
    assert qual.evidence_class == "C" and qual.interval_eligible is False


@functools.cache
def _direct_base() -> MeasuredCounts:
    return _hardware_counts(use_suite=True, client="custom-runner 0.1")


def _direct_run(options: dict[str, Any]) -> MeasuredCounts:
    """A complete raw run on a direct client, with no entries and no mitigation state."""
    base = _direct_base()
    evidence = {
        "count_origin": "per_shot",
        "calibration_binding": "bound",
        "default_shots": 200,
        "executed_qubits": {c.name: list(c.qubits) for c in base.circuits},
    }
    return _with_options(base, evidence | options)


DIRECT_ROUTES = pytest.mark.parametrize(
    ("claimed", "route"),
    [
        ({}, "unknown"),
        ({"route": "unknown"}, "unknown"),
        ({"route": "iqm_direct"}, "iqm_direct"),
        ({"route": "ionq_direct"}, "ionq_direct"),
        ({"route": "IBM_OPEN"}, "IBM_OPEN"),
    ],
    ids=["no_route", "unknown", "iqm_direct", "ionq_direct", "ibm_in_capitals"],
)


@DIRECT_ROUTES
@pytest.mark.parametrize(
    ("mitigation", "reasons"),
    [
        ({}, {"missing_entry_provenance"}),
        ({"mitigation": None}, {"missing_entry_provenance"}),
        ({"mitigation": "unknown"}, {"missing_entry_provenance", "mitigation_enabled"}),
        ({"mitigation": "on"}, {"missing_entry_provenance", "mitigation_enabled"}),
        ({"mitigation": True}, {"missing_entry_provenance", "mitigation_enabled"}),
        ({"mitigation": {"level": 2}}, {"missing_entry_provenance"}),
        (
            {"mitigation": "off", "error_mitigation": "on"},
            {"missing_entry_provenance", "mitigation_enabled"},
        ),
        ({"mitigation": "off", "debiasing": True}, {"mitigation_enabled"}),
        ({"mitigation": "off", "debiasing": {"enabled": True}}, {"mitigation_enabled"}),
        ({"mitigation": "off", "sharpening": 1}, {"mitigation_enabled"}),
    ],
    ids=[
        "omitted",
        "null",
        "unknown",
        "on",
        "true",
        "unread_mapping",
        "off_and_on",
        "off_and_debiasing",
        "off_and_debiasing_mapping",
        "off_and_sharpening_number",
    ],
)
def test_a_direct_run_without_proof_of_mitigation_off_is_class_c(
    claimed: dict[str, Any], route: str, mitigation: dict[str, Any], reasons: set[str]
) -> None:
    qual = qualify_run(_direct_run(claimed | mitigation), factors_identified=True)
    assert qual.route == route
    assert qual.evidence_class == "C"
    assert set(qual.ineligible_reasons) == reasons | {"class_c_origin"}
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


@DIRECT_ROUTES
@pytest.mark.parametrize("off", ["off", "none", "disabled", False], ids=str)
def test_a_direct_run_that_records_mitigation_off_can_qualify(
    claimed: dict[str, Any], route: str, off: Any
) -> None:
    states = {"mitigation": off, "debiasing": off, "sharpening": None}
    qual = qualify_run(_direct_run(claimed | states), factors_identified=True)
    assert qual.route == route
    assert qual.evidence_class == "A"
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True


def test_a_direct_client_that_claims_the_ibm_route_still_needs_mitigation_off() -> None:
    qual = qualify_run(_direct_run({"route": "ibm_open"}), factors_identified=True)
    assert qual.route == "unknown"
    assert qual.evidence_class == "C"
    assert {"contradictory_attempt", "missing_entry_provenance", "class_c_origin"} == set(
        qual.ineligible_reasons
    )
    assert qual.interval_eligible is False


@pytest.mark.parametrize(
    "client",
    [
        "qiskit-ibm-runtime 0.49.0 BackendSamplerV2, qiskit 2.5.2",
        "qiskit-ibm-runtime 0.49.0 FakeSamplerV2, qiskit 2.5.2",
        "qiskit-ibm-runtime 0.49.0 MySamplerV2",
        "qiskit-ibm-runtime 0.49.0 SamplerV2Local, qiskit 2.5.2",
        "qiskit-ibm-runtime 0.49.0 samplerv2, qiskit 2.5.2",
        "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2 BackendSamplerV2",
        "qiskit-ibm-runtime 0.49.0 SamplerV2, my-simulator 1.0",
        "qiskit-ibm-runtime Backend SamplerV2, qiskit 2.5.2",
        "qiskit-ibm-runtime 0.49garbage SamplerV2, qiskit 2.5.2",
        "qiskit-ibm-runtime SamplerV2, qiskit 2.5.2",
        "qiskit-ibm-runtime-fork 0.49.0 SamplerV2, qiskit 2.5.2",
        "my-client for qiskit-ibm-runtime 0.49.0 SamplerV2",
        "qiskit 2.5.2 BackendSamplerV2",
    ],
)
def test_a_saved_run_of_a_client_that_only_resembles_ibm_sampler_v2_is_class_c(
    client: str, tmp_path: Path
) -> None:
    data = _direct_run({}).to_dict()
    data["execution"]["client"] = client
    saved = load_counts(MeasuredCounts.model_validate(data).save(tmp_path / "run.counts.json"))
    assert saved.execution.client == client
    qual = qualify_run(saved, factors_identified=True)
    assert qual.route == "unknown"
    assert qual.evidence_class == "C"
    assert set(qual.ineligible_reasons) == {"missing_entry_provenance", "class_c_origin"}
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


def test_only_the_exact_ibm_client_gives_a_comparison_its_p_value() -> None:
    data = _direct_run({}).to_dict()
    found = {}
    for client in (IBM, IBM.replace("SamplerV2", "BackendSamplerV2")):
        data["execution"]["client"] = client
        found[client] = compare(_toy_profile(), MeasuredCounts.model_validate(data))
    exact, lookalike = found.values()
    assert exact.qualification.evidence_class == "A" and exact.p_value is not None
    assert lookalike.qualification.evidence_class == "C" and lookalike.p_value is None
    assert all(c.shot_noise_95 is None for c in lookalike.circuits)


@pytest.mark.parametrize(
    "client",
    [
        IBM,
        "qiskit-ibm-runtime 0.49.0 SamplerV2",
        "qiskit-ibm-runtime 0.50.0rc1 SamplerV2, qiskit 2.6.0.dev0+1a2b3c4",
    ],
)
def test_each_form_of_the_ibm_sampler_v2_client_proves_the_ibm_route(client: str) -> None:
    data = _direct_run({}).to_dict()
    data["execution"]["client"] = client
    qual = qualify_run(MeasuredCounts.model_validate(data), factors_identified=True)
    assert qual.route == "ibm_open"
    assert qual.evidence_class == "A"
    assert qual.interval_eligible is True


@pytest.mark.parametrize(
    "mitigation",
    [{}, {"mitigation": None}, {"mitigation": "off"}],
    ids=["omitted", "null", "off"],
)
def test_an_ibm_sampler_v2_run_without_entries_needs_no_mitigation_record(
    mitigation: dict[str, Any],
) -> None:
    qual = qualify_run(_eligible_ibm(**mitigation), factors_identified=True)
    assert qual.route == "ibm_open"
    assert qual.evidence_class == "A"
    assert qual.ineligible_reasons == ()
    assert qual.interval_eligible is True


@pytest.mark.parametrize(
    "mitigation",
    [
        {"mitigation": "on"},
        {"mitigation": "unknown"},
        {"mitigation": {"level": 2}},
        {"mitigation": "off", "error_mitigation": "on"},
        {"mitigation": "off", "mitigation_status": {"level": 2}},
        {"mitigation": "off", "debiasing": True},
    ],
    ids=[
        "on",
        "unknown",
        "unread_mapping",
        "off_and_on",
        "off_and_unread_mapping",
        "off_and_debiasing",
    ],
)
def test_an_ibm_sampler_v2_run_with_contrary_mitigation_evidence_is_class_c(
    mitigation: dict[str, Any],
) -> None:
    qual = qualify_run(_eligible_ibm(**mitigation), factors_identified=True)
    assert qual.route == "ibm_open"
    assert qual.evidence_class == "C"
    assert "class_c_origin" in qual.ineligible_reasons
    assert qual.suppress_inference is True
    assert qual.interval_eligible is False


@pytest.mark.parametrize(
    ("row", "permitted"),
    [
        ({"source": "simulated"}, True),
        ({"source": "simulated", "publication_permitted": False}, False),
        (
            {
                "source": "hardware",
                "scheduled_role": "early",
                "route": "ibm_open",
                "run_counts": min(HISTORICAL_EARLY_IBM_COUNTS),
            },
            True,
        ),
        ({"source": "hardware", "scheduled_role": "early", "route": "ibm_open"}, False),
        (
            {
                "source": "hardware",
                "scheduled_role": "early",
                "route": "ibm_open",
                "run_counts": min(HISTORICAL_EARLY_IBM_COUNTS),
                "publication_permitted": "pending",
            },
            False,
        ),
        ({"source": "hardware", "scheduled_role": "early", "route": "braket_program_set"}, False),
        ({"source": "hardware", "scheduled_role": "scheduled", "route": "ibm_open"}, False),
        ({"source": "hardware", "scheduled_role": "trial"}, False),
        (
            {"source": "hardware", "scheduled_role": "scheduled", "publication_permitted": True},
            True,
        ),
        ({"source": "hardware", "scheduled_role": "spare", "publication_permitted": "yes"}, False),
        ({"source": "hardware", "scheduled_role": "spare", "publication_permitted": False}, False),
    ],
)
def test_new_hardware_rows_need_explicit_publication_permission(
    row: dict[str, Any], permitted: bool
) -> None:
    assert publication_permitted(row) is permitted


# Round 3: entry states, shot totals, historical permission and run groups ---------------------


@pytest.mark.parametrize(
    "status",
    ["pending", "error", "canceled", "cancelled", "unconfirmed", "", "  ", 1, True, ["ok"]],
    ids=[
        "pending",
        "error",
        "canceled",
        "cancelled",
        "unconfirmed",
        "empty",
        "blank",
        "int",
        "bool",
        "list",
    ],
)
def test_an_entry_status_outside_the_complete_states_makes_the_run_partial(status: Any) -> None:
    control = qualify_run(_garnet_program_set({"shots": 200}), factors_identified=True)
    assert control.interval_eligible is True, control.ineligible_reasons
    qual = qualify_run(
        _garnet_program_set({"shots": 200}, entry={"status": status}), factors_identified=True
    )
    assert qual.completion == "partial"
    assert "incomplete_run" in qual.ineligible_reasons
    assert qual.interval_eligible is False


@pytest.mark.parametrize(
    "status", ["complete", "completed", "COMPLETED", " ok ", "Succeeded", "success"]
)
def test_a_complete_entry_status_keeps_the_run_complete(status: str) -> None:
    qual = qualify_run(
        _garnet_program_set({"shots": 200}, entry={"status": status}), factors_identified=True
    )
    assert qual.completion == "complete"
    assert qual.interval_eligible is True, qual.ineligible_reasons


def test_an_entry_histogram_total_other_than_the_histogram_is_contradictory() -> None:
    agreed = {"provider_shots": 200, "acquired_shots": 200, "histogram_shots": 200}
    control = qualify_run(
        _garnet_program_set({"shots": 200}, entry=agreed), factors_identified=True
    )
    assert control.ineligible_reasons == ()
    changed = agreed | {"histogram_shots": 100}
    qual = qualify_run(_garnet_program_set({"shots": 200}, entry=changed), factors_identified=True)
    assert "contradictory_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_a_provider_total_below_the_histogram_is_a_shortfall_and_a_contradiction() -> None:
    entry = {"provider_shots": 100, "acquired_shots": 200, "histogram_shots": 200}
    qual = qualify_run(_garnet_program_set({"shots": 200}, entry=entry), factors_identified=True)
    assert {"contradictory_attempt", "shot_shortfall"} <= set(qual.ineligible_reasons)
    assert qual.interval_eligible is False


def test_a_provider_total_that_only_the_histogram_contradicts_is_contradictory() -> None:
    entry = {"provider_shots": 190, "acquired_shots": 190, "histogram_shots": 200}
    qual = qualify_run(_garnet_program_set({"shots": 200}, entry=entry), factors_identified=True)
    assert "contradictory_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


@pytest.mark.parametrize("field", ["provider_shots", "histogram_shots"])
@pytest.mark.parametrize("value", [-1, 200.0, "200", True], ids=["neg", "float", "str", "bool"])
def test_a_malformed_entry_shot_total_is_unreconciled(field: str, value: Any) -> None:
    qual = qualify_run(
        _garnet_program_set({"shots": 200}, entry={field: value}), factors_identified=True
    )
    assert "unreconciled_attempt" in qual.ineligible_reasons
    assert qual.interval_eligible is False


def test_a_provider_total_of_none_records_no_provider_report() -> None:
    entry = {"provider_shots": None, "acquired_shots": 200, "histogram_shots": 200}
    qual = qualify_run(_garnet_program_set({"shots": 200}, entry=entry), factors_identified=True)
    assert qual.ineligible_reasons == ()


def test_only_the_eight_historical_early_ibm_rows_need_no_recorded_permission() -> None:
    table = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))
    committed = table["early_rows"]
    assert len(HISTORICAL_EARLY_IBM_COUNTS) == 8
    assert {r["run_counts"] for r in committed} == HISTORICAL_EARLY_IBM_COUNTS
    assert all("publication_permitted" not in r and publication_permitted(r) for r in committed)
    for value in (False, "pending"):
        assert not publication_permitted(committed[0] | {"publication_permitted": value})

    new = {
        "source": "hardware",
        "scheduled_role": "early",
        "route": "ibm_open",
        "date": "2027-01-04",
        "run_counts": "sha256:" + "d" * 64,
        "counts": "sha256:" + "d" * 64,
    }
    assert not publication_permitted(new)
    assert not publication_permitted({k: v for k, v in new.items() if "counts" not in k})
    # A historical digest in ``counts`` alone never stands for the run of another digest.
    assert not publication_permitted(new | {"counts": sorted(HISTORICAL_EARLY_IBM_COUNTS)[0]})
    assert publication_permitted(new | {"publication_permitted": True})
    # Contradictory source and device_type fields never receive default simulated permission.
    assert not publication_permitted(new | {"device_type": "simulator"})
    assert not publication_permitted(
        committed[0] | {"source": "hardware", "device_type": "simulator"}
    )
    assert not publication_permitted({"source": "simulated", "device_type": "qpu"})
    assert publication_permitted({"source": "simulated", "device_type": "simulator"})
    assert publication_permitted({"device_type": "simulator"})
    # Contradictory raw attempts stay hardware ("qpu") with contradictory_attempt, and direct
    # qualify_run catches conflicting source, device_type, and UTC run_at.
    for bad_att in (
        {"source": "hardware", "device_type": "simulator", "status": "submitted"},
        {"source": "simulated", "device_type": "qpu", "status": "submitted"},
    ):
        q_att = qualify_attempt(bad_att)
        assert q_att.device_type == "qpu"
        assert "contradictory_attempt" in q_att.ineligible_reasons
    hw_counts = _eligible_ibm()
    for bad_run_att in (
        {"source": "simulated"},
        {"device_type": "simulator"},
        {"run_at": "2020-01-01T00:00:00Z"},
    ):
        q_bad = qualify_run(hw_counts, factors_identified=True, attempt=bad_run_att)
        assert q_bad.interval_eligible is False
        assert "contradictory_attempt" in q_bad.ineligible_reasons


def test_a_new_ibm_sampler_v2_early_row_without_permission_stays_private() -> None:
    counts = _eligible_ibm(scheduled_role="early")
    qual = qualify_run(counts, factors_identified=True)
    row = {
        "source": "hardware",
        "scheduled_role": "early",
        "route": qual.route,
        "run_counts": counts.sha256,
    }
    assert qual.route == "ibm_open"
    assert not publication_permitted(row)


DIGEST = "sha256:" + "b" * 64
AID = "att_" + "a" * 16


def test_one_restriction_blocks_every_record_of_the_run_in_any_order() -> None:
    by_counts = {"run_counts": DIGEST, "counts": DIGEST, "publication_permitted": True}
    by_id = {"attempt_id": AID, "publication_permitted": False}
    link = {"counts_sha256": DIGEST, "attempt_id": AID}
    other = {"run_counts": "sha256:" + "c" * 64, "publication_permitted": True}
    for records in itertools.permutations([by_counts, by_id, other]):
        reconciled = reconcile_publication(list(records), [link])
        found = {json.dumps(r.get("run_counts")): r["publication_permitted"] for r in reconciled}
        assert found == {
            json.dumps(DIGEST): False,
            "null": False,
            json.dumps(other["run_counts"]): True,
        }
    # Without the link, the two records name no common run.
    alone = reconcile_publication([by_counts, by_id])
    assert alone[0]["publication_permitted"] is True


def test_conflicting_copies_of_one_attempt_keep_every_link_and_every_denial() -> None:
    # Two copies of one attempt name different counts. Each original copy links its own digest
    # to the attempt id, so the denial of one copy reaches a saved row of the other digest.
    saved = {"run_counts": DIGEST, "counts": DIGEST, "publication_permitted": True}
    deny = {"attempt_id": AID, "counts_sha256": DIGEST, "publication_permitted": False}
    other = {"attempt_id": AID, "counts_sha256": "sha256:" + "0" * 64}
    for copies in itertools.permutations([deny, other | {"publication_permitted": True}]):
        (kept,) = reconcile_publication([saved], list(copies))
        assert kept["publication_permitted"] is False
    # A merge that keeps only the other digest loses the link, so a caller must give the copies.
    (lost,) = reconcile_publication([saved], [other | {"publication_permitted": False}])
    assert lost["publication_permitted"] is True


def test_a_run_without_a_restriction_keeps_its_records_unchanged() -> None:
    records = [{"run_counts": DIGEST}, {"run_counts": DIGEST, "publication_permitted": True}]
    assert reconcile_publication(records) == records
    assert "publication_permitted" not in reconcile_publication(records)[0]
    pending = reconcile_publication(
        [*records, {"counts": DIGEST, "publication_permitted": "pending"}]
    )
    assert [r["publication_permitted"] for r in pending] == ["pending", "pending", "pending"]


def test_two_series_records_conflict_on_any_field_of_the_locked_design() -> None:
    series = {
        "rule": "nv_paid_series_1",
        "fixed_seed": 2,
        "fresh_seed": 7,
        "order_seed": 9,
        "fixed_test": "deep_d8_s2",
        "fresh_test": "deep_d8_f7",
        "logical_circuits": ["a", "deep_d8_s2", "deep_d8_f7"],
        "permutation": [2, 0, 1],
        "inverse_permutation": [1, 2, 0],
    }
    assert not series_conflict(series, series | {"execution_order": "unknown"})
    assert not series_conflict(series, series | {"permutation": (2, 0, 1)})
    for key in series:
        assert series_conflict(series, {k: v for k, v in series.items() if k != key}), key
    assert series_conflict(series, series | {"fixed_seed": True})
    assert series_conflict(series, series | {"order_seed": 10})

    counts = _garnet_program_set({"shots": 200, "series": series})
    assert not attempt_contradicts(counts, {"series": series})
    assert attempt_contradicts(counts, {"series": series | {"fresh_test": "readout"}})
    assert attempt_contradicts(counts, {"series": "locked"})
    qual = qualify_run(
        counts,
        factors_identified=True,
        attempt={"status": "collected", "series": series | {"order_seed": 10}},
    )
    assert "contradictory_attempt" in qual.ineligible_reasons


def test_profile_fingerprint_and_historical_allowlist_normalize_case_and_prefix() -> None:
    from noisevault.qualification import HISTORICAL_EARLY_IBM_COUNTS, publication_permitted

    counts = _garnet_program_set({"shots": 200})
    fp = counts.profile.fingerprint
    for valid in (fp, fp.upper(), f"nv:{fp}", f"NV:{fp.upper()}"):
        assert not attempt_contradicts(counts, {"profile_fingerprint": valid}), valid
    for invalid in (f"sha256:{fp}", "0" * 64, "nv:short", "not-hex"):
        assert attempt_contradicts(counts, {"profile_fingerprint": invalid}), invalid

    sample = next(iter(HISTORICAL_EARLY_IBM_COUNTS))
    for spelling in (sample.upper(), sample[7:].upper(), sample[7:]):
        row = {
            "scheduled_role": "early",
            "route": "ibm_open",
            "counts": spelling,
            "run_counts": spelling,
        }
        assert publication_permitted(row) is True, spelling

    # Malformed non-string historical digests return False without raising TypeError.
    for bad_val in (["x"], {"a": 1}, 123, "x"):
        row = {
            "scheduled_role": "early",
            "route": "ibm_open",
            "counts": bad_val,
            "run_counts": bad_val,
        }
        assert publication_permitted(row) is False, bad_val


def test_attempt_reconciliation_checks_alt_counts_padded_status_stable_digest_and_dual_shots() -> (
    None
):
    stable = "d" * 64
    counts = _garnet_program_set(
        {
            "shots": 200,
            "stable_device_sha256": stable,
            "device_capture": {"pre": {"sha256": "c" * 64, "device_sha256": stable}},
        }
    )
    wrong = "0" * 64
    # Alternate counts keys and malformed empty/dict counts_sha256 all contradict.
    for bad_attempt in (
        {"status": "collected", "run_counts": f"sha256:{wrong}"},
        {"status": "collected", "counts": f"sha256:{wrong}"},
        {"status": "collected", "counts_sha256": ""},
        {"status": "collected", "counts_sha256": {}},
    ):
        qual = qualify_run(counts, factors_identified=True, attempt=bad_attempt)
        assert "contradictory_attempt" in qual.ineligible_reasons, bad_attempt

    # Padded partial/failed status and invalid status alongside complete completion block credit.
    q_fail = qualify_run(counts, factors_identified=True, attempt={"status": " failed "})
    assert q_fail.completion == "failed" and not q_fail.interval_eligible
    q_part = qualify_run(
        counts, factors_identified=True, attempt={"status": "collected", "completion": " partial "}
    )
    assert q_part.completion == "partial" and not q_part.interval_eligible
    q_unk = qualify_run(
        counts,
        factors_identified=True,
        attempt={"completion": "complete", "status": "unrecognized"},
    )
    assert "unreconciled_attempt" in q_unk.ineligible_reasons and not q_unk.interval_eligible

    # Stable digest, profile_id, total_requested_shots, and conflicting requested_shots+shots.
    assert not attempt_contradicts(counts, {"stable_device_sha256": stable.upper()})
    for bad in (
        {"stable_device_sha256": wrong},
        {"stable_device_sha256": stable[:-1]},
        {"profile_id": "ibm_fez"},
        {"requested_shots": 200, "shots": 10},
        {"total_requested_shots": 10},
    ):
        assert attempt_contradicts(counts, bad), bad


def test_legacy_plans_shot_totals_maps_and_falsy_historical_digests() -> None:
    counts = _garnet_program_set({"shots": 200})
    all_names = [c.name for c in counts.circuits]
    full_legacy = [{"name": n} for n in all_names]
    short_legacy = full_legacy[:-1]
    malformed_legacy = [*short_legacy, {}]

    # R10-6: direct qualify_run checks short, malformed, empty, and conflicting legacy plans.
    for bad_plan in (
        {"status": "collected", "circuits": short_legacy},
        {"status": "collected", "circuits": malformed_legacy},
        {"status": "collected", "circuits": []},
        {"status": "collected", "circuits": "abc"},
        {
            "status": "collected",
            "planned_circuits": all_names,
            "circuits": short_legacy,
        },
        {
            "status": "collected",
            "planned_circuits": all_names,
            "circuits": malformed_legacy,
        },
    ):
        q = qualify_run(counts, factors_identified=True, attempt=bad_plan)
        assert not q.interval_eligible, bad_plan

    # A complete matching legacy plan qualifies.
    q_ok = qualify_run(
        counts, factors_identified=True, attempt={"status": "collected", "circuits": full_legacy}
    )
    assert q_ok.interval_eligible, q_ok.ineligible_reasons

    # R10-7: excessive total_requested_shots on a complete legacy plan or counts plan conflicts,
    # invalid/empty shot maps conflict, and equivalent scalar + per-circuit map passes.
    expected_total = 200 * len(all_names)
    assert not attempt_contradicts(
        counts, {"circuits": full_legacy, "total_requested_shots": expected_total}
    )
    assert attempt_contradicts(
        counts, {"circuits": full_legacy, "total_requested_shots": expected_total + 1}
    )
    assert attempt_contradicts(
        counts, {"circuits": full_legacy, "total_requested_shots": expected_total - 1}
    )
    counts_with_plan = _garnet_program_set({"shots": 200, "planned_circuits": all_names})
    assert attempt_contradicts(counts_with_plan, {"total_requested_shots": expected_total + 1})
    assert not attempt_contradicts(counts_with_plan, {"total_requested_shots": expected_total})
    for bad_map in (
        {"requested_shots": {"non-existent": -1}},
        {"requested_shots": {"non-existent": 200}},
        {"requested_shots": {}},
        {"shots": {all_names[0]: 0}},
        {"requested_shots": 200, "shots": {all_names[0]: 199}},
    ):
        assert attempt_contradicts(counts, bad_map), bad_map

    # Equivalent scalar and per-circuit map agree without conflict.
    equiv = {
        "requested_shots": 200,
        "shots": dict.fromkeys(all_names, 200),
        "total_requested_shots": expected_total,
    }
    assert not attempt_contradicts(counts, equiv)

    # R10-8: falsy non-None run_counts never falls back to historical counts for permission.
    from noisevault.qualification import HISTORICAL_EARLY_IBM_COUNTS

    ibm_digest = sorted(HISTORICAL_EARLY_IBM_COUNTS)[0]
    base_ibm = {
        "scheduled_role": "early",
        "route": "ibm_open",
        "counts": ibm_digest,
    }
    assert publication_permitted(base_ibm) is True
    assert publication_permitted(base_ibm | {"run_counts": None}) is True
    for bad_primary in ([], {}, 0, False, "", " ", ["x"], {"k": 1}):
        assert publication_permitted(base_ibm | {"run_counts": bad_primary}) is False, bad_primary


def test_single_copy_manifest_series_explicit_plan_total_and_modern_order() -> None:
    counts = _garnet_program_set({"shots": 200})
    all_names = [c.name for c in counts.circuits]
    plan = [{"name": c.name, "program_hash": program_hash(c)} for c in counts.circuits]
    expected_total = 200 * len(all_names)

    # R11-5: malformed manifest_sha256 or non-mapping series fails even on a single copy when
    # omitted from counts.
    q_manifest = qualify_run(
        counts, factors_identified=True, attempt={"status": "collected", "manifest_sha256": "x"}
    )
    assert "contradictory_attempt" in q_manifest.ineligible_reasons
    assert not q_manifest.interval_eligible
    q_series = qualify_run(
        counts, factors_identified=True, attempt={"status": "collected", "series": "x"}
    )
    assert "contradictory_attempt" in q_series.ineligible_reasons
    assert not q_series.interval_eligible

    # R11-6: explicit planned_circuits argument enforces exact total_requested_shots, and
    # malformed counts default_shots returns a structured reason rather than raising TypeError.
    for total, ok in (
        (expected_total - 1, False),
        (expected_total, True),
        (expected_total + 1, False),
    ):
        q = qualify_run(
            counts,
            factors_identified=True,
            planned_circuits=plan,
            attempt={"status": "collected", "total_requested_shots": total},
        )
        assert q.interval_eligible is ok, (total, q.ineligible_reasons)
    for bad_default in ("400", []):
        broken = _garnet_program_set({"default_shots": bad_default})
        q_bad = qualify_run(
            broken,
            factors_identified=True,
            attempt={
                "status": "collected",
                "planned_circuits": plan,
                "total_requested_shots": expected_total,
            },
        )
        assert not q_bad.interval_eligible
        assert "contradictory_attempt" in q_bad.ineligible_reasons

    # R11-7: reversed modern planned_circuits disagrees with counts' modern plan order.
    counts_planned = _garnet_program_set({"shots": 200, "planned_circuits": plan})
    q_same = qualify_run(
        counts_planned,
        factors_identified=True,
        attempt={"status": "collected", "planned_circuits": plan},
    )
    assert q_same.interval_eligible, q_same.ineligible_reasons
    q_rev = qualify_run(
        counts_planned,
        factors_identified=True,
        attempt={"status": "collected", "planned_circuits": list(reversed(plan))},
    )
    assert not q_rev.interval_eligible
    assert "contradictory_attempt" in q_rev.ineligible_reasons


def test_run_groups_and_reconcile_publication_follow_linked_counts_sha256() -> None:
    d_hist = next(iter(HISTORICAL_EARLY_IBM_COUNTS))
    d_extra = "sha256:" + "4" * 64
    acq = {
        "run_counts": d_hist,
        "scheduled_role": "early",
        "route": "ibm_open",
        "linked_counts_sha256": [d_extra],
    }
    deny = {"counts_sha256": d_extra, "publication_permitted": False}
    groups = run_groups([acq, deny])
    assert groups[0] == groups[1]
    (rec,) = reconcile_publication([acq], [deny])
    assert rec["publication_permitted"] is False
    # linked_counts_sha256 never confers default historical permission on a stub or row.
    stub_only = {
        "counts": None,
        "run_counts": None,
        "scheduled_role": "early",
        "route": "ibm_open",
        "linked_counts_sha256": [d_hist],
    }
    assert publication_permitted(stub_only) is False


def test_historical_ibm_exception_excludes_no_counts_stubs_and_honors_singular_reasons() -> None:
    d_hist = next(iter(HISTORICAL_EARLY_IBM_COUNTS))
    base_ibm = {
        "source": "hardware",
        "device_type": "qpu",
        "scheduled_role": "early",
        "route": "ibm_open",
        "run_counts": d_hist,
    }
    assert publication_permitted(base_ibm) is True
    assert publication_permitted(base_ibm | {"ineligible_reasons": ["no_counts"]}) is False
    assert publication_permitted(base_ibm | {"ineligible_reason": "no_counts"}) is False
    assert (
        publication_permitted(
            base_ibm | {"ineligible_reasons": ["no_counts"], "publication_permitted": True}
        )
        is True
    )

    counts = _garnet_program_set({"shots": 200})
    for extra in (
        {"ineligible_reason": "incomplete_run"},
        {"ineligible_reasons": ["incomplete_run"]},
    ):
        qual = qualify_run(counts, factors_identified=True, attempt=extra)
        assert qual.completion == "failed"
        assert "incomplete_run" in qual.ineligible_reasons
        assert qual.interval_eligible is False
    q_att = qualify_attempt({"device": "iqm_garnet", "ineligible_reason": "unknown_cohort"})
    assert "unknown_cohort" in q_att.ineligible_reasons
    assert q_att.completion == "failed"

    # N1: run_groups and reconcile_publication also follow extra_counts_sha256 on stubs.
    d_extra = "sha256:" + "9" * 64
    stub_multi = {
        "counts": None,
        "run_counts": None,
        "counts_sha256": "sha256:" + "1" * 64,
        "extra_counts_sha256": [d_extra],
        "ineligible_reasons": ["no_counts"],
        "publication_permitted": False,
    }
    target_row = {"run_counts": d_extra, "publication_permitted": True}
    assert run_groups([target_row, stub_multi]) == [0, 0]
    (reconciled_target,) = reconcile_publication([target_row], [stub_multi])
    assert reconciled_target["publication_permitted"] is False

    # P5 & P3-A: shared saved-row validator checks numerics, reason types, secondary counts,
    # and reconciled_attempt_ids invariants consistently across builders and site CLI.
    from noisevault.qualification import parse_attempt_status, validate_saved_row_fields

    assert parse_attempt_status({"status": "error"}) == (None, True)
    assert parse_attempt_status({"status": True}) == (None, True)
    assert parse_attempt_status({"status": "FAILED"}) == ("failed", False)

    d_main = "sha256:" + "a" * 64
    aid_a = "att_" + "a" * 16
    aid_b = "att_" + "b" * 16
    valid_row = {
        "counts": d_main,
        "run_counts": d_main,
        "p_value": 0.25,
        "shots": 1000,
        "gates": {"factor": 1.2, "low": 1.0, "high": 1.4, "bound": None},
        "ineligible_reasons": [],
        "linked_attempt_ids": [aid_a],
        "reconciled_attempt_ids": [aid_a],
    }
    assert validate_saved_row_fields(valid_row, strict_primary=True) is None
    for bad_fields in (
        {"p_value": True},
        {"shots": False},
        {"gates": []},
        {"gates": {"not_identified": [], "factor": True}},
        {"gates": {"not_identified": "   "}},
        {"gates": {"not_identified": "unknown", "factor": 1.0, "low": 3.0, "high": 2.0}},
        {"tvd_profile": float("nan")},
        {"simulated_with": {"gates": True, "readout": 1.0}},
        {"ineligible_reasons": "no_counts"},
        {"ineligible_reason": ["no_counts"]},
        {"counts": "sha256:" + "z" * 64},
        {"reconciled_attempt_ids": ["not_unique"]},
        {"reconciled_attempt_ids": [aid_b]},
        {"reconciled_attempt_ids": [aid_a, aid_a]},
    ):
        assert validate_saved_row_fields(valid_row | bad_fields, strict_primary=False) is not None
        assert validate_saved_row_fields(valid_row | bad_fields, strict_primary=True) is not None

    # Q1 (R20-1 / Opus F-1): reconcile_publication_rows transitively closes denials across
    # empty-direct-digest unnamed stub copies linked by digest or unique attempt ID.
    from noisevault.qualification import reconcile_publication_rows, row_restriction_groups

    sub_id = "sha256:" + "7" * 64
    deny_stub = {
        "attempt_id": sub_id,
        "device": "aux",
        "completion": "complete",
        "ineligible_reasons": ["no_counts"],
        "publication_permitted": False,
    }
    for link_field, link_val, acq in (
        ("linked_counts_sha256", [d_main], {"run_counts": d_main, "publication_permitted": True}),
        (
            "linked_attempt_ids",
            [aid_a],
            {"run_counts": d_main, "attempt_id": aid_a, "publication_permitted": True},
        ),
    ):
        link_stub = {
            "attempt_id": sub_id,
            "device": "aux",
            "completion": "failed",
            "ineligible_reasons": ["no_counts"],
            link_field: link_val,
        }
        for pair in ([deny_stub, link_stub], [link_stub, deny_stub]):
            assert len(set(row_restriction_groups([acq, *pair]))) == 1
            rec = reconcile_publication_rows([acq, *pair])
            assert rec[0]["publication_permitted"] is False

    # R21-1, R21-2, R21-6, Opus N-2, R5-A: raw substitute hashing, canonical digest IDs,
    # numeric permissions, deterministic ordering, planned_at validation, and blank devices.
    from noisevault.qualification import attempt_contradicts

    sub_upper = "  SHA256:" + "7" * 64 + "  "
    deny_upper = dict(deny_stub, attempt_id=sub_upper)
    link_lower = dict(link_stub, attempt_id=sub_id, linked_counts_sha256=[d_main])
    for pair in ([deny_upper, link_lower], [link_lower, deny_upper]):
        assert len(set(row_restriction_groups([acq, *pair]))) == 1
        rec = reconcile_publication_rows([acq, *pair])
        assert rec[0]["publication_permitted"] is False

    raw_legacy = {
        "attempt_id": sub_id,
        "device": "aux",
        "counts_sha256": d_main,
        "publication_permitted": False,
    }
    raw_link = {"attempt_id": sub_id, "device": "aux", "linked_counts_sha256": [d_main]}
    saved_same_id = dict(deny_stub, attempt_id=sub_id, publication_permitted=True)
    assert row_restriction_groups([raw_legacy, saved_same_id], raw_indices={0}) == [0, 1]
    assert row_restriction_groups([raw_legacy, raw_link], raw_indices={0, 1}) == [0, 0]
    rec_raw = reconcile_publication_rows([acq], [raw_legacy], raw_sources=True)
    assert rec_raw[0]["publication_permitted"] is False

    # Numeric permission values (1, 1.0, 0) stay non-True and order-independent (Opus N-2 / R21-6).
    for non_true in (1, 1.0, 0, "1", "pending"):
        r_true = {"run_counts": d_main, "publication_permitted": True}
        r_num = {"run_counts": d_main, "publication_permitted": non_true}
        r_false = {"run_counts": d_main, "publication_permitted": False}
        got_ab = reconcile_publication_rows([r_true, r_num])[0]["publication_permitted"]
        got_ba = reconcile_publication_rows([r_num, r_true])[0]["publication_permitted"]
        assert type(got_ab) is type(non_true) and got_ab == non_true
        assert type(got_ba) is type(non_true) and got_ba == non_true
        assert reconcile_publication_rows([r_false, r_num])[0]["publication_permitted"] is False
        assert reconcile_publication_rows([r_num, r_false])[0]["publication_permitted"] is False
    r_str_a = {"run_counts": d_main, "publication_permitted": "alpha"}
    r_str_b = {"run_counts": d_main, "publication_permitted": "beta"}
    assert (
        reconcile_publication_rows([r_str_a, r_str_b])[0]["publication_permitted"]
        == reconcile_publication_rows([r_str_b, r_str_a])[0]["publication_permitted"]
    )

    # R5-A / R22-11 / R22-13 / R22-14 / R22-16: shared ID, missing-device, UTC overflow,
    # run_at/planned_at, profile_fingerprint, and linked_attempt_ids checks.
    from noisevault.qualification import (
        is_missing_device,
        is_unique_attempt_id,
        parse_utc_timestamp,
    )

    assert is_unique_attempt_id(aid_a) is True
    for bad_uid in ("att_" + "z" * 16, "legacy", [], {}, None, 123):
        assert is_unique_attempt_id(bad_uid) is False
    for miss_dev in (None, "", "   ", "unknown", "UNKNOWN", "UnKnown"):
        assert is_missing_device(miss_dev) is True
    for non_miss_dev in ("iqm_garnet", 123, [], True):
        assert is_missing_device(non_miss_dev) is False
    assert parse_utc_timestamp("9999-12-31T23:59:59-12:00") is None
    assert parse_utc_timestamp("0001-01-01T00:00:00+12:00") is None
    assert (
        validate_saved_row_fields(
            valid_row
            | {
                "run_at": "2026-12-14T10:00:00Z",
                "planned_at": "2026-12-14T09:59:00Z",
                "profile_id": "iqm_garnet",
                "profile_fingerprint": "a" * 64,
            },
            strict_primary=True,
        )
        is None
    )
    for bad_ts in (
        123,
        True,
        "",
        "   ",
        "not-a-time",
        "2026-12-14T10:00:00",
        "9999-12-31T23:59:59-12:00",
    ):
        for field in ("planned_at", "run_at"):
            assert (
                validate_saved_row_fields(valid_row | {field: bad_ts}, strict_primary=True)
                is not None
            )
    assert (
        validate_saved_row_fields(
            valid_row | {"linked_attempt_ids": [aid_a, "bad"]}, strict_primary=True
        )
        is not None
    )
    assert (
        validate_saved_row_fields(
            valid_row | {"profile_fingerprint": "not-hex"}, strict_primary=True
        )
        is not None
    )

    # R5 / Opus F-2: missing, blank, or unknown device strings do not contradict counts device.
    counts_garnet = _garnet_program_set({"shots": 200})
    for blank_dev in (None, "", "   ", "unknown", "UNKNOWN"):
        assert attempt_contradicts(counts_garnet, {"device": blank_dev}) is False
    assert attempt_contradicts(counts_garnet, {"device": "other_qpu"}) is True


def test_validate_saved_row_boolean_markers() -> None:
    """Optional boolean markers accept false/null as inactive and enforce strict target rules."""
    from noisevault.qualification import validate_saved_row_fields

    aid_a = "att_" + "a" * 16
    digest = "sha256:" + "1" * 64
    anon_acq = {
        "counts": digest,
        "run_counts": digest,
        "attempt_id": None,
        "ineligible_reasons": [],
    }
    named_acq = dict(anon_acq, attempt_id=aid_a)
    unnamed_stub = {
        "counts": None,
        "run_counts": None,
        "attempt_id": None,
        "ineligible_reasons": ["no_counts"],
    }
    named_stub = dict(unnamed_stub, attempt_id=aid_a)

    for marker in ("ambiguous_claimants", "has_unresolved_id_only"):
        for base in (anon_acq, named_acq, unnamed_stub, named_stub):
            assert validate_saved_row_fields(base | {marker: False}) is None
            assert validate_saved_row_fields(base | {marker: None}) is None
            for bad in (1, 0, "true", []):
                assert validate_saved_row_fields(base | {marker: bad}) is not None

    # ambiguous_claimants: true is valid only on an anonymous acquisition.
    assert validate_saved_row_fields(anon_acq | {"ambiguous_claimants": True}) is None
    assert validate_saved_row_fields(named_acq | {"ambiguous_claimants": True}) is not None
    assert validate_saved_row_fields(unnamed_stub | {"ambiguous_claimants": True}) is not None
    assert validate_saved_row_fields(named_stub | {"ambiguous_claimants": True}) is not None

    # has_unresolved_id_only: true is valid only on a named no_counts stub.
    assert validate_saved_row_fields(named_stub | {"has_unresolved_id_only": True}) is None
    assert validate_saved_row_fields(unnamed_stub | {"has_unresolved_id_only": True}) is not None
    assert validate_saved_row_fields(anon_acq | {"has_unresolved_id_only": True}) is not None
    assert validate_saved_row_fields(named_acq | {"has_unresolved_id_only": True}) is not None
