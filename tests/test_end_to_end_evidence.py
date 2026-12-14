"""One paid series run, from a synthetic Braket provider response to the realism table.

The run goes through the collection and the counts file of ``scripts/run_on_braket.py``, then
``nv compare`` and ``nv score`` (Python, text and JSON), ``scripts/build_realism_table.py`` and
the site status. The positive control qualifies on every layer. Each negative control removes
one fact from it, and no negative control may add a vendor to Count 2.

The test needs no Braket SDK and no network: a stub ``braket.aws`` module gives the task class,
and the provider response is a local object.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner, Result

import noisevault as nv
from noisevault.cli import app
from noisevault.compare import Comparison
from noisevault.counts import MeasuredCounts, PlannedCircuit, load_counts, simulate
from noisevault.design import Price, design, select_paid_tests
from noisevault.profile import ErrorFactor
from noisevault.qualification import qualify_run
from noisevault.reference import MAX_QUBITS
from noisevault.score import rank
from noisevault.suite import role, suite

ROOT = Path(__file__).resolve().parents[1]
GARNET = ROOT / "tests" / "fixtures" / "braket" / "iqm_garnet_run.json"
SLOT = "garnet-d1"
SHOTS = 1800
RUN_AT = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
TASK = "arn:aws:braket:eu-north-1:000000000000:quantum-task/e2e-0001"
TRUTH = {"gates": {"factor": 1.4}, "readout": {"factor": 1.2}}
ONE = {"attempted": 1, "acquired": 1, "qualified": 1}
CLASS_C_TEXT = "class C, descriptive only (intervals and p-value suppressed)"
DESCRIPTIVE_REASONS = {
    "identical_forecasts",
    "insufficient_evidence",
    "support_conflict",
    "pooling_sensitive",
    "numerical_failure",
    "diagnostic_only",
}

runner = CliRunner()


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


braket_runner = _load_script("run_on_braket")
table_script = _load_script("build_realism_table")


class _ProviderTask:
    """A completed Braket task with a synthetic result and a saved provider response."""

    def __init__(self, task_id: str, result: Any, response: dict[str, Any]) -> None:
        self.id = task_id
        self._result = result
        body = json.dumps(response, sort_keys=True).encode("utf-8")
        self._aws_session = SimpleNamespace(retrieve_s3_object_body=lambda bucket, key: body)

    def result(self) -> Any:
        return self._result

    def state(self) -> str:
        return "COMPLETED"

    def metadata(self) -> dict[str, str]:
        return {"outputS3Bucket": "nv-e2e", "outputS3Directory": "tasks/e2e-0001"}


@pytest.fixture(scope="module", autouse=True)
def _stub_braket_aws() -> Iterator[None]:
    """``collect`` imports ``braket.aws.AwsQuantumTask``. The stub makes each local task one."""
    aws = ModuleType("braket.aws")
    aws.AwsQuantumTask = _ProviderTask  # type: ignore[attr-defined]
    with pytest.MonkeyPatch.context() as patch:
        if importlib.util.find_spec("braket") is None:
            patch.setitem(sys.modules, "braket", ModuleType("braket"))
        patch.setitem(sys.modules, "braket.aws", aws)
        yield


# The plan of one series slot ----------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    profile: nv.Profile
    planned: tuple[PlannedCircuit, ...]
    series: dict[str, Any]
    histograms: dict[str, dict[str, int]]


@pytest.fixture(scope="module")
def plan() -> Plan:
    """The paid series plan of ``SLOT`` on IQM Garnet, as ``prepare`` makes it, and the counts
    that a device with the factors of ``TRUTH`` gives for it."""
    arn = braket_runner.GARNET
    properties = json.loads(GARNET.read_text(encoding="utf-8"))
    profile = braket_runner.calibration(properties, braket_runner.device_name(arn))
    seeds = braket_runner.series_seeds(arn, SLOT)
    made = [c for c in suite(profile, fresh=seeds[0]) if len(c.qubits) <= MAX_QUBITS]
    paid = select_paid_tests(made, made)
    keep = {c.name for c in paid}
    pool = [c for c in made if role(c.name) not in ("test_near", "test_far") or c.name in keep]
    price = braket_runner.PRICES[arn]
    chosen = design(
        profile,
        pool,
        budget=35.0,
        price=Price(float(price.task), float(price.shot), one_task=True),
        tests=2,
    )
    planned, series = braket_runner._series(chosen.circuits, paid, seeds)
    truth = profile.model_copy(update={"unmodeled_error": TRUTH})
    sampled = simulate(truth, planned, shots=SHOTS, seed=11, run_at=RUN_AT)
    histograms = {c.name: dict(c.counts) for c in sampled.circuits}
    return Plan(profile, planned, series, histograms)


# The acquisition, from the provider response to the files beside the counts -----------------


@dataclass(frozen=True)
class Acquired:
    counts: MeasuredCounts
    attempt: dict[str, Any]
    raw_response: bytes
    folder: Path

    @property
    def counts_path(self) -> Path:
        return self.folder / "run.counts.json"

    @property
    def profile_path(self) -> Path:
        return self.folder / "run.profile.json"


def _entry(
    circuit: PlannedCircuit, counts: dict[str, int], *, origin: str, mapping: bool
) -> SimpleNamespace:
    """One ProgramSet entry as the Braket SDK gives it. Braket keys list ``measured_qubits``
    from the left, and the plan measures its qubits in order, so the keys need no change."""
    if origin == "per_shot":
        sub = SimpleNamespace(
            counts=counts,
            measured_qubits=list(circuit.qubits),
            measurements_from_device=True,
            probabilities_from_device=False,
        )
    else:
        total = sum(counts.values())
        sub = SimpleNamespace(
            counts=counts,
            probabilities={key: n / total for key, n in counts.items()},
            measured_qubits=list(circuit.qubits),
            measurements_from_device=False,
            probabilities_from_device=True,
        )
    compiled = "\n".join(f"b[{i}] = measure ${q};" for i, q in enumerate(circuit.qubits))
    metadata = {"iqmMetadata": {"compiledProgram": compiled}} if mapping else {}
    return SimpleNamespace(entries=[sub], additional_metadata=metadata)


def acquire(
    plan: Plan,
    folder: Path,
    *,
    scheduled_role: str = "scheduled",
    drop: str | None = None,
    mapping: bool = True,
    origin: str = "per_shot",
    short: dict[str, int] | None = None,
    permitted: Any = True,
) -> Acquired:
    """Collect a synthetic provider response with the runner, and save what the runner saves.

    ``drop`` leaves one planned circuit out of the submitted task. ``mapping=False`` leaves the
    compiled program out of the response. ``origin="probabilities"`` makes Braket compute the
    counts from device probabilities. ``short`` gives some circuits fewer shots. ``permitted``
    is the publication permission that the owner records in the attempt, or None for none.
    """
    folder.mkdir(parents=True, exist_ok=True)
    submitted_circuits = [c for c in plan.planned if c.name != drop]
    histograms = dict(plan.histograms)
    truth = plan.profile.model_copy(update={"unmodeled_error": TRUTH})
    for name, shots in (short or {}).items():
        circuit = next(c for c in plan.planned if c.name == name)
        sample = simulate(truth, [circuit], shots=shots, seed=12, run_at=RUN_AT)
        histograms[name] = dict(sample.circuits[0].counts)
    result = SimpleNamespace(
        task_metadata=SimpleNamespace(
            createdAt=RUN_AT,
            endedAt=RUN_AT + timedelta(minutes=3),
            deviceParameters={"errorMitigation": None},
        ),
        entries=[
            _entry(c, histograms[c.name], origin=origin, mapping=mapping)
            for c in submitted_circuits
        ],
    )
    response = {
        "braketSchemaHeader": {"name": "braket.task_result.program_set_task_result"},
        "entries": [
            {"counts": histograms[c.name], "measuredQubits": list(c.qubits)}
            for c in submitted_circuits
        ],
    }
    task = _ProviderTask(TASK, result, response)

    arn = braket_runner.GARNET
    pre_meta = {
        "sha256": "a1" * 32,
        "device_sha256": "b2" * 32,
        "retrieved_at": (RUN_AT - timedelta(minutes=5)).isoformat(),
    }
    batch = SimpleNamespace(
        profile=plan.profile,
        planned=plan.planned,
        series=plan.series,
        program_set=True,
        shots=SHOTS,
        cost="29.30",
    )
    manifest_sha256 = "c3" * 32
    identity = braket_runner._identity(
        batch,
        manifest_sha256,
        pre_meta,
        slot_id=SLOT,
        scheduled_role=scheduled_role,
        replaces_date=None,
    )
    submitted = braket_runner.Submitted(
        arn,
        False,
        plan.profile,
        plan.planned,
        SHOTS,
        True,
        ((TASK, tuple(c.name for c in submitted_circuits)),),
        True,
        manifest_sha256=manifest_sha256,
        pre_capture={"file": "run.device-pre.json", **pre_meta},
        identity=identity,
    )
    attempt_path = folder / "run.attempt.json"
    target = SimpleNamespace(name=braket_runner.device_name(arn), arn=arn)
    record = braket_runner._attempt_record(
        batch=batch,
        target=target,
        manifest_sha256=manifest_sha256,
        manifest_path=folder / "run.manifest.json",
        pre_meta=pre_meta,
        pre_path=folder / "run.device-pre.json",
        planned_at=RUN_AT - timedelta(minutes=4),
        identity=identity,
    )
    attempt_path.write_bytes(braket_runner._canonical_json(record))

    saved: list[bytes] = []
    ran = braket_runner.collect([task], submitted, saved.append)
    # The runner saves the provider response before the SDK result, then with the SDK summary.
    first, raw = saved
    assert json.loads(first)["tasks"][0]["provider_response"]["available"] is True
    measured = braket_runner.counts_file(
        plan.profile,
        submitted,
        ran,
        "amazon-braket-sdk 1.0",
        None,
        calibration_binding="bound",
        raw_response={"file": "run.raw-response.json", "sha256": hashlib.sha256(raw).hexdigest()},
        device_capture={
            "pre": {"file": "run.device-pre.json", **pre_meta},
            "post": {"file": "run.device-post.json", **pre_meta},
            "post_history": [],
        },
    )
    measured.save(folder / "run.counts.json")
    plan.profile.save(folder / "run.profile.json")
    complete = len(ran.counts) == len(submitted.planned)
    assert braket_runner._update_attempt(
        attempt_path,
        {
            "status": "collected" if complete else "partial",
            "completion": "complete" if complete else "partial",
            "counts_file": "run.counts.json",
            "counts_sha256": measured.sha256,
            "calibration_binding": "bound",
            "failed_circuits": [f["circuit"] for f in ran.failed],
            "execution_order": "unknown",
            **({} if permitted is None else {"publication_permitted": permitted}),
        },
    )
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    return Acquired(measured, attempt, raw, folder)


def _summary(table: dict[str, Any]) -> tuple[int, int]:
    return table["summary"]["count_1_vendors"], table["summary"]["count_2_vendors"]


def _device(table: dict[str, Any]) -> dict[str, int]:
    stats = table["summary"]["per_device"]["iqm_garnet"]
    return {key: stats[key] for key in ("attempted", "acquired", "qualified")}


def _invoke(*args: str) -> Result:
    result = runner.invoke(app, list(args), env={"COLUMNS": "80"})
    assert result.exit_code == 0, result.output
    return result


def _json(*args: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_invoke(*args, "--json").stdout)
    return data


# The positive control ---------------------------------------------------------------------


@dataclass(frozen=True)
class Positive:
    run: Acquired
    result: Comparison
    table: dict[str, Any]


@pytest.fixture(scope="module")
def positive(plan: Plan, tmp_path_factory: pytest.TempPathFactory) -> Positive:
    run = acquire(plan, tmp_path_factory.mktemp("positive"))
    result = plan.profile.compare(load_counts(run.counts_path))
    return Positive(run, result, table_script.build(run.folder))


def test_the_runner_saves_the_provider_response_and_the_series_before_any_score(
    plan: Plan, positive: Positive
) -> None:
    raw = json.loads(positive.run.raw_response)
    assert raw["kind"] == "raw_provider_response"
    (task,) = raw["tasks"]
    assert task["provider_response"]["available"] is True
    response = task["provider_response"]
    assert response["parsed"]["entries"][0]["counts"]
    assert hashlib.sha256(response["raw_text"].encode("utf-8")).hexdigest() == response["sha256"]
    options = positive.run.counts.execution.options
    recorded = json.loads(json.dumps(options["series"]))
    assert recorded == {**plan.series, "execution_order": "unknown"}
    assert positive.run.attempt["series"] == plan.series
    assert [c.name for c in positive.run.counts.circuits] == plan.series["logical_circuits"]
    assert [e["circuit"] for e in options["entries"]] == [c.name for c in plan.planned]
    assert (options["slot_id"], options["scheduled_role"]) == (SLOT, "scheduled")


def test_every_layer_agrees_that_the_positive_control_qualifies(positive: Positive) -> None:
    result = positive.result
    qual = result.qualification
    assert qual is not None
    assert (qual.evidence_class, qual.count_origin, qual.route) == (
        "A",
        "per_shot",
        "braket_program_set",
    )
    assert (qual.calibration_binding, qual.completion, qual.device_type) == (
        "bound",
        "complete",
        "qpu",
    )
    assert qual.interval_eligible is True and qual.ineligible_reasons == ()
    assert isinstance(result.gates, ErrorFactor) and isinstance(result.readout, ErrorFactor)
    assert result.gates.low is not None and result.gates.high is not None
    assert result.p_value is not None
    assert result.held_out is not None and result.held_out.circuits_scored >= 2
    assert result.held_out.log_gain is not None

    (row,) = positive.table["rows"]
    assert row["interval_eligible"] is True and row["ineligible_reasons"] == []
    assert row["run_counts"] == positive.run.counts.sha256
    assert row["attempt_id"] == positive.run.attempt["attempt_id"]
    assert row["scheduled_role"] == "scheduled"
    for key in ("evidence_class", "count_origin", "calibration_binding", "completion", "route"):
        assert row[key] == getattr(qual, key), key
    assert row["gates"]["factor"] == pytest.approx(result.gates.factor, rel=1e-5)
    assert row["held_out"]["circuits"] == len(result.held_out.circuits)
    assert _summary(positive.table) == (1, 1)
    assert positive.table["summary"]["count_2_vendor_names"] == ["iqm"]
    assert _device(positive.table) == ONE


def test_nv_compare_text_and_json_agree_with_the_python_result(positive: Positive) -> None:
    profile, counts = str(positive.run.profile_path), str(positive.run.counts_path)
    text = _invoke("compare", profile, counts).stdout
    assert "evidence        class A (per-shot)" in text
    assert "95% interval" in text
    assert "held-out        log gain +" in text
    data = _json("compare", profile, counts)
    expected = positive.result.to_dict()
    assert data["qualification"] == expected["qualification"]
    assert data["qualification"]["interval_eligible"] is True
    assert data["gates"] == expected["gates"]
    assert data["held_out"]["circuits_scored"] == expected["held_out"]["circuits_scored"]
    assert data["p_value"] == expected["p_value"]


def test_nv_score_keeps_its_diagnostics_and_names_no_winner_on_class_a(
    plan: Plan, positive: Positive, tmp_path: Path
) -> None:
    counts = load_counts(positive.run.counts_path)
    factors = plan.profile.model_copy(update={"unmodeled_error": TRUTH})
    ranking = rank(
        [("calibration", plan.profile.score(counts)), ("factors", factors.score(counts))]
    )
    for _, forecast in ranking.models:
        assert forecast.evidence_class == "A"
        assert forecast.training_overlap is None
    (test,) = ranking.tests
    assert test.better == "neither"
    assert test.log.reason in DESCRIPTIVE_REASONS
    assert test.log.p_value is not None and test.quadratic.p_value is not None

    factors_path = tmp_path / "factors.profile.json"
    factors.save(factors_path)
    refs = (str(positive.run.profile_path), str(factors_path), str(positive.run.counts_path))
    text = _invoke("score", *refs).stdout
    assert "evidence class A (per-shot)" in text
    assert "note on" not in text
    data = _json("score", *refs)
    (pair,) = data["paired"]
    assert pair["better"] == "neither"
    assert pair["log"]["p_value"] is not None
    assert pair["log"]["diagnostic"] == "approximate_normal"
    assert {m["evidence_class"] for m in data["models"]} == {"A"}


def test_the_site_status_reads_the_counts_of_the_written_table(
    positive: Positive, tmp_path: Path
) -> None:
    written = table_script.write(positive.table, tmp_path / "table", "Realism table")
    for path, data in written.items():
        path.write_bytes(data)
    saved = json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))
    assert saved["summary"] == positive.table["summary"]
    assert "| qualified |" in (tmp_path / "table.md").read_text(encoding="utf-8")
    build_site = _load_script("build_site")
    shown = build_site.hardware_status(saved)
    assert (len(shown["count1"]), len(shown["count2"])) == (1, 1)
    assert shown["weekly"] == 1 and shown["qualified"] == 1
    rendered = build_site.status_html(shown)
    assert "Count 1" in rendered and "Count 2" in rendered and "1 of them qualify" in rendered


# Negative controls: each removes one fact of the positive control -------------------------


def _assert_blocked(table: dict[str, Any], *reasons: str) -> dict[str, Any]:
    (row,) = table["rows"]
    assert row["interval_eligible"] is False
    for reason in reasons:
        assert reason in row["ineligible_reasons"], row["ineligible_reasons"]
    assert table["summary"]["count_2_vendors"] == 0
    assert table["summary"]["per_device"]["iqm_garnet"]["qualified"] == 0
    return row


def test_a_planned_circuit_missing_from_the_submission_blocks_qualification(
    plan: Plan, tmp_path: Path
) -> None:
    train = next(c.name for c in plan.planned if role(c.name) == "train")
    run = acquire(plan, tmp_path, drop=train)
    assert train not in {c.name for c in run.counts.circuits}
    assert run.attempt["completion"] == "partial"
    qual = qualify_run(run.counts, factors_identified=True, attempt=run.attempt)
    assert {"missing_planned_circuit", "incomplete_run"} <= set(qual.ineligible_reasons)
    assert qual.completion == "partial" and qual.interval_eligible is False
    row = _assert_blocked(table_script.build(tmp_path), "missing_planned_circuit", "incomplete_run")
    assert row["completion"] == "partial"


def test_counts_without_the_executed_mapping_block_qualification(
    plan: Plan, tmp_path: Path
) -> None:
    run = acquire(plan, tmp_path, mapping=False)
    entries = run.counts.execution.options["entries"]
    assert all(entry["executed_qubits"] is None for entry in entries)
    qual = qualify_run(run.counts, factors_identified=True)
    assert "missing_executed_mapping" in qual.ineligible_reasons
    assert qual.interval_eligible is False
    _assert_blocked(table_script.build(tmp_path), "missing_executed_mapping")


def test_an_entry_with_fewer_than_95_percent_of_its_shots_blocks_qualification(
    plan: Plan, tmp_path: Path
) -> None:
    train = next(c.name for c in plan.planned if role(c.name) == "train")
    run = acquire(plan, tmp_path, short={train: 400})
    entry = next(e for e in run.counts.execution.options["entries"] if e["circuit"] == train)
    assert (entry["requested_shots"], entry["acquired_shots"]) == (SHOTS, 400)
    assert "shot_shortfall" in qualify_run(run.counts, factors_identified=True).ineligible_reasons
    _assert_blocked(table_script.build(tmp_path), "shot_shortfall")


def _with_options(counts: MeasuredCounts, **options: Any) -> MeasuredCounts:
    data = counts.to_dict()
    data["execution"]["options"] |= options
    return MeasuredCounts.model_validate(data)


@pytest.mark.parametrize(("default_shots", "short"), [(1894, False), (1895, True), (1800, False)])
def test_a_default_shots_request_counts_at_exactly_95_percent(
    positive: Positive, default_shots: int, short: bool
) -> None:
    data = positive.run.counts.to_dict()
    options = data["execution"]["options"]
    del options["shots"]
    for entry in options["entries"]:
        del entry["requested_shots"]
    options["default_shots"] = default_shots
    reasons = qualify_run(
        MeasuredCounts.model_validate(data), factors_identified=True
    ).ineligible_reasons
    assert ("shot_shortfall" in reasons) is short
    assert (100 * SHOTS < 95 * default_shots) is short
    assert "unreconciled_attempt" not in reasons


def test_an_entry_request_has_precedence_over_a_run_default(positive: Positive) -> None:
    counts = _with_options(positive.run.counts, default_shots=1895)
    reasons = qualify_run(counts, factors_identified=True).ineligible_reasons
    assert "shot_shortfall" not in reasons
    assert "unreconciled_attempt" not in reasons


@pytest.mark.parametrize("acquired", [SHOTS // 2, "half", None])
def test_a_provider_total_below_the_histogram_blocks_qualification(
    positive: Positive, acquired: Any
) -> None:
    data = positive.run.counts.to_dict()
    options = data["execution"]["options"]
    for entry in options["entries"]:
        del entry["requested_shots"], entry["acquired_shots"]
    options["acquired_shots"] = acquired
    reasons = qualify_run(
        MeasuredCounts.model_validate(data), factors_identified=True
    ).ineligible_reasons
    if acquired == SHOTS // 2:
        assert "shot_shortfall" in reasons
    assert "unreconciled_attempt" in reasons


def test_a_hardware_row_without_its_attempt_record_earns_no_count_2(
    positive: Positive, tmp_path: Path
) -> None:
    positive.run.counts.save(tmp_path / "run.counts.json")
    (tmp_path / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    # Without the attempt record, no record gives publication permission either.
    public = table_script.build(tmp_path)
    assert public["rows"] == []
    assert _summary(public) == (0, 0)
    table = table_script.build(tmp_path, include_unpermitted=True)
    (row,) = table["rows"]
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert _summary(table) == (0, 0)


def test_corroborated_per_shot_entries_keep_class_a_beside_secondary_vectors(
    positive: Positive,
) -> None:
    data = positive.run.counts.to_dict()
    by_name = {c["name"]: c for c in data["circuits"]}
    for entry in data["execution"]["options"]["entries"]:
        circuit = by_name[entry["circuit"]]
        entry["probabilities"] = {k: v / circuit["shots"] for k, v in circuit["counts"].items()}
    counts = MeasuredCounts.model_validate(data)
    qual = qualify_run(counts, factors_identified=True)
    assert (qual.evidence_class, qual.interval_eligible) == ("A", True), qual.ineligible_reasons

    for entry in data["execution"]["options"]["entries"]:
        entry["flags"] = {}
    bare = qualify_run(MeasuredCounts.model_validate(data), factors_identified=True)
    assert bare.evidence_class == "C"
    assert "class_b_unsupported_for_route" in bare.ineligible_reasons


def test_a_shortfall_of_400_of_1250_default_shots_blocks_qualification(
    positive: Positive,
) -> None:
    data = positive.run.counts.to_dict()
    options = data["execution"]["options"]
    del options["shots"], options["entries"]
    options |= {"default_shots": 1250, "executed_qubits": {}}
    for circuit in data["circuits"]:
        options["executed_qubits"][circuit["name"]] = circuit["qubits"]
    data["circuits"][0]["counts"] = {"0000": 400}
    data["circuits"][0]["shots"] = 400
    counts = MeasuredCounts.model_validate(data)
    assert "shot_shortfall" in qualify_run(counts, factors_identified=True).ineligible_reasons


@pytest.mark.parametrize(
    "names",
    [
        ("m-run", "a-half", "z-half", "b-copy.counts.json.gz", "y-copy"),
        ("z-run", "m-half", "a-half", "y-copy.counts.json.gz", "b-copy"),
        ("a-run", "y-half", "z-half", "m-copy.counts.json.gz", "n-copy"),
    ],
    ids=["original_in_the_middle", "original_last", "original_first"],
)
def test_copies_and_halves_of_the_run_count_one_qualified_acquisition(
    positive: Positive, tmp_path: Path, names: tuple[str, ...]
) -> None:
    counts = positive.run.counts
    first, second = counts.split(0.5, seed=1)
    for item, name in zip((counts, first, second, counts, counts), names, strict=True):
        path = tmp_path / (name if name.endswith(".gz") else f"{name}.counts.json")
        item.save(path)
        stem = path.name.removesuffix(".gz").removesuffix(".json").removesuffix(".counts")
        (tmp_path / f"{stem}.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    gz = next(tmp_path.glob("*.counts.json.gz"))
    assert gzip.decompress(gz.read_bytes())
    (tmp_path / "run.attempt.json").write_text(json.dumps(positive.run.attempt), encoding="utf-8")
    table = table_script.build(tmp_path)
    (row,) = table["rows"]
    assert row["run_counts"] == counts.sha256
    assert row["interval_eligible"] is True, row["ineligible_reasons"]
    assert _device(table) == ONE
    assert _summary(table) == (1, 1)


@pytest.mark.parametrize(
    ("scheduled_role", "count_1"),
    [("trial", 0), ("early", 1), ("main", 0)],
)
def test_a_role_outside_the_scheduled_series_never_enters_count_2(
    plan: Plan, tmp_path: Path, scheduled_role: str, count_1: int
) -> None:
    run = acquire(plan, tmp_path, scheduled_role=scheduled_role)
    assert run.attempt["scheduled_role"] == scheduled_role
    table = table_script.build(tmp_path)
    (row,) = table["rows"]
    assert row["interval_eligible"] is False
    assert row["scheduled_role"] == ("unknown" if scheduled_role == "main" else scheduled_role)
    if scheduled_role == "main":
        assert "unknown_cohort" in row["ineligible_reasons"]
    assert _summary(table) == (count_1, 0)


def test_counts_that_braket_computed_from_probabilities_stay_descriptive_everywhere(
    plan: Plan, tmp_path: Path
) -> None:
    run = acquire(plan, tmp_path, origin="probabilities")
    assert {e["count_origin"] for e in run.counts.execution.options["entries"]} == {"probabilities"}
    result = plan.profile.compare(load_counts(run.counts_path))
    qual = result.qualification
    assert qual is not None and qual.evidence_class == "C"
    assert {"class_b_unsupported_for_route", "class_c_origin"} <= set(qual.ineligible_reasons)
    assert qual.suppress_inference and not qual.interval_eligible
    assert result.p_value is None
    assert all(c.shot_noise_95 is None for c in result.circuits)
    for factor in (result.gates, result.readout):
        assert getattr(factor, "low", None) is None and getattr(factor, "high", None) is None

    profile, counts = str(run.profile_path), str(run.counts_path)
    text = _invoke("compare", profile, counts).stdout
    assert f"evidence        {CLASS_C_TEXT}" in text
    assert "95% interval" not in text and "noise TVD 95%" not in text
    data = _json("compare", profile, counts)
    assert data["p_value"] is None
    assert data["qualification"]["evidence_class"] == "C"
    assert all(c["shot_noise_95"] is None for c in data["circuits"])
    for axis in ("gates", "readout"):
        assert data[axis].get("low") is None and data[axis].get("high") is None

    factors = plan.profile.model_copy(update={"unmodeled_error": TRUTH})
    factors_path = tmp_path / "factors.profile.json"
    factors.save(factors_path)
    scored = rank(
        [("calibration", plan.profile.score(run.counts)), ("factors", factors.score(run.counts))]
    )
    assert all(f.p_value is None for _, f in scored.models)
    (test,) = scored.tests
    for rule in (test.log, test.quadratic):
        assert (rule.p_value, rule.standard_error, rule.z) == (None, None, None)
        assert rule.better == "neither"
    assert test.log.reason == "class_c_hardware"
    pair = _json("score", profile, str(factors_path), counts)["paired"][0]
    assert pair["log"]["p_value"] is None and pair["quadratic"]["p_value"] is None
    assert pair["better"] == "neither"

    row = _assert_blocked(
        table_script.build(tmp_path), "class_b_unsupported_for_route", "class_c_origin"
    )
    assert row["evidence_class"] == "C" and row["p_value"] is None
    for axis in ("gates", "readout"):
        assert row[axis].get("low") is None and row[axis].get("high") is None


def test_a_fit_scored_on_its_own_counts_shows_the_training_improvement_only(
    positive: Positive, tmp_path: Path
) -> None:
    counts = positive.run.counts
    fitted = positive.result.fitted_profile()
    reused = fitted.score(counts)
    assert reused.training_overlap == "reused"
    scored = rank([("calibration", positive.result.profile.score(counts)), ("fitted", reused)])
    (test,) = scored.tests
    assert test.log.reason == "training_reuse"
    assert test.better == "neither"
    for rule in (test.log, test.quadratic):
        assert (rule.p_value, rule.standard_error, rule.z) == (None, None, None)

    fitted_path = tmp_path / "fitted.profile.json"
    fitted.save(fitted_path)
    refs = (str(positive.run.profile_path), str(fitted_path), str(positive.run.counts_path))
    assert "fitted on shots of these counts" in " ".join(_invoke("score", *refs).stdout.split())
    pair = _json("score", *refs)["paired"][0]
    assert (pair["reason"], pair["better"]) == ("training_reuse", "neither")
    assert pair["log"]["p_value"] is None


def test_a_fit_on_one_half_scores_the_other_half_as_an_independent_test(
    plan: Plan, positive: Positive
) -> None:
    first, second = positive.run.counts.split(0.5, seed=1)
    fitted = plan.profile.compare(first).fitted_profile()
    assert fitted.score(first).training_overlap == "reused"
    held_out = fitted.score(second)
    assert held_out.training_overlap is None
    (test,) = rank([("calibration", plan.profile.score(second)), ("fitted", held_out)]).tests
    assert test.log.reason != "training_reuse"
    assert test.log.p_value is not None
    assert test.better == "neither"


# Round 2: the attempt must prove the physical run, and every public output needs permission ---


_DROP = object()


def _rebuilt(
    positive: Positive, folder: Path, counts: MeasuredCounts | None = None, **changes: Any
) -> dict[str, Any]:
    """The table of a folder with ``counts`` and the attempt record of the positive control.

    The attempt names the counts by their digest, with ``changes`` applied. ``_DROP`` removes
    a field.
    """
    folder.mkdir(parents=True, exist_ok=True)
    counts = counts or positive.run.counts
    counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    attempt = dict(positive.run.attempt) | {"counts_sha256": counts.sha256} | changes
    attempt = {key: value for key, value in attempt.items() if value is not _DROP}
    (folder / "run.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")
    return table_script.build(folder)


def _changed(counts: MeasuredCounts, **options: Any) -> MeasuredCounts:
    data = counts.to_dict()
    for key, value in options.items():
        if value is _DROP:
            data["execution"]["options"].pop(key, None)
        else:
            data["execution"]["options"][key] = value
    return MeasuredCounts.model_validate(data)


def _entries(counts: MeasuredCounts, **fields: Any) -> MeasuredCounts:
    data = counts.to_dict()
    for entry in data["execution"]["options"]["entries"]:
        for key, value in fields.items():
            if value is _DROP:
                entry.pop(key, None)
            else:
                entry[key] = value
    return MeasuredCounts.model_validate(data)


def test_the_rebuilt_positive_control_still_qualifies(positive: Positive, tmp_path: Path) -> None:
    assert _summary(_rebuilt(positive, tmp_path)) == (1, 1)


def test_an_attempt_that_names_only_the_design_proves_no_physical_run(
    positive: Positive, tmp_path: Path
) -> None:
    positive.run.counts.save(tmp_path / "run.counts.json")
    (tmp_path / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    design = {
        "manifest_sha256": positive.run.attempt["manifest_sha256"],
        "status": "collected",
        "publication_permitted": True,
    }
    (tmp_path / "run.attempt.json").write_text(json.dumps(design), encoding="utf-8")
    # Without a physical link, the design-only attempt transfers neither Count 1 nor Count 2.
    table = table_script.build(tmp_path)
    assert table["rows"] == [] and _summary(table) == (0, 0)
    private = table_script.build(tmp_path, include_unpermitted=True)
    (priv_row,) = private["rows"]
    assert "unreconciled_attempt" in priv_row["ineligible_reasons"]
    assert priv_row["interval_eligible"] is False

    # Even when the counts themselves carry permission, a design-only attempt still blocks Count 2.
    perm_dir = tmp_path / "self_permitted"
    perm_dir.mkdir()
    _changed(positive.run.counts, publication_permitted=True).save(perm_dir / "run.counts.json")
    (perm_dir / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    (perm_dir / "run.attempt.json").write_text(json.dumps(design), encoding="utf-8")
    perm_table = table_script.build(perm_dir)
    (row,) = perm_table["rows"]
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert _summary(perm_table) == (1, 0)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"device": "aqt_ibex-q1", "device_arn": braket_runner.IBEX},
            "contradictory_attempt",
        ),
        ({"profile_fingerprint": "0" * 64}, "contradictory_attempt"),
        ({"raw_device_sha256": "0" * 64}, "contradictory_attempt"),
        ({"route": "braket_single_task"}, "contradictory_attempt"),
        ({"requested_shots": 10 * SHOTS}, "contradictory_attempt"),
        ({"status": "submitted"}, "incomplete_run"),
    ],
    ids=["device", "fingerprint", "raw_device", "route", "requested_shots", "submitted"],
)
def test_an_attempt_that_disagrees_on_the_execution_earns_no_count_2(
    positive: Positive, tmp_path: Path, changes: dict[str, Any], reason: str
) -> None:
    row = _assert_blocked(_rebuilt(positive, tmp_path, **changes), reason)
    assert row["run_counts"] == positive.run.counts.sha256


@pytest.mark.parametrize("permitted", [None, False, "pending"], ids=["none", "denied", "pending"])
def test_a_run_without_explicit_permission_stays_out_of_every_public_output(
    plan: Plan, tmp_path: Path, permitted: Any
) -> None:
    run = acquire(plan, tmp_path, permitted=permitted)
    table = table_script.build(tmp_path)
    assert table["rows"] == []
    assert _summary(table) == (0, 0)
    assert table["summary"]["per_device"] == {}
    page = table_script.markdown(table, "Realism table")
    assert "iqm_garnet" not in page and run.counts.sha256 not in json.dumps(table)
    shown = _load_script("build_site").hardware_status(table)
    assert (shown["weekly"], shown["qualified"], shown["latest"]) == (0, 0, None)
    private = table_script.build(tmp_path, include_unpermitted=True)
    assert private["summary"]["per_device"]["iqm_garnet"]["acquired"] == 1


def test_flags_that_deny_per_shot_counts_give_class_c_without_a_vector(
    positive: Positive, tmp_path: Path
) -> None:
    flags = {"measurements_from_device": False, "probabilities_from_device": True}
    counts = _entries(positive.run.counts, flags=flags)
    table = _rebuilt(positive, tmp_path, counts)
    row = _assert_blocked(table, "class_b_unsupported_for_route", "class_c_origin")
    assert row["evidence_class"] == "C" and row["p_value"] is None
    assert _summary(table) == (1, 0)


def test_a_recorded_route_never_hides_the_braket_program_set(
    positive: Positive, tmp_path: Path
) -> None:
    counts = _changed(positive.run.counts, route="ibm_open")
    row = _assert_blocked(_rebuilt(positive, tmp_path, counts), "contradictory_attempt")
    assert row["route"] == "braket_program_set"


def test_a_run_total_below_the_entry_totals_is_a_shortfall_and_a_contradiction(
    positive: Positive, tmp_path: Path
) -> None:
    counts = _changed(positive.run.counts, acquired_shots=SHOTS // 2)
    _assert_blocked(_rebuilt(positive, tmp_path, counts), "shot_shortfall", "contradictory_attempt")


def test_a_run_without_a_recorded_mitigation_state_is_class_c(
    positive: Positive, tmp_path: Path
) -> None:
    counts = _changed(_entries(positive.run.counts, mitigation=None), mitigation=_DROP)
    row = _assert_blocked(
        _rebuilt(positive, tmp_path, counts), "missing_entry_provenance", "class_c_origin"
    )
    assert row["evidence_class"] == "C"


@pytest.mark.parametrize(
    "options",
    [{"series": _DROP}, {"slot_id": _DROP}, {"series": {"rule": "nv_paid_series_1"}}],
    ids=["no_series", "no_slot", "no_tests"],
)
def test_a_braket_main_run_without_its_locked_series_earns_no_count_2(
    positive: Positive, tmp_path: Path, options: dict[str, Any]
) -> None:
    counts = _changed(positive.run.counts, **options)
    table = _rebuilt(positive, tmp_path, counts, series=_DROP, slot_id=_DROP)
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)


# Round 3: physical links, entry states and shot totals, and the full locked series ----------


@pytest.mark.parametrize(
    "attempt",
    [
        {"status": "collected", "publication_permitted": True, "manifest_sha256": "<manifest>"},
        {"status": "collected"},
    ],
    ids=["manifest_only", "status_only"],
)
def test_a_direct_row_with_an_attempt_that_names_no_physical_run_earns_no_count_2(
    positive: Positive, attempt: dict[str, Any]
) -> None:
    if attempt.get("manifest_sha256") == "<manifest>":
        attempt = attempt | {"manifest_sha256": positive.run.attempt["manifest_sha256"]}
    built = table_script.row(
        positive.run.counts, positive.result, scheduled_role="scheduled", attempt=attempt
    )
    assert "unreconciled_attempt" in built["ineligible_reasons"]
    assert built["interval_eligible"] is False
    summary = table_script.summary_counts([built | {"publication_permitted": True}])
    assert (summary["count_1_vendors"], summary["count_2_vendors"]) == (1, 0)

    control = table_script.row(
        positive.run.counts,
        positive.result,
        scheduled_role="scheduled",
        attempt=positive.run.attempt,
    )
    assert control["interval_eligible"] is True, control["ineligible_reasons"]
    assert table_script.summary_counts([control])["count_2_vendors"] == 1


@pytest.mark.parametrize(
    ("fields", "reasons"),
    [
        ({"status": "pending"}, ("incomplete_run",)),
        ({"status": "error"}, ("incomplete_run",)),
        ({"status": "canceled"}, ("incomplete_run",)),
        ({"provider_shots": 100}, ("contradictory_attempt", "shot_shortfall")),
        ({"histogram_shots": 100}, ("contradictory_attempt",)),
    ],
    ids=["pending", "error", "canceled", "provider_shots", "histogram_shots"],
)
def test_an_entry_that_proves_no_complete_run_of_its_shots_earns_no_count_2(
    positive: Positive, tmp_path: Path, fields: dict[str, Any], reasons: tuple[str, ...]
) -> None:
    counts = _entries(positive.run.counts, **fields)
    table = _rebuilt(positive, tmp_path, counts)
    _assert_blocked(table, *reasons)
    assert _summary(table) == (1, 0)


def test_the_table_derives_the_series_seeds_as_the_runner_does() -> None:
    for arn in (braket_runner.GARNET, braket_runner.FORTE):
        for slot in (SLOT, "rigetti-d2", "x"):
            assert table_script.series_seeds(arn, slot) == braket_runner.series_seeds(arn, slot)
    assert table_script.SERIES_RULE == braket_runner.SERIES_RULE


def _locked_series(positive: Positive) -> dict[str, Any]:
    series = dict(positive.run.counts.execution.options["series"])
    series.pop("execution_order", None)
    return series


def _shuffled(count: int) -> tuple[list[int], list[int]]:
    permutation = [(i + 1) % count for i in range(count)]
    inverse = [0] * count
    for position, index in enumerate(permutation):
        inverse[index] = position
    return permutation, inverse


def _series_cases(positive: Positive) -> dict[str, dict[str, Any]]:
    series = _locked_series(positive)
    names = [c.name for c in positive.run.counts.circuits]
    count = len(names)
    permutation, inverse = _shuffled(count)
    train = [n for n in names if role(n) == "train"]
    return {
        "training_tests": {"fixed_test": train[0], "fresh_test": train[1]},
        "negative_fresh_seed": {"fresh_seed": -15},
        "other_fresh_seed": {"fresh_seed": series["fresh_seed"] + 1},
        "other_order_seed": {"order_seed": series["order_seed"] + 1},
        "no_rule": {"rule": None},
        "other_rule": {"rule": "nv_paid_series_0"},
        "bool_fixed_seed": {"fixed_seed": True},
        "other_fixed_seed": {"fixed_seed": 3},
        "swapped_tests": {"fixed_test": series["fresh_test"], "fresh_test": series["fixed_test"]},
        "other_permutation": {"permutation": permutation, "inverse_permutation": inverse},
        "reversed_logical": {"logical_circuits": list(reversed(series["logical_circuits"]))},
        "no_logical": {"logical_circuits": None},
        "review_record": {
            "rule": None,
            "fixed_seed": None,
            "fresh_seed": None,
            "order_seed": None,
            "logical_circuits": None,
            "fixed_test": "readout",
            "fresh_test": "readout_1",
            "permutation": list(range(count)),
            "inverse_permutation": list(range(count)),
        },
    }


SERIES_CASES = [
    "training_tests",
    "negative_fresh_seed",
    "other_fresh_seed",
    "other_order_seed",
    "no_rule",
    "other_rule",
    "bool_fixed_seed",
    "other_fixed_seed",
    "swapped_tests",
    "other_permutation",
    "reversed_logical",
    "no_logical",
    "review_record",
]


@pytest.mark.parametrize("case", SERIES_CASES)
def test_a_false_record_of_the_locked_series_earns_no_count_2(
    positive: Positive, tmp_path: Path, case: str
) -> None:
    changes = _series_cases(positive)[case]
    series = {
        key: value
        for key, value in (_locked_series(positive) | changes).items()
        if value is not None
    }
    counts = _changed(positive.run.counts, series=series | {"execution_order": "unknown"})
    # The attempt records the same false series, so only the series check can block the run.
    table = _rebuilt(positive, tmp_path, counts, series=series)
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)


def test_a_series_test_beside_another_held_out_circuit_earns_no_count_2(
    plan: Plan, positive: Positive, tmp_path: Path
) -> None:
    series = _locked_series(positive)
    extra = next(
        c
        for c in suite(plan.profile, fresh=series["fresh_seed"])
        if role(c.name) == "test_near"
        and len(c.qubits) <= MAX_QUBITS
        and c.name not in series["logical_circuits"]
    )
    data = positive.run.counts.to_dict()
    sampled = simulate(plan.profile, [extra], shots=SHOTS, seed=13, run_at=RUN_AT)
    data["circuits"].append(sampled.to_dict()["circuits"][0])
    counts = MeasuredCounts.model_validate(data)
    _assert_blocked(_rebuilt(positive, tmp_path, counts), "unreconciled_attempt")


@pytest.mark.parametrize(
    "attempt_series",
    ["dropped", "other_order_seed", "other_fresh_test"],
)
def test_an_attempt_that_records_another_series_earns_no_count_2(
    positive: Positive, tmp_path: Path, attempt_series: str
) -> None:
    series = _locked_series(positive)
    changed: Any = {
        "dropped": _DROP,
        "other_order_seed": series | {"order_seed": series["order_seed"] + 1},
        "other_fresh_test": series | {"fresh_test": series["fixed_test"]},
    }[attempt_series]
    table = _rebuilt(positive, tmp_path, series=changed)
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)
    if attempt_series != "dropped":
        assert "contradictory_attempt" in table["rows"][0]["ineligible_reasons"]


def test_the_positive_control_records_the_full_series_in_the_counts_and_the_attempt(
    positive: Positive,
) -> None:
    series = _locked_series(positive)
    assert set(series) >= {
        "rule",
        "fixed_seed",
        "fresh_seed",
        "order_seed",
        "fixed_test",
        "fresh_test",
        "logical_circuits",
        "permutation",
        "inverse_permutation",
    }
    assert positive.run.attempt["series"] == json.loads(json.dumps(series))
    assert table_script._series_locked(positive.run.counts, positive.run.attempt)


# Round 4: the series plan, copies of the series, and the identity of the returned task -------


def test_a_series_that_names_a_circuit_the_run_never_submitted_earns_no_count_2(
    positive: Positive, tmp_path: Path
) -> None:
    from noisevault.design import permute_circuits

    series = _locked_series(positive)
    assert "deep_d8_s0" not in series["logical_circuits"]
    logical = [*series["logical_circuits"], "deep_d8_s0"]
    _, permutation, inverse = permute_circuits(logical, series["order_seed"])
    series |= {
        "logical_circuits": logical,
        "permutation": list(permutation),
        "inverse_permutation": list(inverse),
    }
    counts = _changed(positive.run.counts, series=series | {"execution_order": "unknown"})
    assert not table_script._series_locked(counts, series)
    table = _rebuilt(positive, tmp_path, counts, series=series)
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)


def test_a_plan_in_another_order_of_submission_earns_no_count_2(
    positive: Positive, tmp_path: Path
) -> None:
    planned = positive.run.counts.execution.options["planned_circuits"]
    counts = _changed(positive.run.counts, planned_circuits=list(reversed(planned)))
    assert not table_script._series_locked(counts, positive.run.attempt)
    table = _rebuilt(positive, tmp_path, counts)
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)


def test_a_partial_series_run_stays_a_recorded_partial_run(plan: Plan, tmp_path: Path) -> None:
    tests = (plan.series["fixed_test"], plan.series["fresh_test"])
    run = acquire(
        plan, tmp_path, drop=next(n for n in plan.series["logical_circuits"] if n not in tests)
    )
    assert table_script._series_locked(run.counts, run.attempt)
    (row,) = table_script.build(run.folder)["rows"]
    assert row["completion"] == "partial" and row["interval_eligible"] is False


@pytest.mark.parametrize("edited_first", [False, True], ids=["original_first", "edited_first"])
def test_copies_of_an_attempt_with_different_series_earn_no_count_2(
    positive: Positive, tmp_path: Path, edited_first: bool
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    positive.run.counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    original = dict(positive.run.attempt)
    edited = json.loads(json.dumps(original))
    edited["series"]["fresh_seed"] += 1
    pair = [edited, original] if edited_first else [original, edited]
    table = table_script.build(folder, attempts=pair)
    row = _assert_blocked(table, "contradictory_attempt")
    assert row["interval_eligible"] is False
    assert _summary(table) == (1, 0)


def test_a_task_that_returns_another_task_id_gives_no_credit(
    plan: Plan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _ProviderTask.__init__

    def wrong(self: _ProviderTask, task_id: str, result: Any, response: dict[str, Any]) -> None:
        other = task_id[:-1] + "2"
        result.task_metadata.id = other
        original(self, other, result, {**response, "taskMetadata": {"id": other}})

    monkeypatch.setattr(_ProviderTask, "__init__", wrong)
    saved: list[bytes] = []
    monkeypatch.setattr(
        braket_runner, "collect", _recording(braket_runner.collect, saved), raising=True
    )
    with pytest.raises(braket_runner.NoiseVaultError, match="returned task .*e2e-0002"):
        acquire(plan, tmp_path)
    raw = json.loads(saved[-1])
    (task,) = raw["tasks"]
    assert task["task"] == TASK
    assert task["returned_task_ids"] == [TASK[:-1] + "2"]
    response = task["provider_response"]
    assert response["parsed"]["taskMetadata"]["id"] == TASK[:-1] + "2"
    assert hashlib.sha256(response["raw_text"].encode("utf-8")).hexdigest() == response["sha256"]
    assert not (tmp_path / "run.counts.json").exists()
    assert _summary(table_script.build(tmp_path)) == (0, 0)
    private = table_script.build(tmp_path, include_unpermitted=True)
    assert _summary(private) == (0, 0)
    assert private["summary"]["per_device"]["iqm_garnet"]["acquired"] == 0


def _recording(collect: Any, saved: list[bytes]) -> Any:
    """``collect`` that also keeps every raw response file that it writes in ``saved``."""

    def wrapped(tasks: Any, submitted: Any, persist: Any = None, previous: Any = None) -> Any:
        def keep(data: bytes) -> None:
            saved.append(data)
            if persist is not None:
                persist(data)

        return collect(tasks, submitted, keep, previous)

    return wrapped


# Round 5: a restriction in selected counts, an unidentified task and the attempt's plan -------


def test_a_hardware_task_that_returns_no_task_id_gives_no_credit(
    plan: Plan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _ProviderTask.__init__

    def unnamed(self: _ProviderTask, task_id: str, result: Any, response: dict[str, Any]) -> None:
        original(self, task_id, result, response)
        del self.id

    monkeypatch.setattr(_ProviderTask, "__init__", unnamed)
    saved: list[bytes] = []
    monkeypatch.setattr(
        braket_runner, "collect", _recording(braket_runner.collect, saved), raising=True
    )
    with pytest.raises(braket_runner.NoiseVaultError, match="the provider returned no task id"):
        acquire(plan, tmp_path)
    raw = json.loads(saved[-1])
    (task,) = raw["tasks"]
    assert task["task"] == TASK and task["returned_task_ids"] == []
    response = task["provider_response"]
    assert response["available"] is True and "taskMetadata" not in response["parsed"]
    assert hashlib.sha256(response["raw_text"].encode("utf-8")).hexdigest() == response["sha256"]
    assert not (tmp_path / "run.counts.json").exists()
    assert _summary(table_script.build(tmp_path)) == (0, 0)
    private = table_script.build(tmp_path, include_unpermitted=True)
    assert _summary(private) == (0, 0)
    assert private["summary"]["per_device"]["iqm_garnet"]["acquired"] == 0


def test_an_attempt_that_records_another_order_of_submission_earns_no_count_2(
    positive: Positive, tmp_path: Path
) -> None:
    planned = positive.run.attempt["planned_circuits"]
    edited = dict(positive.run.attempt, planned_circuits=list(reversed(planned)))
    assert not table_script._series_locked(positive.run.counts, edited)
    table = _rebuilt(positive, tmp_path, planned_circuits=list(reversed(planned)))
    _assert_blocked(table, "unreconciled_attempt")
    assert _summary(table) == (1, 0)


@pytest.mark.parametrize("edited_first", [False, True], ids=["original_first", "edited_first"])
def test_copies_of_an_attempt_with_different_orders_of_submission_earn_no_count_2(
    positive: Positive, tmp_path: Path, edited_first: bool
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    positive.run.counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    original = dict(positive.run.attempt)
    edited = dict(original, planned_circuits=list(reversed(original["planned_circuits"])))
    pair = [edited, original] if edited_first else [original, edited]
    table = table_script.build(folder, attempts=pair)
    row = _assert_blocked(table, "contradictory_attempt")
    assert row["interval_eligible"] is False
    assert _summary(table) == (1, 0)


def _early_garnet(positive: Positive, folder: Path) -> tuple[MeasuredCounts, dict[str, Any]]:
    """The positive control as a permitted early run in ``folder``, and its attempt record."""
    folder.mkdir(parents=True, exist_ok=True)
    root = _changed(positive.run.counts, scheduled_role="early", publication_permitted=True)
    attempt = dict(positive.run.attempt) | {
        "scheduled_role": "early",
        "publication_permitted": True,
        "counts_sha256": root.sha256,
    }
    root.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    (folder / "run.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")
    return root, attempt


def _shown(table: dict[str, Any]) -> bool:
    """True when the Markdown or the site status names IQM Garnet."""
    build_site = _load_script("build_site")
    page = build_site.status_html(build_site.hardware_status(table))
    return "iqm_garnet" in table_script.markdown(table, "Table") or "iqm_garnet" in page


def test_a_denial_in_selected_counts_restricts_the_saved_row_and_the_root_run(
    positive: Positive, tmp_path: Path
) -> None:
    root, _ = _early_garnet(positive, tmp_path / "root")
    (saved,) = table_script.build(tmp_path / "root")["rows"]
    assert saved["scheduled_role"] == "early" and saved["publication_permitted"] is True
    part = _changed(root.select(["readout"]), publication_permitted=False)
    assert part.execution.options["attempt_id"] == root.execution.options["attempt_id"]

    # The selected counts alone restrict a saved row of their root run.
    alone = tmp_path / "alone"
    alone.mkdir()
    part.save(alone / "part.counts.json")
    public = table_script.build(alone, early_rows=[saved])
    assert public["rows"] == [] and "early_rows" not in public
    assert public["summary"]["count_1_vendors"] == 0 and not _shown(public)
    private = table_script.build(alone, early_rows=[saved], include_unpermitted=True)
    (kept,) = private["early_rows"]
    assert kept["publication_permitted"] is False
    stats = private["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"]) == (1, 1)

    # Beside the root counts and its permitted attempt, the selected counts restrict the root.
    part.save(tmp_path / "root" / "part.counts.json")
    public = table_script.build(tmp_path / "root")
    assert public["rows"] == [] and public["summary"]["count_1_vendors"] == 0
    assert not _shown(public)
    private = table_script.build(tmp_path / "root", include_unpermitted=True)
    (row,) = private["rows"]
    assert row["publication_permitted"] is False
    stats = private["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"]) == (1, 1)
    # A saved row of the run beside them stays restricted too.
    public = table_script.build(tmp_path / "root", early_rows=[saved])
    assert public["rows"] == [] and "early_rows" not in public and not _shown(public)


@pytest.mark.parametrize("deleted", ["parent_counts_sha256", "op"])
def test_a_damaged_lineage_subset_still_restricts_the_saved_row_and_never_counts_as_original(
    positive: Positive, tmp_path: Path, deleted: str
) -> None:
    root, _ = _early_garnet(positive, tmp_path / "root")
    (saved,) = table_script.build(tmp_path / "root")["rows"]
    saved = dict(saved, attempt_id=None)
    part = _changed(root.select(["readout"]), publication_permitted=False)
    data = part.to_dict()
    del data["execution"]["options"]["lineage"][deleted]
    damaged = MeasuredCounts.model_validate(data)

    alone = tmp_path / "alone"
    alone.mkdir()
    damaged.save(alone / "part.counts.json")
    (alone / "part.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    public = table_script.build(alone, early_rows=[saved])
    assert _summary(public) == (0, 0)
    assert public["rows"] == [] and "early_rows" not in public and not _shown(public)

    # Beside an un-ID'd root run, the damaged subset restricts it too.
    unlinked_root = tmp_path / "unlinked_root"
    unlinked_root.mkdir()
    root_no_id = _changed(root, attempt_id=None)
    root_no_id.save(unlinked_root / "root.counts.json")
    (unlinked_root / "root.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    damaged_no_id = _changed(damaged, attempt_id=None)
    data2 = damaged_no_id.to_dict()
    data2["execution"]["options"]["lineage"]["root_counts_sha256"] = root_no_id.sha256
    MeasuredCounts.model_validate(data2).save(unlinked_root / "part.counts.json")
    public2 = table_script.build(unlinked_root)
    assert _summary(public2) == (0, 0) and public2["rows"] == [] and not _shown(public2)


def test_merged_copies_with_conflicting_program_hashes_or_missing_plan_lose_count_2(
    positive: Positive, tmp_path: Path
) -> None:
    folder = tmp_path / "merge"
    folder.mkdir()
    positive.run.counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    a = deepcopy(positive.run.attempt)
    b = deepcopy(a)
    b["planned_circuits"][0]["program_hash"], b["planned_circuits"][1]["program_hash"] = (
        b["planned_circuits"][1]["program_hash"],
        b["planned_circuits"][0]["program_hash"],
    )
    old = {k: v for k, v in a.items() if k != "planned_circuits"}
    rev = dict(a, planned_circuits=list(reversed(a["planned_circuits"])))
    del rev["calibration_binding"]

    for pair in ([a, b], [b, a], [old, rev], [rev, old]):
        built = table_script.build(folder, attempts=pair)
        (row,) = built["rows"]
        assert _summary(built) == (1, 0)
        assert row["interval_eligible"] is False

    # Uppercase bare-hex counts_sha256 keeps valid interval credit.
    upper = dict(a, counts_sha256=a["counts_sha256"][7:].upper())
    built_upper = table_script.build(folder, attempts=[upper])
    (row_upper,) = built_upper["rows"]
    assert _summary(built_upper) == (1, 1)
    assert row_upper["interval_eligible"] is True and row_upper["ineligible_reasons"] == []

    # Pre-counts reasons like fit_not_run or no_counts never erase a plan conflict.
    for prior in ("fit_not_run", "no_counts"):
        x = dict(a, ineligible_reasons=[prior])
        y = dict(b, ineligible_reasons=[prior])
        for pair in ([x, y], [y, x]):
            built_prior = table_script.build(folder, attempts=pair)
            (row_prior,) = built_prior["rows"]
            assert _summary(built_prior) == (1, 0)
            assert row_prior["interval_eligible"] is False
            assert "contradictory_attempt" in row_prior["ineligible_reasons"]

    # Partial plans with gaps merge per position so a wrong hash in a sparser copy blocks Count 2.
    gap_copy = deepcopy(a)
    del gap_copy["planned_circuits"][0]["program_hash"]
    wrong_copy = deepcopy(a)
    wrong_copy["planned_circuits"][0]["program_hash"] = a["planned_circuits"][1]["program_hash"]
    for idx in (1, 2):
        del wrong_copy["planned_circuits"][idx]["program_hash"]
    for pair in ([gap_copy, wrong_copy], [wrong_copy, gap_copy]):
        built_partial = table_script.build(folder, attempts=pair)
        (row_partial,) = built_partial["rows"]
        assert _summary(built_partial) == (1, 0)
        assert row_partial["interval_eligible"] is False
        assert "unexpected_circuit" in row_partial["ineligible_reasons"]

    # A single copy with a malformed non-string program_hash loses interval credit.
    bad_hash = deepcopy(a)
    bad_hash["planned_circuits"][0]["program_hash"] = {}
    built_bad = table_script.build(folder, attempts=[bad_hash])
    (row_bad,) = built_bad["rows"]
    assert _summary(built_bad) == (1, 0) and row_bad["interval_eligible"] is False

    # Uppercase manifest_sha256 and program_hash (prefixed or bare hex) keep valid interval credit.
    for variant in (
        dict(a, manifest_sha256=a["manifest_sha256"].upper()),
        deepcopy(a)
        | {
            "planned_circuits": [
                {
                    "name": a["planned_circuits"][0]["name"],
                    "program_hash": "sha256:"
                    + a["planned_circuits"][0]["program_hash"][7:].upper(),
                },
                *a["planned_circuits"][1:],
            ]
        },
        deepcopy(a)
        | {
            "planned_circuits": [
                {
                    "name": a["planned_circuits"][0]["name"],
                    "program_hash": a["planned_circuits"][0]["program_hash"][7:].upper(),
                },
                *a["planned_circuits"][1:],
            ]
        },
    ):
        built_case = table_script.build(folder, attempts=[variant])
        (row_case,) = built_case["rows"]
        assert _summary(built_case) == (1, 1)
        assert row_case["interval_eligible"] is True and row_case["ineligible_reasons"] == []


@pytest.mark.parametrize("damage", ["missing_root", "truncated_root", "conflicting_root"])
@pytest.mark.parametrize("kind", ["one", "three", "split"])
def test_missing_or_altered_root_digest_still_propagates_restriction_via_parent(
    positive: Positive, tmp_path: Path, damage: str, kind: str
) -> None:
    root, _ = _early_garnet(positive, tmp_path / "root")
    (saved,) = table_script.build(tmp_path / "root")["rows"]
    saved = dict(saved, attempt_id=None)

    def derive(source: MeasuredCounts) -> MeasuredCounts:
        if kind == "one":
            return source.select(["readout"])
        if kind == "three":
            return source.select([c.name for c in source.circuits[:3]])
        return source.split(0.5, seed=3)[0]

    def corrupt(subset: MeasuredCounts) -> MeasuredCounts:
        data = subset.to_dict()
        line = data["execution"]["options"]["lineage"]
        if damage == "missing_root":
            del line["root_counts_sha256"]
        elif damage == "truncated_root":
            line["root_counts_sha256"] = line["root_counts_sha256"][:-1]
        else:
            line["root_counts_sha256"] = "sha256:" + "0" * 64
        return MeasuredCounts.model_validate(data)

    # Against an anonymous saved early row, parent_counts_sha256 still hides the row.
    part = corrupt(_changed(derive(root), publication_permitted=False))
    alone = tmp_path / "alone"
    alone.mkdir()
    part.save(alone / "part.counts.json")
    (alone / "part.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    public = table_script.build(alone, early_rows=[saved])
    assert _summary(public) == (0, 0)
    assert public["rows"] == [] and "early_rows" not in public and not _shown(public)

    # Beside an un-ID'd root run, the corrupted subset hides it too.
    root_no_id = _changed(root, attempt_id=None)
    part2 = corrupt(_changed(derive(root_no_id), publication_permitted=False))
    beside = tmp_path / "beside"
    beside.mkdir()
    root_no_id.save(beside / "root.counts.json")
    (beside / "root.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    part2.save(beside / "part.counts.json")
    public2 = table_script.build(beside)
    assert _summary(public2) == (0, 0) and public2["rows"] == [] and not _shown(public2)


def test_null_lineage_stays_a_subset_and_unreconciled_damaged_restriction_refuses_to_publish(
    positive: Positive, tmp_path: Path
) -> None:
    from noisevault.counts import is_analytical_subset
    from noisevault.errors import NoiseVaultError

    root, _ = _early_garnet(positive, tmp_path / "root")
    (saved,) = table_script.build(tmp_path / "root")["rows"]
    saved = dict(saved, attempt_id=None)

    # A permitted split half with JSON null lineage stays an analytical subset (no new run).
    half_data = _changed(root.split(0.5, seed=3)[0], attempt_id=None).to_dict()
    half_data["execution"]["options"]["lineage"] = None
    null_half = MeasuredCounts.model_validate(half_data)
    assert is_analytical_subset(null_half) is True
    only_null = tmp_path / "only_null"
    only_null.mkdir()
    null_half.save(only_null / "half.counts.json")
    (only_null / "half.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    built = table_script.build(only_null)
    assert _summary(built) == (0, 0) and built["rows"] == []

    # A nested subset (sub2 -> sub1 -> root) with missing root still propagates through sub1.
    sub1 = root.select([c.name for c in root.circuits[:3]])
    sub2_data = _changed(
        sub1.select(["readout"]), publication_permitted=False, attempt_id=None
    ).to_dict()
    del sub2_data["execution"]["options"]["lineage"]["root_counts_sha256"]
    sub2 = MeasuredCounts.model_validate(sub2_data)
    chain = tmp_path / "chain"
    chain.mkdir()
    sub1.save(chain / "sub1.counts.json")
    sub2.save(chain / "sub2.counts.json")
    (chain / "sub1.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    public_chain = table_script.build(chain, early_rows=[saved])
    assert _summary(public_chain) == (0, 0) and "early_rows" not in public_chain

    # Without sub1 (so sub2's restriction cannot link to saved), build() refuses to publish.
    broken = tmp_path / "broken"
    broken.mkdir()
    sub2.save(broken / "sub2.counts.json")
    (broken / "sub2.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    with pytest.raises(NoiseVaultError, match="could not be reconciled"):
        table_script.build(broken, early_rows=[saved])

    # A restricted damaged file with zero valid links (lineage: null) also refuses to publish.
    denied_null = _changed(null_half, publication_permitted=False)
    broken_null = tmp_path / "broken_null"
    broken_null.mkdir()
    denied_null.save(broken_null / "null.counts.json")
    (broken_null / "null.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    with pytest.raises(NoiseVaultError, match="damaged lineage"):
        table_script.build(broken_null, early_rows=[saved])


@pytest.mark.parametrize("kind", ["sel_sel", "mid_split", "half_split"])
@pytest.mark.parametrize("edit", ["flip_digit", "all_zeros"])
def test_deeper_restricted_subset_with_valid_but_wrong_root_refuses_without_middle(
    positive: Positive, tmp_path: Path, kind: str, edit: str
) -> None:
    from noisevault.errors import NoiseVaultError

    root, _ = _early_garnet(positive, tmp_path / "root")
    (saved,) = table_script.build(tmp_path / "root")["rows"]
    saved = dict(saved, attempt_id=None)

    def make_chain(source: MeasuredCounts) -> tuple[MeasuredCounts, MeasuredCounts]:
        if kind == "sel_sel":
            mid = source.select([c.name for c in source.circuits[:3]])
            return mid, mid.select(["readout"])
        if kind == "mid_split":
            mid = source.select([c.name for c in source.circuits[:3]])
            return mid, mid.split(0.5, seed=1)[0]
        mid = source.split(0.5, seed=3)[0]
        return mid, mid.split(0.5, seed=1)[0]

    def mutate_root(child: MeasuredCounts) -> MeasuredCounts:
        data = child.to_dict()
        line = data["execution"]["options"]["lineage"]
        h = line["root_counts_sha256"]
        line["root_counts_sha256"] = (
            h[:-1] + ("0" if h[-1] != "0" else "1")
            if edit == "flip_digit"
            else "sha256:" + "0" * 64
        )
        return MeasuredCounts.model_validate(data)

    mid, raw_child = make_chain(root)
    child = mutate_root(_changed(raw_child, publication_permitted=False, attempt_id=None))

    # Absent intermediate subset: refuses to publish against anonymous saved row.
    missing_mid = tmp_path / "missing_mid"
    missing_mid.mkdir()
    child.save(missing_mid / "child.counts.json")
    (missing_mid / "child.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    with pytest.raises(NoiseVaultError, match="could not be reconciled"):
        table_script.build(missing_mid, early_rows=[saved])

    # Present intermediate subset: transitively hides the saved row.
    mid.save(missing_mid / "mid.counts.json")
    public = table_script.build(missing_mid, early_rows=[saved])
    assert _summary(public) == (0, 0) and "early_rows" not in public and not _shown(public)

    # Absent intermediate subset beside un-ID'd root: refuses to publish.
    root_no_id = _changed(root, attempt_id=None)
    _, raw_child2 = make_chain(root_no_id)
    child2 = mutate_root(_changed(raw_child2, publication_permitted=False, attempt_id=None))
    beside = tmp_path / "beside"
    beside.mkdir()
    root_no_id.save(beside / "root.counts.json")
    (beside / "root.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    child2.save(beside / "child.counts.json")
    with pytest.raises(NoiseVaultError, match="could not be reconciled"):
        table_script.build(beside)


def test_merged_attempt_copies_preserve_every_identity_capture_and_binding_conflict(
    positive: Positive, tmp_path: Path
) -> None:
    folder = tmp_path / "merge_id"
    folder.mkdir()
    positive.run.counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    a = deepcopy(positive.run.attempt)

    # Missing field on one copy must not hide a conflicting value on another copy.
    for key, bad_val in (
        (
            "manifest_sha256",
            a["manifest_sha256"][:-1] + ("0" if a["manifest_sha256"][-1] != "0" else "1"),
        ),
        (
            "profile_fingerprint",
            a["profile_fingerprint"][:-1] + ("0" if a["profile_fingerprint"][-1] != "0" else "1"),
        ),
        (
            "raw_device_sha256",
            a["raw_device_sha256"][:-1] + ("0" if a["raw_device_sha256"][-1] != "0" else "1"),
        ),
        ("slot_id", "wrong-slot"),
        ("device", "wrong-device"),
        ("device_arn", "arn:aws:braket:::device/qpu/wrong/wrong"),
        ("route", "braket_single_task"),
        ("requested_shots", 10),
    ):
        x = {k: v for k, v in a.items() if k != key}
        y = dict(a)
        y[key] = bad_val
        y.pop("calibration_binding", None)
        for pair in ([x, y], [y, x]):
            built = table_script.build(folder, attempts=pair)
            (row,) = built["rows"]
            assert _summary(built) == (1, 0), (key, pair)
            assert row["interval_eligible"] is False

    # Conflicting pre_capture_sha256, shots, truncated counts_sha256, and bad calibration_binding.
    for bad in (
        dict(a, pre_capture_sha256="f" * 64),
        {k: v for k, v in a.items() if k != "requested_shots"} | {"shots": 10},
        {
            k: v
            for k, v in dict(a, counts_sha256=a["counts_sha256"][:-1]).items()
            if k != "calibration_binding"
        },
        dict(a, calibration_binding="unrecognized"),
    ):
        for pair in ([a, bad], [bad, a]):
            built = table_script.build(folder, attempts=pair)
            (row,) = built["rows"]
            assert _summary(built) == (1, 0)
            assert row["interval_eligible"] is False

    # Bare uppercase, nv:, and NV: profile_fingerprint keep credit alone and merged with a.
    fp = a["profile_fingerprint"]
    assert len(fp) == 64
    for variant in (fp.upper(), f"nv:{fp}", f"NV:{fp.upper()}"):
        u = dict(a, profile_fingerprint=variant)
        for items in ([u], [a, u], [u, a]):
            built_ok = table_script.build(folder, attempts=items)
            (row_ok,) = built_ok["rows"]
            assert _summary(built_ok) == (1, 1), variant
            assert row_ok["interval_eligible"] is True and row_ok["ineligible_reasons"] == []


@pytest.mark.parametrize("damage", ["delete", "truncate", "flip", "upper", "null"])
def test_a_subset_with_damaged_root_never_duplicates_the_attempts_count(
    positive: Positive, tmp_path: Path, damage: str
) -> None:
    folder = tmp_path / "single_attempt"
    folder.mkdir()
    positive.run.counts.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    a = deepcopy(positive.run.attempt)

    part = positive.run.counts.select(["readout"])
    data = part.to_dict()
    if damage == "null":
        data["execution"]["options"]["lineage"] = None
    else:
        line = data["execution"]["options"]["lineage"]
        h = line["root_counts_sha256"]
        if damage == "delete":
            del line["root_counts_sha256"]
        elif damage == "truncate":
            line["root_counts_sha256"] = h[:-1]
        elif damage == "flip":
            line["root_counts_sha256"] = h[:-1] + ("0" if h[-1] != "0" else "1")
        else:
            line["root_counts_sha256"] = h.upper()
    MeasuredCounts.model_validate(data).save(folder / "part.counts.json")

    built = table_script.build(folder, attempts=[a])
    assert len(built["rows"]) == 1
    assert built["summary"]["per_device"]["iqm_garnet"]["attempted"] == 1
    assert built["summary"]["per_device"]["iqm_garnet"]["acquired"] == 1

    # Denying publication on the damaged subset keeps the run private with still 1 attempt.
    data["execution"]["options"]["publication_permitted"] = False
    MeasuredCounts.model_validate(data).save(folder / "part.counts.json")
    public = table_script.build(folder, attempts=[a])
    assert _summary(public) == (0, 0) and public["rows"] == []
    private = table_script.build(folder, attempts=[a], include_unpermitted=True)
    assert len(private["rows"]) == 1
    assert private["summary"]["per_device"]["iqm_garnet"]["attempted"] == 1
    assert private["summary"]["per_device"]["iqm_garnet"]["acquired"] == 1


def test_uppercase_historical_early_row_keeps_direct_permission_and_site_credit() -> None:
    from noisevault.qualification import publication_permitted

    table_data = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "realism" / "table.json").read_text(
            encoding="utf-8"
        )
    )
    row = dict(table_data["early_rows"][0])
    row["counts"] = row["counts"].upper()
    row["run_counts"] = row["run_counts"].upper()
    assert publication_permitted(row) is True
    summary = table_script.summary_counts([], [row])
    assert summary["count_1_vendors"] == 1
    site = _load_script("build_site")
    status = site.hardware_status({"rows": [], "early_rows": [row], "summary": summary})
    assert status["early"] == 1 and status["count1"] == ["ibm"]

    # Non-string container values in early rows never crash with TypeError and refuse build().
    from noisevault.errors import NoiseVaultError

    for bad_val in (["x"], {"k": 1}):
        bad = dict(row, run_counts=bad_val)
        assert publication_permitted(bad) is False
        assert table_script.summary_counts([], [bad])["count_1_vendors"] == 0
        with pytest.raises(NoiseVaultError, match="run_counts"):
            table_script.build(None, early_rows=[bad])


def test_pending_attempt_or_wrong_device_digest_cannot_release_restricted_saved_row(
    positive: Positive, tmp_path: Path
) -> None:
    from noisevault.errors import NoiseVaultError

    root, attempt = _early_garnet(positive, tmp_path / "root")
    (tmp_path / "root" / "run.attempt.json").unlink()
    (saved_with_id,) = table_script.build(tmp_path / "root")["rows"]
    aid = root.execution.options["attempt_id"]
    # A row built from original counts without an attempt file retains its unique attempt_id.
    assert saved_with_id["attempt_id"] == aid
    saved = dict(saved_with_id, attempt_id=None)

    mid = root.select([c.name for c in root.circuits[:3]])
    part = _changed(mid.select(["readout"]), publication_permitted=False)
    pending = {"attempt_id": aid, "status": "submitted", "device": saved["device"]}
    complete = dict(attempt)

    for mode in ("flip_root", "delete_root", "null_lineage"):
        data = part.to_dict()
        if mode == "null_lineage":
            data["execution"]["options"]["lineage"] = None
        else:
            line = data["execution"]["options"]["lineage"]
            if mode == "delete_root":
                del line["root_counts_sha256"]
            else:
                h = line["root_counts_sha256"]
                line["root_counts_sha256"] = h[:-1] + ("0" if h[-1] != "0" else "1")
        folder = tmp_path / f"pending_{mode}"
        folder.mkdir()
        MeasuredCounts.model_validate(data).save(folder / "part.counts.json")

        # Pending attempt (no counts) cannot satisfy reconciliation when saved acquisition exists.
        with pytest.raises(NoiseVaultError, match="could not be reconciled"):
            table_script.build(folder, early_rows=[saved], attempts=[pending])

        # Complete attempt linking aid to root.sha256 reconciles and hides the saved acquisition.
        hidden = table_script.build(folder, early_rows=[saved], attempts=[complete])
        assert _summary(hidden) == (0, 0) and "early_rows" not in hidden and not _shown(hidden)

    # Copying an unrelated IBM digest into a restricted Garnet subset refuses to publish.
    ibm = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "realism" / "table.json").read_text(
            encoding="utf-8"
        )
    )["early_rows"][0]
    spoof = _changed(part, attempt_id=None).to_dict()
    spoof["execution"]["options"]["lineage"]["root_counts_sha256"] = ibm["run_counts"]
    spoof_dir = tmp_path / "spoof_ibm"
    spoof_dir.mkdir()
    MeasuredCounts.model_validate(spoof).save(spoof_dir / "part.counts.json")
    with pytest.raises(NoiseVaultError, match="conflicts with matched run"):
        table_script.build(spoof_dir, early_rows=[saved, ibm])

    # Intact Garnet subset hides Garnet and leaves IBM untouched.
    ok_dir = tmp_path / "intact_pair"
    ok_dir.mkdir()
    _changed(part, attempt_id=None).save(ok_dir / "part.counts.json")
    ok_table = table_script.build(ok_dir, early_rows=[saved, ibm])
    assert [r["device"] for r in ok_table["early_rows"]] == [ibm["device"]]
    assert _summary(ok_table) == (1, 0) and not _shown(ok_table)


def test_attempt_alt_counts_padded_status_stable_digest_dual_shots_and_legacy_plans_block_credit(
    positive: Positive, tmp_path: Path
) -> None:
    folder = tmp_path / "r9_attempts"
    folder.mkdir()
    c, a = positive.run.counts, deepcopy(positive.run.attempt)
    c.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())

    def without(rec: dict[str, Any], *keys: str) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if k not in keys}

    # R9-3: sole conflicting run_counts/counts and malformed empty/dict counts_sha256.
    # Without a consistent physical link, the attempt gives neither Count 1 nor Count 2.
    wrong_counts = c.sha256[:-1] + ("0" if c.sha256[-1] != "0" else "1")
    no_counts = without(a, "counts_sha256")
    for alt_key in ("run_counts", "counts"):
        bad = without(no_counts, "calibration_binding") | {alt_key: wrong_counts}
        direct = table_script.row(c, positive.result, scheduled_role="scheduled", attempt=bad)
        assert direct["interval_eligible"] is False
        for items in ([bad], [no_counts, bad], [bad, no_counts]):
            built = table_script.build(folder, attempts=items)
            assert _summary(built) == (0, 0) and built["rows"] == []
            priv = table_script.build(folder, attempts=items, include_unpermitted=True)
            assert priv["rows"][0]["interval_eligible"] is False
            assert "contradictory_attempt" in priv["rows"][0]["ineligible_reasons"]
    for bad_c in ("", {}):
        bad = dict(a, counts_sha256=bad_c)
        built = table_script.build(folder, attempts=[bad])
        assert _summary(built) == (0, 0) and built["rows"] == []
        priv = table_script.build(folder, attempts=[bad], include_unpermitted=True)
        assert priv["rows"][0]["interval_eligible"] is False
        assert "contradictory_attempt" in priv["rows"][0]["ineligible_reasons"]

    # R9-4: padded failed/partial status and unrecognized status alongside valid completion.
    for bad in (
        dict(without(a, "calibration_binding"), status=" failed "),
        dict(a, completion=" partial "),
        dict(a, status="unrecognized"),
    ):
        for items in ([bad], [a, bad], [bad, a]):
            built = table_script.build(folder, attempts=items)
            assert built["rows"][0]["interval_eligible"] is False

    # R9-5: stable_device_sha256, profile_id, total_requested_shots, and dual shots in one copy.
    h_s = a["stable_device_sha256"]
    wrong_s = h_s[:-1] + ("0" if h_s[-1] != "0" else "1")
    for base_copy, bad in (
        (a, dict(a, stable_device_sha256=wrong_s)),
        (
            without(a, "stable_device_sha256"),
            dict(without(a, "calibration_binding"), stable_device_sha256=wrong_s),
        ),
        (a, dict(a, stable_device_sha256=h_s[:-1])),
        (a, dict(a, profile_id="ibm_fez")),
        (a, dict(a, total_requested_shots=100)),
        (a, dict(a, shots=10)),
    ):
        for items in ([bad], [base_copy, bad], [bad, base_copy]):
            built = table_script.build(folder, attempts=items)
            assert _summary(built) == (1, 0) and built["rows"][0]["interval_eligible"] is False
    # Uppercase stable_device_sha256 keeps credit.
    up_s = dict(a, stable_device_sha256=h_s.upper())
    assert _summary(table_script.build(folder, attempts=[a, up_s])) == (1, 1)

    # R9-6: incomplete legacy circuits list merged with full legacy or modern plan blocks credit.
    leg_full = without(a, "planned_circuits")
    leg_short = without(leg_full, "calibration_binding") | {"circuits": leg_full["circuits"][:-1]}
    for base_copy in (leg_full, a):
        for pair in ([base_copy, leg_short], [leg_short, base_copy]):
            built = table_script.build(folder, attempts=pair)
            assert _summary(built) == (1, 0) and built["rows"][0]["interval_eligible"] is False


def test_permission_boundaries_saved_ids_subsets_and_copy_invariance(
    positive: Positive, tmp_path: Path
) -> None:
    from noisevault.errors import NoiseVaultError
    from noisevault.qualification import publication_permitted, qualify_run

    site = _load_script("build_site")
    c, a = positive.run.counts, deepcopy(positive.run.attempt)
    folder = tmp_path / "acq"
    folder.mkdir()
    c.save(folder / "run.counts.json")
    (folder / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())

    def omit(rec: dict[str, Any], *keys: str) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if k not in keys}

    def flip(h: str) -> str:
        return h[:-1] + ("0" if h[-1] != "0" else "1")

    def direct(item: dict[str, Any]) -> dict[str, Any]:
        return table_script.row(c, positive.result, scheduled_role="scheduled", attempt=item)

    # R10-1: permission from a foreign submission sharing only manifest never leaks acquisition.
    foreign = "att_" + "f" * 16
    assert foreign != c.execution.options["attempt_id"]
    foreign_att = dict(omit(a, "counts_sha256", "counts_file"), attempt_id=foreign)
    for status in ("collected", "submitted"):
        probe = dict(foreign_att, status=status)
        if status == "submitted":
            probe.pop("completion", None)
        z = table_script.build(folder, attempts=[probe])
        assert _summary(z) == (0, 0)
        assert all(r.get("run_counts") != c.sha256 for r in z["rows"])
        assert site.hardware_status(z)["count1"] == []
        priv = table_script.build(folder, attempts=[probe], include_unpermitted=True)
        assert len(priv["rows"]) == 2
        assert publication_permitted(direct(probe)) is False
    # Multiple-claim branch also rejects positive permission from a conflicting-ID attempt.
    unperm_own = omit(a, "publication_permitted")
    foreign_same_digest = dict(a, attempt_id=foreign)
    z_multi = table_script.build(folder, attempts=[unperm_own, foreign_same_digest])
    assert _summary(z_multi) == (0, 0)
    assert all(r.get("run_counts") != c.sha256 for r in z_multi["rows"])

    # R10-2: digest-only attempt without attempt_id keeps the counts' att_... ID on saved row.
    root, early = _early_garnet(positive, tmp_path / "early_r10")
    aid = root.execution.options["attempt_id"]
    for alt_early in (
        omit(early, "attempt_id"),
        {"status": "collected", "counts_sha256": root.sha256, "publication_permitted": True},
    ):
        (tmp_path / "early_r10" / "run.attempt.json").write_text(
            json.dumps(alt_early), encoding="utf-8"
        )
        (saved,) = table_script.build(tmp_path / "early_r10")["rows"]
        assert saved["attempt_id"] == aid
        deny = {
            "attempt_id": aid,
            "status": "submitted",
            "device": saved["device"],
            "publication_permitted": False,
        }
        z_denied = table_script.build(None, early_rows=[saved], attempts=[deny])
        assert _summary(z_denied) == (0, 0)
        assert not z_denied.get("early_rows")
        assert site.hardware_status(z_denied)["count1"] == []

    # R10-3 (part 1): malformed non-None digest on a saved pending attempt is rejected.
    anon = dict(saved, attempt_id=None)
    mid = root.select([ci.name for ci in root.circuits[:3]])
    part = _changed(mid.select(["readout"]), publication_permitted=False)
    part_data = part.to_dict()
    part_data["execution"]["options"]["lineage"]["root_counts_sha256"] = flip(
        part_data["execution"]["options"]["lineage"]["root_counts_sha256"]
    )
    bad_child = MeasuredCounts.model_validate(part_data)
    r_dir = tmp_path / "restricted_r10"
    r_dir.mkdir()
    bad_child.save(r_dir / "part.counts.json")
    pending = table_script.attempt_row(
        {
            "attempt_id": aid,
            "status": "submitted",
            "date": saved["date"],
            "device": saved["device"],
            "scheduled_role": "early",
            "vendor": "iqm",
        }
    )
    for key in ("run_counts", "counts"):
        for val in ("", "x", "sha256:0"):
            with pytest.raises(NoiseVaultError, match="not a valid SHA-256 digest"):
                table_script.build(r_dir, early_rows=[anon, dict(pending, **{key: val})])
    # A pending row with no_counts and a valid unrelated digest still cannot satisfy acquisition.
    with pytest.raises(NoiseVaultError, match="could not be reconciled"):
        table_script.build(
            r_dir,
            early_rows=[anon, dict(pending, run_counts=flip(root.sha256))],
        )

    # R10-3 (part 2): a separate-attempt denial on a subset digest refuses damaged/null child.
    original = _changed(root, attempt_id=_DROP)
    origin_dir = tmp_path / "anon_origin"
    origin_dir.mkdir()
    original.save(origin_dir / "run.counts.json")
    (origin_dir / "run.profile.json").write_bytes(positive.run.profile_path.read_bytes())
    (old_saved,) = table_script.build(origin_dir)["rows"]
    assert old_saved["attempt_id"] is None
    sub = _changed(
        original.select([ci.name for ci in original.circuits[:3]]).select(["readout"]),
        publication_permitted=_DROP,
    )
    for mode in ("intact", "flip", "delete", "null"):
        d = sub.to_dict()
        op = d["execution"]["options"]
        if mode == "flip":
            op["lineage"]["root_counts_sha256"] = flip(op["lineage"]["root_counts_sha256"])
        elif mode == "delete":
            del op["lineage"]["root_counts_sha256"]
        elif mode == "null":
            op["lineage"] = None
        child_obj = MeasuredCounts.model_validate(d)
        sub_dir = tmp_path / f"sep_deny_{mode}"
        sub_dir.mkdir()
        child_obj.save(sub_dir / "part.counts.json")
        deny_rec = {
            "counts_sha256": child_obj.sha256,
            "status": "collected",
            "publication_permitted": False,
        }
        if mode == "intact":
            # Both Z and +00:00 run_at timestamps agree cleanly and hide the run.
            for ts in (old_saved["run_at"], old_saved["run_at"].replace("Z", "+00:00")):
                z_ok = table_script.build(
                    sub_dir, early_rows=[dict(old_saved, run_at=ts)], attempts=[deny_rec]
                )
                assert _summary(z_ok) == (0, 0) and not z_ok.get("early_rows")
            # A decoy row stripped of both run_at and calibration is refused (Opus N-1).
            stripped = omit(old_saved, "run_at", "calibration")
            with pytest.raises(NoiseVaultError, match="conflicts with matched run"):
                table_script.build(sub_dir, early_rows=[stripped], attempts=[deny_rec])
        else:
            with pytest.raises(NoiseVaultError):
                table_script.build(sub_dir, early_rows=[old_saved], attempts=[deny_rec])

    # R10-5: copy-count invariance for run_counts/counts AND multi-digest failed claim order.
    for key in ("run_counts", "counts"):
        alt = omit(a, "attempt_id", "counts_sha256") | {key: c.sha256}
        assert direct(alt)["interval_eligible"] is True
        assert _summary(table_script.build(folder, attempts=[alt])) == (1, 1)
        assert _summary(table_script.build(folder, attempts=[alt, alt])) == (1, 1)
        bad = {"status": "failed", "counts_sha256": flip(c.sha256), key: c.sha256}
        rev = {"status": "failed", "counts_sha256": c.sha256, key: flip(c.sha256)}
        assert _summary(table_script.build(folder, attempts=[a, bad])) == (0, 0)
        assert _summary(table_script.build(folder, attempts=[a, rev])) == (0, 0)

    # R10-6: malformed, empty, short, and conflicting legacy circuits plans all fail closed.
    leg = omit(a, "planned_circuits")
    short = dict(leg, circuits=leg["circuits"][:-1])
    malformed = dict(leg, circuits=[*leg["circuits"][:-1], {}])
    for item in (
        short,
        malformed,
        dict(leg, circuits=[]),
        dict(leg, circuits="abc"),
        dict(a, circuits=short["circuits"]),
    ):
        assert qualify_run(c, attempt=item, factors_identified=True).interval_eligible is False
        assert direct(item)["interval_eligible"] is False
        assert _summary(table_script.build(folder, attempts=[item])) == (1, 0)
        assert _summary(table_script.build(folder, attempts=[leg, item])) == (1, 0)

    # R10-7: complete legacy/counts plans enforce exact total_requested_shots; invalid shot maps
    # fail closed; equivalent scalar + per-circuit map keeps (1, 1) alone and merged.
    for bad_shots in (
        dict(a, total_requested_shots=19801),
        dict(leg, total_requested_shots=19799),
        dict(leg, total_requested_shots=19801),
        dict(omit(a, "planned_circuits", "circuits"), total_requested_shots=19801),
        dict(a, requested_shots={"non-existent": -1}),
        dict(a, requested_shots={}),
    ):
        assert direct(bad_shots)["interval_eligible"] is False
        assert _summary(table_script.build(folder, attempts=[bad_shots])) == (1, 0)
    equiv_map = dict(a, shots={ci.name: 1800 for ci in c.circuits})
    assert direct(equiv_map)["interval_eligible"] is True
    assert _summary(table_script.build(folder, attempts=[equiv_map])) == (1, 1)
    assert _summary(table_script.build(folder, attempts=[a, equiv_map])) == (1, 1)
    assert _summary(table_script.build(folder, attempts=[equiv_map, a])) == (1, 1)
    # Uppercase profile_id merged with original keeps (1, 1) (Opus N-2).
    up_prof = dict(a, profile_id=a["profile_id"].upper())
    assert _summary(table_script.build(folder, attempts=[a, up_prof])) == (1, 1)

    # R10-8: falsy non-None run_counts on historical IBM row gets no implicit permission.
    ibm = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))[
        "early_rows"
    ][0]
    for bad_val in (["x"], {"k": 1}, [], {}, 0, False, "", " "):
        item = dict(ibm, run_counts=bad_val)
        summary = table_script.summary_counts([], [item])
        z_ibm = {"rows": [], "early_rows": [item], "summary": summary}
        assert publication_permitted(item) is False, bad_val
        assert _summary(z_ibm) == (0, 0), bad_val
        assert site.hardware_status(z_ibm)["early"] == 0, bad_val
    # Direct hardware_status handles non-string device safely (Opus N-4).
    z_dev = {
        "rows": [],
        "early_rows": [dict(ibm, device=["ibm_fez"])],
        "summary": table_script.summary_counts([], [dict(ibm, device=["ibm_fez"])]),
    }
    assert site.hardware_status(z_dev)["devices"] == 0


def test_source_level_permission_collisions_saved_id_retention_and_site_rendering(
    positive: Positive, tmp_path: Path
) -> None:
    from datetime import timedelta

    from noisevault.errors import NoiseVaultError
    from noisevault.qualification import qualify_run

    site = _load_script("build_site")
    c, a = positive.run.counts, deepcopy(positive.run.attempt)

    def save_run(folder: Path, obj: MeasuredCounts, stem: str = "run") -> None:
        folder.mkdir(exist_ok=True)
        obj.save(folder / f"{stem}.counts.json")
        (folder / f"{stem}.profile.json").write_bytes(positive.run.profile_path.read_bytes())

    def later(obj: MeasuredCounts) -> MeasuredCounts:
        d = obj.to_dict()
        d["run_at"] = (obj.run_at + timedelta(hours=2)).isoformat()
        return MeasuredCounts.model_validate(d)

    folder = tmp_path / "r11_run"
    save_run(folder, c)

    # R11-1: a positive permission on a wrong or malformed digest copy never releases the run
    # after merging with a right-digest copy that has no permission (in any digest/file order).
    private = {k: v for k, v in a.items() if k != "publication_permitted"}
    bad_hi = dict(a, counts_sha256="sha256:" + "f" * 64)
    bad_lo = dict(a, counts_sha256="sha256:" + "0" * 64)
    bad_str = dict(a, counts_sha256="x")
    for claims in (
        [private],
        [bad_hi],
        [private, bad_hi],
        [bad_hi, private],
        [private, bad_lo],
        [private, bad_str],
        [private, bad_hi, dict(private, publication_permitted=False)],
    ):
        z = table_script.build(folder, attempts=claims)
        assert _summary(z) == (0, 0), claims
        assert c.sha256 not in json.dumps(z)
        assert site.hardware_status(z)["count1"] == []

    # R11-2: two distinct originals sharing one submission ID never get published by an ID-only
    # positive permission; an exact digest publishes only that acquisition; a denial hides both.
    two = tmp_path / "r11_two"
    c2 = later(c)
    save_run(two, c, "first")
    save_run(two, c2, "second")
    by_id = {k: v for k, v in a.items() if k != "counts_sha256"}
    z_id = table_script.build(two, attempts=[by_id])
    assert _summary(z_id) == (0, 0)
    assert z_id["rows"] == []
    z_exact = table_script.build(two, attempts=[a])
    assert _summary(z_exact) == (1, 0)
    assert [r["run_counts"] for r in z_exact["rows"]] == [c.sha256]
    z_deny = table_script.build(two, attempts=[dict(by_id, publication_permitted=False)])
    assert _summary(z_deny) == (0, 0)

    # R11-3: rebuilding an anonymous saved row with a linking attempt (or a 90c7364 substitute
    # sha256 ID with original counts) preserves the verified att_... ID for subsequent denials.
    early = tmp_path / "r11_early"
    orig = _changed(c, attempt_id=_DROP, scheduled_role="early", publication_permitted=True)
    save_run(early, orig)
    (old,) = table_script.build(early)["rows"]
    assert old["attempt_id"] is None
    link = dict(a, counts_sha256=orig.sha256, scheduled_role="early")
    deny = {
        "attempt_id": a["attempt_id"],
        "status": "submitted",
        "device": old["device"],
        "publication_permitted": False,
    }
    first_build = table_script.build(None, early_rows=[old], attempts=[link])
    first_json = tmp_path / "first.json"
    first_json.write_text(json.dumps(first_build), encoding="utf-8")
    assert first_build["early_rows"][0]["attempt_id"] == a["attempt_id"]
    for att_list in ([deny], [link, deny]):
        z_after = table_script.build(
            None, early_rows=table_script.load_early_rows(first_json), attempts=att_list
        )
        assert _summary(z_after) == (0, 0)
        assert orig.sha256 not in json.dumps(z_after)
    # Old substitute sha256 ID also upgrades to the verified att_... ID when original counts exist.
    orig_with_id = _changed(c, scheduled_role="early", publication_permitted=True)
    early_sub = tmp_path / "r11_early_sub"
    save_run(early_sub, orig_with_id)
    (fresh_row,) = table_script.build(early_sub)["rows"]
    sub_row = dict(fresh_row, attempt_id="sha256:" + "9" * 64)
    upgraded = table_script.build(early_sub, early_rows=[sub_row])
    assert upgraded["early_rows"][0]["attempt_id"] == orig_with_id.execution.options["attempt_id"]

    # R11-4 & Opus L-1: a decoy sibling row with run_at removed (even keeping calibration) fails
    # closed instead of absorbing a restriction meant for the true parent.
    other = later(orig)
    other_dir = tmp_path / "r11_other"
    save_run(other_dir, other)
    (second_row,) = table_script.build(other_dir)["rows"]
    mid = orig.select([ci.name for ci in orig.circuits[:3]])
    bad_part_data = _changed(mid.select(["readout"]), publication_permitted=False).to_dict()
    bad_part_data["execution"]["options"]["lineage"]["root_counts_sha256"] = other.sha256
    parts_dir = tmp_path / "r11_parts"
    parts_dir.mkdir()
    MeasuredCounts.model_validate(bad_part_data).save(parts_dir / "child.counts.json")
    for decoy in (
        second_row,
        dict(second_row, run_at=None),
        dict(second_row, run_at=None, calibration=None),
    ):
        with pytest.raises(NoiseVaultError, match="conflicts with matched run"):
            table_script.build(parts_dir, early_rows=[old, decoy])

    # R11-5: single vs duplicate malformed manifest, and normalized device/route in merges.
    no_manifest = _changed(c, manifest_sha256=_DROP)
    copies_dir = tmp_path / "r11_copies"
    save_run(copies_dir, no_manifest)
    bad_m = dict(a, counts_sha256=no_manifest.sha256, manifest_sha256="x")
    assert _summary(table_script.build(copies_dir, attempts=[bad_m])) == (1, 0)
    assert _summary(table_script.build(copies_dir, attempts=[bad_m, dict(bad_m)])) == (1, 0)
    for alias in (
        {"device": a["device"].upper()},
        {"route": f" {a['route']} "},
        {"profile_id": a["profile_id"].upper()},
    ):
        alt = dict(a, **alias)
        assert _summary(table_script.build(folder, attempts=[alt])) == (1, 1)
        assert _summary(table_script.build(folder, attempts=[a, alt])) == (1, 1)

    # R11-7: reversed modern planned_circuits fails in direct qualify_run as well as table build.
    rev = dict(a, planned_circuits=list(reversed(a["planned_circuits"])))
    assert qualify_run(c, factors_identified=True, attempt=rev).interval_eligible is False
    assert _summary(table_script.build(folder, attempts=[rev])) == (1, 0)

    # R11-8a: saved no_counts attempt with a valid digest adds no early site run or acquisition.
    pending = table_script.attempt_row(
        {
            "attempt_id": a["attempt_id"],
            "device": "iqm_garnet",
            "vendor": "iqm",
            "scheduled_role": "early",
            "status": "submitted",
            "date": "2026-12-06",
            "run_at": "2026-12-06T13:00:00Z",
            "publication_permitted": True,
        }
    )
    for val in (None, "sha256:" + "a" * 64):
        z_pend = table_script.build(None, early_rows=[dict(pending, run_counts=val)])
        assert z_pend["summary"]["distinct_runs"] == 0
        assert site.hardware_status(z_pend)["early"] == 0

    # R11-8c: damaged lineage with no valid link refuses even in an empty inventory for both
    # attached denials and separate-attempt denials.
    detached = orig.select(["readout"]).to_dict()
    detached["execution"]["options"]["lineage"] = None
    detached["execution"]["options"].pop("publication_permitted", None)
    for attached in (False, True):
        d_copy = deepcopy(detached)
        if attached:
            d_copy["execution"]["options"]["publication_permitted"] = False
        obj = MeasuredCounts.model_validate(d_copy)
        loc = tmp_path / f"r11_detached_{attached}"
        loc.mkdir()
        obj.save(loc / "r.counts.json")
        denial = {
            "counts_sha256": obj.sha256,
            "status": "submitted",
            "publication_permitted": False,
        }
        with pytest.raises(NoiseVaultError, match="damaged lineage with no valid run link"):
            table_script.build(loc, attempts=[] if attached else [denial])

    # R11-9: site.status_html renders safely when a historical mismatch row has null device or date.
    committed = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))
    mismatch = site.hardware_status(committed)["mismatch"]
    assert mismatch is not None
    m_row = next(
        r
        for r in committed["early_rows"]
        if (r["device"], r["date"]) == (mismatch["device"], mismatch["date"])
    )
    for null_key in ("device", "date"):
        z_null = table_script.build(None, early_rows=[dict(m_row, **{null_key: None})])
        status = site.hardware_status(z_null)
        assert status["mismatch"] is None
        html = site.status_html(status)
        assert "Count 1" in html

    # R12-1 & Opus R12-1/N-1: a selection from a colliding original OR a competing attempt with
    # two digests or a malformed alias field still blocks ID-only positive permission.
    id_only = {k: v for k, v in a.items() if k != "counts_sha256"}
    for label, extra_obj, expect in (
        ("other_orig", c2, (0, 0)),
        ("other_part", c2.select(["readout"]), (0, 0)),
        ("own_part", c.select(["readout"]), (1, 1)),
    ):
        d_col = tmp_path / f"r12_col_{label}"
        save_run(d_col, c, "0")
        save_run(d_col, extra_obj, "1")
        z_col = table_script.build(d_col, attempts=[id_only])
        assert _summary(z_col) == expect, label
        if expect == (0, 0):
            assert c.sha256 not in json.dumps(z_col)
    comp = {"attempt_id": a["attempt_id"], "status": "collected", "counts_sha256": c2.sha256}
    for claim in (comp, dict(comp, counts=c.sha256), dict(comp, counts="x")):
        z_comp = table_script.build(folder, attempts=[id_only, claim])
        assert _summary(z_comp) == (0, 0), claim
        assert c.sha256 not in json.dumps(z_comp)

    # R12-2: an intact selection carrying the sole verified ID upgrades a saved substitute ID
    # so a subsequent reload + ID-only denial hides the run.
    early_r12 = tmp_path / "r12_early_sel"
    root_r12, att_r12 = _early_garnet(positive, early_r12)
    (row_r12,) = table_script.build(early_r12)["rows"]
    old_sub = dict(row_r12, attempt_id="sha256:" + "d" * 64)
    part_dir = tmp_path / "r12_part_only"
    save_run(part_dir, root_r12.select(["readout"]), "part")
    ban_r12 = {
        "attempt_id": att_r12["attempt_id"],
        "status": "submitted",
        "publication_permitted": False,
    }
    first_r12 = table_script.build(part_dir, early_rows=[old_sub])
    assert first_r12["early_rows"][0]["attempt_id"] == att_r12["attempt_id"]
    first_r12_path = tmp_path / "first_r12.json"
    first_r12_path.write_text(json.dumps(first_r12), encoding="utf-8")
    after_r12 = table_script.build(
        None, early_rows=table_script.load_early_rows(first_r12_path), attempts=[ban_r12]
    )
    assert _summary(after_r12) == (0, 0)
    assert root_r12.sha256 not in json.dumps(after_r12)

    # R13-1 & Opus R13-1/R13-3: damaged, uppercase, truncated, substituted, or relabelled
    # selections from a colliding original still block ID-only positive permission and Count 2.
    for mode in ("missing", "truncated", "upper", "substituted", "relabelled"):
        d_bad = tmp_path / f"r13_sub_{mode}"
        save_run(d_bad, c, "a")
        part_d = c2.select(["readout"]).to_dict()
        lin_d = part_d["execution"]["options"]["lineage"]
        if mode == "missing":
            del lin_d["root_counts_sha256"]
        elif mode == "truncated":
            lin_d["root_counts_sha256"] = lin_d["root_counts_sha256"][:-1]
        elif mode == "upper":
            lin_d["root_counts_sha256"] = c2.sha256.upper()
        elif mode == "substituted":
            lin_d["root_counts_sha256"] = c.sha256
        elif mode == "relabelled":
            lin_d["root_counts_sha256"] = c.sha256
            lin_d["parent_counts_sha256"] = c.sha256
        MeasuredCounts.model_validate(part_d).save(d_bad / "part.counts.json")
        z_bad = table_script.build(d_bad, attempts=[id_only])
        assert _summary(z_bad) == (0, 0), mode
        assert c.sha256 not in json.dumps(z_bad), mode

    # R13-2: a planning date on the previous UTC day across midnight still preserves the verified
    # submission ID on a saved row so a reload + ID-only denial hides the acquisition.
    midnight_old = dict(
        row_r12,
        attempt_id="sha256:" + "d" * 64,
        date="2026-12-06",
        run_at="2026-12-06T00:01:00Z",
    )
    midnight_att = dict(
        att_r12,
        counts_sha256=root_r12.sha256,
        date="2026-12-05",
        planned_at="2026-12-05T23:57:00Z",
    )
    mid_first = table_script.build(None, early_rows=[midnight_old], attempts=[midnight_att])
    assert mid_first["early_rows"][0]["attempt_id"] == att_r12["attempt_id"]
    mid_path = tmp_path / "mid_first.json"
    mid_path.write_text(json.dumps(mid_first), encoding="utf-8")
    mid_after = table_script.build(
        None, early_rows=table_script.load_early_rows(mid_path), attempts=[ban_r12]
    )
    assert _summary(mid_after) == (0, 0)
    assert root_r12.sha256 not in json.dumps(mid_after)

    # R13-3 (G3-A): reconciling multiple saved stubs before deduplication preserves worst
    # completion and disqualifying reasons in both orders, while a clean collected stub keeps (1,1).
    good_stub = table_script.attempt_row(a)
    failed_stub = table_script.attempt_row(dict(a, status="failed", completion="failed"))
    partial_stub = table_script.attempt_row(dict(a, status="submitted"))
    reason_stub = table_script.attempt_row(dict(a, ineligible_reasons=["unreconciled_attempt"]))
    for stubs, expect_sum, expect_comp in (
        ([good_stub], (1, 1), "complete"),
        ([failed_stub], (0, 0), "failed"),
        ([good_stub, failed_stub], (0, 0), "failed"),
        ([failed_stub, good_stub], (0, 0), "failed"),
        ([good_stub, partial_stub], (1, 0), "partial"),
        ([partial_stub, good_stub], (1, 0), "partial"),
        ([reason_stub], (1, 0), "complete"),
        ([good_stub, reason_stub], (1, 0), "complete"),
        ([reason_stub, good_stub], (1, 0), "complete"),
    ):
        z_st = table_script.build(folder, attempts=[a], early_rows=stubs)
        assert _summary(z_st) == expect_sum, (expect_comp, expect_sum)
        assert z_st["rows"][0]["completion"] == expect_comp
        assert z_st["summary"]["per_device"]["iqm_garnet"]["attempted"] == 1
        assert "## Early runs" not in table_script.markdown(z_st, "Table")
        if expect_comp == "complete" and expect_sum == (1, 0):
            assert "unreconciled_attempt" in z_st["rows"][0]["ineligible_reasons"]

    # Opus R14-1 (H3-B): a live-matching failed or partial stub stays in early_rows (excluded from
    # totals and Markdown) so a documented --early-rows reload cannot restore qualification.
    for st_row, expect_sum, expect_comp in (
        (failed_stub, (0, 0), "failed"),
        (partial_stub, (1, 0), "partial"),
    ):
        z1 = table_script.build(folder, attempts=[a], early_rows=[st_row])
        p1 = tmp_path / f"h3b_{expect_comp}.json"
        p1.write_text(json.dumps(z1), encoding="utf-8")
        z2 = table_script.build(folder, attempts=[a], early_rows=table_script.load_early_rows(p1))
        assert _summary(z2) == expect_sum
        assert z2["rows"][0]["completion"] == expect_comp
        assert z2["summary"]["per_device"]["iqm_garnet"]["attempted"] == 1
        assert "## Early runs" not in table_script.markdown(z2, "Table")

    # R14-2: a raw attempt claiming a colliding, substituted, relabelled, or invalid-op selection
    # blocks ID-only positive permission on the original.
    c_other_no_id = _changed(c, attempt_id=_DROP).model_copy(
        update={"run_at": c.run_at + timedelta(hours=2)}
    )
    for mode in ("intact", "substituted", "relabelled", "invalid_op"):
        d_raw = tmp_path / f"r14_2_{mode}"
        save_run(d_raw, c, "a")
        part_data = c_other_no_id.select(["readout"]).to_dict()
        lin = part_data["execution"]["options"]["lineage"]
        if mode != "intact":
            lin["root_counts_sha256"] = c.sha256
        if mode == "relabelled":
            lin["parent_counts_sha256"] = c.sha256
        if mode == "invalid_op":
            lin["op"] = "bad"
        part = MeasuredCounts.model_validate(part_data)
        part.save(d_raw / "part.counts.json")
        raw_claim = {
            "attempt_id": a["attempt_id"],
            "counts_sha256": part.sha256,
            "status": "collected",
        }
        z_r14_2 = table_script.build(d_raw, attempts=[id_only, raw_claim])
        assert _summary(z_r14_2) == (0, 0), mode
        assert c.sha256 not in json.dumps(z_r14_2), mode

    # R14-3: an ID-only permission with a conflicting device, profile_id, or run_at never releases
    # the original, and a conflicting run_at on an exact-digest attempt flags contradiction.
    for foreign in (
        dict(id_only, device="ibm_fez"),
        dict(id_only, profile_id="ibm_fez"),
        dict(id_only, run_at="2020-01-01T00:00:00Z"),
    ):
        z_for = table_script.build(folder, attempts=[foreign])
        assert _summary(z_for) == (0, 0) and c.sha256 not in json.dumps(z_for)
    z_ts_exact = table_script.build(folder, attempts=[dict(a, run_at="2020-01-01T00:00:00Z")])
    assert _summary(z_ts_exact) == (1, 0)
    assert "contradictory_attempt" in z_ts_exact["rows"][0]["ineligible_reasons"]

    # R14-6: a saved trial stub reconciles onto a live scheduled run identically to a raw trial
    # attempt, removing both Count 1 and Count 2 credit.
    trial_att = dict(a, scheduled_role="trial")
    z_trial_raw = table_script.build(folder, attempts=[a, trial_att])
    z_trial_saved = table_script.build(
        folder, attempts=[a], early_rows=[table_script.attempt_row(trial_att)]
    )
    assert _summary(z_trial_raw) == (0, 0) and _summary(z_trial_saved) == (0, 0)
    assert z_trial_saved["rows"][0]["scheduled_role"] == "trial"
    assert "contradictory_attempt" in z_trial_saved["rows"][0]["ineligible_reasons"]

    # R14-7 & H1-A: an ordinary selection of a split half beside its loaded split halves preserves
    # ID-only positive permission (split_other_partition_sha256 is verified against the loaded half,
    # never counted as a second root), while an unloaded intermediate parent stays fail-closed on
    # ID-only permission and still passes with exact-digest permission.
    left_h, right_h = c.split(0.5, seed=1)
    child_h = left_h.select(["readout"])
    d_split_all = tmp_path / "r14_7_all"
    save_run(d_split_all, c, "a")
    left_h.save(d_split_all / "left.counts.json")
    right_h.save(d_split_all / "right.counts.json")
    child_h.save(d_split_all / "child.counts.json")
    assert _summary(table_script.build(d_split_all, attempts=[id_only])) == (1, 1)
    d_split_no_half = tmp_path / "r14_7_no_half"
    save_run(d_split_no_half, c, "a")
    child_h.save(d_split_no_half / "child.counts.json")
    assert _summary(table_script.build(d_split_no_half, attempts=[id_only])) == (0, 0)
    assert _summary(table_script.build(d_split_no_half, attempts=[a])) == (1, 1)
    # Tampered split_other_partition_sha256 on child fails the loaded split-half check cleanly.
    bad_child_d = child_h.to_dict()
    bad_child_d["execution"]["options"]["lineage"]["split_other_partition_sha256"] = (
        "sha256:" + "f" * 64
    )
    d_split_bad_other = tmp_path / "r14_7_bad_other"
    save_run(d_split_bad_other, c, "a")
    left_h.save(d_split_bad_other / "left.counts.json")
    MeasuredCounts.model_validate(bad_child_d).save(d_split_bad_other / "child.counts.json")
    assert _summary(table_script.build(d_split_bad_other, attempts=[id_only])) == (0, 0)

    # R15-2 (B1) & Q3-A: a saved no_counts stub claiming another digest blocks ID-only permission
    # while an exact-digest permission still publishes (Count 1 = 1); when the same submission ID
    # claims two digests it flags contradictory_attempt (Count 2 = 0, matching raw input), whereas
    # a foreign submission linking A preserves Count 2 = 1 for A's exact-digest permission.
    c_no_id = _changed(c, attempt_id=_DROP)
    other_r15 = c_no_id.model_copy(update={"run_at": c.run_at + timedelta(hours=2)})
    stub_other = dict(
        table_script.attempt_row(
            dict(a, counts_sha256=other_r15.sha256, publication_permitted=None)
        ),
        run_counts=other_r15.sha256,
    )
    assert _summary(table_script.build(folder, attempts=[id_only], early_rows=[stub_other])) == (
        0,
        0,
    )
    assert _summary(table_script.build(folder, attempts=[a], early_rows=[stub_other])) == (1, 0)
    stub_other_foreign = table_script.attempt_row(
        {
            "attempt_id": "att_" + "e" * 16,
            "counts_sha256": other_r15.sha256,
            "status": "collected",
            "device": "iqm_garnet",
            "linked_attempt_ids": [a["attempt_id"]],
        }
    )
    assert _summary(
        table_script.build(folder, attempts=[id_only], early_rows=[stub_other_foreign])
    ) == (0, 0)
    assert _summary(table_script.build(folder, attempts=[a], early_rows=[stub_other_foreign])) == (
        1,
        1,
    )

    # R15-3 (B2): a nested selection walks all loaded ancestors so an intermediate selection whose
    # parent names another run blocks ID-only permission for both raw claims and direct IDs.
    mid_d = c_no_id.select(["readout", c.circuits[-1].name]).to_dict()
    mid_d["execution"]["options"]["lineage"]["root_counts_sha256"] = c.sha256
    mid_obj = MeasuredCounts.model_validate(mid_d)
    child_obj = mid_obj.select(["readout"])
    d_b2 = tmp_path / "r15_b2_chain"
    save_run(d_b2, c, "a")
    mid_obj.save(d_b2 / "mid.counts.json")
    child_obj.save(d_b2 / "child.counts.json")
    for obj in (mid_obj, child_obj):
        raw_sub = {
            "attempt_id": a["attempt_id"],
            "counts_sha256": obj.sha256,
            "status": "collected",
        }
        assert _summary(table_script.build(d_b2, attempts=[id_only, raw_sub])) == (0, 0)
    d_b2_id = tmp_path / "r15_b2_child_id"
    save_run(d_b2_id, c, "a")
    mid_obj.save(d_b2_id / "mid.counts.json")
    _changed(child_obj, attempt_id=a["attempt_id"]).save(d_b2_id / "child.counts.json")
    assert _summary(table_script.build(d_b2_id, attempts=[id_only])) == (0, 0)

    # R15-4 (B3): a selection whose circuit counts come from the opposite split half is refused.
    bad_half_d = child_h.to_dict()
    bad_half_d["circuits"][0] = right_h.select(["readout"]).to_dict()["circuits"][0]
    d_b3 = tmp_path / "r15_b3_other_half"
    save_run(d_b3, c, "a")
    left_h.save(d_b3 / "left.counts.json")
    right_h.save(d_b3 / "right.counts.json")
    MeasuredCounts.model_validate(bad_half_d).save(d_b3 / "bad_child.counts.json")
    assert _summary(table_script.build(d_b3, attempts=[id_only])) == (0, 0)

    # R15-1 (B4): a raw attempt naming a loaded selection preserves its restriction link onto an
    # anonymous saved acquisition across reload even when the raw attempt is absent on reload.
    d_b4_orig = tmp_path / "r15_b4_orig"
    save_run(d_b4_orig, c_no_id, "u")
    s_b4 = dict(
        table_script.build(d_b4_orig, attempts=[dict(a, counts_sha256=c_no_id.sha256)])["rows"][0],
        attempt_id=None,
        scheduled_role="early",
        interval_eligible=False,
    )
    sub_b4 = c_no_id.select(["readout"])
    d_b4_sel = tmp_path / "r15_b4_sel"
    d_b4_sel.mkdir()
    sub_b4.save(d_b4_sel / "sub.counts.json")
    raw_b4 = {"attempt_id": a["attempt_id"], "counts_sha256": sub_b4.sha256, "status": "collected"}
    deny_b4 = {"attempt_id": a["attempt_id"], "status": "submitted", "publication_permitted": False}
    z_b4 = table_script.build(d_b4_sel, attempts=[raw_b4], early_rows=[s_b4])
    b4_path = tmp_path / "b4_reload.json"
    b4_path.write_text(json.dumps(z_b4), encoding="utf-8")
    z_b4_later = table_script.build(
        d_b4_sel, attempts=[deny_b4], early_rows=table_script.load_early_rows(b4_path)
    )
    assert _summary(z_b4_later) == (0, 0) and c_no_id.sha256 not in json.dumps(z_b4_later)

    # R15-6 (B5): loading the original counts beside a saved acquisition preserves raw failure,
    # partial, and trial restrictions identically to having only the saved acquisition.
    d_b5 = tmp_path / "r15_b5_same"
    save_run(d_b5, root_r12, "e")
    for ch, want_sum in (
        ({"status": "failed", "completion": "failed"}, (0, 0)),
        ({"status": "partial", "completion": "partial"}, (1, 0)),
        ({"scheduled_role": "trial"}, (0, 0)),
    ):
        raw_b5 = dict(att_r12, **ch)
        for src_dir in (None, d_b5):
            z_b5 = table_script.build(src_dir, attempts=[raw_b5], early_rows=[row_r12])
            assert _summary(z_b5) == want_sum, (ch, src_dir)

    # R15-7 (B6): a foreign failed submission claiming A's digest stays a separate failed attempt
    # regardless of whether its ID sorts before or after A, with or without raw A.
    a8 = "att_" + "8" * 16
    c_a8 = _changed(c, attempt_id=a8)
    att_a8 = dict(a, attempt_id=a8, counts_sha256=c_a8.sha256)
    d_b6 = tmp_path / "r15_b6"
    save_run(d_b6, c_a8, "a8")
    for digit in ("1", "f"):
        b_id = "att_" + digit * 16
        fail_b = dict(att_a8, attempt_id=b_id, status="failed", completion="failed")
        for recs in ([fail_b], [att_a8, fail_b]):
            z_b6 = table_script.build(d_b6, attempts=recs, include_unpermitted=True)
            by_id = {r["attempt_id"]: (r["completion"], r["run_counts"]) for r in z_b6["rows"]}
            assert by_id == {a8: ("complete", c_a8.sha256), b_id: ("failed", None)}

    # R15-5 (D): simulator-labeled ID-only permissions never release hardware runs.
    for sim_label in (
        {"source": "hardware", "device_type": "simulator"},
        {"source": "simulated", "device_type": "simulator"},
    ):
        z_sim = table_script.build(folder, attempts=[dict(id_only, **sim_label)])
        assert _summary(z_sim) == (0, 0) and c.sha256 not in json.dumps(z_sim)


def test_anonymous_and_named_live_originals_keep_claim_identities_order_independent(
    plan: list[PlannedCircuit], tmp_path: Path, _stub_braket_aws: None
) -> None:
    live = acquire(plan, tmp_path / "live")

    def make_folder(name: str, counts: MeasuredCounts) -> Path:
        dest = tmp_path / name
        dest.mkdir()
        counts.save(dest / "run.counts.json")
        (dest / "run.profile.json").write_bytes(live.profile_path.read_bytes())
        return dest

    # Opus R16-1 / Astra R16-4: anonymous live counts with two named claims (collected + failed)
    # stay anonymous and preserve both claims' statuses identically in both ID sort orders.
    un = _changed(live.counts, attempt_id=_DROP)
    f_anon = make_folder("anon", un)
    for good, bad in (("1", "f"), ("f", "1")):
        good_id = "att_" + good * 16
        bad_id = "att_" + bad * 16
        ok = dict(
            live.attempt,
            attempt_id=good_id,
            counts_sha256=un.sha256,
            status="collected",
            publication_permitted=True,
        )
        no = dict(
            live.attempt,
            attempt_id=bad_id,
            counts_sha256=un.sha256,
            status="failed",
            completion="failed",
            publication_permitted=True,
        )
        z = table_script.build(f_anon, attempts=[ok, no])
        st = z["summary"]["per_device"]["iqm_garnet"]
        assert (st["attempted"], st["acquired"]) == (2, 1)
        acqs = [r for r in z["rows"] if r.get("counts")]
        assert len(acqs) == 1 and acqs[0]["attempt_id"] is None
        assert "contradictory_attempt" in acqs[0]["ineligible_reasons"]
        by_id = {r["attempt_id"]: r for r in z["rows"] if r["attempt_id"] is not None}
        assert by_id[good_id]["completion"] == "complete"
        assert by_id[bad_id]["completion"] == "failed"

    # Opus R16-2 / Astra R16-5: named live counts reconcile with their own claim without emitting
    # a duplicate row for that ID when an unnamed copy also names the digest.
    own_id = "att_" + "8" * 16
    c_own = _changed(live.counts, attempt_id=own_id)
    f_own = make_folder("own", c_own)
    a_own = dict(live.attempt, attempt_id=own_id, counts_sha256=c_own.sha256)
    unnamed = {k: v for k, v in a_own.items() if k != "attempt_id"}
    z_own = table_script.build(f_own, attempts=[a_own, unnamed], include_unpermitted=True)
    st_own = z_own["summary"]["per_device"]["iqm_garnet"]
    assert (st_own["attempted"], st_own["acquired"]) == (2, 1)
    assert [r["attempt_id"] for r in z_own["rows"] if r.get("attempt_id") == own_id] == [own_id]

    # Astra K3 safeguard: raw failed unpermitted A + saved permitted stub B on an anonymous
    # permitted original keeps the original anonymous and never confers permission onto A.
    un_perm = _changed(un, publication_permitted=True)
    f_sg = make_folder("sg", un_perm)
    raw_a = {
        k: v
        for k, v in dict(
            live.attempt,
            attempt_id="att_" + "a" * 16,
            counts_sha256=un_perm.sha256,
            status="failed",
            completion="failed",
        ).items()
        if k != "publication_permitted"
    }
    saved_b = table_script.attempt_row(
        dict(
            live.attempt,
            attempt_id="att_" + "c" * 16,
            counts_sha256=un_perm.sha256,
            status="collected",
            publication_permitted=True,
        )
    )
    z_sg = table_script.build(f_sg, attempts=[raw_a], early_rows=[saved_b])
    st_sg = z_sg["summary"]["per_device"]["iqm_garnet"]
    assert (st_sg["attempted"], st_sg["acquired"]) == (1, 1)
    assert all(
        r.get("attempt_id") != raw_a["attempt_id"]
        for r in z_sg["rows"] + z_sg.get("early_rows", [])
    )

    # M3-A parity on Braket fixture: live and saved anonymous counts agree when a named failed
    # claim and an unnamed collected claim both cite the exact digest, including after reload.
    a_fail = dict(raw_a, publication_permitted=True)
    unnamed_ok = {
        k: v
        for k, v in dict(
            live.attempt,
            counts_sha256=un_perm.sha256,
            status="collected",
            publication_permitted=True,
        ).items()
        if k != "attempt_id"
    }
    (saved_un,) = table_script.build(f_sg, attempts=[unnamed_ok])["rows"]
    saved_anon = dict(saved_un, attempt_id=None)
    live_m3 = table_script.build(f_sg, attempts=[a_fail, unnamed_ok], include_unpermitted=True)
    saved_m3 = table_script.build(
        None, early_rows=[saved_anon], attempts=[a_fail, unnamed_ok], include_unpermitted=True
    )
    reload_m3 = table_script.build(
        None, early_rows=saved_m3["early_rows"], include_unpermitted=True
    )
    for tab in (live_m3, saved_m3, reload_m3):
        st_m3 = tab["summary"]["per_device"]["iqm_garnet"]
        assert (st_m3["attempted"], st_m3["acquired"], st_m3["permitted"]) == (2, 1, 1)
        all_rows = tab["rows"] + tab.get("early_rows", [])
        acqs = [r for r in all_rows if "no_counts" not in (r.get("ineligible_reasons") or ())]
        assert (
            len(acqs) == 1 and acqs[0]["attempt_id"] is None and acqs[0]["completion"] == "complete"
        )

    # Opus R18-1 parity on Braket fixture: raw foreign claim, saved foreign stub, conflicting saved
    # acquisition, and reloaded builder output all flag contradictory_attempt (Count 2 = 0).
    site = _load_script("build_site")
    own_id2 = "att_" + "2" * 16
    foreign_id2 = "att_" + "3" * 16
    c_named = _changed(live.counts, attempt_id=own_id2)
    f_named = make_folder("opus_r18_1", c_named)
    own_claim = dict(
        live.attempt, attempt_id=own_id2, counts_sha256=c_named.sha256, publication_permitted=True
    )
    foreign_claim = dict(
        live.attempt,
        attempt_id=foreign_id2,
        counts_sha256=c_named.sha256,
        publication_permitted=True,
    )
    (base_live,) = table_script.build(f_named, include_unpermitted=True)["rows"]
    converted_early = table_script.build(
        f_named,
        early_rows=[dict(base_live, attempt_id=foreign_id2)],
        attempts=[own_claim],
        include_unpermitted=True,
    )["early_rows"]
    for saved_in, raw_in in (
        ([], [own_claim, foreign_claim]),
        ([table_script.attempt_row(foreign_claim)], [own_claim]),
        ([dict(base_live, attempt_id=foreign_id2)], [own_claim]),
        (converted_early, [own_claim]),
    ):
        z_op = table_script.build(f_named, early_rows=saved_in, attempts=raw_in)
        assert "contradictory_attempt" in z_op["rows"][0]["ineligible_reasons"]
        assert z_op["summary"]["count_2_devices"] == 0
        assert site.hardware_status(z_op)["count2Devices"] == 0

    # R19-5 & N3-A parity on Braket fixture: named live run + own claim + unnamed claim give the
    # same contradictory (2, 1) and Count 2 = 0 across raw, saved, mixed forms, and private reloads.
    unnamed_claim = {k: v for k, v in own_claim.items() if k != "attempt_id"}
    for idx, (saved_in, raw_in) in enumerate(
        (
            ([], [own_claim, unnamed_claim]),
            ([table_script.attempt_row(unnamed_claim)], [own_claim]),
            ([table_script.attempt_row(own_claim)], [unnamed_claim]),
        )
    ):
        z_mix = table_script.build(f_named, early_rows=saved_in, attempts=raw_in)
        z_priv = table_script.build(
            f_named, early_rows=saved_in, attempts=raw_in, include_unpermitted=True
        )
        p_rel = tmp_path / f"r19_5_reload_{idx}.json"
        p_rel.write_bytes(table_script.write(z_priv, p_rel, "T")[p_rel])
        z_rel = table_script.build(
            f_named, early_rows=table_script.load_early_rows(p_rel), attempts=raw_in
        )
        for z_check in (z_mix, z_rel):
            live_row = next(r for r in z_check["rows"] if r.get("counts"))
            assert "contradictory_attempt" in live_row["ineligible_reasons"]
            assert z_check["summary"]["count_2_devices"] == 0
            assert site.hardware_status(z_check)["count2Devices"] == 0
            per = z_check["summary"]["per_device"][live_row["device"]]
            assert (per["attempted"], per["acquired"]) == (2, 1)

    # R21-20: live named counts and a different saved acquisition sharing one physical attempt_id
    # flag contradictory_attempt and propagate worst completion across 3 builds, while a foreign
    # acquisition that only lists the ID in linked_attempt_ids does not block Count 2.
    other_d = "sha256:" + "5" * 64
    for mode, comp, want_acq in (("failed", "failed", 0), ("collected", "complete", 2)):
        saved_same_id = dict(
            base_live,
            counts=other_d,
            run_counts=other_d,
            attempt_id=own_id2,
            completion=comp,
            publication_permitted=True,
        )
        cur_early = [saved_same_id]
        for step in range(3):
            z20 = table_script.build(
                f_named, early_rows=cur_early, attempts=[own_claim], include_unpermitted=True
            )
            z20_pub = table_script.build(f_named, early_rows=cur_early, attempts=[own_claim])
            for zc in (z20, z20_pub):
                per = zc["summary"]["per_device"]["iqm_garnet"]
                assert (per["attempted"], per["acquired"]) == (2, want_acq)
                assert zc["summary"]["count_2_devices"] == 0
                assert site.hardware_status(zc)["count2Devices"] == 0
                live_r = next(r for r in zc["rows"] if r.get("run_counts") == c_named.sha256)
                assert "contradictory_attempt" in live_r["ineligible_reasons"]
                if comp == "failed":
                    assert live_r["completion"] == "failed"
            p20 = tmp_path / f"r21_20_{mode}_{step}.json"
            p20.write_bytes(table_script.write(z20, p20, "T")[p20])
            cur_early = table_script.load_early_rows(p20)

    saved_foreign_link = dict(
        base_live,
        counts=other_d,
        run_counts=other_d,
        attempt_id=foreign_id2,
        linked_attempt_ids=[own_id2],
        completion="complete",
        publication_permitted=True,
    )
    z20_ctrl = table_script.build(f_named, early_rows=[saved_foreign_link], attempts=[own_claim])
    live_ctrl = next(r for r in z20_ctrl["rows"] if r.get("run_counts") == c_named.sha256)
    assert "contradictory_attempt" not in live_ctrl["ineligible_reasons"]
    assert z20_ctrl["summary"]["count_2_devices"] == 1

    # Opus F-3: live anonymous permitted counts with saved/raw ok(A, D) and raw/saved ID-only
    # fail(A) propagate failed completion across all 4 storage forms and 3 builds.
    f_anon_id = "att_" + "9" * 16
    ok_anon = dict(
        live.attempt,
        attempt_id=f_anon_id,
        counts_sha256=un_perm.sha256,
        status="collected",
        publication_permitted=True,
    )
    fail_id_only = {
        k: v
        for k, v in dict(ok_anon, status="failed").items()
        if k not in ("counts_sha256", "counts")
    }
    for mask in ("RR", "RS", "SR", "SS"):
        sav_f3 = [
            table_script.attempt_row(r)
            for r, m in zip((ok_anon, fail_id_only), mask, strict=True)
            if m == "S"
        ]
        raw_f3 = [r for r, m in zip((ok_anon, fail_id_only), mask, strict=True) if m == "R"]
        cur_f3 = sav_f3
        for step in range(3):
            z_f3 = table_script.build(
                f_sg, early_rows=cur_f3, attempts=raw_f3, include_unpermitted=True
            )
            z_f3_pub = table_script.build(f_sg, early_rows=cur_f3, attempts=raw_f3)
            for zc in (z_f3, z_f3_pub):
                assert zc["summary"]["count_2_devices"] == 0
                assert site.hardware_status(zc)["count2Devices"] == 0
                acqs = [
                    r
                    for r in zc["rows"] + zc.get("early_rows", [])
                    if r.get("run_counts") == un_perm.sha256
                ]
                assert len(acqs) == 1 and acqs[0]["completion"] == "failed"
            p_f3 = tmp_path / f"opus_f3_{mask}_{step}.json"
            p_f3.write_bytes(table_script.write(z_f3, p_f3, "T")[p_f3])
            cur_f3 = table_script.load_early_rows(p_f3)

    # R22-4 on Braket fixture: overlapping unnamed placeholder bridge propagates a saved failure
    # on secondary digest X onto both anonymous and named live counts across all 4 storage forms.
    c_named_perm = _changed(c_named, publication_permitted=True)
    f_named_perm = make_folder("named_perm", c_named_perm)
    for tag, live_dir, live_sha in (
        ("anon", f_sg, un_perm.sha256),
        ("named", f_named_perm, c_named_perm.sha256),
    ):
        p_br = {"device": "iqm_garnet", "scheduled_role": "scheduled"}
        fail_x = p_br | {"counts_sha256": other_d, "status": "failed"}
        bridge = p_br | {"counts_sha256": live_sha, "extra_counts_sha256": [other_d]}
        for mask in ("RR", "RS", "SR", "SS"):
            sav_b = [
                table_script.attempt_row(r)
                for r, m in zip((fail_x, bridge), mask, strict=True)
                if m == "S"
            ]
            raw_b = [r for r, m in zip((fail_x, bridge), mask, strict=True) if m == "R"]
            z_b = table_script.build(live_dir, early_rows=sav_b, attempts=raw_b)
            live_b = next(r for r in z_b["rows"] if r.get("run_counts") == live_sha)
            assert live_b["completion"] == "failed", (tag, mask)
            assert site.hardware_status(z_b)["weekly"] == 0, (tag, mask)
