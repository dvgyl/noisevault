"""scripts/run_on_braket.py on the free Braket LocalEmulator, with synthetic device properties.

No test opens an AWS account. ``Hardware`` puts a LocalEmulator behind the AwsDevice interface,
so the tests take the paid path (cost check, job file, collection) without a paid device.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import require

import noisevault as nv
from noisevault import gates
from noisevault.counts import PlannedCircuit, load_counts, plan, program_hash, simulate
from noisevault.design import permute_circuits, select_paid_tests
from noisevault.errors import NoiseVaultError, install_hint
from noisevault.profile import Profile
from noisevault.qualification import qualify_run
from noisevault.reference import MAX_QUBITS, Op
from noisevault.suite import TEST_SEED, role, suite

require("braket.emulation.local_emulator")
from botocore.exceptions import ClientError  # noqa: E402
from braket.emulation.local_emulator import LocalEmulator  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_on_braket.py"
FIXTURES = ROOT / "tests" / "fixtures" / "braket"
GARNET = "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
EMERALD = "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald"
CEPHEUS = "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q"
IBEX = "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1"
FORTE = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"
DEVICES = {
    GARNET: "iqm_garnet_run.json",
    CEPHEUS: "rigetti_cepheus_run.json",
    IBEX: "aqt_ibex_run.json",
    FORTE: "ionq_forte_run.json",
}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_on_braket", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()
QUOTA = ClientError(
    {
        "Error": {"Code": "ServiceQuotaExceededException", "Message": "too many tasks"},
        "ResponseMetadata": {"HTTPStatusCode": 402},
    },
    "CreateQuantumTask",
)
REFUSED = (
    "An error occurred (ServiceQuotaExceededException) when calling the CreateQuantumTask"
    " operation: too many tasks"
)


@dataclass
class Hardware:
    """A LocalEmulator behind the AwsDevice interface. It keeps every task that it creates."""

    emulator: Any
    tasks: dict[str, Any] = field(default_factory=dict)
    refuse_from: int | None = None
    failure: BaseException = field(default_factory=lambda: QUOTA)
    options: list[dict[str, Any]] = field(default_factory=list)

    def run(self, specification: Any, shots: int, **options: Any) -> Any:
        if self.refuse_from is not None and len(self.tasks) >= self.refuse_from:
            raise self.failure
        self.options.append(options)
        task = self.emulator.run(specification, shots=shots)
        self.tasks[task.id] = task
        return task


def _properties(arn: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / DEVICES[arn]).read_text(encoding="utf-8"))
    return data


def _target(
    arn: str,
    properties: dict[str, Any] | None = None,
    *,
    device_status: str | None = "ONLINE",
    raw_device: dict[str, Any] | None = None,
) -> tuple[Any, Hardware]:
    properties = properties or _properties(arn)
    hardware = Hardware(LocalEmulator.from_json(json.dumps(properties)))
    name = script.device_name(arn)
    envelope = (
        raw_device
        if raw_device is not None
        else {
            "deviceArn": arn,
            "deviceName": name,
            "deviceStatus": device_status,
            "deviceCapabilities": json.dumps(properties, sort_keys=True),
        }
    )
    raw_sha256 = hashlib.sha256(script._canonical_json(envelope)).hexdigest()
    return (
        script.Target(
            arn,
            name,
            hardware,
            properties,
            raw_device=envelope,
            retrieved_at=datetime(2026, 12, 6, 12, 0, tzinfo=UTC),
            raw_sha256=raw_sha256,
            device_status=device_status,
        ),
        hardware,
    )


@dataclass
class Run:
    output: Path
    pending: Path
    hardware: Hardware
    target: Any

    def __call__(self, **kwargs: Any) -> Any:
        options: dict[str, Any] = {
            "shots": 400,
            "output": self.output,
            "pending": self.pending,
            "open_target": lambda: self.target,
            "open_task": self.hardware.tasks.__getitem__,
            "price": None,
            "confirm_cost": Decimal("1000"),
            "device_arn": self.target.arn,
            # A paid scheduled or spare run needs the locked series design. The collection tests
            # use trial runs, and the series tests give the role, the slot and the tests.
            "scheduled_role": "trial",
        }
        options |= kwargs
        if "confirm_hash" not in kwargs and options["confirm_cost"] is not None:
            options["confirm_hash"] = self.manifest_hash(options)
        return script.run(**options)

    def manifest_hash(self, options: dict[str, Any]) -> str | None:
        """The hash that a preview of ``self.target`` shows, as a person would confirm it."""
        if self.target.local is not None:
            return None
        try:
            batch = script.prepare(
                self.target,
                options["shots"],
                options["price"] or script._price(self.target.arn),
                deep=options.get("deep", False),
                budget=options.get("budget"),
                tests=options.get("tests", script.DEFAULT_TESTS),
                max_circuits=options.get("max_circuits"),
                single_task=options.get("single_task", False),
                slot_id=options.get("slot_id"),
            )
        except NoiseVaultError:
            return None
        return str(script.build_manifest(batch, self.target)[2][:12])


def _run(tmp_path: Path, arn: str = GARNET) -> Run:
    target, hardware = _target(arn)
    output = tmp_path / "dev.counts.json"
    return Run(output, tmp_path / "dev.job.json", hardware, target)


@pytest.fixture
def garnet(tmp_path: Path) -> Iterator[Run]:
    yield _run(tmp_path)


# The cost --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arn", "shots", "program_set", "dollars"),
    [
        (GARNET, 4000, True, "23.50"),
        (CEPHEUS, 4000, True, "7.10"),
        (IBEX, 2000, False, "189.20"),
        (FORTE, 4000, False, "1281.20"),
        (FORTE, 1000, False, "321.20"),
    ],
)
def test_one_run_costs_the_task_price_per_task_and_the_shot_price_per_shot(
    arn: str, shots: int, program_set: bool, dollars: str
) -> None:
    target, _ = _target(arn)
    batch = script.prepare(target, shots, script.PRICES[arn])
    assert len(batch.planned) == 4
    assert batch.program_set is program_set
    assert batch.cost == Decimal(dollars)


def test_aqt_takes_at_most_2000_shots_in_one_task_and_is_pinned_to_single_tasks(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, IBEX)
    with pytest.raises(NoiseVaultError, match="runs 1 to 2000 shots per task, not 4000"):
        run(shots=4000, confirm_cost=None)
    target, _ = _target(IBEX)
    assert script.prepare(target, 500, script.PRICES[IBEX]).program_set is False
    assert script.prepare(target, 600, script.PRICES[IBEX]).program_set is False


def test_a_program_set_over_the_device_limits_becomes_one_task_per_circuit() -> None:
    properties = _properties(GARNET)
    properties["action"]["braket.ir.openqasm.program_set"]["maximumTotalShots"] = 1000
    target, _ = _target(GARNET, properties)
    batch = script.prepare(target, 4000, script.PRICES[GARNET])
    assert batch.program_set is False
    assert batch.cost == 4 * Decimal("0.30") + 16000 * Decimal("0.00145")


def test_without_confirm_cost_the_script_shows_the_cost_and_submits_nothing(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    assert garnet(confirm_cost=None) is None
    out = capsys.readouterr().out
    manifest_path = garnet.output.with_name("dev.manifest.json")
    assert manifest_path.exists()
    hash12 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    assert "about $2.62 ($0.30 a task, $0.00145 a shot)" in out
    assert out.endswith(
        f"nothing submitted. To submit, run the same command with --confirm-cost 2.62 {hash12}\n"
    )
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()


def test_a_confirmed_cost_below_the_estimate_submits_nothing(garnet: Run) -> None:
    with pytest.raises(NoiseVaultError) as caught:
        garnet(confirm_cost=Decimal("2.61"))
    assert caught.value.message == (
        "the run costs about $2.62, more than --confirm-cost 2.61. The script submitted nothing"
    )
    assert str(caught.value.hint).startswith("give --confirm-cost 2.62 ")
    assert str(caught.value.hint).endswith(" to accept the cost")
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()


def test_a_device_without_a_known_price_needs_both_prices(tmp_path: Path) -> None:
    other = "arn:aws:braket:us-east-1::device/qpu/ionq/Tempo-1"
    target, hardware = _target(FORTE)
    run = Run(tmp_path / "t.counts.json", tmp_path / "t.job.json", hardware, target)
    run.target = script.Target(
        other, script.device_name(other), hardware, target.properties, device_status="ONLINE"
    )
    with pytest.raises(NoiseVaultError, match="the script has no price for " + other):
        run(confirm_cost=None)
    price = script.Price(Decimal("0.30"), Decimal("0.03"))
    assert run(confirm_cost=None, price=price) is None
    assert script.device_name(other) == "ionq_tempo-1"


# The plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize("arn", list(DEVICES))
def test_each_planned_gate_runs_as_one_native_gate_in_a_verbatim_box(arn: str) -> None:
    target, _ = _target(arn)
    _assert_native(script.prepare(target, 100, script.PRICES[arn]), target)


@pytest.mark.parametrize("arn", list(DEVICES))
def test_each_gate_of_the_deep_circuit_set_runs_as_one_native_gate(arn: str) -> None:
    target, _ = _target(arn)
    batch = script.prepare(target, 100, script.PRICES[arn], deep=True)
    dropped = {name for name, _ in batch.gate_filtered}
    if arn == FORTE:
        assert "qubits_d256" in dropped
        assert all(len(c.ops) <= 2000 for c in batch.planned)
    else:
        assert not dropped
    assert [c.name for c in batch.planned] == [
        name for name in _narrow(batch.profile) if name not in dropped
    ]
    assert len(batch.planned) > 20
    _assert_native(batch, target)


def _narrow(profile: Profile) -> list[str]:
    """The names of the circuits of ``suite`` that a Braket run keeps: 10 qubits or fewer."""
    return [c.name for c in suite(profile) if len(c.qubits) <= MAX_QUBITS]


def _with_a_wide_circuit(profile: Profile) -> tuple[PlannedCircuit, ...]:
    wide = PlannedCircuit(name="clifford_n20_d3", qubits=tuple(range(20)), ops=())
    return (*suite(profile), wide)


@pytest.mark.parametrize("budget", [None, Decimal("2")])
def test_a_suite_run_leaves_out_each_circuit_above_10_qubits_and_says_so(
    garnet: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    budget: Decimal | None,
) -> None:
    monkeypatch.setattr(script, "suite", _with_a_wide_circuit)
    target, _ = _target(GARNET)

    batch = script.prepare(target, 100, script.PRICES[GARNET], deep=True, budget=budget)
    assert garnet(confirm_cost=None, deep=True, budget=budget, scheduled_role="trial") is None

    assert batch.left_out == 1
    assert all(len(c.qubits) <= MAX_QUBITS for c in batch.planned)
    out = capsys.readouterr().out
    assert "1 circuit on more than 10 qubits, which nv compare cannot score" in out


def _assert_native(batch: Any, target: Any) -> None:
    natives = {g.lower() for g in target.properties["paradigm"]["nativeGateSet"]}
    for planned, built in zip(batch.planned, batch.circuits, strict=True):
        source = built.to_ir("OPENQASM").source
        assert "#pragma braket verbatim\nbox{" in source
        assert "qubit[" not in source
        body = source.split("box{\n", 1)[1].split("}", 1)[0]
        assert {
            statement.split("(")[0].split(" ")[0] for statement in body.split(";\n") if statement
        } <= natives
        assert [m for m in source.split("\n") if "measure" in m] == [
            f"b[{i}] = measure ${q};" for i, q in enumerate(planned.qubits)
        ]
        gates_ran = [
            i
            for i in built.instructions
            if i.operator.name not in ("StartVerbatimBox", "EndVerbatimBox", "Measure")
        ]
        assert len(gates_ran) == len(planned.ops)
        for op, instruction in zip(planned.ops, gates_ran, strict=True):
            assert [int(q) for q in instruction.target] == [planned.qubits[q] for q in op.qubits]
            assert script._same_up_to_phase(
                instruction.operator.to_matrix(), gates.unitary(op.name, op.params)
            )


@pytest.mark.parametrize(
    ("op", "natives", "braket"),
    [
        (Op("r", (0,), (math.pi / 2, 0.3)), ["gpi", "gpi2", "ms"], "GPi2"),
        (Op("r", (0,), (math.pi, 0.3)), ["gpi", "gpi2", "ms"], "GPi"),
        (Op("r", (0,), (0.7, 0.3)), ["gpi", "gpi2", "ms"], None),
        (Op("r", (0,), (0.7, 0.3)), ["prx", "cz"], "PRx"),
        (Op("rx", (0,), (0.7,)), ["prx", "cz"], "PRx"),
        (Op("rx", (0,), (0.7,)), ["rx", "rz", "cz"], "Rx"),
        (Op("cx", (0, 1), ()), ["cnot"], "CNot"),
        (Op("ms", (0, 1), (0.2, 0.4)), ["ms"], "MS"),
        (Op("rxx", (0, 1), (0.9,)), ["xx"], "XX"),
        (Op("rzz", (0, 1), (0.9,)), ["zz"], "ZZ"),
        (Op("cz", (0, 1), ()), ["iswap"], None),
        (Op("sx", (0,), ()), ["prx"], None),
    ],
)
def test_a_native_gate_is_chosen_only_when_its_matrix_matches(
    op: Op, natives: list[str], braket: str | None
) -> None:
    gate = script.native_gate(op, natives)
    assert (None if gate is None else type(gate).__name__) == braket


def test_a_gate_that_is_not_native_is_refused_before_anything_is_saved(garnet: Run) -> None:
    properties = _properties(GARNET)
    properties["paradigm"]["nativeGateSet"] = ["cz", "gpi"]
    garnet.target = script.Target(
        GARNET, "iqm_garnet", garnet.hardware, properties, device_status="ONLINE"
    )
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == (
        "circuit ghz_chain: r(1.5708, 0.785398) on qubit 1 is not one native gate of iqm_garnet,"
        " whose native gates are cz, gpi"
    )
    assert not garnet.pending.exists()


def test_a_device_without_verbatim_compilation_is_refused(garnet: Run) -> None:
    properties = _properties(GARNET)
    properties["action"]["braket.ir.openqasm.program"]["supportedPragmas"] = []
    garnet.target = script.Target(
        GARNET, "iqm_garnet", garnet.hardware, properties, device_status="ONLINE"
    )
    with pytest.raises(NoiseVaultError, match="does not list verbatim compilation"):
        garnet()


@pytest.mark.parametrize("arn", [IBEX, FORTE])
def test_the_plan_holds_no_delay_and_the_profile_says_why(arn: str) -> None:
    name = script.device_name(arn)
    stated = nv.from_braket(_properties(arn), device=name)
    assert any(op.name == "delay" for c in plan(stated) for op in c.ops)
    profile = script.calibration(_properties(arn), name)
    assert not any(op.name == "delay" for c in plan(profile) for op in c.ops)
    assert all("duration_ns" not in g for g in profile.to_dict()["gates"].values())
    assert any("removed the gate durations" in note for note in profile.provenance.notes)
    assert profile.to_dict()["readout"] == stated.to_dict()["readout"]


def test_a_calibration_without_durations_is_kept_as_imported() -> None:
    stated = nv.from_braket(_properties(GARNET), device="iqm_garnet")
    assert script.calibration(_properties(GARNET), "iqm_garnet") == stated


def test_a_braket_key_lists_the_measured_qubits_in_their_order() -> None:
    circuit = PlannedCircuit(name="c", qubits=(4, 2, 7), ops=())
    found = {"100": 3, "011": 5}
    assert script._clbit0_left(circuit, found, [2, 7, 4]) == {"010": 3, "101": 5}
    with pytest.raises(
        NoiseVaultError, match="Braket measured qubits 2-4, not the planned qubits 2-3"
    ):
        script._clbit0_left(PlannedCircuit(name="c", qubits=(2, 3), ops=()), {"00": 1}, [2, 4])


# The deep circuit set and the budget -----------------------------------------------------------


@functools.cache
def _designed(arn: str, budget: str) -> Any:
    target, _ = _target(arn)
    return script.prepare(target, 0, script.PRICES[arn], budget=Decimal(budget))


def _reuse(monkeypatch: pytest.MonkeyPatch, arn: str, budget: str) -> Any:
    """Make run() take the cached batch, so that a test makes each design only one time."""
    batch = _designed(arn, budget)

    def prepare(target: Any, shots: int, price: Any, **options: Any) -> Any:
        assert options == {
            "deep": False,
            "budget": Decimal(budget),
            "tests": 2,
            "max_circuits": None,
            "single_task": False,
            "slot_id": None,
        }
        return batch

    monkeypatch.setattr(script, "prepare", prepare)
    return batch


@pytest.mark.parametrize(
    ("arn", "budget"), [(FORTE, "50"), (IBEX, "100"), (GARNET, "2"), (CEPHEUS, "10.50")]
)
def test_a_budget_run_costs_at_most_the_budget_and_one_more_shot_costs_more(
    arn: str, budget: str
) -> None:
    batch = _designed(arn, budget)
    price = script.PRICES[arn]
    n = len(batch.planned)
    assert batch.design is not None and batch.planned == batch.design.circuits
    assert batch.shots == batch.design.shots >= 100
    assert batch.cost == script.estimate(price, n, batch.shots, batch.program_set)
    assert batch.cost <= Decimal(budget)
    assert script.estimate(price, n, batch.shots + 1, batch.program_set) > Decimal(budget)
    assert batch.program_set is (arn not in (FORTE, IBEX))
    names = [c.name for c in batch.planned]
    assert {"readout", "readout_1"} <= set(names)
    assert [role(name) for name in names].count("test_near") == 2
    assert names == [n for n in _narrow(batch.profile) if n in names]


@pytest.mark.parametrize(
    ("limit", "value", "budget", "program_set"),
    [("maximumTotalShots", 1500, "3", True), ("maximumExecutables", 3, "3", False)],
)
def test_a_design_keeps_to_the_program_set_limits_or_pays_one_task_per_circuit(
    limit: str, value: int, budget: str, program_set: bool
) -> None:
    properties = _properties(GARNET)
    limits = properties["action"]["braket.ir.openqasm.program_set"]
    limits[limit] = value
    target, _ = _target(GARNET, properties)
    price = script.PRICES[GARNET]
    batch = script.prepare(target, 0, price, budget=Decimal(budget))
    n = len(batch.planned)
    assert batch.program_set is program_set
    assert n * batch.shots <= limits["maximumTotalShots"] or not program_set
    assert batch.cost == script.estimate(price, n, batch.shots, batch.program_set)
    assert batch.cost <= Decimal(budget)


def test_the_design_for_one_task_keeps_to_the_limits_while_it_selects_the_circuits() -> None:
    properties = _properties(GARNET)
    limits = properties["action"]["braket.ir.openqasm.program_set"]
    limits["maximumExecutables"] = 5
    target, _ = _target(GARNET, properties)
    price = script.PRICES[GARNET]

    batch = script.prepare(target, 0, price, budget=Decimal("2"))

    assert batch.program_set is True
    assert len(batch.planned) == 5
    assert len(batch.planned) * batch.shots <= limits["maximumTotalShots"]
    assert batch.cost <= Decimal("2")
    assert script.estimate(price, 5, batch.shots + 1, True) > Decimal("2")


def test_a_budget_run_shows_the_design_and_saves_exactly_its_circuits(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = _reuse(monkeypatch, GARNET, "2")
    assert garnet(confirm_cost=None, budget=Decimal("2"), scheduled_role="trial") is None
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert ["circuit", "qubits", "gates", "role"] in [x.split() for x in lines]
    for c in batch.planned:
        assert any(x.startswith(f"{c.name} ") and x.endswith(f"  {role(c.name)}") for x in lines)
    assert "budget          $2\n" in out
    assert f"shots           {batch.shots} per circuit, {len(batch.planned)} circuits in 1" in out
    assert "gate factor     predicted standard error " in out
    assert "readout factor  predicted standard error " in out
    shown = script._cents(batch.cost)
    assert shown <= Decimal("2")
    manifest_path = garnet.output.with_name("dev.manifest.json")
    hash12 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    assert out.endswith(f"run the same command with --confirm-cost {shown} {hash12}\n")
    assert not garnet.hardware.tasks

    measured = garnet(
        confirm_cost=shown, confirm_hash=hash12, budget=Decimal("2"), scheduled_role="trial"
    )
    assert load_counts(garnet.output) == measured
    assert [(c.name, c.qubits, c.ops) for c in measured.circuits] == [
        (c.name, c.qubits, c.ops) for c in batch.planned
    ]
    assert all(c.shots == batch.shots for c in measured.circuits)
    assert measured.execution.options["shots"] == batch.shots
    assert len(garnet.hardware.tasks) == 1


def test_a_budget_run_on_a_device_without_program_sets_runs_one_task_per_circuit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    batch = _reuse(monkeypatch, FORTE, "50")
    measured = run(budget=Decimal("50"), scheduled_role="trial")
    assert [c.name for c in measured.circuits] == [c.name for c in batch.planned]
    assert len(run.hardware.tasks) == len(batch.planned)
    assert measured.execution.options["program_set"] is False
    assert load_counts(run.output) == measured


def test_a_budget_below_the_smallest_design_submits_nothing(garnet: Run) -> None:
    with pytest.raises(NoiseVaultError) as caught:
        garnet(budget=Decimal("0.50"), scheduled_role="trial")
    assert caught.value.message == (
        "a budget of 0.5 does not pay 100 shots of 5 circuits, which cost 1.02. The script"
        " submitted nothing"
    )
    assert caught.value.hint == "give a larger --budget"
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()


def test_a_suite_run_on_an_ion_trap_saves_every_suite_circuit(tmp_path: Path) -> None:
    run = _run(tmp_path, IBEX)
    measured = run(shots=10, deep=True)
    profile = nv.load(str(run.output.with_name("dev.profile.json")))
    assert [c.name for c in load_counts(run.output).circuits] == _narrow(profile)
    assert len(run.hardware.tasks) == len(measured.circuits)
    assert all(c.shots == 10 for c in measured.circuits)


def test_the_same_command_collects_a_stopped_suite_run(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    collect = script.collect
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        garnet(shots=10, deep=True)
    monkeypatch.setattr(script, "collect", collect)
    capsys.readouterr()
    measured = garnet(confirm_cost=None)
    assert measured is not None
    assert len(garnet.hardware.tasks) == 1
    assert capsys.readouterr().out.startswith("collecting task ")
    profile = nv.load(str(garnet.output.with_name("dev.profile.json")))
    assert [c.name for c in load_counts(garnet.output).circuits] == _narrow(profile)
    assert not garnet.pending.exists()


def test_a_shown_cost_is_rounded_up_to_the_cent() -> None:
    assert script._cents(Decimal("0.4717")) == Decimal("0.48")
    assert script._cents(Decimal("2.62")) == Decimal("2.62")


# The run ---------------------------------------------------------------------------------------


def test_a_run_saves_the_counts_and_the_calibration_that_nv_compare_scores(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    measured = garnet()
    profile_path = garnet.output.with_name("dev.profile.json")
    assert load_counts(garnet.output) == measured
    profile = nv.load(str(profile_path))
    assert (measured.backend, measured.profile.id) == ("iqm_garnet", "iqm_garnet")
    assert measured.profile.fingerprint == profile.calibration_fingerprint
    assert measured.source == "simulated"
    assert [(c.name, c.qubits, c.ops) for c in measured.circuits] == [
        (c.name, c.qubits, c.ops) for c in plan(profile)
    ]
    assert all(c.shots == 400 for c in measured.circuits)
    (task_id,) = garnet.hardware.tasks
    assert measured.execution.job_ids == (task_id,)
    assert measured.execution.options["program_set"] is True
    assert measured.execution.client.startswith("amazon-braket-sdk ")
    assert not garnet.pending.exists()
    result = profile.compare(measured)
    assert result.p_value is not None and result.p_value > 0.001
    out = capsys.readouterr().out
    assert f"next            nv compare {profile_path} {garnet.output}\n" in out


def test_a_device_without_program_sets_runs_one_task_per_circuit(tmp_path: Path) -> None:
    run = _run(tmp_path, FORTE)
    measured = run(shots=100)
    assert len(run.hardware.tasks) == 4
    assert measured.execution.job_ids == tuple(run.hardware.tasks)
    assert measured.execution.options["program_set"] is False


def test_the_job_file_holds_the_plan_and_each_task_before_the_wait(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[dict[str, Any]]] = []

    def look(tasks: Any, submitted: Any, *_: Any) -> Any:
        seen.append([json.loads(x) for x in garnet.pending.read_text().splitlines()])
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "collect", look)
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == "stopped before the script saved the counts"
    assert str(caught.value.hint).startswith("run the same command again to collect them.")
    first, task, end = seen[0]
    assert end == {"end": 1}
    assert first["device"] == GARNET and first["program_set"] is True and first["shots"] == 400
    assert [c["name"] for c in first["planned"]] == [
        "ghz_chain",
        "mirror",
        "single_qubit",
        "readout",
    ]
    assert len(first["programs"]) == 4
    assert task == {
        "task": next(iter(garnet.hardware.tasks)),
        "circuits": [c["name"] for c in first["planned"]],
    }
    assert garnet.pending.exists()


def test_the_same_command_collects_a_stopped_wait_and_submits_nothing(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    collect = script.collect
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        garnet()
    monkeypatch.setattr(script, "collect", collect)
    capsys.readouterr()
    measured = garnet(confirm_cost=None)
    assert measured is not None
    assert len(garnet.hardware.tasks) == 1
    assert capsys.readouterr().out.startswith(f"collecting task {measured.execution.job_ids[0]}")
    assert not garnet.pending.exists()


def test_a_refused_first_task_leaves_no_job_file(garnet: Run) -> None:
    garnet.hardware.refuse_from = 0
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == f"Braket refused the task ({REFUSED})"
    assert not garnet.pending.exists()


@pytest.mark.parametrize("failure", [TimeoutError("read timed out"), KeyboardInterrupt()])
def test_a_first_task_that_braket_did_not_confirm_keeps_the_job_file(
    garnet: Run, failure: BaseException
) -> None:
    garnet.hardware.refuse_from = 0
    garnet.hardware.failure = failure
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message.startswith("Braket did not confirm the task (")
    assert caught.value.message.endswith("). Braket may have accepted it")
    assert caught.value.hint == (
        f"look for a new task in the Amazon Braket console. If there is none, delete"
        f" {garnet.pending} and run the command again. The script submits nothing while the job"
        " file exists"
    )
    end = json.loads(garnet.pending.read_text().splitlines()[-1])
    assert end == {"end": 0, "unconfirmed": script._reason(failure)}
    garnet.hardware.refuse_from = None
    with pytest.raises(NoiseVaultError) as again:
        garnet()
    assert again.value.message == f"{garnet.pending} records no task"
    assert not garnet.hardware.tasks


def _client_error(status: int | None) -> ClientError:
    response: dict[str, Any] = {"Error": {"Code": "Error", "Message": "no answer"}}
    if status is not None:
        response["ResponseMetadata"] = {"HTTPStatusCode": status}
    return ClientError(response, "CreateQuantumTask")  # type: ignore[arg-type]


@pytest.mark.parametrize("status", [408, 409, 500, 503, None])
def test_a_service_error_that_can_follow_a_created_task_keeps_the_job_file(
    garnet: Run, status: int | None
) -> None:
    garnet.hardware.refuse_from = 0
    garnet.hardware.failure = _client_error(status)
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message.endswith("Braket may have accepted it")
    assert garnet.pending.exists()


@pytest.mark.parametrize("status", [400, 402, 403, 429])
def test_a_client_error_is_a_refusal(garnet: Run, status: int) -> None:
    garnet.hardware.refuse_from = 0
    garnet.hardware.failure = _client_error(status)
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message.startswith("Braket refused the task (")
    assert not garnet.pending.exists()


def test_counts_that_another_run_saved_after_the_first_check_stop_the_submission(
    garnet: Run,
) -> None:
    garnet.output.write_text("{}")
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == (
        f"{garnet.output} exists, so another run saved its counts. The script submitted nothing"
    )
    assert not garnet.pending.exists()
    assert not garnet.hardware.tasks


def test_tasks_accepted_before_a_refusal_are_collected_by_the_same_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, FORTE)
    run.hardware.refuse_from = 2
    with pytest.raises(NoiseVaultError) as caught:
        run(shots=100)
    assert caught.value.message.startswith("Braket accepted 2 tasks (")
    assert caught.value.message.endswith(f"), and then the submission stopped ({REFUSED})")
    run.hardware.refuse_from = None
    measured = run(shots=100)
    assert [c.name for c in measured.circuits] == ["ghz_chain", "mirror"]
    assert len(run.hardware.tasks) == 2
    err = capsys.readouterr().err
    assert "warning: the counts leave out single_qubit, readout" in err


def test_a_lost_connection_after_some_tasks_says_the_next_task_may_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, FORTE)
    run.hardware.refuse_from = 1
    run.hardware.failure = ConnectionError("connection reset")
    with pytest.raises(NoiseVaultError) as caught:
        run(shots=100)
    assert caught.value.message.endswith(
        "(connection reset). Braket may also have accepted the next task"
    )
    end = json.loads(run.pending.read_text().splitlines()[-1])
    assert end == {"end": 1, "unconfirmed": "connection reset"}
    capsys.readouterr()
    run.hardware.refuse_from = None
    measured = run(shots=100)
    assert [c.name for c in measured.circuits] == ["ghz_chain"]
    assert "connection reset" in measured.execution.options["unconfirmed"]
    (task_id,) = run.hardware.tasks
    assert (
        f"warning: Braket did not answer the request after task {task_id} (connection reset), so"
        " Braket may have accepted one more task. Look for it in the Amazon Braket console. The"
        " counts leave it out"
    ) in capsys.readouterr().err


def test_an_end_line_that_a_full_disk_cuts_off_is_removed_or_left_out_with_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, FORTE)
    run.hardware.refuse_from = 2
    write = script.os.write

    def full_disk(fd: int, data: Any) -> int:
        if bytes(data).startswith(b'{"end"'):
            write(fd, bytes(data)[:7])
            raise OSError(28, "No space left on device")
        return write(fd, data)

    monkeypatch.setattr(script.os, "write", full_disk)
    with pytest.raises(NoiseVaultError):
        run(shots=100)
    monkeypatch.undo()
    assert "To collect the tasks, add --partial" in capsys.readouterr().err
    lines = run.pending.read_bytes().splitlines(keepends=True)
    assert len(lines) == 3 and lines[-1].endswith(b"\n")
    run.pending.write_bytes(b"".join(lines) + b'{"end":')
    run.hardware.refuse_from = None
    measured = run(shots=100, partial=True)
    assert [c.name for c in measured.circuits] == ["ghz_chain", "mirror"]


def test_a_job_file_without_the_end_of_its_submission_waits_for_the_submitting_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        run(shots=100)
    monkeypatch.undo()
    lines = run.pending.read_text().splitlines()
    assert json.loads(lines[-1]) == {"end": 4}
    run.pending.write_text("\n".join(lines[:3]) + "\n")
    with pytest.raises(NoiseVaultError) as caught:
        run(shots=100)
    assert caught.value.message == (
        f"{run.pending} records 2 of 4 tasks and no end of the submission, so another run may"
        " still submit tasks"
    )
    assert run.pending.exists()
    measured = run(shots=100, partial=True)
    assert [c.name for c in measured.circuits] == ["ghz_chain", "mirror"]
    assert len(run.hardware.tasks) == 4


def test_an_existing_counts_file_keeps_the_job_file_for_a_new_name(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    collect = script.collect

    def written_during_the_wait(*args: Any) -> Any:
        garnet.output.write_text("another program's file")
        return collect(*args)

    monkeypatch.setattr(script, "collect", written_during_the_wait)
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == f"could not save the counts, because {garnet.output} exists"
    assert garnet.output.read_text() == "another program's file"
    assert garnet.pending.exists()
    monkeypatch.undo()
    other = garnet.output.with_name("new.counts.json")
    measured = garnet(output=other, collect_only=True)
    assert measured is not None and other.exists()


def test_an_empty_job_file_is_damaged(garnet: Run) -> None:
    garnet.pending.write_bytes(b"")
    with pytest.raises(NoiseVaultError, match="is damaged"):
        garnet()


def test_a_damaged_job_file_names_its_tasks(garnet: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        garnet()
    (task_id,) = garnet.hardware.tasks
    lines = garnet.pending.read_text().splitlines()
    garnet.pending.write_text("{broken\n" + lines[1] + "\n")
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message.startswith(f"{garnet.pending} is damaged")
    assert f"find the tasks {task_id} in the Amazon Braket console" in str(caught.value.hint)


def test_tasks_on_another_device_are_refused(garnet: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        garnet()
    target, _ = _target(CEPHEUS)
    garnet.target = target
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message == f"{garnet.pending} records tasks on {GARNET}, not on {CEPHEUS}"


def test_a_job_id_that_cannot_be_saved_is_kept_in_a_new_job_file(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    append = script.Owned.append

    def full_disk(self: Any, data: bytes) -> None:
        if self.path == garnet.pending and b'"task"' in data:
            raise OSError(28, "No space left on device")
        append(self, data)

    monkeypatch.setattr(script.Owned, "append", full_disk)
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    (task_id,) = garnet.hardware.tasks
    kept = garnet.output.with_name(f"dev.{task_id}.job.json")
    assert caught.value.message == (
        f"could not save task {task_id} to {garnet.pending} ([Errno 28] No space left on device)."
        f" The script saved the tasks to {kept} and submitted no more tasks"
    )
    assert caught.value.hint == f"run the same command with --collect={kept} to collect them"
    monkeypatch.undo()
    garnet.pending.unlink()
    measured = garnet(pending=kept, collect_only=True)
    assert measured is not None and measured.execution.job_ids == (task_id,)
    assert not kept.exists()


def test_a_newer_calibration_from_before_the_run_gives_a_warning(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        garnet()
    monkeypatch.undo()
    properties = _properties(GARNET)
    properties["standardized"]["oneQubitProperties"]["1"]["T1"]["value"] = 12.0
    garnet.target = script.Target(GARNET, "iqm_garnet", garnet.hardware, properties)
    capsys.readouterr()
    measured = garnet()
    err = capsys.readouterr().err
    assert (
        "warning: iqm_garnet has a calibration from 2026-10-20 06:00Z, before the end of the run"
        in err
    )
    assert "The counts file marks the calibration check inconclusive" in err
    assert measured.execution.options["calibration_check"]["inconclusive"] is True
    assert measured.profile.fingerprint != script.calibration(properties, "iqm_garnet").fingerprint


def _submitted_and_stopped(run: Run, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> None:
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(NoiseVaultError):
        run(**kwargs)
    monkeypatch.undo()


@dataclass
class _Failed:
    id: str

    def result(self) -> None:
        return None

    def state(self) -> str:
        return "FAILED"


def test_a_failed_task_keeps_the_counts_of_the_other_tasks_and_records_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    second = list(run.hardware.tasks)[1]
    run.hardware.tasks[second] = _Failed(second)
    measured = run(shots=100)
    assert [c.name for c in measured.circuits] == ["ghz_chain", "single_qubit", "readout"]
    assert [dict(f) for f in measured.execution.options["failed"]] == [
        {"circuit": "mirror", "task": second, "reason": "FAILED"}
    ]
    assert "warning: circuit mirror gave no counts (FAILED)" in capsys.readouterr().err
    assert not run.pending.exists()


def test_a_run_where_no_circuit_gave_counts_keeps_the_job_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    for task_id in list(run.hardware.tasks):
        run.hardware.tasks[task_id] = _Failed(task_id)
    with pytest.raises(NoiseVaultError, match="no circuit gave counts"):
        run(shots=100)
    assert run.pending.exists()
    assert not run.output.exists()


@dataclass
class _OneEntryFailed:
    task: Any

    @property
    def id(self) -> str:
        return str(self.task.id)

    def result(self) -> Any:
        real = self.task.result()
        entries = list(real.entries)
        entries[1] = SimpleNamespace(entries=[SimpleNamespace(failureMetadata="device error")])
        return SimpleNamespace(entries=entries, task_metadata=real.task_metadata)


def test_a_failed_entry_of_a_program_set_keeps_the_counts_of_the_other_entries(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    ((task_id, task),) = garnet.hardware.tasks.items()
    garnet.hardware.tasks[task_id] = _OneEntryFailed(task)
    measured = garnet()
    assert [c.name for c in measured.circuits] == ["ghz_chain", "single_qubit", "readout"]
    assert [dict(f) for f in measured.execution.options["failed"]] == [
        {"circuit": "mirror", "task": task_id, "reason": "device error"}
    ]


@dataclass
class _FromProbabilities:
    task: Any

    @property
    def id(self) -> str:
        return str(self.task.id)

    def result(self) -> Any:
        real = self.task.result()
        return SimpleNamespace(
            measurement_counts=real.measurement_counts,
            measured_qubits=real.measured_qubits,
            measurement_probabilities=real.measurement_probabilities,
            task_metadata=real.task_metadata,
            measurements_copied_from_device=False,
            measurement_counts_copied_from_device=False,
            measurement_probabilities_copied_from_device=True,
        )


def test_counts_that_braket_computed_from_probabilities_keep_the_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    for task_id, task in list(run.hardware.tasks.items()):
        run.hardware.tasks[task_id] = _FromProbabilities(task)
    measured = run(shots=100)
    kept = measured.execution.options["probabilities"]
    assert set(kept["circuits"]) == {c.name for c in measured.circuits}
    for circuit in measured.circuits:
        probabilities = kept["circuits"][circuit.name]
        assert set(probabilities) == set(circuit.counts)
        assert sum(probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("arn", "options"), [(CEPHEUS, {"disable_qubit_rewiring": True}), (FORTE, {})]
)
def test_a_rigetti_task_turns_off_qubit_rewiring(
    tmp_path: Path, arn: str, options: dict[str, Any]
) -> None:
    properties = _properties(arn)
    properties["action"].pop(script.PROGRAM_SET, None)
    target, hardware = _target(arn, properties)
    run = Run(tmp_path / "t.counts.json", tmp_path / "t.job.json", hardware, target)
    run(shots=100)
    assert len(hardware.options) == 4 and all(o == options for o in hardware.options)


@pytest.mark.parametrize(
    ("theta", "wrapped"),
    [
        (0.5, 0.5),
        (math.pi, math.pi),
        (-math.pi, math.pi),
        (4.0, 4.0 - 2 * math.pi),
        (-7.0, -7.0 + 2 * math.pi),
    ],
)
def test_a_rotation_angle_is_wrapped_into_minus_pi_to_pi(theta: float, wrapped: float) -> None:
    assert script._wrap(theta) == pytest.approx(wrapped)


def test_a_large_rx_angle_still_runs_as_one_native_gate_with_the_same_matrix() -> None:
    op = Op("rx", (0,), (5.0,))
    gate = script.native_gate(op, ["rx"])
    assert gate is not None and -math.pi < gate.angle <= math.pi


def test_the_region_comes_from_the_arn() -> None:
    assert script.region(GARNET) == "eu-north-1"
    assert script.region("arn:aws:braket:us-west-1:123456789012:quantum-task/abc") == "us-west-1"
    with pytest.raises(NoiseVaultError):
        script.region("not-an-arn")


@dataclass
class _Waiting:
    id: str

    def result(self) -> None:
        return None

    def state(self) -> str:
        return "RUNNING"


def test_a_task_still_running_after_the_wait_keeps_the_job_file_and_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    second = list(run.hardware.tasks)[1]
    run.hardware.tasks[second] = _Waiting(second)
    with pytest.raises(NoiseVaultError, match=f"task {second} has no result yet \\(RUNNING\\)"):
        run(shots=100)
    assert run.pending.exists()
    assert not run.output.exists()


@dataclass
class _NoShots:
    task: Any

    @property
    def id(self) -> str:
        return str(self.task.id)

    def result(self) -> Any:
        real = self.task.result()
        return SimpleNamespace(
            measurement_counts={},
            measured_qubits=real.measured_qubits,
            task_metadata=real.task_metadata,
        )


def test_a_circuit_with_no_shots_is_a_failure_and_the_others_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    first = list(run.hardware.tasks)[0]
    run.hardware.tasks[first] = _NoShots(run.hardware.tasks[first])
    measured = run(shots=100)
    assert [c.name for c in measured.circuits] == ["mirror", "single_qubit", "readout"]
    assert dict(measured.execution.options["failed"][0])["reason"] == "no shots"


def test_an_unknown_end_of_the_run_makes_a_new_calibration_inconclusive() -> None:
    run_at = datetime(2026, 12, 1, tzinfo=UTC)
    ran = script.Ran(
        "hardware", run_at, {}, ("t",), ({"task": "t", "created_at": None, "ended_at": None},)
    )
    assert ran.ended_at is None
    target, _ = _target(GARNET)
    profile = script.calibration(target.properties, target.name)
    properties = _properties(GARNET)
    properties["standardized"]["oneQubitProperties"]["1"]["T1"]["value"] = 12.0
    later = script.Target(GARNET, "iqm_garnet", None, properties)
    submitted = script.Submitted(GARNET, False, profile, plan(profile), 100, True, (("t", ()),))
    found = script.recalibrated(later, submitted, ran.ended_at)
    assert found is not None and "the end of the run is not known" in found


def test_a_local_rigetti_run_of_single_tasks_runs_on_the_emulator(tmp_path: Path) -> None:
    properties = _properties(CEPHEUS)
    properties["action"].pop(script.PROGRAM_SET, None)
    path = tmp_path / "cepheus.json"
    path.write_text(json.dumps(properties))
    target = script.open_local(CEPHEUS, path)
    run = Run(tmp_path / "c.counts.json", tmp_path / "c.job.json", Hardware(None), target)
    measured = run(shots=100, open_task=lambda task_id: pytest.fail("no task to open"))
    assert measured.source == "simulated" and len(measured.circuits) == 4


def test_a_pair_missing_from_the_connectivity_graph_is_refused_before_anything_is_saved() -> None:
    properties = _properties(GARNET)
    profile = script.calibration(properties, "iqm_garnet")
    planned = plan(profile)
    pair = next(
        tuple(c.qubits[q] for q in op.qubits)
        for c in planned
        for op in c.ops
        if len(op.qubits) == 2
    )
    graph = properties["paradigm"]["connectivity"]["connectivityGraph"]
    a, b = (str(q) for q in pair)
    graph[a] = [t for t in graph.get(a, []) if t != b]
    graph[b] = [t for t in graph.get(b, []) if t != a]
    with pytest.raises(NoiseVaultError, match="does not list. The script submitted nothing"):
        script._check_pairs(planned, properties, "iqm_garnet")


def test_an_angle_just_above_minus_pi_stays_where_it_is() -> None:
    theta = -math.pi + 1e-12
    assert script._wrap(theta) == theta


def test_the_calibration_check_reads_the_device_again_after_the_run(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    planned = garnet.target
    properties = _properties(GARNET)
    properties["standardized"]["oneQubitProperties"]["1"]["T1"]["value"] = 12.0
    later = script.Target(GARNET, "iqm_garnet", garnet.hardware, properties)
    opened = iter([planned, later])
    measured = garnet(open_target=lambda: next(opened))
    assert measured.execution.options["calibration_check"]["inconclusive"] is True
    assert "before the end of the run" in capsys.readouterr().err


def test_an_unchanged_calibration_leaves_no_check_and_each_task_has_its_times(
    garnet: Run,
) -> None:
    measured = garnet()
    options = measured.execution.options
    assert "calibration_check" not in options
    (task,) = options["tasks"]
    assert set(task) == {"task", "created_at", "ended_at"}
    created = task["created_at"] or task["ended_at"]
    assert measured.run_at == script._utc(created)


# The command line ------------------------------------------------------------------------------


def _main(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = script.main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_a_local_run_writes_simulated_counts_with_no_aws_account(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "f.counts.json"
    properties = FIXTURES / DEVICES[IBEX]
    code, stdout, stderr = _main(
        capsys, "aqt_ibex-q1", "--local", str(properties), "--shots", "200", "-o", str(out)
    )
    assert code == 0, stderr
    assert "cost            none on the local emulator, about $20.00 ($0.30 a task" in stdout
    counts = load_counts(out)
    assert counts.source == "simulated"
    assert counts.execution.options["emulator"] == "LocalEmulator"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "f.counts.json",
        "f.manifest.json",
        "f.profile.json",
        "f.raw-results.json",
    ]


@pytest.mark.parametrize(
    ("args", "deep", "budget", "shots", "tests", "max_circuits"),
    [
        ([], False, None, 4000, 2, None),
        (["--suite", "--shots", "20"], True, None, 20, 2, None),
        (["--budget", "35"], False, Decimal("35"), 4000, 2, None),
        (
            ["--budget", "94.70", "--tests", "1", "--max-circuits", "6"],
            False,
            Decimal("94.70"),
            4000,
            1,
            6,
        ),
    ],
)
def test_suite_and_budget_reach_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    deep: bool,
    budget: Decimal | None,
    shots: int,
    tests: int,
    max_circuits: int | None,
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(script, "run", lambda **options: seen.update(options))
    out = str(tmp_path / "x.counts.json")
    assert script.main(["iqm_garnet", *args, "-o", out]) == 0
    assert (
        seen["deep"],
        seen["budget"],
        seen["shots"],
        seen["tests"],
        seen["max_circuits"],
    ) == (deep, budget, shots, tests, max_circuits)


def test_a_gz_counts_file_from_a_local_run_is_gzip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "f.counts.json.gz"
    properties = FIXTURES / DEVICES[IBEX]
    code, _, stderr = _main(
        capsys, "aqt_ibex-q1", "--local", str(properties), "--shots", "200", "-o", str(out)
    )
    assert code == 0, stderr
    assert out.read_bytes()[:2] == b"\x1f\x8b"
    counts = load_counts(out)
    assert counts.source == "simulated"
    assert out.read_bytes() == counts.file_bytes(out)


def test_a_local_job_file_left_by_a_killed_run_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "f.counts.json"
    profile = script.calibration(_properties(GARNET), "iqm_garnet")
    first = {
        "device": GARNET,
        "local": "garnet.json",
        "profile": profile.to_dict(),
        "planned": [c.model_dump(mode="json") for c in plan(profile)],
        "shots": 100,
        "program_set": True,
        "programs": [],
    }
    (tmp_path / "f.job.json").write_text(json.dumps(first) + "\n")
    local = str(FIXTURES / DEVICES[GARNET])
    code, _, err = _main(capsys, "iqm_garnet", "--local", local, "-o", str(out))
    assert code == 1
    assert "records a run on the local emulator, which the script cannot collect later" in err


def test_a_missing_braket_extra_gives_the_install_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "braket.aws", None)
    code, out, err = _main(capsys, "iqm_garnet", "-o", "x.json")
    assert (code, out) == (1, "")
    assert err == (
        f"error: run_on_braket.py needs amazon-braket-sdk\nhint: {install_hint('braket')}\n"
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["ibm_fez"], "error: 'ibm_fez' is not a device that the script knows"),
        (
            ["iqm_garnet", "--task-price", "0.3"],
            "error: give --task-price and --shot-price together",
        ),
        (["iqm_garnet", "--collect", "none.job.json"], "error: no job file none.job.json"),
        (
            ["iqm_garnet", "--budget", "35", "--shots", "100"],
            "error: give --budget or --shots, not both",
        ),
        (
            ["iqm_garnet", "--task-price", "0.30", "--shot-price", "0.001"],
            "error: --task-price 0.30 and --shot-price 0.001 are below the price of iqm_garnet"
            " ($0.30 a task, $0.00145 a shot)",
        ),
    ],
)
def test_command_line_mistakes_stop_before_any_account_opens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, "open_aws", lambda arn: pytest.fail("the account opened"))
    code, _, err = _main(capsys, *args, "-o", "x.counts.json")
    assert code == 1
    assert err.splitlines()[0] == message


@pytest.mark.parametrize("amount", ["-1", "nan", "twenty", "inf"])
def test_confirm_cost_and_budget_take_only_an_amount_in_dollars(amount: str) -> None:
    with pytest.raises(SystemExit):
        script._parser().parse_args(["iqm_garnet", "-o", "x", "--budget", amount])
    with pytest.raises(SystemExit):
        script._parser().parse_args(
            ["iqm_garnet", "-o", "x", "--confirm-cost", amount, "0123456789ab"]
        )
    assert script._dollars("$23.50") == Decimal("23.50")


@pytest.mark.parametrize("bad_hash", ["01234", "zzzzzzzzzzzz", "0123456789abc"])
def test_confirm_cost_requires_amount_and_twelve_hex_manifest_hash(bad_hash: str) -> None:
    with pytest.raises(SystemExit):
        script._parser().parse_args(["iqm_garnet", "-o", "x", "--confirm-cost", "23.50"])
    with pytest.raises(SystemExit):
        script._parser().parse_args(["iqm_garnet", "-o", "x", "--confirm-cost", "23.50", bad_hash])
    parsed = script._parser().parse_args(
        ["iqm_garnet", "-o", "x", "--confirm-cost", "23.50", "0123456789AB"]
    )
    assert parsed.confirm_cost == Decimal("23.50")
    assert parsed.confirm_hash == "0123456789ab"


def test_the_known_devices_have_the_names_the_docs_give() -> None:
    assert [script.device_name(arn) for arn in script.PRICES] == [
        "iqm_garnet",
        "iqm_emerald",
        "rigetti_cepheus-1-108q",
        "aqt_ibex-q1",
        "ionq_forte-1",
    ]
    docs = (ROOT / "docs" / "recipes.md").read_text(encoding="utf-8")
    documented = [arn for arn in script.PRICES if arn != EMERALD]
    assert all(f"`{script.device_name(arn)}`" in docs for arn in documented)
    assert np.isclose(float(script.PRICES[GARNET].shot), 0.00145)
    assert script.PRICES[EMERALD] == script.Price(Decimal("0.30"), Decimal("0.00160"))


def test_iqm_garnet_and_emerald_enforce_20000_shot_cap_and_honor_lower_live_cap() -> None:
    assert script.TASK_SHOTS[GARNET] == 20_000
    assert script.TASK_SHOTS[EMERALD] == 20_000
    assert script.arn_of("iqm_emerald") == EMERALD

    properties = _properties(GARNET)
    properties["service"]["shotsRange"] = [1, 100_000]
    properties["action"][script.PROGRAM_SET]["maximumTotalShots"] = 200_000
    target, _ = _target(GARNET, properties)
    with pytest.raises(NoiseVaultError, match="runs 1 to 20000 shots per task, not 25000"):
        script.prepare(target, 25_000, script.PRICES[GARNET])
    assert script.prepare(target, 6_000, script.PRICES[GARNET]).program_set is False
    assert script.prepare(target, 5_000, script.PRICES[GARNET]).program_set is True

    properties["service"]["shotsRange"] = [1, 10_000]
    properties["action"][script.PROGRAM_SET]["maximumTotalShots"] = 10_000
    emerald = script.Target(
        EMERALD, "iqm_emerald", target.device, properties, device_status="ONLINE"
    )
    with pytest.raises(NoiseVaultError, match="runs 1 to 10000 shots per task, not 12000"):
        script.prepare(emerald, 12_000, script.PRICES[EMERALD])


def test_aqt_pinned_single_task_matches_small_and_main_budget_layouts() -> None:
    target, _ = _target(IBEX)
    small = script.prepare(target, 0, script.PRICES[IBEX], budget=Decimal("10.60"), tests=1)
    assert small.program_set is False
    assert len(small.planned) == 4 and small.shots == 100
    assert small.cost == Decimal("10.6000")

    main = script.prepare(
        target, 0, script.PRICES[IBEX], budget=Decimal("94.70"), tests=2, max_circuits=6
    )
    assert main.program_set is False
    assert len(main.planned) == 6 and main.shots == 658
    assert main.cost == Decimal("94.5780")


def test_max_circuits_applies_to_both_program_set_and_single_task_branches() -> None:
    garnet_target, _ = _target(GARNET)
    ps_capped = script.prepare(
        garnet_target, 0, script.PRICES[GARNET], budget=Decimal("10"), tests=2, max_circuits=6
    )
    assert ps_capped.program_set is True
    assert len(ps_capped.planned) == 6

    forte_target, _ = _target(FORTE)
    single_capped = script.prepare(
        forte_target, 0, script.PRICES[FORTE], budget=Decimal("160"), tests=2, max_circuits=6
    )
    assert single_capped.program_set is False
    assert len(single_capped.planned) == 6 and single_capped.shots == 329
    assert single_capped.cost == Decimal("159.72")
    assert single_capped.design is not None
    assert single_capped.design.gate_error == pytest.approx(0.056, abs=0.002)
    assert single_capped.design.readout_error == pytest.approx(0.314, abs=0.005)


def test_budget_design_refuses_shortfall_in_tests_and_unidentified_factor() -> None:
    target, _ = _target(GARNET)
    with pytest.raises(NoiseVaultError, match="fewer than tests=99"):
        script.prepare(target, 0, script.PRICES[GARNET], budget=Decimal("10"), tests=99)

    no_ro = _properties(GARNET)
    for q in no_ro["standardized"]["oneQubitProperties"].values():
        q["oneQubitFidelity"] = [
            f for f in q["oneQubitFidelity"] if f["fidelityType"]["name"] != "READOUT"
        ]
    target_no_ro = script.Target(
        GARNET, "iqm_garnet", Hardware(None), no_ro, device_status="ONLINE"
    )
    with pytest.raises(NoiseVaultError, match="does not identify the readout factor"):
        script.prepare(target_no_ro, 0, script.PRICES[GARNET], budget=Decimal("10"), tests=2)


def test_forte_2000_native_gate_guard_filters_pre_design_and_refuses_pre_submit() -> None:
    target, hardware = _target(FORTE)
    assert target.properties["paradigm"]["nativeGateSet"] == ["GPI", "GPI2", "ZZ"]
    batch = script.prepare(
        target, 0, script.PRICES[FORTE], budget=Decimal("160"), tests=2, max_circuits=6
    )
    assert any(name == "qubits_d256" and count > 2000 for name, count in batch.gate_filtered)
    assert all(script._native_gate_count(src) <= 2000 for src in batch.program_sources)
    assert (
        script._native_gate_count(
            "OPENQASM 3.0;\nbit[1] b;\n#pragma braket verbatim\nbox{\ngpi(0.0) $0;\n}\n"
            "b[0]=measure $0;\n"
        )
        == 1
    )

    too_long = PlannedCircuit(
        name="over_limit",
        qubits=(0,),
        ops=tuple(Op("r", (0,), (math.pi / 2, 0.0)) for _ in range(2001)),
    )
    built = script.braket_circuit(too_long, ["gpi", "gpi2", "zz"], "ionq_forte-1")
    bad_batch = script.Batch(
        profile=batch.profile,
        planned=(too_long,),
        circuits=(built,),
        shots=100,
        program_set=False,
        cost=Decimal("8.30"),
        price=script.PRICES[FORTE],
    )
    with pytest.raises(NoiseVaultError, match="has 2001 native gates, above the 2000 limit"):
        script.submit(target, bad_batch, lambda *a: pytest.fail("should not submit"))
    assert not hardware.tasks


@pytest.mark.parametrize("bad_status", ["PAUSED", "OFFLINE", "RETIRED", None, "MAINTENANCE", ""])
def test_online_guard_refuses_every_non_online_state_on_prepare_and_submit(
    bad_status: str | None,
) -> None:
    online_target, _ = _target(GARNET, device_status="ONLINE")
    valid_batch = script.prepare(online_target, 100, script.PRICES[GARNET])

    refused_target, hardware = _target(GARNET, device_status=bad_status)
    with pytest.raises(NoiseVaultError, match="not 'ONLINE'"):
        script.prepare(refused_target, 100, script.PRICES[GARNET])
    with pytest.raises(NoiseVaultError, match="not 'ONLINE'"):
        script.submit(refused_target, valid_batch, lambda *a: pytest.fail("should not submit"))
    assert not hardware.tasks


def test_open_aws_captures_raw_get_device_and_status_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    props = _properties(GARNET)
    raw_response = {
        "deviceArn": GARNET,
        "deviceName": "Garnet",
        "providerName": "IQM",
        "deviceType": "QPU",
        "deviceStatus": "PAUSED",
        "deviceCapabilities": json.dumps(props),
        "ResponseMetadata": {"RequestId": "req-1", "HTTPStatusCode": 200},
    }
    calls: list[str] = []

    class FakeSession:
        region = "eu-north-1"

        def get_device(self, arn: str) -> dict[str, Any]:
            calls.append(arn)
            return raw_response

    monkeypatch.setattr(script, "_session", lambda arn: FakeSession())
    target = script.open_aws(GARNET)
    assert calls == [GARNET]
    assert target.device_status == "PAUSED"
    assert target.raw_device == raw_response
    assert target.raw_sha256 is not None and len(target.raw_sha256) == 64
    assert target.retrieved_at is not None
    with pytest.raises(NoiseVaultError, match="'PAUSED', not 'ONLINE'"):
        script.prepare(target, 100, script.PRICES[GARNET])


@pytest.mark.parametrize("post_status", ["PAUSED", "OFFLINE", "RETIRED", None])
def test_collect_never_blocks_on_non_online_device_status(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, post_status: str | None
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    garnet.target, _ = _target(GARNET, device_status=post_status)
    measured = garnet(confirm_cost=None, collect_only=True)
    assert measured is not None
    assert load_counts(garnet.output) == measured
    assert measured.execution.options["calibration_binding"] == "bound"


def test_collect_recovers_tasks_when_device_endpoint_fails(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    capsys.readouterr()

    def failing_device() -> Any:
        raise ConnectionError("braket endpoint unreachable")

    monkeypatch.setattr(script, "CAPTURE_DELAYS", (0.0,))
    measured = garnet(
        confirm_cost=None,
        collect_only=True,
        open_target=failing_device,
        accept_inconclusive=True,
    )
    assert measured is not None
    assert load_counts(garnet.output) == measured
    assert not garnet.pending.exists()
    check = measured.execution.options["calibration_check"]
    assert check["inconclusive"] is True
    assert "inconclusive (device read failed)" in check["reason"]
    assert measured.execution.options["calibration_binding"] == "inconclusive"
    assert measured.execution.options["device_capture"]["post"] is None
    assert not garnet.output.with_name("dev.device-post.json").exists()
    assert garnet.output.with_name("dev.raw-results.json").exists()
    attempt = json.loads(garnet.output.with_name("dev.attempt.json").read_text(encoding="utf-8"))
    assert attempt["status"] == "collected"
    assert attempt["calibration_binding"] == "inconclusive"
    assert attempt["counts_sha256"] == measured.sha256


@pytest.mark.parametrize("exc", [ValueError("sdk parse error"), TypeError("bad response field")])
def test_ambiguous_python_exceptions_keep_the_pending_job_file(
    garnet: Run, exc: BaseException
) -> None:
    garnet.hardware.refuse_from = 0
    garnet.hardware.failure = exc
    with pytest.raises(NoiseVaultError) as caught:
        garnet()
    assert caught.value.message.endswith("Braket may have accepted it")
    assert garnet.pending.exists()
    attempt = json.loads(garnet.output.with_name("dev.attempt.json").read_text(encoding="utf-8"))
    assert attempt["status"] == "failed"
    assert attempt["failure_code"] == "submission_unconfirmed"


@pytest.mark.parametrize(
    "found",
    [
        {"0": 1},
        {"000": 1},
        {"02": 1},
        {10: 1},
        {"00": True},
        {"00": 1.5},
        {"00": -1},
        {"00": "3"},
    ],
)
def test_clbit0_left_rejects_malformed_bitstrings_and_non_integer_counts(
    found: dict[Any, Any],
) -> None:
    circuit = PlannedCircuit(name="c", qubits=(2, 3), ops=())
    with pytest.raises(NoiseVaultError):
        script._clbit0_left(circuit, found, [2, 3])


def test_manifest_binding_and_private_attempt_ledger_lifecycle(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert garnet(confirm_cost=None) is None
    capsys.readouterr()
    manifest_path = garnet.output.with_name("dev.manifest.json")
    pre_path = garnet.output.with_name("dev.device-pre.json")
    attempt_path = garnet.output.with_name("dev.attempt.json")
    assert manifest_path.exists()
    assert pre_path.exists()
    assert not attempt_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hash12 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    assert manifest["schema"] == "nv_braket_manifest_1"
    assert manifest["route"] == "braket_program_set"
    assert len(manifest["circuits"]) == 4
    assert all(len(c["program_sha256"]) == 64 for c in manifest["circuits"])

    with pytest.raises(NoiseVaultError, match=f"does not match recomputed {hash12}"):
        garnet(confirm_cost=Decimal("2.62"), confirm_hash=None)

    with pytest.raises(NoiseVaultError, match=f"deadbeef0000 does not match recomputed {hash12}"):
        garnet(confirm_cost=Decimal("2.62"), confirm_hash="deadbeef0000")

    changed = _properties(GARNET)
    changed["standardized"]["oneQubitProperties"]["1"]["T1"]["value"] = 14.0
    changed_target, _ = _target(GARNET, changed)
    with pytest.raises(NoiseVaultError) as caught:
        garnet(
            confirm_cost=Decimal("2.62"), confirm_hash=hash12, open_target=lambda: changed_target
        )
    assert hash12 in caught.value.message and "does not match recomputed" in caught.value.message

    later_envelope = dict(garnet.target.raw_device)
    later_envelope["ResponseMetadata"] = {"RequestId": "different-request-id"}
    later_envelope["deviceQueueInfo"] = [{"queue": "QUANTUM_TASKS_QUEUE", "queueSize": "99"}]
    same_target = script.Target(
        GARNET,
        "iqm_garnet",
        garnet.hardware,
        garnet.target.properties,
        raw_device=later_envelope,
        retrieved_at=datetime(2026, 12, 6, 12, 5, tzinfo=UTC),
        raw_sha256=hashlib.sha256(script._canonical_json(later_envelope)).hexdigest(),
        device_status="ONLINE",
    )

    seen_before_submit: list[dict[str, Any]] = []
    original_run = garnet.hardware.run

    def spy_run(spec: Any, shots: int, **options: Any) -> Any:
        assert attempt_path.exists()
        seen_before_submit.append(json.loads(attempt_path.read_text(encoding="utf-8")))
        return original_run(spec, shots, **options)

    monkeypatch.setattr(garnet.hardware, "run", spy_run)
    measured = garnet(
        confirm_cost=Decimal("2.62"), confirm_hash=hash12, open_target=lambda: same_target
    )
    assert seen_before_submit and seen_before_submit[0]["status"] == "submitted"
    assert seen_before_submit[0]["manifest_sha256"].startswith(hash12)

    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    assert attempt["status"] == "collected"
    assert attempt["completion"] == "complete"
    assert attempt["counts_sha256"] == measured.sha256
    assert attempt["calibration_binding"] == "bound"
    assert garnet.output.with_name("dev.device-post.json").exists()
    assert garnet.output.with_name("dev.raw-results.json").exists()
    capture = measured.execution.options["device_capture"]
    assert capture["pre"]["sha256"] and capture["pre"]["retrieved_at"]
    assert capture["pre"]["profile_sha256"]
    assert capture["post"]["sha256"] and capture["post"]["retrieved_at"]
    assert measured.execution.options["manifest_sha256"].startswith(hash12)


def test_program_set_entry_origin_classification_and_unknown_default(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    ((task_id, real_task),) = garnet.hardware.tasks.items()
    real = real_task.result()

    entries = []
    for idx, comp in enumerate(real.entries):
        me = comp.entries[0]
        if idx == 0:
            sub = SimpleNamespace(
                counts=me.counts,
                probabilities=me.probabilities,
                measured_qubits=me.measured_qubits,
                measurements_from_device=True,
                probabilities_from_device=False,
            )
        elif idx == 1:
            sub = SimpleNamespace(
                counts=me.counts,
                probabilities=me.probabilities,
                measured_qubits=me.measured_qubits,
                measurements_from_device=False,
                probabilities_from_device=True,
            )
        elif idx == 2:
            sub = SimpleNamespace(
                counts=me.counts,
                probabilities=me.probabilities,
                measured_qubits=me.measured_qubits,
            )
        else:
            sub = SimpleNamespace(
                counts=me.counts,
                probabilities=me.probabilities,
                measured_qubits=me.measured_qubits,
                measurements_from_device=False,
                probabilities_from_device=False,
            )
        entries.append(SimpleNamespace(entries=[sub], additional_metadata=None))

    wrapped = SimpleNamespace(
        id=task_id,
        result=lambda: SimpleNamespace(entries=entries, task_metadata=real.task_metadata),
    )
    garnet.hardware.tasks[task_id] = wrapped
    measured = garnet()
    by_circuit = {e["circuit"]: e for e in measured.execution.options["entries"]}
    names = [c.name for c in measured.circuits]
    assert by_circuit[names[0]]["count_origin"] == "per_shot"
    assert by_circuit[names[1]]["count_origin"] == "probabilities"
    assert by_circuit[names[2]]["count_origin"] == "unknown"
    assert by_circuit[names[3]]["count_origin"] == "unknown"
    assert measured.execution.options["count_origin"] == "unknown"
    assert names[1] in measured.execution.options["probabilities"]["circuits"]


def test_rigetti_program_set_checks_executed_physical_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ok = _run(tmp_path / "ok", CEPHEUS)
    (tmp_path / "ok").mkdir()
    _submitted_and_stopped(run_ok, monkeypatch, shots=100)
    ((tid, real_task),) = run_ok.hardware.tasks.items()
    real = real_task.result()
    planned = plan(script.calibration(run_ok.target.properties, "rigetti_cepheus-1-108q"))

    def with_quil(rewire_second: bool, drop_meta: bool = False, task_id: str = tid) -> Any:
        wrapped_entries = []
        for idx, (comp, circ) in enumerate(zip(real.entries, planned, strict=True)):
            if drop_meta:
                meta = None
            else:
                qubits = (
                    tuple(q + 10 for q in circ.qubits)
                    if rewire_second and idx == 1
                    else circ.qubits
                )
                quil = "\n".join(f"MEASURE {q} ro[{i}]" for i, q in enumerate(qubits))
                meta = SimpleNamespace(
                    rigettiMetadata=SimpleNamespace(
                        compiledProgram=quil,
                        nativeQuilMetadata=SimpleNamespace(
                            finalRewiring=list(qubits), topologicalSwaps=0
                        ),
                    )
                )
            wrapped_entries.append(SimpleNamespace(entries=comp.entries, additional_metadata=meta))
        # The task and its result metadata name the task that the run accepted.
        metadata = real.task_metadata.copy(update={"id": task_id})
        return SimpleNamespace(
            id=task_id,
            result=lambda: SimpleNamespace(entries=wrapped_entries, task_metadata=metadata),
        )

    run_ok.hardware.tasks[tid] = with_quil(rewire_second=False)
    measured_ok = run_ok(shots=100)
    assert measured_ok.execution.options["mapping_check"] == {
        "checked": True,
        "ok": True,
        "mismatched": (),
    }
    assert all(not e["mapping_mismatch"] for e in measured_ok.execution.options["entries"])

    run_bad = _run(tmp_path / "bad", CEPHEUS)
    (tmp_path / "bad").mkdir()
    _submitted_and_stopped(run_bad, monkeypatch, shots=100)
    ((tid2, _),) = run_bad.hardware.tasks.items()
    run_bad.hardware.tasks[tid2] = with_quil(rewire_second=True, task_id=tid2)
    capsys.readouterr()
    measured_bad = run_bad(shots=100)
    assert measured_bad.execution.options["mapping_check"] == {
        "checked": True,
        "ok": False,
        "mismatched": (planned[1].name,),
    }
    assert f"circuit {planned[1].name} did not verify" in capsys.readouterr().err

    run_miss = _run(tmp_path / "miss", CEPHEUS)
    (tmp_path / "miss").mkdir()
    _submitted_and_stopped(run_miss, monkeypatch, shots=100)
    ((tid3, _),) = run_miss.hardware.tasks.items()
    run_miss.hardware.tasks[tid3] = with_quil(rewire_second=False, drop_meta=True, task_id=tid3)
    measured_miss = run_miss(shots=100)
    assert measured_miss.execution.options["mapping_check"]["ok"] is False
    assert all(
        e["executed_qubits"] is None and e["mapping_mismatch"]
        for e in measured_miss.execution.options["entries"]
    )
    lower_meta = SimpleNamespace(
        rigettiMetadata=SimpleNamespace(
            compiledProgram="declare ro bit[2]\npragma foo 99\nmeasure 5 ro[0]\nmeasure 6 ro[1]\n",
            nativeQuilMetadata=None,
        )
    )
    assert script._executed_mapping(
        circuit=PlannedCircuit(name="m", qubits=(5, 6), ops=()),
        metadata=lower_meta,
        measured=[5, 6],
        rigetti_program_set=True,
        local=False,
    ) == ([5, 6], False)


def test_garnet_35_and_cepheus_1050_prefer_program_set_and_support_single_task_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    garnet_target, _ = _target(GARNET)
    ps_garnet = script.prepare(garnet_target, 0, script.PRICES[GARNET], budget=Decimal("35"))
    assert ps_garnet.program_set is True
    assert len(ps_garnet.planned) == 11 and ps_garnet.shots == 1_818
    assert ps_garnet.cost == Decimal("29.29710")

    st_garnet = script.prepare(
        garnet_target, 0, script.PRICES[GARNET], budget=Decimal("35"), single_task=True
    )
    assert st_garnet.program_set is False
    assert len(st_garnet.planned) == 11 and st_garnet.shots == 1_987
    assert st_garnet.cost == Decimal("34.99265")

    cepheus_target, cepheus_hw = _target(CEPHEUS)
    ps_cepheus = script.prepare(cepheus_target, 0, script.PRICES[CEPHEUS], budget=Decimal("10.50"))
    assert ps_cepheus.program_set is True
    assert len(ps_cepheus.planned) == 10 and ps_cepheus.shots == 2_400
    assert ps_cepheus.cost == Decimal("10.500000")

    st_cepheus = script.prepare(
        cepheus_target, 0, script.PRICES[CEPHEUS], budget=Decimal("10.50"), single_task=True
    )
    assert st_cepheus.program_set is False
    assert len(st_cepheus.planned) == 9 and st_cepheus.shots == 2_039
    assert st_cepheus.cost == Decimal("10.499175")

    seen_rewiring: list[bool] = []
    real_run = cepheus_hw.run

    def spy_run(circuit: Any, *, shots: int, disable_qubit_rewiring: bool = False) -> Any:
        seen_rewiring.append(disable_qubit_rewiring)
        return real_run(circuit, shots=shots, disable_qubit_rewiring=disable_qubit_rewiring)

    monkeypatch.setattr(cepheus_hw, "run", spy_run)
    script.submit(cepheus_target, st_cepheus, lambda _task, _names: None)
    assert seen_rewiring == [True] * len(st_cepheus.planned)

    runner = _run(tmp_path / "garnet", GARNET)
    (tmp_path / "garnet").mkdir()
    assert runner(budget=Decimal("35"), confirm_cost=None, scheduled_role="trial") is None
    manifest_path = script.beside(runner.output, ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    hash12 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    assert manifest["route"] == "braket_program_set"
    with pytest.raises(NoiseVaultError, match="manifest hash"):
        runner(
            budget=Decimal("35"),
            scheduled_role="trial",
            single_task=True,
            confirm_cost=Decimal("35"),
            confirm_hash=hash12,
        )


# Attempt identity, persistence and capture recovery -------------------------------------------


def _attempt(run: Run) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        run.output.with_name("dev.attempt.json").read_text(encoding="utf-8")
    )
    return data


def test_each_submission_gets_its_own_attempt_id_and_records_its_slot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        run = _run(tmp_path / folder)
        measured = run(slot_id="rigetti-d2", scheduled_role="spare", replaces_date="2027-01-15")
        attempt = _attempt(run)
        ids.append(attempt["attempt_id"])
        assert attempt["attempt_id"].startswith("att_") and len(attempt["attempt_id"]) == 20
        assert attempt["attempt_id"] != attempt["manifest_sha256"]
        assert (attempt["slot_id"], attempt["scheduled_role"], attempt["replaces_date"]) == (
            "rigetti-d2",
            "spare",
            "2027-01-15",
        )
        # A spare run with a slot runs the locked series design, in its permuted order.
        assert attempt["series"]["fixed_test"] in {c.name for c in measured.circuits}
        assert sorted(attempt["planned_circuits"], key=lambda c: c["name"]) == sorted(
            ({"name": c.name, "program_hash": program_hash(c)} for c in measured.circuits),
            key=lambda c: c["name"],
        )
        assert len(attempt["raw_device_sha256"]) == len(attempt["stable_device_sha256"]) == 64
        options = measured.execution.options
        for key in (
            "attempt_id",
            "slot_id",
            "scheduled_role",
            "replaces_date",
            "manifest_sha256",
            "raw_device_sha256",
            "stable_device_sha256",
        ):
            assert options[key] == attempt[key], key
        assert [dict(c) for c in options["planned_circuits"]] == attempt["planned_circuits"]
    assert ids[0] != ids[1]
    capsys.readouterr()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scheduled_role": "main"}, "role 'main' is not one of"),
        ({"slot_id": "../x"}, "slot id '../x' is not 1 to 64"),
        ({"replaces_date": "15 Jan"}, "replaces date '15 Jan' is not a YYYY-MM-DD date"),
    ],
)
def test_a_bad_slot_role_or_date_submits_nothing(
    garnet: Run, kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(NoiseVaultError, match=message):
        garnet(**kwargs)
    assert not garnet.hardware.tasks


def test_a_library_call_without_the_manifest_hash_submits_nothing(garnet: Run) -> None:
    assert not garnet.output.with_name("dev.manifest.json").exists()
    with pytest.raises(NoiseVaultError, match="manifest hash none does not match recomputed"):
        garnet(confirm_cost=Decimal("1000"), confirm_hash=None)
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()


def test_a_relative_attempt_record_is_updated_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target, hardware = _target(GARNET)
    monkeypatch.chdir(tmp_path)
    relative = Run(Path("dev.counts.json"), Path("dev.job.json"), hardware, target)
    _submitted_and_stopped(relative, monkeypatch)
    job = (tmp_path / "dev.job.json").read_text(encoding="utf-8")
    assert json.loads(job.splitlines()[0])["attempt_file"] == "dev.attempt.json"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    absolute = Run(tmp_path / "dev.counts.json", tmp_path / "dev.job.json", hardware, target)
    measured = absolute(confirm_cost=None, collect_only=True)
    assert list(elsewhere.iterdir()) == []
    attempt = _attempt(absolute)
    assert attempt["status"] == "collected"
    assert attempt["counts_sha256"] == measured.sha256
    capsys.readouterr()


@pytest.mark.parametrize("recorded", ["../../evil.attempt.json", "/tmp/evil.attempt.json"])
def test_a_job_file_never_writes_an_attempt_record_outside_the_counts_folder(
    garnet: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    recorded: str,
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    lines = garnet.pending.read_text(encoding="utf-8").splitlines(keepends=True)
    first = json.loads(lines[0])
    first["attempt_file"] = recorded
    garnet.pending.write_text(json.dumps(first) + "\n" + "".join(lines[1:]), encoding="utf-8")
    before = garnet.output.with_name("dev.attempt.json").read_bytes()
    assert garnet(confirm_cost=None, collect_only=True) is not None
    assert garnet.output.with_name("dev.attempt.json").read_bytes() == before
    assert not (garnet.output.parent.parent.parent / "evil.attempt.json").exists()
    assert garnet.pending.exists()
    assert "leaves every attempt record unchanged" in capsys.readouterr().err


def test_a_job_file_with_the_same_record_name_elsewhere_writes_beside_the_counts(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    lines = garnet.pending.read_text(encoding="utf-8").splitlines(keepends=True)
    first = json.loads(lines[0])
    first["attempt_file"] = "../other/dev.attempt.json"
    garnet.pending.write_text(json.dumps(first) + "\n" + "".join(lines[1:]), encoding="utf-8")
    measured = garnet(confirm_cost=None, collect_only=True)
    assert _attempt(garnet)["counts_sha256"] == measured.sha256
    assert not (garnet.output.parent.parent / "other").exists()


def test_a_collection_to_a_new_counts_name_updates_the_original_attempt_record(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    renamed = replace(garnet, output=garnet.output.with_name("new.counts.json"))
    measured = renamed(confirm_cost=None, collect_only=True)
    attempt = _attempt(garnet)
    assert attempt["status"] == "collected"
    assert attempt["counts_sha256"] == measured.sha256
    assert attempt["counts_file"] == "new.counts.json"
    assert not garnet.output.with_name("new.attempt.json").exists()
    assert not garnet.pending.exists()
    capsys.readouterr()


def test_a_collection_elsewhere_never_touches_an_unrelated_attempt_record(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    elsewhere = garnet.output.parent / "elsewhere"
    elsewhere.mkdir()
    unrelated = elsewhere / "dev.attempt.json"
    unrelated.write_text(
        json.dumps({"attempt_id": "att_" + "0" * 16, "status": "submitted"}), encoding="utf-8"
    )
    before = unrelated.read_bytes()
    moved = replace(garnet, output=elsewhere / "dev.counts.json")
    measured = moved(confirm_cost=None, collect_only=True)
    assert unrelated.read_bytes() == before
    attempt = _attempt(garnet)
    assert attempt["counts_sha256"] == measured.sha256
    assert attempt["status"] == "collected"
    assert not garnet.pending.exists()
    capsys.readouterr()


@pytest.mark.parametrize("field", ["attempt_id", "manifest_sha256"])
def test_an_attempt_record_with_another_identity_stays_unchanged_and_the_job_file_stays(
    garnet: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    path = garnet.output.with_name("dev.attempt.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    record[field] = "att_" + "f" * 16 if field == "attempt_id" else "f" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    before = path.read_bytes()
    measured = garnet(confirm_cost=None, collect_only=True)
    assert load_counts(garnet.output) == measured
    assert path.read_bytes() == before
    assert garnet.pending.exists()
    err = capsys.readouterr().err
    assert "leaves every attempt record unchanged" in err
    assert f"kept {garnet.pending}" in err


def test_a_legacy_job_file_without_identity_marks_a_missing_circuit_partial() -> None:
    target, _ = _target(GARNET)
    profile = script.calibration(target.properties, target.name)
    planned = tuple(
        c for c in suite(profile) if role(c.name) != "probe" and len(c.qubits) <= MAX_QUBITS
    )
    truth = profile.model_copy(update={"unmodeled_error": {"gates": {"factor": 1.3}}})
    sim = simulate(
        truth, list(planned), shots=400, seed=4, run_at=datetime(2026, 12, 6, tzinfo=UTC)
    )
    histograms = {c.name: dict(c.counts) for c in sim.circuits}
    for dropped in (None, planned[0].name, planned[-1].name):
        kept = [c for c in planned if c.name != dropped]
        tasks = tuple((f"task-{i}", (c.name,)) for i, c in enumerate(kept))
        submitted = script.Submitted(
            GARNET, False, profile, planned, 400, False, tasks, True, identity={}
        )
        ran = script.Ran(
            "hardware",
            datetime(2026, 12, 6, tzinfo=UTC),
            {c.name: histograms[c.name] for c in kept},
            tuple(t for t, _ in tasks),
            entries=tuple(
                {
                    "circuit": c.name,
                    "count_origin": "per_shot",
                    "requested_shots": 400,
                    "acquired_shots": 400,
                    "mitigation": "off",
                    "executed_qubits": list(c.qubits),
                    "mapping_mismatch": False,
                    "flags": {"measurements_copied_from_device": True},
                }
                for c in kept
            ),
        )
        counts = script.counts_file(
            profile, submitted, ran, "amazon-braket-sdk 1.0", None, calibration_binding="bound"
        )
        options = counts.execution.options
        assert [p["name"] for p in options["planned_circuits"]] == [c.name for c in planned]
        qual = profile.compare(counts).qualification
        assert qual is not None
        if dropped is None:
            assert "completion" not in options
            assert qual.ineligible_reasons == (), qual.ineligible_reasons
            assert qual.interval_eligible is True
        else:
            assert options["completion"] == "partial"
            assert list(options["not_submitted"]) == [dropped]
            assert qual.completion == "partial"
            assert {"missing_planned_circuit", "incomplete_run"} <= set(qual.ineligible_reasons)
            assert qual.interval_eligible is False


def test_an_identity_that_lists_other_planned_circuits_makes_the_job_file_damaged() -> None:
    target, _ = _target(GARNET)
    profile = script.calibration(target.properties, target.name)
    planned = tuple(plan(profile))
    other = [{"name": "not_planned", "program_hash": "0" * 64}]
    submitted = script.Submitted(
        GARNET,
        False,
        profile,
        planned,
        400,
        True,
        (("t", tuple(c.name for c in planned)),),
        identity={"planned_circuits": other},
    )
    probe = script.Ran(
        "hardware", datetime(2026, 12, 6, tzinfo=UTC), {c.name: {"0": 1} for c in planned}, ()
    )
    with pytest.raises(ValueError, match="other planned circuits"):
        script.counts_file(profile, submitted, probe, "check")


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]"])
def test_update_attempt_never_creates_or_breaks_a_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    path = tmp_path / "x.attempt.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert script._update_attempt(path, {"status": "collected"}) is False
    assert path.exists() is (content is not None)
    if content is not None:
        assert path.read_text(encoding="utf-8") == content
    assert "warning: could not update" in capsys.readouterr().err
    assert script._update_attempt(None, {"status": "collected"}) is False


def test_counts_stay_saved_when_the_attempt_record_is_damaged(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    garnet.output.with_name("dev.attempt.json").write_text("{broken", encoding="utf-8")
    measured = garnet(confirm_cost=None, collect_only=True)
    assert load_counts(garnet.output) == measured
    assert garnet.pending.exists()
    assert garnet.output.with_name("dev.attempt.json").read_text(encoding="utf-8") == "{broken"
    err = capsys.readouterr().err
    assert "could not read the attempt record" in err
    assert "so the attempt stays unresolved" in err


def test_the_raw_responses_are_saved_before_the_counts_are_parsed(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)

    def broken(*args: Any) -> Any:
        raise NoiseVaultError("parse failed")

    monkeypatch.setattr(script, "_clbit0_left", broken)
    with pytest.raises(NoiseVaultError, match="parse failed"):
        garnet(confirm_cost=None, collect_only=True)
    raw_path = garnet.output.with_name("dev.raw-response.json")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert raw["kind"] == "raw_provider_response"
    (task,) = raw["tasks"]
    assert task["provider_response"]["available"] is False
    assert task["sdk_summary"]["entries"]
    assert garnet.pending.exists() and not garnet.output.exists()
    assert (
        _attempt(garnet)["raw_response_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    )

    monkeypatch.undo()
    measured = garnet(confirm_cost=None, collect_only=True)
    options = measured.execution.options
    assert options["raw_response"]["file"] == "dev.raw-response.json"
    summary = json.loads(garnet.output.with_name("dev.raw-results.json").read_text("utf-8"))
    assert summary["kind"] == "sdk_summary"


def test_the_provider_response_is_read_from_the_task_results_file() -> None:
    body = json.dumps({"measurements": [[0, 1]]})

    class Session:
        def retrieve_s3_object_body(self, bucket: str, key: str) -> str:
            assert (bucket, key) == ("bucket", "tasks/abc/results.json")
            return body

    task = SimpleNamespace(
        _aws_session=Session(),
        metadata=lambda: {"outputS3Bucket": "bucket", "outputS3Directory": "tasks/abc"},
    )
    found = script._provider_response(task)
    assert found == {
        "available": True,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "raw_text": body,
        "parsed": {"measurements": [[0, 1]]},
    }
    assert script._provider_response(SimpleNamespace())["available"] is False


def _results_task(body: Any) -> Any:
    class Session:
        def retrieve_s3_object_body(self, bucket: str, key: str) -> Any:
            return body

    return SimpleNamespace(
        _aws_session=Session(),
        metadata=lambda: {"outputS3Bucket": "bucket", "outputS3Directory": "tasks/abc"},
    )


def test_the_saved_provider_response_reproduces_its_digest_byte_for_byte() -> None:
    original = b'{ "unprocessed" : [ 0.1000, 2 ] }\n'
    found = script._provider_response(_results_task(original))
    saved = json.loads(script._canonical_json({"provider_response": found}))["provider_response"]
    assert saved["raw_text"].encode("utf-8") == original
    assert hashlib.sha256(saved["raw_text"].encode("utf-8")).hexdigest() == saved["sha256"]
    assert saved["sha256"] == hashlib.sha256(original).hexdigest()
    assert saved["parsed"] == {"unprocessed": [0.1, 2]}
    assert "body" not in saved

    binary = b"\xff\xfe not utf-8"
    found = script._provider_response(_results_task(binary))
    assert base64.b64decode(found["raw_base64"]) == binary
    assert found["sha256"] == hashlib.sha256(binary).hexdigest()
    assert "raw_text" not in found and "parsed" not in found


@dataclass
class _Running:
    id: str

    def result(self) -> None:
        return None

    def state(self) -> str:
        return "RUNNING"


def test_each_returned_response_is_saved_before_the_script_waits_for_the_next_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    first, second = list(run.hardware.tasks)[:2]
    run.hardware.tasks[second] = _Running(second)
    with pytest.raises(NoiseVaultError, match="has no result yet"):
        run(shots=100, confirm_cost=None, collect_only=True)
    raw_path = run.output.with_name("dev.raw-response.json")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    # The record of the waiting task is saved before its result, with no SDK summary yet.
    assert [task["task"] for task in raw["tasks"]] == [first, second]
    assert raw["tasks"][0]["sdk_summary"]
    assert raw["tasks"][1]["sdk_summary"] is None
    assert _attempt(run)["raw_response_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert run.pending.exists() and not run.output.exists()
    capsys.readouterr()


@pytest.mark.parametrize(
    ("params", "additional", "status"),
    [
        (None, None, "unknown"),
        ({"errorMitigation": None}, None, "off"),
        ({"errorMitigation": [{"type": "debias"}]}, None, "[{'type': 'debias'}]"),
        (
            {"braketSchemaHeader": {"name": "braket.device_schema.iqm.iqm_device_parameters"}},
            None,
            "off",
        ),
        ({"braketSchemaHeader": {"name": "braket.device_schema.aqt.other"}}, None, "unknown"),
        ({}, {"ionqMetadata": {"sharpenedProbabilities": {"0": 1.0}}}, "sharpening"),
    ],
    ids=["nothing", "ionq_empty", "ionq_debias", "iqm_schema", "unknown_schema", "sharpened"],
)
def test_mitigation_is_off_only_when_the_request_proves_it(
    params: dict[str, Any] | None, additional: dict[str, Any] | None, status: str
) -> None:
    metadata = None if params is None else {"deviceParameters": params}
    assert script._mitigation_status(metadata, additional) == status


def test_mitigation_reads_a_parsed_ionq_request() -> None:
    from braket.device_schema.ionq.ionq_device_parameters_v1 import IonqDeviceParameters

    params = IonqDeviceParameters.construct(errorMitigation=None)
    assert script._mitigation_status({"deviceParameters": params}, None) == "off"


def test_open_local_reads_a_saved_device_capture(tmp_path: Path) -> None:
    target, _ = _target(GARNET)
    _, data, meta = script._capture_envelope(target)
    path = tmp_path / "g.device-pre.json"
    path.write_bytes(data)
    local = script.open_local(GARNET, path)
    assert local.properties == target.properties
    assert local.raw_sha256 == meta["sha256"]
    assert local.device_status == "ONLINE"
    assert local.retrieved_at == datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    with pytest.raises(NoiseVaultError, match=f"is a capture of {GARNET}, not of {CEPHEUS}"):
        script.open_local(CEPHEUS, path)

    envelope = json.loads(data)
    envelope["response"]["deviceStatus"] = "OFFLINE"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="but its response has"):
        script.open_local(GARNET, path)

    response = json.loads(data)["response"]
    path.write_text(json.dumps(response), encoding="utf-8")
    assert script.open_local(GARNET, path).properties == target.properties


def test_the_device_read_after_the_run_retries_and_records_each_read(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(script, "CAPTURE_DELAYS", (0.0, 5.0, 7.0))
    reads = iter([ConnectionError("down"), ConnectionError("still down"), garnet.target])

    def flaky() -> Any:
        found = next(reads)
        if isinstance(found, BaseException):
            raise found
        return found

    submitted = script.Submitted(
        GARNET, False, script.calibration(garnet.target.properties, "iqm_garnet"), (), 1, True, ()
    )
    ran = script.Ran("hardware", datetime(2026, 12, 6, tzinfo=UTC), {}, ())
    check, binding, latest, history = script._check_after(
        flaky, submitted, ran, garnet.pending, sleep=waits.append
    )
    assert (check, binding, latest) == (None, "bound", garnet.target)
    assert waits == [5.0, 7.0]
    assert [h["ok"] for h in history] == [False, False, True]
    assert history[0]["error"] == "down"
    assert all(script._utc(h["at"]) for h in history)


def test_a_failed_device_read_keeps_the_job_file_for_a_later_collection(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    monkeypatch.setattr(script, "CAPTURE_DELAYS", (0.0, 0.0))

    def failing_device() -> Any:
        raise ConnectionError("braket endpoint unreachable")

    with pytest.raises(NoiseVaultError) as caught:
        garnet(confirm_cost=None, collect_only=True, open_target=failing_device)
    assert "the calibration binding is not known. The script saved no counts" in (
        caught.value.message
    )
    assert "--accept-inconclusive" in str(caught.value.hint)
    assert garnet.pending.exists() and not garnet.output.exists()
    attempt = _attempt(garnet)
    assert attempt["status"] == "submitted"
    assert [h["ok"] for h in attempt["post_capture_history"]] == [False, False]
    assert attempt["post_capture_deadline"]

    measured = garnet(confirm_cost=None, collect_only=True)
    assert measured.execution.options["calibration_binding"] == "bound"
    history = measured.execution.options["device_capture"]["post_history"]
    assert [h["ok"] for h in history] == [False, False, True]
    assert [h["ok"] for h in _attempt(garnet)["post_capture_history"]] == [False, False, True]
    capsys.readouterr()


def test_after_the_recapture_window_the_counts_save_as_inconclusive(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    monkeypatch.setattr(script, "CAPTURE_DELAYS", (0.0,))
    monkeypatch.setattr(script, "RECAPTURE_WINDOW", script.timedelta(0))

    def failing_device() -> Any:
        raise ConnectionError("braket endpoint unreachable")

    measured = garnet(confirm_cost=None, collect_only=True, open_target=failing_device)
    assert measured.execution.options["calibration_binding"] == "inconclusive"
    assert not garnet.pending.exists()
    capsys.readouterr()


# A paid series run ------------------------------------------------------------------------------


@functools.cache
def _series_batch(arn: str, budget: str, slot_id: str, tests: int = 2) -> Any:
    target, _ = _target(arn)
    return script.prepare(
        target, 0, script.PRICES[arn], budget=Decimal(budget), tests=tests, slot_id=slot_id
    )


def test_a_series_slot_picks_the_middle_fixed_test_and_the_closest_fresh_test() -> None:
    batch = _series_batch(GARNET, "2", "garnet-d1")
    series = batch.series
    fresh_seed, order_seed = script.series_seeds(GARNET, "garnet-d1")
    assert (series["fixed_seed"], series["fresh_seed"], series["order_seed"]) == (
        TEST_SEED,
        fresh_seed,
        order_seed,
    )
    assert fresh_seed != order_seed
    made = suite(batch.profile, fresh=fresh_seed)
    narrow = [c for c in made if len(c.qubits) <= MAX_QUBITS]
    fixed, fresh = select_paid_tests(narrow, narrow)
    assert (series["fixed_test"], series["fresh_test"]) == (fixed.name, fresh.name)
    assert fixed.name.endswith(f"_s{TEST_SEED}") and fresh.name.endswith(f"_f{fresh_seed}")
    assert program_hash(fixed) != program_hash(fresh)
    tests = [c.name for c in batch.planned if role(c.name) in ("test_near", "test_far")]
    assert sorted(tests) == sorted([fixed.name, fresh.name])
    assert batch.design is not None and batch.design.identified


def test_the_submission_order_is_the_recorded_permutation_and_its_inverse_undoes_it() -> None:
    batch = _series_batch(GARNET, "2", "garnet-d1")
    series = batch.series
    logical = series["logical_circuits"]
    assert logical == [c.name for c in batch.design.circuits]
    assert [c.name for c in batch.planned] == [logical[i] for i in series["permutation"]]
    assert [batch.planned[i].name for i in series["inverse_permutation"]] == logical
    assert [c.name for c in batch.planned] != logical
    again, permutation, inverse = permute_circuits(batch.design.circuits, series["order_seed"])
    assert again == batch.planned
    assert (list(permutation), list(inverse)) == (
        series["permutation"],
        series["inverse_permutation"],
    )
    assert [c.name for c in script._logical_order(batch.planned, series)] == logical


def test_the_same_slot_gives_the_same_manifest_and_another_slot_gives_new_seeds() -> None:
    target, _ = _target(GARNET)
    first = script.build_manifest(_series_batch(GARNET, "2", "garnet-d1"), target)
    again = script.prepare(
        target, 0, script.PRICES[GARNET], budget=Decimal("2"), slot_id="garnet-d1"
    )
    assert script.build_manifest(again, target)[2] == first[2]
    other = _series_batch(GARNET, "2", "garnet-d2").series
    assert other["fixed_test"] == first[0]["series"]["fixed_test"]
    assert other["fresh_seed"] != first[0]["series"]["fresh_seed"]
    assert other["order_seed"] != first[0]["series"]["order_seed"]
    assert script.series_seeds(CEPHEUS, "garnet-d1") != script.series_seeds(GARNET, "garnet-d1")


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"slot_id": None}, "no slot"),
        ({"slot_id": "aqt-d1", "tests": 1}, "one test"),
    ],
)
def test_a_run_outside_the_series_keeps_the_general_design(
    options: dict[str, Any], reason: str
) -> None:
    del reason
    target, _ = _target(GARNET)
    batch = script.prepare(target, 0, script.PRICES[GARNET], budget=Decimal("2"), **options)
    assert batch.series is None
    assert "series" not in script.build_manifest(batch, target)[0]
    assert not any("_f" in c.name for c in batch.planned)
    assert batch.planned == batch.design.circuits


def test_a_series_run_records_its_seeds_before_the_preview_and_maps_back_to_the_design(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = _series_batch(GARNET, "2", "garnet-d1")
    options = {"budget": Decimal("2"), "slot_id": "garnet-d1"}
    assert garnet(confirm_cost=None, **options) is None
    out = capsys.readouterr().out
    series = batch.series
    assert f"series          tests {series['fixed_test']} and {series['fresh_test']}" in out
    manifest_path = garnet.output.with_name("dev.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["series"] == series
    assert [c["name"] for c in manifest["circuits"]] == [c.name for c in batch.planned]
    hash12 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    assert not garnet.hardware.tasks
    manifest_path.unlink()
    garnet.output.with_name("dev.device-pre.json").unlink()

    shown = script._cents(batch.cost)
    measured = garnet(confirm_cost=shown, confirm_hash=hash12, **options)
    capsys.readouterr()
    recorded = json.loads(json.dumps(measured.execution.options))
    assert recorded["series"] == {**series, "execution_order": "unknown"}
    assert [c.name for c in measured.circuits] == series["logical_circuits"]
    assert [e["circuit"] for e in recorded["entries"]] == [c.name for c in batch.planned]
    assert [c["name"] for c in recorded["planned_circuits"]] == [c.name for c in batch.planned]
    attempt = _attempt(garnet)
    assert attempt["series"] == series
    assert attempt["execution_order"] == "unknown"
    assert attempt["planned_circuits"] == [
        {"name": c.name, "program_hash": program_hash(c)} for c in batch.planned
    ]
    assert len(garnet.hardware.tasks) == 1
    assert load_counts(garnet.output) == measured


@pytest.mark.parametrize(
    "damage",
    [
        lambda s: s.update(permutation=s["permutation"][::-1]),
        lambda s: s.update(inverse_permutation=s["inverse_permutation"][1:]),
        lambda s: s.update(logical_circuits=s["logical_circuits"][::-1]),
        lambda s: s.update(permutation="0,1"),
    ],
    ids=["reversed_permutation", "short_inverse", "other_design_order", "not_a_list"],
)
def test_a_job_file_whose_permutation_does_not_map_back_is_damaged(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, damage: Any
) -> None:
    monkeypatch.setattr(script, "collect", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    options = {"budget": Decimal("2"), "slot_id": "garnet-d1"}
    with pytest.raises(NoiseVaultError):
        garnet(**options)
    lines = garnet.pending.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    damage(first["identity"]["series"])
    garnet.pending.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(NoiseVaultError) as caught:
        garnet(confirm_cost=None, collect_only=True)
    assert caught.value.message.startswith(f"{garnet.pending} is damaged")
    assert not garnet.output.exists()


def test_the_slot_id_reaches_the_design_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(script, "run", lambda **options: seen.update(options))
    out = str(tmp_path / "x.counts.json")
    argv = ["iqm_garnet", "--budget", "35", "--slot-id", "garnet-d1", "-o", out]
    assert script.main(argv) == 0
    assert (seen["budget"], seen["tests"], seen["slot_id"]) == (Decimal("35"), 2, "garnet-d1")


@pytest.mark.parametrize(
    "options",
    [
        {"scheduled_role": "scheduled"},
        {"scheduled_role": "spare", "replaces_date": "2027-01-15"},
        {"scheduled_role": "scheduled", "slot_id": "garnet-d1", "tests": 1},
        {"scheduled_role": "scheduled", "tests": 2},
    ],
    ids=["scheduled_no_slot", "spare_no_slot", "one_test", "no_slot"],
)
def test_a_paid_main_run_needs_the_locked_series_design(
    garnet: Run, options: dict[str, Any]
) -> None:
    for confirm in (None, Decimal("1000")):
        with pytest.raises(NoiseVaultError, match="needs the locked series design") as caught:
            garnet(budget=Decimal("2"), confirm_cost=confirm, confirm_hash="0" * 12, **options)
        assert "--role trial" in str(caught.value.hint)
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()
    assert not garnet.output.with_name("dev.manifest.json").exists()


def test_a_trial_keeps_its_single_test_design(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    assert garnet(budget=Decimal("2"), tests=1, confirm_cost=None, scheduled_role="trial") is None
    assert garnet.output.with_name("dev.manifest.json").exists()
    capsys.readouterr()


def test_a_series_main_run_passes_the_lock(garnet: Run, capsys: pytest.CaptureFixture[str]) -> None:
    options = {"budget": Decimal("2"), "slot_id": "garnet-d1", "confirm_cost": None}
    assert garnet(scheduled_role="scheduled", **options) is None
    assert garnet(scheduled_role="spare", replaces_date="2027-01-15", **options) is None
    capsys.readouterr()


def test_a_preview_saves_the_design_and_the_device_read_before_it_shows_them(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = garnet.output.with_name("dev.manifest.json")
    pre = garnet.output.with_name("dev.device-pre.json")
    seen: list[tuple[bool, bool]] = []
    real = script.summary

    def spy(*args: Any, **kwargs: Any) -> str:
        seen.append((manifest.exists(), pre.exists()))
        return str(real(*args, **kwargs))

    monkeypatch.setattr(script, "summary", spy)
    assert garnet(budget=Decimal("2"), slot_id="garnet-d1", confirm_cost=None) is None
    assert seen == [(True, True)]
    hash12 = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    assert capsys.readouterr().out.endswith(f" {hash12}\n")


# Round 2: recovery, provider shots and the series lock without a budget ------------------------


class _Stored:
    """A local task with a provider results file that the AWS session of the task can read."""

    def __init__(self, task: Any, body: bytes | None, error: BaseException | None = None) -> None:
        self._task = task
        self.id = task.id
        self._error = error
        if body is not None:
            self._aws_session = SimpleNamespace(retrieve_s3_object_body=lambda bucket, key: body)

    def metadata(self) -> dict[str, str]:
        return {"outputS3Bucket": "bucket", "outputS3Directory": "tasks/abc"}

    def result(self) -> Any:
        if self._error is not None:
            raise self._error
        return self._task.result()

    def state(self) -> str:
        return str(self._task.state())


ORIGINAL = b'{ "unprocessed" : [ 0.1000, 2 ] }\n'


def _store(run: Run, body: bytes | None, error: BaseException | None = None) -> str:
    (task_id,) = list(run.hardware.tasks)
    task = run.hardware.tasks[task_id]
    inner = task._task if isinstance(task, _Stored) else task
    run.hardware.tasks[task_id] = _Stored(inner, body, error)
    return task_id


def _saved_response(run: Run) -> dict[str, Any]:
    raw = json.loads(run.output.with_name("dev.raw-response.json").read_text(encoding="utf-8"))
    (task,) = raw["tasks"]
    response: dict[str, Any] = task["provider_response"]
    return response


def test_a_collection_to_a_folder_with_another_runs_files_writes_nothing(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    other = tmp_path / "other"
    other.mkdir()
    counts = other / "dev.counts.json"
    raw = other / "dev.raw-response.json"
    counts.write_text("another run's counts", encoding="utf-8")
    raw.write_text("another run's raw response", encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="exists, so the script collected nothing"):
        garnet(output=counts, confirm_cost=None, collect_only=True)
    assert counts.read_text(encoding="utf-8") == "another run's counts"
    assert raw.read_text(encoding="utf-8") == "another run's raw response"
    assert garnet.pending.exists()

    counts.unlink()
    with pytest.raises(NoiseVaultError, match="holds no raw responses of these tasks"):
        garnet(output=counts, confirm_cost=None, collect_only=True)
    assert raw.read_text(encoding="utf-8") == "another run's raw response"
    assert not counts.exists() and garnet.pending.exists()


def test_the_provider_response_is_saved_before_the_sdk_decodes_the_result(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    _store(garnet, ORIGINAL, ValueError("the SDK could not decode the result"))
    with pytest.raises(NoiseVaultError, match="could not decode"):
        garnet(confirm_cost=None, collect_only=True)
    response = _saved_response(garnet)
    assert response["available"] is True
    assert response["raw_text"].encode("utf-8") == ORIGINAL
    assert response["sha256"] == hashlib.sha256(ORIGINAL).hexdigest()
    assert garnet.pending.exists() and not garnet.output.exists()


def test_a_response_written_during_wait_is_saved_on_sdk_decode_error(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    (task_id,) = list(garnet.hardware.tasks)
    inner = garnet.hardware.tasks[task_id]

    class _LateStore:
        def __init__(self) -> None:
            self.id = inner.id

        def metadata(self) -> dict[str, str]:
            return {"outputS3Bucket": "bucket", "outputS3Directory": "tasks/abc"}

        def result(self) -> Any:
            self._aws_session = SimpleNamespace(
                retrieve_s3_object_body=lambda bucket, key: ORIGINAL
            )
            raise ValueError("late SDK decode error")

        def state(self) -> str:
            return "COMPLETED"

    garnet.hardware.tasks[task_id] = _LateStore()
    with pytest.raises(NoiseVaultError, match="late SDK decode error"):
        garnet(confirm_cost=None, collect_only=True)
    response = _saved_response(garnet)
    assert response["available"] is True
    assert response["raw_text"].encode("utf-8") == ORIGINAL
    assert response["sha256"] == hashlib.sha256(ORIGINAL).hexdigest()
    assert garnet.pending.exists() and not garnet.output.exists()


def test_a_retry_keeps_the_first_valid_provider_response(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    _store(garnet, ORIGINAL)

    def broken(*args: Any) -> Any:
        raise NoiseVaultError("parse failed")

    monkeypatch.setattr(script, "_clbit0_left", broken)
    with pytest.raises(NoiseVaultError, match="parse failed"):
        garnet(confirm_cost=None, collect_only=True)
    monkeypatch.undo()
    assert _saved_response(garnet)["available"] is True

    _store(garnet, None)  # The retry has lost the AWS session of the task.
    assert garnet(confirm_cost=None, collect_only=True) is not None
    response = _saved_response(garnet)
    assert response["available"] is True
    assert response["raw_text"].encode("utf-8") == ORIGINAL
    assert not garnet.pending.exists()


def test_a_job_file_without_an_attempt_id_never_changes_an_attempt_record_with_one(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    path = garnet.output.with_name("dev.attempt.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    record["attempt_id"] = "att_" + "f" * 16
    path.write_text(json.dumps(record), encoding="utf-8")
    before = path.read_bytes()
    lines = garnet.pending.read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    del header["identity"]["attempt_id"]
    garnet.pending.write_bytes(b"".join([(json.dumps(header) + "\n").encode(), *lines[1:]]))

    measured = garnet(confirm_cost=None, collect_only=True)
    assert load_counts(garnet.output) == measured
    assert path.read_bytes() == before
    assert garnet.pending.exists()
    assert "records no attempt id to verify" in capsys.readouterr().err


def _legacy_plan() -> tuple[Profile, tuple[PlannedCircuit, ...]]:
    target, _ = _target(GARNET)
    profile = script.calibration(target.properties, target.name)
    planned = tuple(
        c for c in suite(profile) if role(c.name) != "probe" and len(c.qubits) <= MAX_QUBITS
    )
    return profile, planned


def _legacy(
    tasks: tuple[tuple[str, tuple[str, ...]], ...],
    counted: list[str],
    task_ids: tuple[str, ...],
    *,
    program_set: bool = False,
) -> Any:
    profile, planned = _legacy_plan()
    truth = profile.model_copy(update={"unmodeled_error": {"gates": {"factor": 1.3}}})
    sim = simulate(
        truth, list(planned), shots=400, seed=4, run_at=datetime(2026, 12, 6, tzinfo=UTC)
    )
    histograms = {c.name: dict(c.counts) for c in sim.circuits}
    histograms["unplanned"] = {"00": 400}
    by_name = {c.name: c for c in planned}
    submitted = script.Submitted(GARNET, False, profile, planned, 400, program_set, tasks, True)
    ran = script.Ran(
        "hardware",
        datetime(2026, 12, 6, tzinfo=UTC),
        {name: histograms[name] for name in counted},
        task_ids,
        entries=tuple(
            {
                "circuit": name,
                "count_origin": "per_shot",
                "requested_shots": 400,
                "acquired_shots": 400,
                "mitigation": "off",
                "executed_qubits": list(by_name[name].qubits),
                "mapping_mismatch": False,
                "flags": {"measurements_copied_from_device": True},
            }
            for name in counted
            if name in by_name
        ),
    )
    counts = script.counts_file(
        profile, submitted, ran, "amazon-braket-sdk 1.0", None, calibration_binding="bound"
    )
    return profile, planned, counts


def test_the_counts_must_come_from_the_accepted_and_returned_tasks() -> None:
    _, planned = _legacy_plan()
    names = [c.name for c in planned]
    tasks = tuple((f"task-{i}", (name,)) for i, name in enumerate(names))
    ids = tuple(t for t, _ in tasks)
    profile, _, control = _legacy(tasks, names, ids)
    qual = profile.compare(control).qualification
    assert qual is not None and qual.ineligible_reasons == (), qual.ineligible_reasons

    cases = {
        "one_task_not_accepted": (tasks[:-1], names, ids[:-1]),
        "other_task_ids": (tasks, names, tuple(f"other-{i}" for i in range(len(ids)))),
        "unexpected_histogram": (tasks, [*names, "unplanned"], ids),
    }
    for case, (given, counted, returned) in cases.items():
        _, _, counts = _legacy(given, counted, returned)
        options = counts.execution.options
        assert options["completion"] == "partial", case
        assert "do not match" in options["unconfirmed"], case
        qual = profile.compare(counts).qualification
        assert qual is not None and qual.interval_eligible is False, case
        assert "incomplete_run" in qual.ineligible_reasons, case
    _, _, extra = _legacy(tasks, [*names, "unplanned"], ids)
    assert list(extra.execution.options["unexpected_circuits"]) == ["unplanned"]


def test_a_provider_total_that_differs_from_the_histogram_stays_visible() -> None:
    metadata = SimpleNamespace(shots=400)
    entry = SimpleNamespace(measurements=np.zeros((380, 2), dtype=int))
    assert script._provider_shots(entry, metadata, program_set=True) == 380
    assert script._provider_shots(SimpleNamespace(), metadata, program_set=False) == 400
    assert script._provider_shots(SimpleNamespace(), metadata, program_set=True) is None


def test_a_collected_entry_records_its_histogram_and_provider_shots(garnet: Run) -> None:
    measured = garnet()
    for entry in measured.execution.options["entries"]:
        assert entry["histogram_shots"] == 400
        assert entry["provider_shots"] in (None, 400)
        assert entry["acquired_shots"] == 400


@pytest.mark.parametrize("role_name", ["scheduled", "spare"])
def test_a_paid_main_run_without_a_budget_needs_the_locked_series_design(
    garnet: Run, role_name: str
) -> None:
    extra = {"replaces_date": "2027-01-15"} if role_name == "spare" else {}
    for confirm in (None, Decimal("1000")):
        with pytest.raises(NoiseVaultError, match="needs the locked series design"):
            garnet(
                deep=True,
                shots=100,
                scheduled_role=role_name,
                confirm_cost=confirm,
                confirm_hash="0" * 12,
                **extra,
            )
    assert not garnet.hardware.tasks
    assert not garnet.pending.exists()
    assert not garnet.output.with_name("dev.manifest.json").exists()


def test_a_main_run_without_a_budget_plans_the_locked_series(garnet: Run) -> None:
    target = garnet.target
    batch = script.prepare(target, 100, script._price(target.arn), deep=True, slot_id="garnet-d1")
    assert batch.series is not None
    names = [c.name for c in batch.planned]
    assert batch.series["fixed_test"] in names and batch.series["fresh_test"] in names
    assert sorted(batch.series["permutation"]) == list(range(len(names)))
    tests = [n for n in names if role(n) in ("test_near", "test_far")]
    assert sorted(tests) == sorted([batch.series["fixed_test"], batch.series["fresh_test"]])


def test_a_preview_never_replaces_the_manifest_of_a_collected_run(
    garnet: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    assert garnet() is not None
    manifest = garnet.output.with_name("dev.manifest.json")
    pre = garnet.output.with_name("dev.device-pre.json")
    before = (manifest.read_bytes(), pre.read_bytes())
    with pytest.raises(NoiseVaultError, match="another run uses this file name") as caught:
        garnet(shots=127, confirm_cost=None)
    assert "choose a new -o output path" in str(caught.value.hint)
    assert (manifest.read_bytes(), pre.read_bytes()) == before
    assert _attempt(garnet)["manifest_sha256"] == hashlib.sha256(before[0]).hexdigest()
    capsys.readouterr()


# Round 3: recovery keeps every response, one attempt per name, positive identity, exact tasks --


def _raw_tasks(run: Run) -> list[dict[str, Any]]:
    raw = json.loads(run.output.with_name("dev.raw-response.json").read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = raw["tasks"]
    return tasks


def test_a_partial_retry_keeps_every_valid_response_of_an_earlier_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    inner = dict(run.hardware.tasks)
    order = list(inner)
    assert len(order) == 4
    bodies = [json.dumps({"capture": i}).encode() for i in range(len(order))]

    def stage(body: Any, failing: int | None) -> None:
        for i, task_id in enumerate(order):
            error = ValueError(f"decode failed on {i}") if i == failing else None
            run.hardware.tasks[task_id] = _Stored(inner[task_id], body(i), error)

    def check() -> None:
        tasks = _raw_tasks(run)
        assert [t["task"] for t in tasks] == order
        for i, task in enumerate(tasks):
            response = task["provider_response"]
            assert response["available"] is True, i
            assert response["raw_text"].encode("utf-8") == bodies[i]

    stage(lambda i: bodies[i], 3)
    with pytest.raises(NoiseVaultError, match="decode failed on 3"):
        run(confirm_cost=None, collect_only=True)
    check()
    summaries = [t["sdk_summary"] for t in _raw_tasks(run)]

    stage(lambda i: None, 0)
    with pytest.raises(NoiseVaultError, match="decode failed on 0"):
        run(confirm_cost=None, collect_only=True)
    check()
    # A failed decode never replaces the SDK summary that an earlier collection saved.
    assert _raw_tasks(run)[0]["sdk_summary"] == summaries[0]

    stage(lambda i: None, None)
    assert run(confirm_cost=None, collect_only=True) is not None
    check()
    assert not run.pending.exists()


def test_a_confirmation_never_submits_a_second_task_for_an_attempt_that_exists(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    original = _attempt(garnet)
    garnet(output=garnet.output.with_name("new.counts.json"), confirm_cost=None, collect_only=True)
    collected = _attempt(garnet)
    assert (collected["status"], collected["counts_file"]) == ("collected", "new.counts.json")
    assert not garnet.pending.exists()
    tasks = dict(garnet.hardware.tasks)

    for confirm in (Decimal("1000"), None):
        with pytest.raises(NoiseVaultError, match="another run uses this file name") as caught:
            garnet(confirm_cost=confirm, confirm_hash=original["manifest_sha256"][:12])
        assert "choose a new -o output path" in str(caught.value.hint)
    assert garnet.hardware.tasks == tasks
    assert _attempt(garnet) == collected
    assert not garnet.output.exists() and not garnet.pending.exists()
    capsys.readouterr()


def test_a_collection_beside_another_device_capture_writes_nothing(
    garnet: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    _store(garnet, ORIGINAL)
    attempt = garnet.output.with_name("dev.attempt.json")
    before = attempt.read_bytes()
    post = garnet.output.with_name("dev.device-post.json")
    post.write_text("another run's capture", encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="exists, so the script collected nothing"):
        garnet(confirm_cost=None, collect_only=True)
    assert post.read_text(encoding="utf-8") == "another run's capture"
    assert not garnet.output.with_name("dev.raw-response.json").exists()
    assert attempt.read_bytes() == before
    assert garnet.pending.exists() and not garnet.output.exists()


def _edit_job(run: Run, change: Any) -> None:
    lines = run.pending.read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    change(header)
    run.pending.write_bytes(b"".join([(json.dumps(header) + "\n").encode(), *lines[1:]]))


def _edit_attempt(run: Run, change: Any) -> bytes:
    path = run.output.with_name("dev.attempt.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path.read_bytes()


@pytest.mark.parametrize("case", ["no_manifest_hash", "no_attempt_id_on_either_side"])
def test_a_job_file_without_positive_identity_never_changes_the_attempt_record(
    garnet: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)
    if case == "no_manifest_hash":
        _edit_job(garnet, lambda header: header.pop("manifest_sha256"))
        before = _edit_attempt(garnet, lambda record: record.update(manifest_sha256="f" * 64))
        message = "records no manifest hash to verify"
    else:
        _edit_job(garnet, lambda header: header["identity"].pop("attempt_id"))
        before = _edit_attempt(garnet, lambda record: record.pop("attempt_id"))
        message = "records no attempt id to verify"

    measured = garnet(confirm_cost=None, collect_only=True)
    assert load_counts(garnet.output) == measured
    assert garnet.output.with_name("dev.attempt.json").read_bytes() == before
    assert garnet.pending.exists()
    assert message in capsys.readouterr().err


def test_the_task_list_must_be_exactly_the_accepted_tasks_of_the_planned_circuits() -> None:
    _, planned = _legacy_plan()
    names = [c.name for c in planned]
    tasks = tuple((f"task-{i}", (name,)) for i, name in enumerate(names))
    ids = tuple(t for t, _ in tasks)
    cases = {
        "one_id_for_every_task": (tuple(("same", (n,)) for n in names), names, ("same",)),
        "one_id_for_every_task_repeated": (
            tuple(("same", (n,)) for n in names),
            names,
            tuple("same" for _ in names),
        ),
        "a_returned_id_twice": (tasks, names, (*ids[:-1], ids[0])),
        "returned_ids_in_another_order": (tasks, names, tuple(reversed(ids))),
        "extra_task_for_an_unplanned_circuit": (
            (*tasks, ("task-x", ("unplanned",))),
            names,
            (*ids, "task-x"),
        ),
        "a_circuit_in_two_tasks": ((*tasks, ("task-x", (names[0],))), names, (*ids, "task-x")),
    }
    for case, (given, counted, returned) in cases.items():
        profile, _, counts = _legacy(given, counted, returned)
        options = counts.execution.options
        assert options["completion"] == "partial", case
        assert "do not" in options["unconfirmed"], case
        qual = profile.compare(counts).qualification
        assert qual is not None and qual.interval_eligible is False, case
        assert "incomplete_run" in qual.ineligible_reasons, case


def test_a_refused_submission_keeps_its_attempt_and_points_to_a_new_output_path(
    garnet: Run,
) -> None:
    garnet.hardware.refuse_from = 0
    with pytest.raises(NoiseVaultError, match="Braket refused the task") as caught:
        garnet()
    assert "new -o output path" in str(caught.value.hint)
    refused = _attempt(garnet)
    assert refused["failure_code"] == "submission_refused"
    garnet.hardware.refuse_from = None
    with pytest.raises(NoiseVaultError, match="another run uses this file name"):
        garnet()
    assert not garnet.hardware.tasks and _attempt(garnet) == refused


# Round 4: task identity, one circuit per task, the first SDK summary, valid identity ----------


class _Renamed:
    """A task whose task object names another task than the accepted one."""

    def __init__(self, task: Any, task_id: str) -> None:
        self._task = task
        self.id = task_id

    def result(self) -> Any:
        return self._task.result()

    def state(self) -> str:
        return str(self._task.state())


def test_a_task_that_names_another_task_gives_no_counts_and_blocks_the_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    second = list(run.hardware.tasks)[1]
    other = second[:-1] + ("0" if second[-1] != "0" else "1")
    run.hardware.tasks[second] = _Renamed(run.hardware.tasks[second], other)
    measured = run(shots=100)
    options = measured.execution.options
    assert "mirror" not in [c.name for c in measured.circuits]
    (failed,) = options["failed"]
    assert failed["circuit"] == "mirror" and failed["task"] == second
    assert f"returned task {other}" in failed["reason"]
    assert other in measured.execution.job_ids and second not in measured.execution.job_ids
    assert options["completion"] == "partial"
    assert "returned task ids do not match" in options["unconfirmed"]
    raw = _raw_tasks(run)
    # The task object names the other task, and the result metadata names the accepted task.
    assert raw[1]["task"] == second and set(raw[1]["returned_task_ids"]) == {other, second}
    assert all("returned_task_ids" not in t for i, t in enumerate(raw) if i != 1)
    qual = qualify_run(measured, factors_identified=True)
    assert qual.interval_eligible is False


@pytest.mark.parametrize("program_set", [False, True], ids=["single_task", "program_set"])
def test_every_accepted_task_holds_the_circuits_that_its_route_allows(program_set: bool) -> None:
    _, planned = _legacy_plan()
    names = [c.name for c in planned]
    tasks = tuple((str(i), (n,)) for i, n in enumerate(names))
    ids = tuple(t for t, _ in tasks)
    cases = {"extra_empty_task": ((*tasks, ("extra", ())), names, (*ids, "extra"))}
    if not program_set:
        cases["every_circuit_in_one_task"] = ((("single", tuple(names)),), names, ("single",))
    for case, (given, counted, returned) in cases.items():
        _, _, counts = _legacy(given, counted, returned, program_set=program_set)
        options = counts.execution.options
        assert options["completion"] == "partial", case
        assert "do not assign each planned circuit to one task" in options["unconfirmed"], case
        qual = qualify_run(counts, factors_identified=True)
        assert qual.interval_eligible is False, case
    profile, _, control = _legacy(tasks, names, ids, program_set=program_set)
    assert "unconfirmed" not in control.execution.options


def test_a_retry_never_replaces_the_first_valid_sdk_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    inner = dict(run.hardware.tasks)
    order = list(inner)
    bodies = [json.dumps({"capture": i}).encode() for i in range(len(order))]

    def stage(body: Any, failing: int | None) -> None:
        for i, task_id in enumerate(order):
            error = RuntimeError(f"task {i} failed") if i == failing else None
            run.hardware.tasks[task_id] = _Stored(inner[task_id], body(i), error)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("the counts could not be read")

    stage(lambda i: bodies[i], None)
    with monkeypatch.context() as patch:
        patch.setattr(script, "_clbit0_left", refuse)
        with pytest.raises((ValueError, NoiseVaultError), match="could not be read"):
            run(confirm_cost=None, collect_only=True)
    first = [json.dumps(t["sdk_summary"], sort_keys=True) for t in _raw_tasks(run)]
    assert all(json.loads(summary) for summary in first)

    original = script._sdk_summary

    def changed(*args: Any, **kwargs: Any) -> Any:
        summary = original(*args, **kwargs)
        assert script._valid_summary(summary)
        return {**summary, "extra_field": "retry metadata"}

    stage(lambda i: None, 1)
    with monkeypatch.context() as patch:
        patch.setattr(script, "_sdk_summary", changed)
        with pytest.raises(NoiseVaultError, match="task 1 failed"):
            run(confirm_cost=None, collect_only=True)
    after = [json.dumps(t["sdk_summary"], sort_keys=True) for t in _raw_tasks(run)]
    assert after == first
    for i, task in enumerate(_raw_tasks(run)):
        assert task["provider_response"]["raw_text"].encode("utf-8") == bodies[i]


@pytest.mark.parametrize(
    ("attempt_id", "manifest"),
    [
        (" ", " "),
        ("", "f" * 64),
        (" att_" + "f" * 16, "f" * 64),
        ("att_" + "f" * 16, " "),
        ("att_" + "f" * 16, "z" * 64),
        ("att_" + "f" * 16, "sha256:" + "f" * 64),
    ],
    ids=["blank_both", "empty_id", "padded_id", "blank_manifest", "not_hex", "prefixed"],
)
def test_an_invalid_attempt_id_or_manifest_hash_never_changes_the_attempt_record(
    garnet: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    attempt_id: str,
    manifest: str,
) -> None:
    _submitted_and_stopped(garnet, monkeypatch)

    def header_change(header: dict[str, Any]) -> None:
        header["manifest_sha256"] = manifest
        header["identity"]["manifest_sha256"] = manifest
        header["identity"]["attempt_id"] = attempt_id

    _edit_job(garnet, header_change)
    before = _edit_attempt(
        garnet, lambda record: record.update(attempt_id=attempt_id, manifest_sha256=manifest)
    )
    measured = garnet(confirm_cost=None, collect_only=True)
    assert load_counts(garnet.output) == measured
    assert garnet.output.with_name("dev.attempt.json").read_bytes() == before
    assert garnet.pending.exists()
    assert "to verify against the attempt record" in capsys.readouterr().err


# Round 5: a hardware task must return its task id ----------------------------------------------


class _WithoutId:
    """An object that hides the ``id`` of ``inner`` and gives every other attribute of it."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "id":
            raise AttributeError(name)
        return getattr(self._inner, name)


class _Unnamed:
    """A task result whose metadata names no task."""

    def __init__(self, result: Any) -> None:
        self._result = result
        self.task_metadata = _WithoutId(result.task_metadata)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._result, name)


class _Provider:
    """A task that the collection takes for an ``AwsQuantumTask`` when the test says so.

    ``named=False`` gives a task whose task object and result metadata name no task.
    """

    def __init__(self, task: Any, *, named: bool) -> None:
        self._task = task
        self._named = named
        if named:
            self.id = task.id

    def result(self) -> Any:
        result = self._task.result()
        return result if self._named else _Unnamed(result)

    def state(self) -> str:
        return str(self._task.state())


@pytest.mark.parametrize("hardware", [True, False], ids=["hardware", "local"])
def test_a_hardware_task_that_returns_no_task_id_gives_no_counts_and_blocks_the_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hardware: bool
) -> None:
    run = _run(tmp_path, FORTE)
    _submitted_and_stopped(run, monkeypatch, shots=100)
    order = list(run.hardware.tasks)
    second = order[1]
    for task_id in order:
        run.hardware.tasks[task_id] = _Provider(
            run.hardware.tasks[task_id], named=task_id != second
        )
    if hardware:
        import braket.aws

        monkeypatch.setattr(braket.aws, "AwsQuantumTask", _Provider)
    measured = run(shots=100)
    options = measured.execution.options
    raw = _raw_tasks(run)
    if not hardware:
        # A task of a simulator needs no provider id, so its counts stay.
        assert "mirror" in [c.name for c in measured.circuits]
        assert list(measured.execution.job_ids) == order
        assert all("returned_task_ids" not in t for t in raw)
        return
    assert measured.source == "hardware"
    assert "mirror" not in [c.name for c in measured.circuits]
    (failed,) = options["failed"]
    assert failed == {
        "circuit": "mirror",
        "task": second,
        "reason": "the provider returned no task id",
    }
    assert second not in measured.execution.job_ids
    assert list(measured.execution.job_ids) == [order[0], "", *order[2:]]
    assert options["completion"] == "partial"
    assert "returned task ids do not match" in options["unconfirmed"]
    # The record of the task keeps its response and says that it returned no id.
    assert raw[1]["task"] == second and raw[1]["returned_task_ids"] == []
    assert "provider_response" in raw[1]
    assert all("returned_task_ids" not in t for i, t in enumerate(raw) if i != 1)
    qual = qualify_run(measured, factors_identified=True)
    assert qual.interval_eligible is False
