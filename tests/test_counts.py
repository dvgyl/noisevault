from __future__ import annotations

import copy
import gzip
import json
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache, reduce
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
from conftest import deeper_than_the_parser_takes, require, toy
from pydantic import ValidationError

import noisevault as nv
from noisevault import (
    CountsError,
    DisabledGateError,
    LayoutError,
    NoiseVaultError,
    UnsupportedEffect,
)
from noisevault import profile as profile_module
from noisevault.counts import (
    SAMPLER_V2_OPTIONS,
    MeasuredCircuit,
    MeasuredCounts,
    PlannedCircuit,
    circuit_counts_hash,
    counts_lineage,
    is_analytical_subset,
    load_counts,
    plan,
    program_hash,
    simulate,
    split_params,
)
from noisevault.profile import Profile
from noisevault.reference import Op, probabilities

KINGSTON = "ibm_kingston@2026-04-15"
RUN_AT = datetime(2026, 4, 16, 9, 30, 2, tzinfo=UTC)
FITTED = {"gates": {"factor": 1.8}, "readout": {"factor": 0.0}}


@cache
def kingston() -> Profile:
    return nv.load(KINGSTON)


def _run(bit_order: str = "clbit0_left") -> dict[str, Any]:
    bell = {"00": 46, "01": 3, "10": 5, "11": 46}
    readout = {"000": 97, "100": 2, "010": 1}
    if bit_order == "qiskit":
        bell = {k[::-1]: v for k, v in bell.items()}
        readout = {k[::-1]: v for k, v in readout.items()}
    return {
        "nv_counts": "1.0",
        "source": "hardware",
        "profile": {"id": "ibm_kingston", "fingerprint": kingston().fingerprint},
        "backend": "ibm_kingston",
        "run_at": "2026-04-16T09:30:02Z",
        "bit_order": bit_order,
        "execution": {
            "client": "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2",
            "transpiled": False,
            "gate_twirling": False,
            "measure_twirling": False,
            "dynamical_decoupling": False,
            "init_qubits": True,
            "job_ids": ["d3f0c1"],
            "options": {
                "twirling": {"enable_gates": False, "enable_measure": False},
                "dynamical_decoupling": {"enable": False},
                "execution": {"init_qubits": True, "meas_type": "classified"},
            },
        },
        "circuits": [
            {
                "name": "bell",
                "qubits": [148, 149],
                "ops": [
                    ["sx", [0], []],
                    ["delay", [1], [32.0]],
                    ["cz", [0, 1], []],
                    ["sx", [0], []],
                    ["delay", [1], [32]],
                ],
                "shots": 100,
                "counts": bell,
            },
            {
                "name": "readout",
                "qubits": [148, 149, 150],
                "ops": [],
                "shots": 100,
                "counts": readout,
            },
        ],
    }


def _write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data))
    return path


def test_both_bit_orders_load_to_one_model_with_one_hash_and_one_file(tmp_path: Path) -> None:
    qiskit = _write(tmp_path / "qiskit.counts.json", _run("qiskit"))
    left = _run("clbit0_left")
    left["circuits"][1]["counts"]["111"] = 0
    left = _write(tmp_path / "left.counts.json", left)

    a, b = load_counts(qiskit), load_counts(left)

    assert a == b
    assert a.sha256 == b.sha256
    assert a.bit_order == "clbit0_left"
    assert dict(a.circuits[1].counts) == {"000": 97, "010": 1, "100": 2}
    assert a.save(tmp_path / "a.json").read_bytes() == b.save(tmp_path / "b.json").read_bytes()


def test_a_saved_file_loads_back_equal_and_gzip_is_accepted(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "run.counts.json", _run("qiskit")))
    saved = counts.save(tmp_path / "saved.counts.json")
    packed = tmp_path / "saved.counts.json.gz"
    packed.write_bytes(gzip.compress(saved.read_bytes()))

    assert load_counts(saved) == counts
    assert load_counts(packed).sha256 == counts.sha256


def _set(*path: str | int, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(data: dict[str, Any]) -> None:
        reduce(lambda node, key: node[key], path[:-1], data)[path[-1]] = value

    return change


def _drop(key: str) -> Callable[[dict[str, Any]], None]:
    return lambda data: data.pop(key)


def _too_many_outcomes(data: dict[str, Any]) -> None:
    wide = {"qubits": list(range(10)), "ops": [], "shots": 1, "counts": {"0" * 10: 1}}
    data["circuits"] = [{"name": f"c{i}", **wide} for i in range(5)]


def _shots(circuit: int, shots: int) -> Callable[[dict[str, Any]], None]:
    return lambda data: data["circuits"][circuit].update(shots=shots, counts={"000": shots})


class _Refusal(NamedTuple):
    change: Callable[[dict[str, Any]], None]
    words: str
    hint: str | None


_REFUSALS: dict[str, _Refusal] = {
    "no nv_counts": _Refusal(
        _drop("nv_counts"),
        "is not a counts file (it has no nv_counts key)",
        'give a counts file, which holds "nv_counts": "1.0"',
    ),
    "another format": _Refusal(
        _set("nv_counts", value="2.0"),
        'is counts format "2.0", and this NoiseVault reads only "1.0"',
        "upgrade NoiseVault to read a newer format",
    ),
    "gate twirling on": _Refusal(
        _set("execution", "gate_twirling", value=True),
        "execution: gate_twirling is true, so the device ran random Pauli gates that the ops do"
        " not list",
        "run the circuits again without gate twirling",
    ),
    "twirling recorded on": _Refusal(
        _set("execution", "options", "twirling", "enable_gates", value=True),
        "execution: options.twirling.enable_gates is true, so the device ran random Pauli gates",
        "SamplerV2 option twirling.enable_gates set to False",
    ),
    "init_qubits false": _Refusal(
        _set("execution", "init_qubits", value=False),
        "execution: init_qubits is false, so a shot may start where the previous one ended,"
        " not from 0",
        "with every qubit reset before each shot",
    ),
    "init_qubits not a bool": _Refusal(
        _set("execution", "init_qubits", value=1),
        "execution: init_qubits is 1. Give true or false",
        None,
    ),
    "kerneled": _Refusal(
        _set("execution", "options", "execution", "meas_type", value="kerneled"),
        'options.execution.meas_type is "kerneled", so the job returned IQ data, not bitstrings',
        'execution.meas_type set to "classified"',
    ),
    "counts short of shots": _Refusal(
        _set("circuits", 0, "counts", "11", value=45),
        "circuits[0]: counts sum to 99, but shots is 100",
        "add up to shots",
    ),
    "more shots than a counts file accepts": _Refusal(
        _shots(1, 10**10 + 1),
        "circuits[1].shots: 10000000001 is more than 10000000000, the most shots that a counts"
        " file accepts for one circuit",
        "split the shots over several circuits with the same qubits and ops",
    ),
    "key of the wrong length": _Refusal(
        _set("circuits", 0, "counts", value={"00": 99, "011": 1}),
        'circuits[0].counts: key "011" has 3 bits, but the circuit measures 2 qubits',
        "write each key in 0 and 1, one bit per circuit qubit",
    ),
    "key not of bits": _Refusal(
        _set("circuits", 0, "counts", value={"00": 99, "0x": 1}),
        'circuits[0].counts: key "0x" holds characters other than 0 and 1',
        "write each key in 0 and 1",
    ),
    "op on an unmeasured qubit": _Refusal(
        _set("circuits", 0, "ops", 2, value=["cz", [1, 2], []]),
        "circuits[0]: ops[2] acts on circuit qubit 2, but the circuit measures only circuit"
        " qubits 0 and 1",
        "circuit qubit i is qubits[i]",
    ),
    "op on one qubit twice": _Refusal(
        _set("circuits", 0, "ops", 2, value=["cz", [1, 1], []]),
        "circuits[0].ops[2]: cz acts on qubits 1-1, but its qubits must be distinct",
        None,
    ),
    "measure in ops": _Refusal(
        _set("circuits", 0, "ops", 3, value=["measure", [0], []]),
        "circuits[0].ops[3]: ops cannot hold measure, because the device measures each"
        " measured circuit qubit",
        "remove the measure",
    ),
    "gate outside the registry": _Refusal(
        _set("circuits", 0, "ops", 2, value=["sycamore", [0, 1], []]),
        'circuits[0].ops[2]: "sycamore" is not a gate NoiseVault can simulate',
        "use a gate name from the registry, such as sx, cz or rz, or delay",
    ),
    "gate name with accents": _Refusal(
        _set("circuits", 0, "ops", 2, value=["résumé", [0, 1], []]),
        'circuits[0].ops[2]: "résumé" is not a gate NoiseVault can simulate',
        None,
    ),
    "misspelled gate": _Refusal(
        _set("circuits", 0, "ops", 2, value=["iswapp", [0, 1], []]),
        '"iswapp" is not a gate NoiseVault can simulate',
        "did you mean 'iswap'?",
    ),
    "not an op": _Refusal(
        _set("circuits", 0, "ops", 0, value=["sx", 0]),
        'circuits[0].ops[0]: ["sx", 0] is not an op',
        '["rz", [0], [1.5708]]',
    ),
    "more than 4096 outcomes": _Refusal(
        _too_many_outcomes,
        "the circuits have 5120 outcomes in all, more than the 4096 nv compare holds",
        "split the circuits over several counts files",
    ),
    "repeated circuit name": _Refusal(
        _set("circuits", 1, "name", value="bell"),
        'circuits[1] repeats the name "bell"',
        "own name",
    ),
    "delay of NaN": _Refusal(
        _set("circuits", 0, "ops", 1, value=["delay", [1], [float("nan")]]),
        "circuits[0].ops[1]: delay duration nan is not a finite number",
        "nanoseconds, 0 or more",
    ),
    "delay of infinity": _Refusal(
        _set("circuits", 0, "ops", 1, value=["delay", [1], [float("inf")]]),
        "circuits[0].ops[1]: delay duration inf is not a finite number",
        "nanoseconds, 0 or more",
    ),
    "negative delay": _Refusal(
        _set("circuits", 0, "ops", 1, value=["delay", [1], [-5]]),
        "circuits[0].ops[1]: delay duration -5 ns is negative",
        "nanoseconds, 0 or more",
    ),
    "delay on two qubits": _Refusal(
        _set("circuits", 0, "ops", 1, value=["delay", [0, 1], [32.0]]),
        "circuits[0].ops[1]: a delay idles one qubit, not 2",
        "one delay for each qubit",
    ),
    "delay without a duration": _Refusal(
        _set("circuits", 0, "ops", 1, value=["delay", [1], []]),
        "circuits[0].ops[1]: a delay takes one duration, not 0",
        "nanoseconds, 0 or more",
    ),
    "parameter too large for a float": _Refusal(
        _set("circuits", 0, "ops", 0, value=["rz", [0], [10**400]]),
        "circuits[0].ops[0]: rz parameter inf is not a finite number",
        None,
    ),
    "short fingerprint": _Refusal(
        _set("profile", "fingerprint", value="609c845ed934"),
        "profile.fingerprint: not a full fingerprint. Give all 64 hex digits",
        None,
    ),
    "unknown key": _Refusal(
        _set("circuits", 0, "count", value={}),
        "circuits[0].count: not a counts format 1.0 key",
        None,
    ),
    "run_at as a number": _Refusal(
        _set("run_at", value=20260930),
        "run_at: 20260930 is not an ISO 8601 time with a timezone. Give a time such as"
        " 2026-09-30T08:00:00Z",
        None,
    ),
    "run_at as a string of digits": _Refusal(
        _set("run_at", value="20260930"),
        'run_at: "20260930" is not an ISO 8601 time with a timezone',
        None,
    ),
    "surrogate in backend": _Refusal(
        _set("backend", value="ibm_\ud800"),
        "backend: the string holds the unpaired surrogate \\ud800, which UTF-8 cannot encode."
        " Remove the surrogate or write the whole character",
        None,
    ),
    "surrogate in profile id": _Refusal(
        _set("profile", "id", value="\ud800"),
        "profile.id: the string holds the unpaired surrogate \\ud800",
        None,
    ),
    "surrogate in client": _Refusal(
        _set("execution", "client", value="q\udfff"),
        "execution.client: the string holds the unpaired surrogate \\udfff",
        None,
    ),
    "surrogate in a job id": _Refusal(
        _set("execution", "job_ids", 0, value="\ud800"),
        "execution.job_ids[0]: the string holds the unpaired surrogate \\ud800",
        None,
    ),
    "surrogate in a circuit name": _Refusal(
        _set("circuits", 1, "name", value="\ud800"),
        "circuits[1].name: the string holds the unpaired surrogate \\ud800",
        None,
    ),
    "surrogate in an option key": _Refusal(
        _set("execution", "options", "\ud800", value=1),
        "execution.options: the key '\\ud800' holds the unpaired surrogate \\ud800",
        None,
    ),
    "surrogate in a counts key": _Refusal(
        _set("circuits", 0, "counts", value={"00": 99, "\ud800": 1}),
        'circuits[0].counts: key "\\ud800" holds characters other than 0 and 1',
        "write each key in 0 and 1",
    ),
    "surrogate in an op name": _Refusal(
        _set("circuits", 0, "ops", 2, value=["\ud800", [0, 1], []]),
        'circuits[0].ops[2]: "\\ud800" is not a gate NoiseVault can simulate',
        "use a gate name from the registry",
    ),
    "surrogate in an option value": _Refusal(
        _set("execution", "options", "note", value="\ud800"),
        "execution.options: note: the string holds the unpaired surrogate \\ud800",
        None,
    ),
}


@pytest.mark.parametrize("case", list(_REFUSALS))
def test_each_refusal_is_one_counts_error_line_that_starts_with_the_path(
    tmp_path: Path, case: str
) -> None:
    change, words, hint = _REFUSALS[case]
    data = _run()
    change(data)
    path = _write(tmp_path / "run.counts.json", data)

    with pytest.raises(CountsError) as caught:
        load_counts(path)

    text = str(caught.value)
    assert text.startswith(f"{path}")
    assert "\n" not in text and "problems)" not in text
    assert words in caught.value.message
    if hint is not None:
        assert hint in caught.value.hint


def test_a_file_that_is_not_counts_is_named_with_what_to_give(tmp_path: Path) -> None:
    damaged = tmp_path / "run.counts.json"
    damaged.write_text("{not json")
    cut = tmp_path / "cut.counts.json"
    cut.write_text('{"nv_counts": "1.0", "source": "hardw')
    notes = tmp_path / "notes.txt"
    notes.write_text("not counts\n")
    profile = tmp_path / "toy.json"
    profile.write_text(json.dumps(toy()))
    wrong = tmp_path / "run.json.gz"
    wrong.write_bytes(b"\x1f\x8b\x08\x00 cut")

    errors = {}
    for path in (damaged, cut, notes, profile, wrong):
        with pytest.raises(CountsError) as caught:
            load_counts(path)
        errors[path] = caught.value

    assert errors[damaged].message.startswith(f"{damaged} is not JSON (expecting property name")
    assert errors[damaged].hint == "the file is damaged or truncated. Save the counts again"
    assert errors[cut].message == (
        f"{cut} is not JSON (unterminated string starting at line 1, column 32)"
    )
    assert errors[notes].message == f"{notes} is not JSON (expecting value at line 1, column 1)"
    assert errors[notes].hint == "give a counts file (.json or .json.gz)"
    assert errors[profile].message == f"{profile} is a profile, not a counts file"
    assert errors[profile].hint == "nv compare takes the profile first and the counts file second"
    assert errors[wrong].message.startswith(f"{wrong} is a damaged gzip file (")
    assert errors[wrong].hint == "the file is damaged or truncated. Save the counts again"
    assert all("\n" not in str(e) for e in errors.values())


def test_a_counts_file_that_expands_past_the_limit_is_one_counts_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profile_module, "JSON_LIMIT", 2**20)
    path = tmp_path / "big.counts.json.gz"
    path.write_bytes(gzip.compress(b'{"nv_counts": "1.0"' + b" " * 2**21 + b"}"))

    with pytest.raises(CountsError) as caught:
        load_counts(path)

    assert (caught.value.message, caught.value.hint) == (
        f"{path} holds more than 1 MiB of JSON, the limit",
        "check that the file is a NoiseVault counts file",
    )


def test_an_outcome_counted_twice_is_refused_before_the_second_count_replaces_the_first(
    tmp_path: Path,
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "compare" / "toy-xx.counts.json"
    text = fixture.read_text()
    path = tmp_path / "twice.counts.json"
    path.write_text(text.replace('"counts": {"0": 3950,', '"counts": {"0": 1, "1": 50, "0": 3950,'))

    with pytest.raises(CountsError) as caught:
        load_counts(path)

    assert (caught.value.message, caught.value.hint) == (
        f"{path} has the key circuits[0].counts['0'] twice",
        "the file is damaged. Save the counts again, or keep one of the two keys",
    )


@pytest.mark.filterwarnings("ignore::pydantic.PydanticDeprecatedSince20")
@pytest.mark.parametrize(
    ("method", "kind"), [("model_validate_json", "json_invalid"), ("parse_raw", "value_error")]
)
def test_a_model_json_method_refuses_an_outcome_counted_twice(method: str, kind: str) -> None:
    text = (Path(__file__).parent / "fixtures" / "compare" / "toy-xx.counts.json").read_text()
    read = getattr(MeasuredCounts, method)

    with pytest.raises(ValidationError) as caught:
        read(text.replace('"counts": {"0": 3950,', '"counts": {"0": 1, "1": 50, "0": 3950,'))

    message = "the key circuits[0].counts['0'] appears twice"
    assert [(e["type"], e["msg"].endswith(message)) for e in caught.value.errors()] == [
        (kind, True)
    ]
    assert read(text) == MeasuredCounts.model_validate(json.loads(text))


def test_a_file_nested_deeper_than_the_parser_takes_is_one_counts_error_line(
    tmp_path: Path,
) -> None:
    nested = deeper_than_the_parser_takes()
    deep = tmp_path / "deep.counts.json"
    deep.write_text(nested)

    with pytest.raises(CountsError) as caught:
        load_counts(deep)

    depth = len(nested) // 2
    assert caught.value.message == (
        f"{deep} is not JSON (nested {depth} levels deep at line 1, column {depth})"
    )
    assert caught.value.hint == "the file is damaged or truncated. Save the counts again"


def test_options_nested_past_64_levels_is_one_counts_error_line(tmp_path: Path) -> None:
    nested: Any = 0
    for _ in range(599):
        nested = [nested]
    data = _run()
    data["execution"]["options"] = {"deep": nested}
    path = _write(tmp_path / "run.counts.json", data)

    with pytest.raises(CountsError) as caught:
        load_counts(path)

    assert caught.value.message == f"{path}: execution.options: nested more than 64 levels deep"


def test_a_file_with_several_problems_names_the_first_and_counts_them(tmp_path: Path) -> None:
    data = _run()
    _set("execution", "gate_twirling", value=True)(data)
    _set("circuits", 0, "shots", value=99)(data)

    with pytest.raises(CountsError) as caught:
        load_counts(_write(tmp_path / "run.counts.json", data))

    assert caught.value.message.endswith(
        "execution: gate_twirling is true, so the device ran random Pauli gates that the ops do"
        " not list (1 of 2 problems)"
    )


def test_the_sampler_options_name_real_qiskit_ibm_runtime_options() -> None:
    options_module = require("qiskit_ibm_runtime.options")
    options = options_module.SamplerOptions()
    for path, value in SAMPLER_V2_OPTIONS.items():
        *parents, leaf = path.split(".")
        setattr(reduce(getattr, parents, options), leaf, value)
        assert reduce(getattr, path.split("."), options) == value


def test_vector_is_a_fresh_copy_that_leaves_the_model_and_its_hash_alone(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "run.counts.json", _run()))
    before = counts.sha256
    bell = counts.circuits[0]

    vector = bell.vector()
    vector[:] = 0

    assert vector is not bell.vector()
    assert bell.vector().tolist() == [46, 3, 5, 46]
    assert counts.sha256 == before == MeasuredCounts.model_validate(counts.to_dict()).sha256


def test_vector_puts_circuit_qubit_0_first_as_the_reference_does() -> None:
    device = Profile.uniform(
        "ideal", technology="superconducting", num_qubits=2, one_qubit_error=0, two_qubit_error=0
    )
    circuit = PlannedCircuit(name="x0", qubits=(0, 1), ops=(Op("x", (0,)),))

    counts = simulate(device, [circuit], shots=10, seed=0, run_at=RUN_AT)

    probs = probabilities(device, circuit.ops, 2, layout=circuit.qubits)
    assert dict(counts.circuits[0].counts) == {"10": 10}
    assert np.argmax(counts.circuits[0].vector()) == np.argmax(probs) == 2


def test_a_counts_model_revalidates_after_its_hash_is_read(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "run.counts.json", _run()))
    before = counts.sha256

    again = MeasuredCounts.model_validate(counts)

    assert again == counts and again.sha256 == before


def test_an_update_through_model_copy_is_validated_and_hashed_afresh(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "run.counts.json", _run()))
    before = counts.sha256

    changed = counts.model_copy(update={"source": "simulated"})

    assert changed.sha256 != before
    assert changed.sha256 == MeasuredCounts.model_validate(changed.to_dict()).sha256
    with pytest.raises(ValidationError):
        counts.model_copy(update={"bit_order": "msb"})


def _timeline(profile: Profile, circuit: PlannedCircuit) -> list[float]:
    clock = [0.0] * len(circuit.qubits)
    for op in circuit.ops:
        if op.name == "delay":
            clock[op.qubits[0]] += op.params[0]
            continue
        starts = {clock[q] for q in op.qubits}
        assert len(starts) == 1, f"{circuit.name}: {op} starts with its qubits out of step"
        found = profile.table.gate(op.name, [circuit.qubits[q] for q in op.qubits])
        for q in op.qubits:
            clock[q] += found.duration_ns or 0.0
    return clock


def test_plan_runs_the_check_circuits_with_every_qubit_busy_or_delayed_to_the_end() -> None:
    profile = kingston()
    expected = profile.check(frameworks=[])
    checked = [c for c in expected.circuits if c.name != "chain_mirror"]

    planned = plan(profile)

    assert [c.name for c in planned] == [c.name for c in checked]
    for circuit, check_circuit in zip(planned, checked, strict=True):
        assert circuit.qubits == tuple(expected.layout[i] for i in range(check_circuit.num_qubits))
        assert tuple(op for op in circuit.ops if op.name != "delay") == check_circuit.ops
        clock = _timeline(profile, circuit)
        assert len(set(clock)) == 1, f"{circuit.name} ends at {clock}"
    mirror = next(c for c in planned if c.name == "mirror")
    idle: dict[int, float] = {}
    for op in mirror.ops:
        if op.name == "delay":
            idle[op.qubits[0]] = idle.get(op.qubits[0], 0.0) + op.params[0]
    assert idle == {0: 136.0, 2: 136.0}


def test_plan_writes_no_delay_for_a_profile_without_durations() -> None:
    planned = plan(nv.load("quantinuum_h1-1"))

    assert [c.name for c in planned] == ["ghz_chain", "mirror", "single_qubit", "readout"]
    assert all(op.name != "delay" for c in planned for op in c.ops)


def test_a_fitted_profile_plans_the_run_of_its_calibration() -> None:
    fitted = kingston().model_copy(update={"unmodeled_error": FITTED})

    assert plan(fitted) == plan(kingston())


def test_simulate_is_deterministic_and_binds_to_the_calibration(tmp_path: Path) -> None:
    fitted = kingston().model_copy(update={"unmodeled_error": FITTED})
    circuits = plan(kingston())

    first = simulate(fitted, circuits, shots=2000, seed=7, run_at=RUN_AT)
    second = simulate(fitted, circuits, shots=2000, seed=7, run_at=RUN_AT)
    stated = simulate(kingston(), circuits, shots=2000, seed=7, run_at=RUN_AT)

    assert first == second and first.sha256 == second.sha256
    assert (
        first.save(tmp_path / "a.json").read_bytes()
        == second.save(tmp_path / "b.json").read_bytes()
    )
    assert first.source == "simulated" and first.backend == "ibm_kingston"
    assert first.profile.fingerprint == kingston().fingerprint != fitted.fingerprint
    assert first.run_at == RUN_AT
    assert first.execution.options["unmodeled_error"] == fitted.to_dict()["unmodeled_error"]
    assert [c.counts for c in first.circuits] != [c.counts for c in stated.circuits]
    assert first.qubits == (148, 149, 150, 151)
    assert load_counts(first.save(tmp_path / "run.json")) == first


def test_simulate_without_run_at_stamps_the_current_utc_time() -> None:
    circuit = PlannedCircuit(name="readout", qubits=(0,), ops=())
    device = Profile.uniform("one", technology="superconducting", num_qubits=1, one_qubit_error=0)

    before = datetime.now(UTC)
    counts = simulate(device, [circuit], shots=1, seed=0)

    assert counts.run_at.tzinfo is not None
    assert before <= counts.run_at <= datetime.now(UTC)


@pytest.mark.parametrize("ref", [KINGSTON, "quantinuum_h1-1"])
def test_loaded_circuits_key_a_cache_as_the_planned_ones_do(tmp_path: Path, ref: str) -> None:
    profile = nv.load(ref)
    circuits = plan(profile)
    counts = simulate(profile, circuits, shots=100, seed=1, run_at=RUN_AT)

    loaded = load_counts(counts.save(tmp_path / "run.json"))

    assert all(isinstance(op, Op) for c in loaded.circuits for op in c.ops)
    assert {(c.qubits, c.ops) for c in loaded.circuits} == {(c.qubits, c.ops) for c in circuits}


def test_plan_refuses_a_profile_with_no_calibrated_native_on_the_chain() -> None:
    gates = {"rz": {"virtual": True}, "sx": {}}
    profile = Profile.model_validate(toy(gates=gates, calibrations=[]))
    calibrate = "use a profile that calibrates a 1-qubit native gate with a known unitary"
    with pytest.raises(NoiseVaultError) as info:
        plan(profile)
    assert info.value.message.endswith("on qubit 0, so there is nothing to run")
    assert info.value.hint == calibrate
    with pytest.raises(NoiseVaultError) as info:
        plan(profile, layout=[1])
    assert info.value.message.endswith("on qubit 1, so there is nothing to run")
    assert info.value.hint == calibrate


@pytest.mark.parametrize("allow", ["exact", "approximate"])
def test_simulate_refuses_an_effect_that_the_profile_does_not_let_it_leave_out(allow: str) -> None:
    effect = {"type": "atom_loss", "on": "readout", "prob": 1e-3, "allow": allow}
    profile = Profile.model_validate(toy(effects=[effect]))
    circuit = PlannedCircuit(name="sx", qubits=(0,), ops=(Op("sx", (0,)),))
    with pytest.raises(UnsupportedEffect) as caught:
        simulate(profile, [circuit], shots=100, seed=0, run_at=RUN_AT)
    assert caught.value.message == (
        f"circuit 'sx': effect atom_loss on readout asks for allow='{allow}', but the reference"
        " simulator does not model effects yet"
    )
    assert caught.value.hint == "set allow to 'omit' to leave the effect out"


@pytest.mark.parametrize("name", ["measure", "delay"])
def test_simulate_refuses_an_op_that_the_profile_disables(name: str) -> None:
    data = toy()
    data["gates"][name] = {"disabled": True}
    ops = (Op("sx", (0,)), Op("delay", (0,), (100.0,)))
    circuit = PlannedCircuit(name="sx", qubits=(1,), ops=ops)
    with pytest.raises(DisabledGateError) as caught:
        simulate(Profile.model_validate(data), [circuit], shots=100, seed=0, run_at=RUN_AT)
    assert caught.value.message == f"circuit 'sx': {name} on qubit 1 is disabled in this profile"
    assert caught.value.hint is None


def test_plan_measures_no_qubit_whose_measurement_the_profile_disables() -> None:
    gates = {**toy()["gates"], "measure": {}}
    off = [{"gate": "measure", "qubits": [0], "disabled": True}]
    profile = Profile.model_validate(toy(gates=gates, calibrations=off))
    assert {c.qubits for c in plan(profile)} == {(1, 2)}
    with pytest.raises(LayoutError, match=r"^test_toy disables measure on qubit 0, but"):
        plan(profile, layout=[0, 1])


def _delay_off(ref: str, qubit: int) -> Profile:
    data = nv.load(ref).to_dict()
    data["gates"]["delay"] = {}
    off = {"gate": "delay", "qubits": [qubit], "disabled": True}
    data["calibrations"] = [*data.get("calibrations", []), off]
    return Profile.model_validate(data)


@pytest.mark.parametrize("qubit", [148, 151])
def test_plan_writes_no_delay_on_a_qubit_where_the_profile_disables_delay(qubit: int) -> None:
    profile = _delay_off(KINGSTON, qubit)
    with pytest.raises(LayoutError) as info:
        plan(profile, layout=[148, 149, 150, 151])
    assert info.value.message == (
        f"circuit 'ghz_chain': qubit {qubit} waits 136 ns, but ibm_kingston disables delay on"
        " that qubit"
    )
    assert info.value.hint == "pass layout= with qubits that allow delay"
    chain = [0, 1, 2, 3]
    assert plan(_delay_off("quantinuum_h1-1", 0), chain) == plan(nv.load("quantinuum_h1-1"), chain)


def test_simulate_refuses_a_shot_count_that_is_not_positive() -> None:
    with pytest.raises(ValueError, match="shots=0: give an integer number of shots, 1 or more"):
        simulate(kingston(), plan(kingston()), shots=0, seed=0)


def test_a_circuit_of_the_most_shots_loads_simulates_and_one_more_shot_is_refused(
    tmp_path: Path,
) -> None:
    data = _run()
    _shots(1, 10**10)(data)
    one = plan(kingston())[:1]

    loaded = load_counts(_write(tmp_path / "run.counts.json", data))
    drawn = simulate(kingston(), one, shots=10**10, seed=0, run_at=RUN_AT)

    assert loaded.circuits[1].vector()[0] == 10**10
    assert drawn.circuits[0].vector().sum() == 10**10
    with pytest.raises(ValueError, match="give at most 10000000000 shots"):
        simulate(kingston(), one, shots=10**10 + 1, seed=0, run_at=RUN_AT)


def test_the_example_in_the_counts_format_page_loads(tmp_path: Path) -> None:
    page = Path(__file__).parents[1] / "docs" / "counts-format.md"
    example = page.read_text(encoding="utf-8").split("```json\n", 1)[1].split("```", 1)[0]

    counts = load_counts(_write(tmp_path / "example.counts.json", json.loads(example)))

    assert counts.profile.fingerprint == kingston().fingerprint
    assert dict(counts.circuits[1].counts) == {"000": 3923, "001": 34, "010": 39, "100": 4}


def test_circuit_models_given_with_qiskit_bit_order_are_read_in_that_order() -> None:
    data = _run("qiskit")
    circuits = [MeasuredCircuit.model_validate(c) for c in data["circuits"]]

    given = MeasuredCounts.model_validate({**data, "circuits": circuits})

    assert given == MeasuredCounts.model_validate(_run("clbit0_left"))


def test_validating_a_run_leaves_the_given_dict_unchanged() -> None:
    data = _run("qiskit")
    kept = copy.deepcopy(data)

    MeasuredCounts.model_validate(data)

    assert data == kept


WIDE = 20


def _wide_run() -> dict[str, Any]:
    """The run of ``_run`` with one more circuit on 20 qubits, wider than the reference holds."""
    data = _run()
    data["circuits"].append(
        {
            "name": "wide",
            "qubits": list(range(WIDE)),
            "ops": [["x", [0], []], ["x", [0], []]],
            "shots": 100,
            "counts": {"0" * WIDE: 70, "1" + "0" * (WIDE - 1): 20, "0" * (WIDE - 1) + "1": 10},
        }
    )
    return data


def test_a_wide_circuit_saves_loads_selects_and_splits(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "wide.counts.json", _wide_run()))
    wide = counts.circuits[2]

    again = load_counts(counts.save(tmp_path / "saved.counts.json.gz"))
    first, second = counts.split(0.5, seed=1)

    assert again == counts
    assert counts.select(["wide"]).circuits[0].counts == wide.counts
    assert first.circuits[2].shots == second.circuits[2].shots == 50
    summed = {
        key: first.circuits[2].counts.get(key, 0) + second.circuits[2].counts.get(key, 0)
        for key in wide.counts
    }
    assert summed == dict(wide.counts)


def test_a_circuit_on_more_than_256_qubits_is_refused() -> None:
    data = _wide_run()
    data["circuits"][2].update(qubits=list(range(257)), counts={"0" * 257: 100})

    with pytest.raises(ValidationError, match="at most 256 items"):
        MeasuredCounts.model_validate(data)


def test_the_outcome_limit_counts_only_the_circuits_that_the_reference_holds() -> None:
    data = _run()
    _too_many_outcomes(data)
    data["circuits"] = [*data["circuits"][:4], _wide_run()["circuits"][2]]

    counts = MeasuredCounts.model_validate(data)

    assert [len(c.qubits) for c in counts.circuits] == [10, 10, 10, 10, WIDE]


@pytest.mark.parametrize("task", ["vector", "score", "compare", "simulate"])
def test_each_function_that_needs_the_reference_refuses_a_wide_circuit_by_name(
    tmp_path: Path, task: str
) -> None:
    counts = load_counts(_write(tmp_path / "wide.counts.json", _wide_run()))
    calls: dict[str, Callable[[], Any]] = {
        "vector": counts.circuits[2].vector,
        "score": lambda: kingston().score(counts, circuits=[c.name for c in counts.circuits]),
        "compare": lambda: kingston().compare(counts),
        "simulate": lambda: simulate(kingston(), counts.circuits, shots=10, seed=0),
    }

    with pytest.raises(CountsError, match="circuit wide has 20 qubits, more than the 10 that"):
        calls[task]()


def test_the_refusal_of_a_wide_circuit_says_what_to_do_instead(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "wide.counts.json", _wide_run()))

    with pytest.raises(CountsError) as caught:
        kingston().score(counts, circuits=[c.name for c in counts.circuits])

    assert caught.value.hint == (
        "select the circuits of 10 qubits or fewer, or score the wider circuits with"
        " noisevault.events.score_wide"
    )


def test_the_circuits_of_a_wide_run_that_the_reference_holds_still_score(tmp_path: Path) -> None:
    counts = load_counts(_write(tmp_path / "wide.counts.json", _wide_run()))
    names = ["bell", "readout"]
    fitted = kingston().model_copy(update={"unmodeled_error": FITTED})

    a, b = kingston().score(counts, circuits=names), fitted.score(counts, circuits=names)

    assert [c.name for c in a.circuits] == names
    assert nv.score.paired(a, b).quadratic.outcome == "tested"
    assert kingston().compare(counts.select(names)).summary_lines()


def test_the_reference_refuses_more_than_10_qubits_with_a_hint() -> None:
    with pytest.raises(nv.errors.TooWideError, match="holds 1 to 10 qubits, not 11") as caught:
        probabilities(kingston(), [], 11, layout=list(range(11)))

    assert isinstance(caught.value, ValueError)
    assert "noisevault.wide" in (caught.value.hint or "")


def _counts() -> MeasuredCounts:
    return MeasuredCounts.model_validate(_run())


def test_program_hash_names_the_physical_program_only() -> None:
    bell = _counts().circuits[0]
    digest = program_hash(bell)
    assert digest.startswith("sha256:") and len(digest) == 7 + 64
    renamed = bell.model_copy(update={"name": "other"})
    planned = PlannedCircuit(name="x", qubits=bell.qubits, ops=bell.ops)
    assert program_hash(renamed) == program_hash(planned) == digest
    half = MeasuredCircuit.model_validate(
        bell.model_dump(mode="json") | {"shots": 46, "counts": {"00": 46}}
    )
    assert program_hash(half) == digest

    def with_ops(*ops: Any, **changes: Any) -> PlannedCircuit:
        return PlannedCircuit.model_validate({"name": "c", "qubits": [3, 4], "ops": ops} | changes)

    zero = with_ops(["rz", [0], [0.0]])
    assert program_hash(with_ops(["rz", [0], [-0.0]])) == program_hash(zero)
    assert program_hash(with_ops(["rz", [0], [0.1]])) != program_hash(zero)
    assert program_hash(with_ops(["rz", [1], [0.0]])) != program_hash(zero)
    assert program_hash(with_ops(["rz", [0], [0.0]], qubits=[4, 3])) != program_hash(zero)
    assert program_hash(with_ops(["rz", [0], [0.0]], measured=[1, 0])) != program_hash(zero)


def test_select_and_split_record_their_lineage_and_keep_the_run_fields(tmp_path: Path) -> None:
    whole = _counts()
    assert counts_lineage(whole) is None and not is_analytical_subset(whole)
    names = [c.name for c in whole.circuits]

    picked = whole.select([names[1]])
    lineage = counts_lineage(picked)
    assert lineage == {
        "root_counts_sha256": whole.sha256,
        "parent_counts_sha256": whole.sha256,
        "op": "select",
        "program_hashes": {names[1]: program_hash(whole.circuits[1])},
        "root_programs": {c.name: program_hash(c) for c in whole.circuits},
        "selected_circuits": [names[1]],
    }
    assert is_analytical_subset(picked)
    for key in ("nv_counts", "source", "profile", "backend", "run_at", "bit_order"):
        assert picked.to_dict()[key] == whole.to_dict()[key]
    kept = {k: v for k, v in picked.execution.options.items() if k != "lineage"}
    assert kept == dict(whole.execution.options)

    first, second = picked.split(0.5, seed=4)
    a, b = counts_lineage(first), counts_lineage(second)
    assert a is not None and b is not None
    assert a["root_counts_sha256"] == b["root_counts_sha256"] == whole.sha256
    assert a["parent_counts_sha256"] == b["parent_counts_sha256"] == picked.sha256
    assert (a["partition"], b["partition"]) == ("first", "second")
    assert a["split_id"] == b["split_id"]
    expected = "sha256:" + profile_module._sha256(
        [picked.sha256, 0.5, 4, "multivariate_hypergeometric_v1"]
    )
    assert a["split_id"] == expected
    assert (a["fraction"], a["seed"], a["algorithm"]) == (
        0.5,
        4,
        "multivariate_hypergeometric_v1",
    )
    assert a["op"] == "split" and "selected_circuits" not in a
    assert counts_lineage(first.split(0.5, seed=1)[0])["root_counts_sha256"] == whole.sha256

    loaded = load_counts(first.save(tmp_path / "half.counts.json.gz"))
    assert loaded.sha256 == first.sha256 and counts_lineage(loaded) == a
    assert whole.split(0.5, seed=4)[0].sha256 != whole.split(0.5, seed=5)[0].sha256


def test_selecting_every_circuit_gives_the_same_counts() -> None:
    whole = _counts()
    assert whole.select([c.name for c in reversed(whole.circuits)]) is whole


def test_a_file_without_lineage_keeps_its_hash_on_read(tmp_path: Path) -> None:
    path = _write(tmp_path / "old.counts.json", _run())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "lineage" not in json.dumps(data)
    assert load_counts(path).sha256 == MeasuredCounts.model_validate(_run()).sha256


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
HELD_FAR = ["ghz_chain", "mirror", "single_qubit"]


def test_a_part_of_a_suite_run_keeps_its_circuit_roles_through_save_and_reload(
    tmp_path: Path,
) -> None:
    from noisevault.suite import circuit_roles, role

    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    # The original file has no lineage, so its bytes and its hash stay as they were.
    assert whole.sha256.startswith("sha256:39e4adb7c25d") and counts_lineage(whole) is None

    picked = whole.select(HELD_FAR)
    lineage = counts_lineage(picked)
    assert lineage is not None and lineage["suite"] is True
    assert lineage["circuit_roles"] == dict.fromkeys(HELD_FAR, "test_far")
    loaded = load_counts(picked.save(tmp_path / "far.counts.json"))
    assert loaded.sha256 == picked.sha256 and counts_lineage(loaded) == lineage
    # The names alone hold no circuit that only the suite makes, but the roles stay known.
    assert circuit_roles(loaded) == dict.fromkeys(HELD_FAR, "test_far")

    first, second = whole.split(0.5, seed=3)
    for part in (first, second):
        assert counts_lineage(part)["circuit_roles"] == {
            c.name: role(c.name) for c in whole.circuits
        }
    chained = loaded.split(0.5, seed=1)[0].select(["mirror"])
    assert counts_lineage(chained)["suite"] is True
    assert counts_lineage(chained)["circuit_roles"] == {"mirror": "test_far"}


def test_a_part_of_a_plan_run_records_no_role_and_keeps_its_hash() -> None:
    whole = load_counts(EXAMPLES / "kingston-simulated.counts.json")
    train, test = whole.split(0.5, seed=1)

    # The workshop prints these digests, so the lineage of a plan run must not change.
    assert train.sha256.startswith("sha256:7c227e48c5ae")
    assert test.sha256.startswith("sha256:5976b6755a6d")
    for part in (train, test, whole.select(["mirror"]), train.select(["mirror"])):
        lineage = counts_lineage(part)
        assert lineage is not None and "suite" not in lineage and "circuit_roles" not in lineage


def test_a_selection_keeps_the_split_in_any_order_and_through_save_and_reload(
    tmp_path: Path,
) -> None:
    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    first, second = whole.split(0.5, seed=3)
    split_id = counts_lineage(first)["split_id"]
    picked = first.select(["readout", "deep_d24_s0", "mirror"])
    twice = picked.select(["readout", "mirror"])
    reloaded = load_counts(twice.save(tmp_path / "part.counts.json"))

    for part in (picked, twice, reloaded):
        lineage = counts_lineage(part)
        assert (lineage["op"], lineage["split_id"], lineage["partition"]) == (
            "select",
            split_id,
            "first",
        )
    assert counts_lineage(second.select(["mirror"]))["partition"] == "second"

    # A split after a selection is a new split of that selection.
    low, high = whole.select(["readout", "mirror"]).split(0.5, seed=3)
    for part, partition in ((low, "first"), (high, "second")):
        lineage = counts_lineage(part.select(["mirror"]))
        assert lineage["split_id"] == counts_lineage(low)["split_id"] != split_id
        assert lineage["partition"] == partition
        assert lineage["root_counts_sha256"] == whole.sha256


def test_a_selection_of_a_split_half_keeps_the_digests_of_that_half_at_every_depth() -> None:
    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    first, second = whole.split(0.5, seed=3)
    # A first-level split keeps its lineage, so its hash stays as before.
    assert "split_counts_sha256" not in counts_lineage(first)
    assert "root_programs" not in counts_lineage(first)
    data = first.to_dict()
    data["execution"]["options"]["lineage"]["partition"] = "second"
    relabeled = MeasuredCounts.model_validate(data)

    for half, other in ((first, relabeled.sha256), (second, None)):
        picked = half.select(["readout", "readout_1", "mirror"])
        for part in (picked, picked.select(["readout", "mirror"]).select(["readout"])):
            lineage = counts_lineage(part)
            assert lineage["split_counts_sha256"] == half.sha256
            assert lineage["split_other_partition_sha256"] != half.sha256
            if other is not None:
                assert lineage["split_other_partition_sha256"] == other
    # A selection of a relabeled half gives the digest of the genuine half as the other digest.
    assert counts_lineage(relabeled.select(["readout"]))["split_other_partition_sha256"] == (
        first.sha256
    )
    # A nested split starts a new split, and its selections record the nested half.
    low, _ = first.select(["readout", "mirror"]).split(0.5, seed=2)
    lineage = counts_lineage(low.select(["mirror"]))
    assert lineage["split_counts_sha256"] == low.sha256
    assert (
        lineage["split_id"] == counts_lineage(low)["split_id"] != counts_lineage(first)["split_id"]
    )
    # A selection of a run without a split records no split digest.
    assert "split_counts_sha256" not in counts_lineage(whole.select(["mirror"]))


def test_a_selection_of_a_split_half_carries_the_split_parameters_at_every_depth() -> None:
    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    first, _ = whole.split(0.5, seed=3)
    expected = (whole.sha256, 0.5, 3, "multivariate_hypergeometric_v1")
    assert split_params(counts_lineage(first)) == expected

    picked = first.select(["readout", "readout_1"])
    for part in (picked, picked.select(["readout"])):
        lineage = counts_lineage(part)
        assert (
            lineage["split_parent_sha256"],
            lineage["split_fraction"],
            lineage["split_seed"],
            lineage["split_algorithm"],
        ) == expected
        assert split_params(lineage) == expected
    # A nested split records the parameters of the nested split.
    low, _ = first.split(0.5, seed=1)
    assert split_params(counts_lineage(low.select(["readout"]))) == (
        first.sha256,
        0.5,
        1,
        expected[3],
    )


def _edited_lineage(counts: MeasuredCounts, **changes: object) -> MeasuredCounts:
    """``counts`` with ``changes`` in its lineage. A value of None deletes the key."""
    data = counts.to_dict()
    lineage = data["execution"]["options"]["lineage"]
    for key, value in changes.items():
        if value is None:
            del lineage[key]
        else:
            lineage[key] = value
    return MeasuredCounts.model_validate(data)


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": None},
        {"seed": 4},
        {"seed": True},
        {"seed": 3.0},
        {"fraction": 0.4},
        {"fraction": 1.5},
        {"fraction": True},
        {"fraction": "0.5"},
        {"algorithm": ""},
        {"algorithm": None},
        {"split_id": "sha256:" + "0" * 64},
        {"partition": []},
        {"partition": "third"},
    ],
)
def test_a_selection_of_a_half_with_invalid_split_parameters_records_no_split(
    changes: dict[str, object],
) -> None:
    first, _ = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json").split(0.5, seed=3)
    edited = _edited_lineage(first, **changes)
    assert split_params(counts_lineage(edited)) is None

    lineage = counts_lineage(edited.select(["readout"]))

    split_keys = {"split_id", "partition", "split_parent_sha256", "split_counts_sha256"}
    assert split_keys.isdisjoint(lineage)


@pytest.mark.parametrize(
    "changes",
    [
        {"split_parent_sha256": "sha256:short"},
        {"split_counts_sha256": "sha256:short"},
        {"split_other_partition_sha256": None},
        {"split_seed": 4},
        {"split_id": "sha256:" + "0" * 64},
    ],
)
def test_a_selection_of_a_selection_with_an_invalid_split_record_records_no_split(
    changes: dict[str, object],
) -> None:
    first, _ = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json").split(0.5, seed=3)
    edited = _edited_lineage(first.select(["readout", "readout_1"]), **changes)

    lineage = counts_lineage(edited.select(["readout"]))

    assert {"split_id", "partition", "split_counts_sha256"}.isdisjoint(lineage)


def test_a_selection_with_equal_split_digests_records_no_split() -> None:
    first, _ = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json").split(0.5, seed=3)
    picked = first.select(["readout", "readout_1"])
    half = counts_lineage(picked)["split_counts_sha256"]
    edited = _edited_lineage(picked, split_other_partition_sha256=half)

    assert "split_id" not in counts_lineage(edited.select(["readout"]))


def test_circuit_counts_hash_changes_with_the_name_the_shots_and_the_histogram() -> None:
    counts = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    circuit = counts.circuits[0]
    digest = circuit_counts_hash(circuit)
    assert digest.startswith("sha256:") and len(digest) == 71
    assert circuit_counts_hash(circuit.model_copy()) == digest
    first, second = counts.split(0.5, seed=3)
    assert circuit_counts_hash(first.circuits[0]) != circuit_counts_hash(second.circuits[0])
    renamed = MeasuredCircuit.model_validate({**circuit.model_dump(mode="json"), "name": "other"})
    assert circuit_counts_hash(renamed) != digest


def test_the_workshop_split_keeps_its_published_hashes() -> None:
    train, test = load_counts(EXAMPLES / "kingston-simulated.counts.json").split(0.5, seed=1)
    assert (train.sha256[7:19], test.sha256[7:19]) == ("7c227e48c5ae", "5976b6755a6d")


def test_circuit_roles_refuses_a_recorded_role_that_is_not_the_role_of_its_name() -> None:
    from noisevault.errors import CountsError
    from noisevault.suite import circuit_roles

    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    data = whole.select(HELD_FAR).to_dict()
    data["execution"]["options"]["lineage"]["circuit_roles"]["mirror"] = "train"
    edited = MeasuredCounts.model_validate(data)

    with pytest.raises(CountsError, match="circuit 'mirror' has conflicting recorded role"):
        circuit_roles(edited)
    # A plan run records no role and stays a plan run.
    assert circuit_roles(load_counts(EXAMPLES / "kingston-simulated.counts.json")) is None
    assert (
        circuit_roles(load_counts(EXAMPLES / "kingston-simulated.counts.json").select(["mirror"]))
        is None
    )


def test_a_damaged_lineage_record_is_an_analytical_subset_and_cannot_derive_or_crash() -> None:
    from noisevault.errors import CountsError

    whole = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    first, _ = whole.split(0.5, seed=3)

    # Unhashable op and huge fraction never raise TypeError or OverflowError.
    dict_op = _edited_lineage(first, op={})
    assert counts_lineage(dict_op) is None and is_analytical_subset(dict_op)
    huge_half = _edited_lineage(first, fraction=10**309)
    assert split_params(counts_lineage(huge_half)) is None
    huge_sel = _edited_lineage(first.select(["readout"]), split_fraction=10**309)
    assert split_params(counts_lineage(huge_sel)) is None

    # Deleting parent_counts_sha256 or op keeps subset status and stops further selection or split.
    for key in ("parent_counts_sha256", "op"):
        data = first.to_dict()
        del data["execution"]["options"]["lineage"][key]
        damaged = MeasuredCounts.model_validate(data)
        assert counts_lineage(damaged) is None and is_analytical_subset(damaged)
        with pytest.raises(CountsError, match="damaged lineage"):
            damaged.select(["readout"])
        with pytest.raises(CountsError, match="damaged lineage"):
            damaged.split(0.5, seed=1)

    # Malformed root or parent digests, conflicting first-level split root, and JSON null lineage
    # all count as damaged analytical subsets and refuse further selection or splitting.
    null_data = first.to_dict()
    null_data["execution"]["options"]["lineage"] = None
    bad_cases = [
        _edited_lineage(first, root_counts_sha256=whole.sha256[:-1]),
        _edited_lineage(first, root_counts_sha256="x"),
        _edited_lineage(first, root_counts_sha256=""),
        _edited_lineage(first, root_counts_sha256=whole.sha256.upper()),
        _edited_lineage(first, root_counts_sha256="sha256:" + "0" * 64),
        _edited_lineage(first, parent_counts_sha256="sha256:short"),
        MeasuredCounts.model_validate(null_data),
    ]
    for bad in bad_cases:
        assert counts_lineage(bad) is None and is_analytical_subset(bad)
        with pytest.raises(CountsError, match="damaged lineage"):
            bad.select(["readout"])
        with pytest.raises(CountsError, match="damaged lineage"):
            bad.split(0.5, seed=1)
