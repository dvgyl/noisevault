"""Profiles from Amazon Braket standardized device properties saved by the user."""

from __future__ import annotations

import contextlib
import hashlib
import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import deeper_than_the_parser_takes, require

import noisevault as nv
from noisevault.reference import Op, probabilities
from noisevault.sources.braket import from_braket

FIXTURES = Path(__file__).parent / "fixtures" / "braket"
IQM = FIXTURES / "iqm_capabilities_v1.json"
RIGETTI = FIXTURES / "rigetti_standardized_v1.json"
IONQ = FIXTURES / "ionq_capabilities_v3.json"


def test_fixtures_are_valid_braket_documents() -> None:
    require("braket.device_schema")
    from braket.device_schema.ionq.ionq_device_capabilities_v1 import IonqDeviceCapabilities
    from braket.device_schema.iqm.iqm_device_capabilities_v1 import IqmDeviceCapabilities
    from braket.device_schema.standardized_gate_model_qpu_device_properties_v1 import (
        StandardizedGateModelQpuDeviceProperties,
    )

    IqmDeviceCapabilities.parse_raw(IQM.read_text())
    IonqDeviceCapabilities.parse_raw(IONQ.read_text())
    StandardizedGateModelQpuDeviceProperties.parse_raw(RIGETTI.read_text())


def test_iqm_capabilities_keep_braket_qubit_numbers() -> None:
    profile = from_braket(IQM, device="garnet")
    assert (profile.id, profile.device.technology) == ("iqm_garnet", "superconducting")
    assert profile.device.calibrated_at.isoformat() == "2026-09-15T08:30:00+00:00"
    assert profile.device.num_qubits == 5  # ids 1..4 stay 1..4; index 0 has no qubit
    assert profile.table.qubit(0).disabled
    assert [q.label for q in profile.qubits if not q.disabled] == ["1", "2", "3", "4"]
    assert profile.connectivity.edges == ((1, 2), (2, 3), (3, 4))
    first = profile.table.qubit(1)
    assert (first.t1_ns, first.t2_ns) == pytest.approx((41_000, 22_000))
    assert first.readout == pytest.approx((0.038, 0.038))


def test_fidelity_types_map_to_methods_in_preference_order() -> None:
    profile = from_braket(IQM, device="garnet")
    one = {r.qubits[0]: r for r in profile.calibrations if r.gate == "r"}
    assert (one[1].avg_infidelity, one[1].method, one[1].stderr) == (0.0009, "rb", 0.0001)
    assert (one[3].method, one[3].measured) == ("srb", "simultaneous")  # only SRB given
    cz = {r.qubits: r for r in profile.calibrations if r.gate == "cz"}
    assert (cz[(1, 2)].avg_infidelity, cz[(1, 2)].method) == (0.009, "irb")  # IRB over RB
    assert "Braket gives a fidelity" in profile.gates["cz"].assumption


def test_standardized_only_file_uses_directions_and_pair_keys() -> None:
    profile = from_braket(RIGETTI)
    cx = {r.qubits: r.avg_infidelity for r in profile.calibrations if r.gate == "cx"}
    assert cx == {(1, 0): 0.045, (1, 3): 0.038}  # control first, from direction
    assert profile.connectivity.edges == ((0, 1), (1, 3))
    assert profile.table.qubit(2).disabled
    notes = " ".join(profile.provenance.notes)
    assert "PURITY_BENCHMARKING" in notes
    assert "the device lists no one-qubit native gate" in notes


def test_v3_device_level_values() -> None:
    profile = from_braket(IONQ)
    assert (profile.device.technology, profile.device.num_qubits) == ("trapped_ion", 4)
    assert profile.connectivity == "all_to_all"
    one, two = profile.gates["r"], profile.gates["ms"]
    assert (one.avg_infidelity, one.duration_ns) == (0.0004, 120_000)
    assert (two.avg_infidelity, two.duration_ns, two.stderr) == (0.0079, 600_000, 0.0004)
    assert (profile.readout.error, profile.readout.duration_ns) == (0.0058, 200_000)
    assert (profile.idle.t1_us, profile.idle.t2_us) == (1e7, 5e5)
    # the characterization time, not the later service refresh (2026-09-20)
    assert profile.device.calibrated_at.isoformat() == "2026-09-19T12:00:00+00:00"
    assert any("standardized updatedAt" in note for note in profile.provenance.notes)


def _ionq_with_ids(ids: list[int], *, graph: bool = False) -> dict:
    data = json.loads(IONQ.read_text())
    if graph:
        edges = {str(a): [str(b)] for a, b in zip(ids, ids[1:], strict=False)}
        data["paradigm"]["connectivity"] = {"fullyConnected": False, "connectivityGraph": edges}
    else:
        rb = {"name": "RANDOMIZED_BENCHMARKING"}
        entry = {"oneQubitFidelity": [{"fidelityType": rb, "fidelity": 0.9991, "unit": "fraction"}]}
        data["standardized"]["oneQubitProperties"] = {str(i): entry for i in ids}
    return data


@pytest.mark.parametrize(
    ("ids", "graph", "num_qubits", "disabled"),
    [
        ([1, 2, 3, 4], False, 5, [0]),
        ([1, 2, 3, 4], True, 5, [0]),
        ([0, 1, 3], True, 4, [2]),
        ([0, 1, 2, 3], False, 4, []),
    ],
)
def test_v3_indices_with_no_braket_id_are_disabled(
    ids: list[int], graph: bool, num_qubits: int, disabled: list[int]
) -> None:
    profile = from_braket(_ionq_with_ids(ids, graph=graph), device="ids")
    assert profile.device.num_qubits == num_qubits
    assert [q.index for q in profile.qubits if q.disabled] == disabled
    usable = [q for q in range(num_qubits) if not profile.table.qubit(q).disabled]
    assert usable == ids
    notes = [n for n in profile.provenance.notes if "no Braket id" in n]
    assert notes == ([f"qubits {disabled} have no Braket id and are disabled"] if disabled else [])


def test_v3_from_one_never_places_a_circuit_on_index_zero() -> None:
    profile = from_braket(_ionq_with_ids([1, 2, 3, 4], graph=True), device="from_one")
    assert profile.suggest_layout(1) == {0: 1}
    with pytest.raises(nv.LayoutError, match="qubit 0, which ionq_from_one marks disabled"):
        probabilities(profile, [Op("r", (0,), (np.pi / 2, 0.0))], 1, layout=[0])


_DEVICE_WIDE = "v3 values are device-wide, so every qubit and pair gets the same values"


def _ionq_with_fidelities(fidelities: dict[int, tuple[str, float]]) -> dict:
    data = json.loads(IONQ.read_text())
    data["standardized"]["oneQubitProperties"] = {
        str(q): {
            "oneQubitFidelity": [
                {"fidelityType": {"name": kind}, "fidelity": value, "unit": "fraction"}
            ]
        }
        for q, (kind, value) in fidelities.items()
    }
    return data


_PER_QUBIT = {q: ("RANDOMIZED_BENCHMARKING", 0.9991 if q == 0 else 0.9996) for q in range(4)}


def test_v3_per_qubit_input_is_a_valid_braket_document() -> None:
    require("braket.device_schema")
    v3 = pytest.importorskip(
        "braket.device_schema.standardized_gate_model_qpu_device_properties_v3",
        reason="the installed amazon-braket-schemas predates standardized v3",
    )
    v3.StandardizedGateModelQpuDeviceProperties.parse_obj(
        _ionq_with_fidelities(_PER_QUBIT)["standardized"]
    )


def test_v3_per_qubit_fidelity_overrides_the_device_value_and_the_note_says_so() -> None:
    profile = from_braket(_ionq_with_fidelities(_PER_QUBIT), device="per_qubit")
    errors = [profile.table.gate("r", (q,)).avg_infidelity for q in range(4)]
    assert errors == [0.0009, 0.0004, 0.0004, 0.0004]
    notes = [n for n in profile.provenance.notes if n.startswith("v3 values")]
    assert notes == [
        "v3 values are device-wide defaults, except that qubits [0, 1, 2, 3] use their"
        " oneQubitProperties fidelity for the one-qubit native gates (r)"
    ]


@pytest.mark.parametrize(
    "data",
    [
        json.loads(IONQ.read_text()),
        _ionq_with_fidelities({q: ("UNKNOWN_BENCHMARK", 0.9991) for q in range(4)}),
    ],
    ids=["no-per-qubit-entry", "no-known-per-qubit-type"],
)
def test_v3_with_no_per_qubit_value_keeps_the_device_wide_note(data: dict) -> None:
    profile = from_braket(data, device="device_wide")
    errors = {profile.table.gate("r", (q,)).avg_infidelity for q in range(4)}
    assert errors == {0.0004}
    assert [n for n in profile.provenance.notes if n.startswith("v3 values")] == [_DEVICE_WIDE]


def test_v3_without_qubit_ids_numbers_the_qubits_from_zero() -> None:
    profile = from_braket(IONQ)
    assert profile.qubits == ()
    assert profile.suggest_layout(4) == {0: 0, 1: 1, 2: 2, 3: 3}


_EDGELESS = (
    "no qubit pair is connected, because Braket's connectivity graph has no edges and is"
    " not fully connected"
)


def _with_graph(path: Path, graph: dict[str, list[str]]) -> dict:
    data = json.loads(path.read_text())
    data["paradigm"]["connectivity"] = {"fullyConnected": False, "connectivityGraph": graph}
    return data


@pytest.mark.parametrize(
    ("path", "graph"),
    [(IONQ, {}), (IONQ, {"0": [], "1": [], "2": [], "3": []}), (IQM, {})],
)
def test_a_graph_with_no_edges_connects_no_pair(path: Path, graph: dict[str, list[str]]) -> None:
    profile = from_braket(_with_graph(path, graph), device="edgeless")
    assert profile.to_dict()["connectivity"] == {"directed": False, "edges": []}
    assert _EDGELESS in profile.provenance.notes


def test_v3_with_no_edges_refuses_a_two_qubit_gate() -> None:
    profile = from_braket(_with_graph(IONQ, {"0": [], "1": [], "2": [], "3": []}), device="none")
    with pytest.raises(
        nv.MissingCalibrationError, match="the connectivity does not allow ms there"
    ):
        probabilities(profile, [Op("ms", (0, 1), (0.0, 0.0))], 2, layout=[0, 1])


def test_v1_with_no_edges_keeps_the_calibrated_pairs() -> None:
    profile = from_braket(_with_graph(IQM, {}), device="garnet")
    cz = profile.table.gate("cz", (1, 2))
    assert (cz.origin, cz.avg_infidelity) == ("record", 0.009)


@pytest.mark.parametrize(
    ("path", "graph", "count", "usable"),
    [
        (IONQ, {"1": ["2"], "2": [], "3": [], "4": []}, 4, [1, 2, 3, 4]),
        (IQM, {"1": ["2"], "2": ["3"], "3": ["4"], "5": []}, 5, [1, 2, 3, 4, 5]),
    ],
)
def test_graph_keys_with_no_edges_are_qubit_ids(
    path: Path, graph: dict[str, list[str]], count: int, usable: list[int]
) -> None:
    data = _with_graph(path, graph)
    data["paradigm"]["qubitCount"] = count
    profile = from_braket(data, device="keys")
    n = profile.device.num_qubits
    assert [q for q in range(n) if not profile.table.qubit(q).disabled] == usable


def test_with_no_graph_and_no_calibrated_pair_every_pair_is_allowed() -> None:
    data = json.loads(RIGETTI.read_text())
    data["twoQubitProperties"] = {}
    assert from_braket(data, device="rig").connectivity == "all_to_all"


def test_timestamp_without_time_zone_is_read_as_utc() -> None:
    require("braket.device_schema")
    from braket.device_schema.iqm.iqm_device_capabilities_v1 import IqmDeviceCapabilities

    data = json.loads(IQM.read_text())
    data["service"]["updatedAt"] = "2020-06-16T19:28:02.869136"
    saved = IqmDeviceCapabilities.parse_raw(json.dumps(data)).json()  # as AwsDevice saves it
    profile = from_braket(json.loads(saved), device="garnet")
    assert profile.device.calibrated_at.isoformat() == "2020-06-16T19:28:02.869136+00:00"
    assert (
        "the service updatedAt had no time zone, so NoiseVault reads it as UTC"
        in profile.provenance.notes
    )


def test_provenance_hashes_what_was_read() -> None:
    profile = from_braket(IQM)
    prov = profile.provenance
    assert prov.source_hash == "sha256:" + hashlib.sha256(IQM.read_bytes()).hexdigest()
    assert (prov.source_kind, prov.redistributable) == ("user_file", "no")
    as_dict = from_braket(json.loads(IQM.read_text()), device=IQM.stem)
    assert as_dict.fingerprint == profile.fingerprint


@pytest.mark.parametrize(
    ("path", "layout", "ops"),
    [
        (IQM, [1, 2], [Op("r", (0,), (np.pi / 2, 0.0)), Op("cz", (0, 1))]),
        (RIGETTI, [1, 0], [Op("r", (0,), (np.pi / 2, 0.0)), Op("cx", (0, 1))]),
        (IONQ, [0, 1], [Op("r", (0,), (np.pi / 2, 0.0)), Op("ms", (0, 1), (0.0, 0.0))]),
    ],
)
def test_profiles_convert_on_their_natives(path: Path, layout: list[int], ops: list[Op]) -> None:
    profile = from_braket(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert probabilities(
            profile, [*ops, Op("rz", (1,), (0.2,))], 2, layout=layout
        ).sum() == pytest.approx(1)


def test_errors_say_what_to_save(tmp_path: Path) -> None:
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"braketSchemaHeader": {"name": "something.else", "version": "1"}}))
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(other)
    assert info.value.message == "other.json is not Braket standardized gate-model properties"
    assert info.value.hint == "save AwsDevice(arn).properties.json() and pass that file"
    v3_alone = json.loads(IONQ.read_text())["standardized"]
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(v3_alone)
    assert info.value.message == (
        "Braket v3 standardized properties hold device-level values only, so the qubit count"
        " and native gates are missing"
    )
    assert info.value.hint == (
        "pass the whole AwsDevice(arn).properties.json(), not only its standardized part"
    )


_SAVE = "save AwsDevice(arn).properties.json() and pass that file"


def test_values_it_cannot_read_are_named() -> None:
    data = json.loads(RIGETTI.read_text())
    newer = {**data, "braketSchemaHeader": {**data["braketSchemaHeader"], "version": "4"}}
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(newer)
    assert str(info.value) == (
        "the dict passed in: Braket standardized properties version 4 is not supported"
    )
    data["oneQubitProperties"]["0"]["T1"]["unit"] = "min"
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(data)
    assert str(info.value) == (
        "the dict passed in: oneQubitProperties['0'].T1.unit is 'min', not 'ns', 'us', 'ms'"
        f" or 's'; {_SAVE}"
    )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            b'{"oneQubitProperties": {',
            "is not JSON (expecting property name enclosed in double quotes at line 1, column 25)",
        ),
        (
            b'{"braketSchemaHeader": {"name": "braket',
            "is not JSON (unterminated string starting at line 1, column 33)",
        ),
        (b'{\n  "braketSchemaHeader": "\xb5"}', "is not UTF-8 text (byte 0xb5 on line 2)"),
        (b"[]", "is not Braket standardized gate-model properties"),
        (b'{"standardized": [1]}', "is not Braket standardized gate-model properties"),
        (b'{"standardized": {}, "standardized": []}', "has the key standardized twice"),
    ],
    ids=["truncated", "cut-in-a-string", "latin-1", "array", "standardized-array", "key-twice"],
)
def test_a_file_that_is_not_braket_json_names_the_file(
    tmp_path: Path, raw: bytes, message: str
) -> None:
    path = tmp_path / "saved.json"
    path.write_bytes(raw)
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(path)
    assert str(info.value) == f"saved.json {message}; {_SAVE}"


def test_a_file_nested_deeper_than_the_parser_takes_names_the_file(tmp_path: Path) -> None:
    nested = deeper_than_the_parser_takes()
    path = tmp_path / "saved.json"
    path.write_text(nested)
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(path)
    depth = len(nested) // 2
    assert str(info.value) == (
        f"saved.json is not JSON (nested {depth} levels deep at line 1, column {depth}); {_SAVE}"
    )


_DELETE = object()


def _parent(doc: Any, path: tuple[str | int, ...]) -> Any:
    for key in path[:-1]:
        doc = doc[key]
    return doc


@pytest.mark.parametrize(
    ("fixture", "path", "value", "shown"),
    [
        (
            IQM,
            ("standardized", "oneQubitProperties", "1", "T1", "value"),
            _DELETE,
            "standardized.oneQubitProperties['1'].T1 has no 'value'",
        ),
        (
            IQM,
            ("standardized", "oneQubitProperties", "2", "oneQubitFidelity", 1, "fidelityType"),
            _DELETE,
            "standardized.oneQubitProperties['2'].oneQubitFidelity[1] has no 'fidelityType'",
        ),
        (
            RIGETTI,
            ("twoQubitProperties", "0-1", "twoQubitGateFidelity", 0, "gateName"),
            _DELETE,
            "twoQubitProperties['0-1'].twoQubitGateFidelity[0] has no 'gateName'",
        ),
        (
            RIGETTI,
            ("twoQubitProperties", "0-1", "twoQubitGateFidelity", 0, "direction", "target"),
            _DELETE,
            "twoQubitProperties['0-1'].twoQubitGateFidelity[0].direction has no 'target'",
        ),
        (
            IONQ,
            ("standardized", "readoutFidelity", 0, "fidelity"),
            _DELETE,
            "standardized.readoutFidelity[0] has no 'fidelity'",
        ),
        (
            IONQ,
            ("standardized", "twoQubitGateDuration", "value"),
            _DELETE,
            "standardized.twoQubitGateDuration has no 'value'",
        ),
        (
            RIGETTI,
            ("oneQubitProperties", "0", "T1", "unit"),
            _DELETE,
            "oneQubitProperties['0'].T1 has no 'unit'",
        ),
        (
            IONQ,
            ("standardized", "twoQubitGateDuration", "unit"),
            _DELETE,
            "standardized.twoQubitGateDuration has no 'unit'",
        ),
        (
            RIGETTI,
            ("twoQubitProperties", "0-1", "twoQubitGateFidelity", 0, "fidelityType"),
            _DELETE,
            "twoQubitProperties['0-1'].twoQubitGateFidelity[0] has no 'fidelityType'",
        ),
        (
            IQM,
            ("standardized", "oneQubitProperties"),
            [{"T1": {"value": 4.1e-05, "unit": "s"}}],
            "standardized.oneQubitProperties is not a JSON object",
        ),
        (
            RIGETTI,
            ("oneQubitProperties", "0", "oneQubitFidelity"),
            {"fidelityType": {"name": "RANDOMIZED_BENCHMARKING"}, "fidelity": 0.99},
            "oneQubitProperties['0'].oneQubitFidelity is not a JSON array",
        ),
        (IONQ, ("service",), "maintenance", "service is not a JSON object"),
        (IQM, ("paradigm",), False, "paradigm is not a JSON object"),
        (IQM, ("braketSchemaHeader",), "iqm", "braketSchemaHeader is not a JSON object"),
    ],
    ids=[
        "T1-value",
        "fidelity-type",
        "gate-name",
        "direction-target",
        "v3-readout-fidelity",
        "v3-duration-value",
        "T1-unit",
        "v3-duration-unit",
        "two-qubit-fidelity-type",
        "object",
        "array",
        "service",
        "paradigm",
        "header",
    ],
)
def test_a_file_missing_a_value_the_reader_needs_names_where(
    tmp_path: Path, fixture: Path, path: tuple[str | int, ...], value: object, shown: str
) -> None:
    doc = json.loads(fixture.read_text())
    if value is _DELETE:
        del _parent(doc, path)[path[-1]]
    else:
        _parent(doc, path)[path[-1]] = value
    damaged = tmp_path / fixture.name
    damaged.write_text(json.dumps(doc))
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(damaged)
    assert str(info.value) == f"{fixture.name}: {shown}; {_SAVE}"


def _key_paths(node: Any, path: tuple[str | int, ...] = ()) -> Iterator[tuple[str | int, ...]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield (*path, key)
            yield from _key_paths(value, (*path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _key_paths(value, (*path, index))


@pytest.mark.parametrize(
    ("fixture", "path"),
    [
        pytest.param(fixture, path, id=f"{fixture.stem}:{'.'.join(map(str, path))}")
        for fixture in (IQM, RIGETTI, IONQ)
        for path in _key_paths(json.loads(fixture.read_text()))
    ],
)
def test_a_file_missing_any_key_imports_or_raises_source_data_error(
    tmp_path: Path, fixture: Path, path: tuple[str | int, ...]
) -> None:
    doc = json.loads(fixture.read_text())
    del _parent(doc, path)[path[-1]]
    damaged = tmp_path / fixture.name
    damaged.write_text(json.dumps(doc))
    with contextlib.suppress(nv.SourceDataError):
        from_braket(damaged)


def test_v3_fidelity_with_no_type_is_read_as_randomized_benchmarking() -> None:
    data = json.loads(IONQ.read_text())
    del data["standardized"]["singleQubitFidelity"][0]["fidelityType"]
    data["standardized"]["twoQubitGateFidelity"][0]["fidelityType"] = None
    profile = from_braket(data, device="untyped")
    one, two = profile.gates["r"], profile.gates["ms"]
    assert (one.avg_infidelity, one.method) == (0.0004, "rb")
    assert (two.avg_infidelity, two.method) == (0.0079, "rb")


def test_public_api() -> None:
    assert nv.from_braket(IQM).fingerprint == from_braket(IQM).fingerprint
    named = nv.from_braket(json.loads(IQM.read_text()), device="garnet")
    assert named.id == "iqm_garnet"


def _rigetti_with(pair: str, entries: list[dict]) -> dict:
    data = json.loads(RIGETTI.read_text())
    data["twoQubitProperties"][pair]["twoQubitGateFidelity"] = entries
    return data


def test_each_direction_of_a_directed_gate_keeps_its_own_fidelity() -> None:
    irb = {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"}
    data = _rigetti_with(
        "0-1",
        [
            {
                "direction": {"control": 1, "target": 0},
                "gateName": "CNOT",
                "fidelity": 0.955,
                "fidelityType": irb,
            },
            {
                "direction": {"control": 0, "target": 1},
                "gateName": "CNOT",
                "fidelity": 0.98,
                "fidelityType": irb,
            },
        ],
    )
    profile = from_braket(data, device="rig")
    cx = {r.qubits: r.avg_infidelity for r in profile.calibrations if r.gate == "cx"}
    assert cx == {(1, 0): 0.045, (0, 1): 0.02, (1, 3): 0.038}
    assert profile.table.typical(2, (0, 1)).avg_infidelity == 0.02


def test_directionless_fidelity_of_a_directed_gate_covers_both_orders() -> None:
    irb = {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"}
    data = _rigetti_with("1-3", [{"gateName": "CNOT", "fidelity": 0.962, "fidelityType": irb}])
    profile = from_braket(data, device="rig")
    cx = {r.qubits: r.avg_infidelity for r in profile.calibrations if r.gate == "cx"}
    assert cx == {(1, 0): 0.045, (1, 3): 0.038, (3, 1): 0.038}
    assert profile.table.gate("cx", (3, 1)).origin == "record"


def _ionq_natives(natives: list[str]) -> dict:
    data = json.loads(IONQ.read_text())
    data["paradigm"]["nativeGateSet"] = natives
    return data


def test_v3_xx_native_keeps_the_two_qubit_calibration() -> None:
    profile = from_braket(_ionq_natives(["RX", "RZ", "XX"]), device="xx")
    assert sorted(profile.gates) == ["rx", "rxx", "rz"]
    xx = profile.gates["rxx"]
    assert (xx.avg_infidelity, xx.duration_ns, xx.stderr) == (0.0079, 600_000, 0.0004)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ops = [Op("rx", (0,), (np.pi / 2,)), Op("rxx", (0, 1), (np.pi / 2,))]
        assert probabilities(profile, ops, 2, layout=[0, 1]).sum() == pytest.approx(1)


@pytest.mark.parametrize(
    ("native", "gate"),
    [("XX", "rxx"), ("YY", "ryy"), ("ZZ", "rzz"), ("MS", "ms"), ("ECR", "ecr"), ("CNOT", "cx")],
)
def test_two_qubit_natives_get_their_canonical_gate(native: str, gate: str) -> None:
    profile = from_braket(_ionq_natives(["GPI", "GPI2", native]), device="two")
    assert profile.gates[gate].avg_infidelity == 0.0079


@pytest.mark.parametrize(
    ("native", "gate"), [("V", "sx"), ("VI", "sxdg"), ("I", "id"), ("PRX", "r")]
)
def test_one_qubit_natives_get_their_canonical_gate(native: str, gate: str) -> None:
    profile = from_braket(_ionq_natives([native, "MS"]), device="one")
    assert profile.gates[gate].avg_infidelity == 0.0004


def test_natives_with_no_equivalent_are_named_in_a_note() -> None:
    profile = from_braket(_ionq_natives(["GPI", "GPI2", "MS", "XY", "CPhaseShift"]), device="odd")
    assert sorted(profile.gates) == ["ms", "r", "rz"]
    left_out = "NoiseVault left out the native gates that are not a known one- or two-qubit gate:"
    assert f"{left_out} ['cphaseshift', 'xy']" in profile.provenance.notes


def test_a_value_a_profile_cannot_hold_names_the_file_and_the_value(tmp_path: Path) -> None:
    data = json.loads(RIGETTI.read_text())
    [readout] = [
        f
        for f in data["oneQubitProperties"]["3"]["oneQubitFidelity"]
        if f["fidelityType"]["name"] == "READOUT"
    ]
    readout["fidelity"] = 1.5
    path = tmp_path / "rigetti.json"
    path.write_text(json.dumps(data))
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(path)
    assert (info.value.message, info.value.hint) == (
        "rigetti.json: readout.error of qubit 3: Input should be greater than or equal to 0,"
        " got -0.5",
        "correct that value in rigetti.json",
    )


@pytest.mark.parametrize(
    ("file", "device", "hint"),
    [
        ("rigetti.json.bak", None, "rename rigetti.json.bak or pass device= with another name"),
        ("rigetti.json", "rigetti.gz", "pass device= with another name"),
    ],
    ids=["file-name", "device"],
)
def test_a_name_that_is_not_a_profile_id_says_how_to_name_the_device(
    tmp_path: Path, file: str, device: str | None, hint: str
) -> None:
    path = tmp_path / file
    path.write_bytes(RIGETTI.read_bytes())
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(path, device=device)
    id_from = device or path.stem
    assert info.value.message.startswith(f"{file}: device: the profile id {id_from!r}")
    assert info.value.hint == hint


def _set(path: tuple[str | int, ...], value: object) -> Callable[[Any], None]:
    return lambda doc: _parent(doc, path).__setitem__(path[-1], value)


def _rekey(doc: Any) -> None:
    pairs = doc["standardized"]["twoQubitProperties"]
    pairs["1-2-3"] = pairs.pop("1-2")


def _relabel(kind: str, old: str, new: str) -> Callable[[Any], None]:
    return lambda doc: doc["standardized"][kind].__setitem__(
        new, doc["standardized"][kind].pop(old)
    )


_RIGETTI_DIRECTION = ("twoQubitProperties", "0-1", "twoQubitGateFidelity", 0, "direction")


@pytest.mark.parametrize(
    ("fixture", "edit", "shown"),
    [
        (
            IONQ,
            _set(("standardized", "T1", "value"), True),
            "standardized.T1.value is True, not a number",
        ),
        (
            IONQ,
            _set(("standardized", "singleQubitFidelity", 0, "fidelity"), "0.9996"),
            "standardized.singleQubitFidelity[0].fidelity is '0.9996', not a number",
        ),
        (
            IQM,
            _set(("paradigm", "qubitCount"), "4"),
            "paradigm.qubitCount is '4', not an integer",
        ),
        (
            IQM,
            _set(("paradigm", "connectivity", "fullyConnected"), "no"),
            "paradigm.connectivity.fullyConnected is 'no', not true or false",
        ),
        (
            RIGETTI,
            _set((*_RIGETTI_DIRECTION, "control"), 1.5),
            "twoQubitProperties['0-1'].twoQubitGateFidelity[0].direction.control is 1.5, not an"
            " integer",
        ),
        (
            RIGETTI,
            _set((*_RIGETTI_DIRECTION, "control"), 3),
            "twoQubitProperties['0-1'].twoQubitGateFidelity[0].direction goes from qubit 3 to"
            " qubit 0, not between the qubits of '0-1'",
        ),
        (
            IQM,
            _rekey,
            "standardized.twoQubitProperties has the key '1-2-3', not a pair of qubit ids such as"
            " '0-1'",
        ),
        (
            IONQ,
            _set(("standardized", "updatedAt"), "yesterday"),
            "the standardized updatedAt is 'yesterday', not an ISO 8601 time",
        ),
        (
            IQM,
            _set(("service", "updatedAt"), "2026-13-01"),
            "the service updatedAt is '2026-13-01', not an ISO 8601 time",
        ),
        (
            IONQ,
            _set(("standardized", "updatedAt"), False),
            "the standardized updatedAt is False, not an ISO 8601 time",
        ),
        (
            IQM,
            _set(("service", "updatedAt"), ""),
            "the service updatedAt is '', not an ISO 8601 time",
        ),
        (
            IONQ,
            _set(("braketSchemaHeader", "name"), 7),
            "braketSchemaHeader.name is 7, not a string",
        ),
        (
            IQM,
            _set(("standardized", "braketSchemaHeader", "version"), 1),
            "standardized.braketSchemaHeader.version is 1, not a string",
        ),
        (
            IQM,
            _relabel("oneQubitProperties", "1", "\u00b2"),
            "a key of standardized.oneQubitProperties is '\u00b2', not a qubit id such as '0'",
        ),
        (
            IQM,
            _set(("paradigm", "connectivity", "connectivityGraph", "1", 0), "q2"),
            "paradigm.connectivity.connectivityGraph['1'][0] is 'q2', not a qubit id such as '0'",
        ),
        (
            IQM,
            _relabel("twoQubitProperties", "1-2", "1-02"),
            "standardized.twoQubitProperties has the key '1-02', not a pair of qubit ids such as"
            " '0-1'",
        ),
    ],
    ids=[
        "bool-T1",
        "text-fidelity",
        "text-qubit-count",
        "text-flag",
        "direction",
        "pair",
        "key",
        "standardized-time",
        "service-time",
        "false-time",
        "empty-time",
        "number-header-name",
        "number-version",
        "superscript-id",
        "named-id",
        "padded-pair",
    ],
)
def test_a_value_of_the_wrong_kind_names_the_file_the_field_and_the_value(
    tmp_path: Path, fixture: Path, edit: Callable[[Any], None], shown: str
) -> None:
    doc = json.loads(fixture.read_text())
    edit(doc)
    damaged = tmp_path / fixture.name
    damaged.write_text(json.dumps(doc))
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(damaged)
    assert (info.value.message, info.value.hint) == (
        f"{fixture.name}: {shown}",
        f"correct that value in {fixture.name}",
    )


def test_a_dict_with_a_key_that_is_not_a_string_names_the_key() -> None:
    data = json.loads(RIGETTI.read_text())
    data["oneQubitProperties"][5] = data["oneQubitProperties"]["0"]
    with pytest.raises(nv.SourceDataError) as info:
        from_braket(data)
    assert (info.value.message, info.value.hint) == (
        "the dict passed in: a key of oneQubitProperties is 5, not a string",
        "correct that value in the dict passed in",
    )


def _garnet_run() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / "iqm_garnet_run.json").read_text("utf-8"))
    return data


def test_a_time_of_zero_or_less_is_left_out_and_named_in_the_notes() -> None:
    data = _garnet_run()
    one = data["standardized"]["oneQubitProperties"]
    one["1"]["T1"]["value"] = 0.0
    one["2"]["T2"]["value"] = -3.0
    profile = from_braket(data, device="garnet")
    assert profile.table.qubit(1).t1_ns is None
    assert profile.table.qubit(2).t2_ns is None
    assert profile.table.qubit(3).t1_ns is not None
    notes = " ".join(profile.provenance.notes)
    assert "left out T1 = 0 us of qubit 1" in notes
    assert "left out T2 = -3 us of qubit 2" in notes


def test_a_gate_at_full_depolarization_is_disabled_and_its_qubits_are_unusable() -> None:
    data = _garnet_run()
    pair = next(iter(data["standardized"]["twoQubitProperties"]))
    data["standardized"]["twoQubitProperties"][pair]["twoQubitGateFidelity"][0]["fidelity"] = 0.2
    one = data["standardized"]["oneQubitProperties"]
    lone = next(q for q in one if q not in pair.split("-"))
    for entry in one[lone]["oneQubitFidelity"]:
        if entry["fidelityType"]["name"] != "READOUT":
            entry["fidelity"] = 0.4
    profile = from_braket(data, device="garnet")
    a, b = (int(q) for q in pair.split("-"))
    assert profile.table.gate("cz", (a, b)).state == "disabled"
    assert f"cz on [{a}, {b}]" in " ".join(profile.provenance.notes)
    unusable = profile.unusable_qubits()
    assert "calibrated 1-qubit gates" in unusable[int(lone)]


def test_a_qubit_connected_to_no_other_qubit_is_unusable() -> None:
    data = _garnet_run()
    graph = data["paradigm"]["connectivity"]["connectivityGraph"]
    del graph["1"]
    del data["standardized"]["twoQubitProperties"]["1-2"]
    profile = from_braket(data, device="garnet")
    assert profile.unusable_qubits()[1] == "it is connected to no other qubit"
    assert 2 not in profile.unusable_qubits()


def test_a_device_wide_gate_at_full_depolarization_is_disabled_on_every_qubit() -> None:
    data = json.loads(IONQ.read_text("utf-8"))
    data["standardized"]["twoQubitGateFidelity"][0]["fidelity"] = 0.2
    profile = from_braket(data)
    (two,) = profile.table.natives(2)
    assert profile.table.gate(two, (0, 1)).state == "disabled"
    assert f"disabled {two} on every qubit" in " ".join(profile.provenance.notes)


def test_v3_sparse_overrides_on_all_to_all_keep_unnamed_qubits_enabled() -> None:
    data = json.loads((FIXTURES / "aqt_ibex_run.json").read_text("utf-8"))
    data["paradigm"]["qubitCount"] = 12
    one = data["standardized"]["oneQubitProperties"]
    one["0"]["oneQubitFidelity"][0]["fidelity"] = 0.9985
    data["standardized"]["oneQubitProperties"] = {"0": one["0"], "1": one["1"]}
    profile = from_braket(data, device="ibex_sparse")
    assert profile.device.num_qubits == 12
    assert [q for q in range(12) if profile.table.qubit(q).disabled] == []
    assert (profile.table.gate("r", (0,)).origin, profile.table.gate("r", (0,)).avg_infidelity) == (
        "record",
        pytest.approx(0.0015),
    )
    assert (profile.table.gate("r", (1,)).origin, profile.table.gate("r", (1,)).avg_infidelity) == (
        "record",
        pytest.approx(0.0008),
    )
    assert (profile.table.gate("r", (2,)).origin, profile.table.gate("r", (2,)).avg_infidelity) == (
        "default",
        pytest.approx(0.0007),
    )
    assert profile.table.gate("r", (11,)).origin == "default"
    assert not any("no Braket id" in note for note in profile.provenance.notes)


def test_uppercase_time_units_convert_like_lowercase_and_invalid_units_fail() -> None:
    iqm = json.loads(IQM.read_text("utf-8"))
    iqm["standardized"]["oneQubitProperties"]["1"]["T1"]["unit"] = "S"
    iqm["standardized"]["oneQubitProperties"]["1"]["T2"]["unit"] = "S"
    profile_v1 = from_braket(iqm, device="garnet_upper")
    q1 = profile_v1.table.qubit(1)
    assert (q1.t1_ns, q1.t2_ns) == pytest.approx((41_000, 22_000))

    ionq = json.loads(IONQ.read_text("utf-8"))
    ionq["standardized"]["T1"]["unit"] = "S"
    ionq["standardized"]["singleQubitGateDuration"]["unit"] = "S"
    ionq["standardized"]["readoutDuration"] = {"value": 0.2, "unit": "Ms"}
    ionq["standardized"]["activeResetDuration"] = {"value": 150.0, "unit": "US"}
    profile_v3 = from_braket(ionq, device="ionq_upper")
    assert profile_v3.idle.t1_us == pytest.approx(1e7)
    assert profile_v3.gates["r"].duration_ns == pytest.approx(120_000)
    assert profile_v3.readout.duration_ns == pytest.approx(200_000)
    assert profile_v3.gates["reset"].duration_ns == pytest.approx(150_000)

    bad = json.loads(RIGETTI.read_text("utf-8"))
    bad["oneQubitProperties"]["0"]["T1"]["unit"] = "MIN"
    with pytest.raises(nv.SourceDataError, match="T1.unit"):
        from_braket(bad)


def test_simultaneous_interleaved_rb_is_recognized_and_ranked_between_irb_and_rb() -> None:
    data = json.loads(IQM.read_text("utf-8"))
    sirb = {"name": "SIMULTANEOUS_INTERLEAVED_RANDOMIZED_BENCHMARKING"}
    rb = {"name": "RANDOMIZED_BENCHMARKING"}
    irb = {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"}
    pairs = data["standardized"]["twoQubitProperties"]
    pairs["1-2"]["twoQubitGateFidelity"] = [
        {"gateName": "CZ", "fidelity": 0.985, "fidelityType": rb},
        {"gateName": "CZ", "fidelity": 0.992, "fidelityType": sirb},
    ]
    pairs["2-3"]["twoQubitGateFidelity"] = [
        {"gateName": "CZ", "fidelity": 0.989, "fidelityType": sirb},
        {"gateName": "CZ", "fidelity": 0.994, "fidelityType": irb},
    ]
    profile = from_braket(data, device="garnet_sirb")
    cz = {r.qubits: r for r in profile.calibrations if r.gate == "cz"}
    assert (cz[(1, 2)].avg_infidelity, cz[(1, 2)].method, cz[(1, 2)].measured) == (
        0.008,
        "irb",
        "simultaneous",
    )
    assert (cz[(2, 3)].avg_infidelity, cz[(2, 3)].method, cz[(2, 3)].measured) == (
        0.006,
        "irb",
        None,
    )
    assert not any("SIMULTANEOUS_INTERLEAVED" in n for n in profile.provenance.notes)


def test_two_qubit_clifford_benchmark_entries_are_skipped_and_do_not_shadow_cz() -> None:
    data = json.loads(IQM.read_text("utf-8"))
    sirb = {"name": "SIMULTANEOUS_INTERLEAVED_RANDOMIZED_BENCHMARKING"}
    for props in data["standardized"]["twoQubitProperties"].values():
        props["twoQubitGateFidelity"].append(
            {"gateName": "Two_Qubit_Clifford", "fidelity": 0.969214, "fidelityType": sirb}
        )
    profile = from_braket(data, device="garnet_clifford")
    assert "two_qubit_clifford" not in profile.gates
    assert all(r.gate != "two_qubit_clifford" for r in profile.calibrations)
    typical = profile.table.typical(2, (1, 2))
    assert (typical.gate, typical.avg_infidelity) == ("cz", 0.009)
    skipped_notes = [n for n in profile.provenance.notes if "Two_Qubit_Clifford" in n]
    assert len(skipped_notes) == 1


def test_directional_readout_maps_error_probabilities_directly_and_falls_back_when_incomplete() -> (
    None
):
    data = json.loads(IQM.read_text("utf-8"))
    one = data["standardized"]["oneQubitProperties"]
    one["1"]["oneQubitFidelity"] += [
        {"fidelityType": {"name": "READOUT_ERROR_0_TO_1"}, "fidelity": 0.0072},
        {"fidelityType": {"name": "READOUT_ERROR_1_TO_0"}, "fidelity": 0.0309},
    ]
    one["2"]["oneQubitFidelity"].append(
        {"fidelityType": {"name": "READOUT_ERROR_0_TO_1"}, "fidelity": 0.01}
    )
    profile = from_braket(data, device="garnet_dir")
    assert profile.table.qubit(1).readout == pytest.approx((0.0072, 0.0309))
    assert profile.table.qubit(2).readout == pytest.approx((0.049, 0.049))
    notes = " ".join(profile.provenance.notes)
    assert "READOUT_ERROR_0_TO_1 and READOUT_ERROR_1_TO_0" in notes
    assert "1 - the READOUT fidelity" in notes
    assert "no known meaning" not in notes

    v3 = json.loads(IONQ.read_text("utf-8"))
    v3["standardized"]["readoutFidelity"] = [
        {"fidelityType": {"name": "READOUT_ERROR_0_TO_1"}, "fidelity": 0.004},
        {"fidelityType": {"name": "READOUT_ERROR_1_TO_0"}, "fidelity": 0.012},
    ]
    profile_v3 = from_braket(v3, device="ionq_dir")
    assert profile_v3.table.qubit(0).readout == pytest.approx((0.004, 0.012))

    v3_incomplete = json.loads(IONQ.read_text("utf-8"))
    v3_incomplete["standardized"]["readoutFidelity"] = [
        {"fidelityType": {"name": "READOUT_ERROR_0_TO_1"}, "fidelity": 0.004},
    ]
    assert from_braket(v3_incomplete, device="ionq_half").readout is None


def test_rigetti_dead_link_sentinel_disables_cz_before_fidelity_conversion() -> None:
    data = json.loads((FIXTURES / "rigetti_cepheus_run.json").read_text("utf-8"))
    pairs = data["standardized"]["twoQubitProperties"]
    pairs["0-1"]["twoQubitGateFidelity"][0].update(fidelity=0.5, standardError=1.0)
    pairs["1-2"]["twoQubitGateFidelity"][0].update(fidelity=0.5, standardError=0.05)
    profile = from_braket(data, device="cepheus_dead")
    assert profile.table.gate("cz", (0, 1)).state == "disabled"
    assert profile.table.gate("cz", (1, 2)).state == "calibrated"
    assert profile.table.gate("cz", (1, 2)).avg_infidelity == pytest.approx(0.5)
    notes = " ".join(profile.provenance.notes)
    assert "dead-site marker" in notes and "cz on [0, 1]" in notes

    std_only = json.loads(RIGETTI.read_text("utf-8"))
    std_only["twoQubitProperties"]["0-1"]["twoQubitGateFidelity"][0].update(
        fidelity=0.5, standardError=1.0
    )
    std_profile = from_braket(std_only, device="rigetti_std_dead")
    assert std_profile.device.vendor is None
    assert std_profile.table.gate("cx", (1, 0)).state == "disabled"


def test_ionq_braket_1q_fallback_uses_provider_mean_only_when_standardized_is_absent() -> None:
    data = json.loads((FIXTURES / "ionq_forte_run.json").read_text("utf-8"))
    normal = from_braket(data, device="forte_std")
    assert (normal.gates["r"].avg_infidelity, normal.gates["r"].method) == (0.0002, "rb")
    assert not any("provider.fidelity.1Q.mean" in n for n in normal.provenance.notes)

    data["standardized"]["singleQubitFidelity"] = []
    data["provider"]["fidelity"]["1Q"]["mean"] = 0.9995
    fallback = from_braket(data, device="forte_fallback")
    one = fallback.gates["r"]
    assert (one.avg_infidelity, one.method, one.statistic) == (0.0005, "vendor", "mean")
    assert any("provider.fidelity.1Q.mean" in n for n in fallback.provenance.notes)


def test_v3_active_reset_duration_sets_reset_gate_duration() -> None:
    base = json.loads(IONQ.read_text("utf-8"))
    assert "reset" not in from_braket(base, device="no_reset").gates

    base["standardized"]["activeResetDuration"] = {"value": 0.0001, "unit": "s"}
    with_reset = from_braket(base, device="with_reset")
    assert with_reset.gates["reset"].duration_ns == pytest.approx(100_000.0)
    assert "reset" not in with_reset.table.natives(1)


def test_iqm_braket_prefers_provider_t2_echo_and_notes_replaced_t2() -> None:
    data = json.loads(IQM.read_text("utf-8"))
    data["provider"] = {
        "braketSchemaHeader": {
            "name": "braket.device_schema.iqm.iqm_provider_properties",
            "version": "1",
        },
        "properties": {
            "one_qubit": {
                "1": {"T2_echo": 3.5e-5},
                "2": {"T2_echo": 0.0},
            }
        },
    }
    profile = from_braket(data, device="garnet_echo")
    by_index = {q.index: q for q in profile.qubits}
    assert (by_index[1].t2_us, by_index[1].t2_kind) == (pytest.approx(35.0), "echo")
    assert (by_index[2].t2_us, by_index[2].t2_kind) == (pytest.approx(18.0), None)
    assert (by_index[3].t2_us, by_index[3].t2_kind) == (pytest.approx(30.0), None)
    notes = " ".join(profile.provenance.notes)
    assert "T2_echo" in notes and "qubit 1 (22 us)" in notes
