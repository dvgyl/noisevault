from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import SAVED_CLIENT, check_saved_counts, regenerate_counts, with_client

import noisevault as nv
from noisevault import compare as fit
from noisevault.compare import CircuitScore, Comparison, NoEstimate, compare
from noisevault.counts import (
    MeasuredCounts,
    PlannedCircuit,
    _flipped_partition_sha256,
    circuit_counts_hash,
    load_counts,
    plan,
    simulate,
)
from noisevault.errors import CountsError, NoiseVaultError, UnsupportedEffect
from noisevault.metrics import scale_readout
from noisevault.profile import ErrorFactor, Profile
from noisevault.reference import Op
from noisevault.reference import probabilities as reference

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "kingston-simulated.counts.json"
SUITE_EXAMPLE = ROOT / "examples" / "kingston-suite-simulated.counts.json"
SUITE_CIRCUITS = {
    "readout",
    "readout_1",
    "deep_d24_s0",
    "deep_d24_s2",
    "ghz_chain",
    "mirror",
    "single_qubit",
}
KINGSTON = "ibm_kingston@2026-04-15"
TRUE_GATE, TRUE_READOUT = 1.8, 1.3
EXAMPLE_SEED = 1
RUN_AT = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
slow = pytest.mark.skipif(
    os.environ.get("NOISEVAULT_SLOW") != "1", reason="set NOISEVAULT_SLOW=1 to run (3 minutes)"
)


def scaled(profile: Profile, gate: float | None = None, readout: float | None = None) -> Profile:
    factors = {k: {"factor": v} for k, v in (("gates", gate), ("readout", readout)) if v}
    return profile.model_copy(update={"unmodeled_error": factors})


@cache
def example_circuits() -> dict[Path, Sequence[PlannedCircuit]]:
    from noisevault.suite import suite

    kingston = nv.load(KINGSTON)
    return {
        EXAMPLE: plan(kingston),
        SUITE_EXAMPLE: [c for c in suite(kingston) if c.name in SUITE_CIRCUITS],
    }


def example_counts() -> dict[Path, MeasuredCounts]:
    """A new simulation of each counts file in examples/."""
    truth = scaled(nv.load(KINGSTON), TRUE_GATE, TRUE_READOUT)
    return {
        path: simulate(truth, circuits, shots=4000, seed=EXAMPLE_SEED, run_at=RUN_AT)
        for path, circuits in example_circuits().items()
    }


def written(
    profile: Profile, circuits: Sequence[tuple[str, Sequence[Op], dict[str, int]]]
) -> MeasuredCounts:
    return MeasuredCounts.model_validate(
        {
            "nv_counts": "1.0",
            "source": "simulated",
            "profile": {"id": profile.id, "fingerprint": profile.calibration_fingerprint},
            "backend": profile.device.name,
            "run_at": LATER.isoformat(),
            "bit_order": "clbit0_left",
            "execution": {
                "client": "hand-written",
                "transpiled": False,
                "gate_twirling": False,
                "measure_twirling": False,
                "dynamical_decoupling": False,
                "init_qubits": True,
            },
            "circuits": [
                {
                    "name": name,
                    "qubits": list(range(len(next(iter(counts))))),
                    "ops": [[op.name, list(op.qubits), list(op.params)] for op in ops],
                    "shots": sum(counts.values()),
                    "counts": counts,
                }
                for name, ops, counts in circuits
            ],
        }
    )


def rebound(counts: MeasuredCounts, profile: Profile) -> MeasuredCounts:
    binding = {"id": profile.id, "fingerprint": profile.calibration_fingerprint}
    return counts.model_copy(update={"profile": binding})


def moved(counts: MeasuredCounts, circuit: str, source: str, target: str, n: int) -> MeasuredCounts:
    data = counts.to_dict()
    for entry in data["circuits"]:
        if entry["name"] == circuit:
            entry["counts"][source] -= n
            entry["counts"][target] = entry["counts"].get(target, 0) + n
    return MeasuredCounts.model_validate(data)


def covers(result: ErrorFactor | NoEstimate, truth: float) -> bool:
    if not isinstance(result, ErrorFactor):
        return False
    return (result.low or 0) <= truth <= (result.high or math.inf)


def toy() -> Profile:
    return Profile.uniform(
        "toy", technology="superconducting", num_qubits=1, one_qubit_error=0.001, readout_error=0.01
    )


def one_qubit(name: str, gates: dict[str, Any], **sections: Any) -> Profile:
    return Profile.model_validate(
        {
            "noisevault": "1.0",
            "device": {"name": name, "technology": "superconducting", "num_qubits": 1},
            "connectivity": "all_to_all",
            "gates": gates,
            **sections,
        }
    )


XX = (Op("x", (0,)), Op("x", (0,)))


def test_the_example_counts_give_back_the_factors_they_were_simulated_with() -> None:
    result = compare(nv.load(KINGSTON), load_counts(EXAMPLE))
    assert covers(result.gates, TRUE_GATE), result.gates
    assert covers(result.readout, TRUE_READOUT), result.readout
    assert result.gates.high / result.gates.low < 1.8


def test_a_new_simulation_gives_the_frozen_example_counts() -> None:
    for path, made in example_counts().items():
        check_saved_counts(made, path)


@pytest.mark.parametrize(
    ("field", "edit"),
    [
        ("source", lambda data: data.update(source="hardware")),
        ("profile", lambda data: data["profile"].update(fingerprint="0" * 64)),
        ("backend", lambda data: data.update(backend="ibm_fez")),
        ("run_at", lambda data: data.update(run_at="2026-04-16T09:31:00Z")),
        ("execution", lambda data: data["execution"]["options"].update(seed=2)),
        ("circuits", lambda data: data["circuits"][0].update(counts={"0000": 4000})),
        ("circuits", lambda data: data["circuits"][0].update(shots=1, counts={"0000": 1})),
        ("circuits", lambda data: data["circuits"][0].update(ops=[])),
        ("circuits", lambda data: data["circuits"].pop()),
    ],
)
def test_a_change_of_any_field_but_the_client_fails_the_frozen_check(
    field: str, edit: Callable[[dict[str, Any]], object]
) -> None:
    made = with_client(load_counts(EXAMPLE), f"noisevault {nv.__version__} simulate")
    check_saved_counts(made, EXAMPLE)
    data = made.to_dict()
    edit(data)
    with pytest.raises(AssertionError, match=f"changes {field} of {EXAMPLE.name}"):
        check_saved_counts(MeasuredCounts.model_validate(data), EXAMPLE)


def test_regeneration_keeps_a_frozen_file_until_its_counts_change(tmp_path: Path) -> None:
    saved = load_counts(EXAMPLE)
    path = saved.save(tmp_path / EXAMPLE.name)
    newer = with_client(saved, "noisevault 99.0.0 simulate")
    assert regenerate_counts(newer, path) == f"kept {path.name}"
    with pytest.raises(SystemExit, match='set SAVED_CLIENT .* "noisevault 99.0.0 simulate"'):
        regenerate_counts(moved(newer, "readout", "0000", "0001", 1), path)
    assert path.read_bytes() == EXAMPLE.read_bytes()

    changed = moved(saved, "readout", "0000", "0001", 1)
    assert changed.execution.client == SAVED_CLIENT
    assert regenerate_counts(changed, path) == f"wrote {path.name}"
    assert load_counts(path) == changed


@slow
def test_each_interval_covers_its_truth_on_the_plan() -> None:
    kingston = nv.load(KINGSTON)
    truth, circuits = scaled(kingston, TRUE_GATE, TRUE_READOUT), plan(kingston)
    hits = {"gate": 0, "readout": 0}
    for seed in range(1000, 1100):
        result = compare(kingston, simulate(truth, circuits, shots=4000, seed=seed, run_at=RUN_AT))
        hits["gate"] += covers(result.gates, TRUE_GATE)
        hits["readout"] += covers(result.readout, TRUE_READOUT)
    assert 88 <= hits["gate"] <= 100 and 88 <= hits["readout"] <= 100, hits


def sparse_counts(errors: int) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit("sparse", {"x": {"avg_infidelity": 0.0}}, readout={"error": 0.00055})
    circuits = {c.name: c.ops for c in plan(profile)}
    assert list(circuits) == ["single_qubit", "readout"]
    half = errors // 2
    return profile, written(
        profile,
        [
            ("single_qubit", circuits["single_qubit"], {"0": 2000 - half, "1": half}),
            ("readout", circuits["readout"], {"0": 2000 - errors + half, "1": errors - half}),
        ],
    )


def test_sparse_counts_with_no_error_keep_an_upper_end_the_chi_square_cutoff_misses() -> None:
    result = compare(*sparse_counts(0))
    assert isinstance(result.readout, ErrorFactor) and result.readout.bound == "lower"
    assert result.readout.high > 1.3


def test_sparse_counts_cover_the_true_factor_over_every_error_count() -> None:
    p = scale_readout((0.00055, 0.00055), 1.0)[0]
    coverage = 0.0
    for errors in range(80):
        weight = math.comb(4000, errors) * p**errors * (1 - p) ** (4000 - errors)
        coverage += weight * covers(compare(*sparse_counts(errors)).readout, 1.0)
    assert coverage >= 0.95


def dense(errors: int) -> tuple[Profile, MeasuredCounts]:
    profile = Profile.uniform(
        "dense", technology="superconducting", num_qubits=1, one_qubit_error=0.0, readout_error=0.1
    )
    shots = 1_000_000
    return profile, written(profile, [("readout", (), {"0": shots - errors, "1": errors})])


def test_dense_counts_refine_the_maximum_between_grid_points() -> None:
    result = compare(*dense(100698))
    assert isinstance(result.readout, ErrorFactor)
    assert abs(result.readout.factor - 1.007832) < 1e-4
    assert result.readout.low < result.readout.factor < result.readout.high
    assert result.readout.describe() == "x1.008 (95% interval 1.001 to 1.015)"
    assert result.dof == 0 and result.dispersion == 1


def test_dense_counts_cover_the_true_factor_without_wide_intervals() -> None:
    rng = np.random.default_rng(2024)
    hits = sum(
        covers(compare(*dense(int(rng.binomial(1_000_000, 0.1)))).readout, 1.0) for _ in range(200)
    )
    assert 180 <= hits <= 199


LONG_GATE = 1.13


def long_circuit(seed: int, shots: int = 1_000_000) -> tuple[Profile, MeasuredCounts]:
    profile = Profile.uniform(
        "long", technology="superconducting", num_qubits=1, one_qubit_error=0.001
    )
    circuit = PlannedCircuit(name="x1000", qubits=(0,), ops=(Op("x", (0,)),) * 1000)
    truth = scaled(profile, LONG_GATE)
    return profile, simulate(truth, [circuit], shots=shots, seed=seed, run_at=LATER)


def test_a_long_circuit_gets_nodes_until_its_interval_covers_the_truth() -> None:
    result = compare(*long_circuit(0))
    assert covers(result.gates, LONG_GATE), result.gates


@slow
def test_each_interval_covers_its_truth_on_a_long_circuit() -> None:
    hits = sum(covers(compare(*long_circuit(seed)).gates, LONG_GATE) for seed in range(100))
    assert hits >= 93, hits


def test_nodes_that_one_comparison_adds_leave_the_next_unchanged() -> None:
    first = compare(*long_circuit(0)).to_dict()
    compare(*long_circuit(1, shots=10_000_000))
    assert compare(*long_circuit(0)).to_dict() == first


def two_peaks(
    seed: int,
    shots: int = 1_000_000,
    last: tuple[float, float] = (7 * math.pi / 4, 0.0),
    truth: float = 1.0,
) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit("peaks", {"r": {"pauli": [0.04875, 0.00375, 0.00125]}})
    angles = [(math.pi / 2, math.pi / 2), (math.pi / 4, math.pi / 2)]
    angles += [(3 * math.pi / 4, math.pi / 2), last]
    circuit = PlannedCircuit(name="r4", qubits=(0,), ops=tuple(Op("r", (0,), a) for a in angles))
    simulated = scaled(profile, truth) if truth != 1 else profile
    return profile, simulate(simulated, [circuit], shots=shots, seed=seed, run_at=LATER)


EQUAL_ENDS = (3.1401960091961363, math.pi / 4)


def test_an_interval_spans_every_range_the_test_accepts() -> None:
    result = compare(*two_peaks(0))
    assert covers(result.gates, 1.0) and result.gates.high > 8, result.gates


def test_of_two_equal_peaks_the_estimate_is_the_one_nearest_factor_1() -> None:
    result = compare(*two_peaks(5))
    assert isinstance(result.gates, ErrorFactor) and result.gates.high > 8
    assert 0.9 < result.gates.factor < 1.1, result.gates


@pytest.mark.parametrize("shots", [1_000_000, 20_000_000])
def test_intervals_with_two_peaks_cover_the_true_factor(shots: int) -> None:
    hits = sum(covers(compare(*two_peaks(seed, shots)).gates, 1.0) for seed in range(100))
    assert hits >= 93, hits


def test_an_interval_holds_a_peak_narrower_than_the_grid() -> None:
    result = compare(*two_peaks(10, 20_000_000))
    assert covers(result.gates, 8.470897) and covers(result.gates, 1.0), result.gates


OTHER_PEAK = (
    (0.6752639144059001, 2.4641956201773256),
    (5.506796082841274, 5.765717338121322),
    (1.4669746608300045, 0.4946132930675121),
    (2.282016992462106, 0),
)


def drawn_maxima(
    monkeypatch: pytest.MonkeyPatch, held: bool = False
) -> list[tuple[Any, np.ndarray, np.ndarray]]:
    found = []
    draw_max = fit._Fit.draw_max

    def recorded(self: Any, draws: np.ndarray, windows: Any = ()) -> Any:
        best = draw_max(self, draws, windows)
        if bool(windows) == held:
            found.append((self, draws, best.top))
        return best

    monkeypatch.setattr(fit._Fit, "draw_max", recorded)
    return found


def test_each_drawn_maximum_starts_at_every_peak_the_fit_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch)
    profile, counts = two_peaks(0)
    other = tuple(Op("r", (0,), angles) for angles in OTHER_PEAK)
    r4 = ("r4", counts.circuits[0].ops, {"0": 487757, "1": 512243})
    result = compare(profile, written(profile, [r4, ("other", other, {"0": 516284, "1": 483716})]))
    ((fitted, draws, top),) = found
    above = fitted.surface.loglik(draws).max(axis=(0, 1)) - top
    assert above.max() <= 2 * fit.ASCENT_TOL, (int(above.argmax()), above.max())
    assert result.p_value is not None and result.p_value < 0.01, result.p_value


NARROW_PEAK = (
    (2.8772287700302974, 5.607170066284057),
    (1.4900865844996414, 1.999679683809982),
    (1.8728307606540497, 3.3559370891061864),
    (5.555862988709424, 1.1107825236451372),
)


def test_each_drawn_maximum_climbs_a_kept_peak_narrower_than_the_grid_around_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch)
    profile = one_qubit("probe", {"r": {"pauli": [0, 0, 0.28236591812141487]}})
    narrow = tuple(Op("r", (0,), angles) for angles in NARROW_PEAK)
    eight = (Op("r", (0,), (math.pi / 2, 0)),) * 8
    counts = written(
        profile,
        [("c0", narrow, {"0": 50791, "1": 49209}), ("c1", eight, {"0": 49970, "1": 50030})],
    )
    compare(profile, counts)
    ((fitted, draws, top),) = found
    above = fitted.surface.loglik(draws).max(axis=(0, 1)) - top
    assert above.max() <= fit.TIE, (int(above.argmax()), above.max())


def test_no_drawn_maximum_is_below_the_likelihood_at_a_kept_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch)
    compare(*floor_counts(3999, 1))
    ((fitted, draws, top),) = found
    for peak in fit._retained(fitted.peaks, fitted.cutoff):
        at_peak = fitted.surface.loglik_at([peak.gate], [peak.readout], draws)[0]
        assert (at_peak <= top).all(), (peak, float((at_peak - top).max()))


def assert_each_held_maximum_reaches_the_grid(
    found: list[tuple[Any, np.ndarray, np.ndarray]],
) -> None:
    assert found
    for fitted, draws, top in found:
        above = fitted.surface.loglik(draws).max(axis=(0, 1)) - top
        assert above.max() <= fit.TIE, (int(above.argmax()), above.max())


END_HIGHER = (
    (1.5388235517986604, 0.6200689061258465),
    (1.4908331026741775, 2.251421135121015),
    (1.6451867538740885, 2.250085372747919),
    (1.4696510705733379, 1.0525008338374768),
    (-3.102152313951698, -2.335052332028416),
)


def test_a_drawn_maximum_climbs_from_its_grid_when_an_end_of_the_range_is_higher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch, held=True)
    pauli = [0.0009939335043485835, 0.002291845372172767, 0.028796997812182916]
    profile = one_qubit("ends", {"r": {"pauli": pauli}})
    ops = tuple(Op("r", (0,), angles) for angles in END_HIGHER)
    compare(profile, written(profile, [("c0", ops, {"0": 95913, "1": 4087})]))
    assert_each_held_maximum_reaches_the_grid(found)


def zero_error_loops(seed: int) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit("zloop2", {"r": {"pauli": [0, 0, 0.1]}})
    steps = [(0.01, [1] * 10 + [-1] * 10), (0.015, [1] * 5 + [-1] * 5)]
    circuits = [
        PlannedCircuit(
            name=f"r{len(signs)}",
            qubits=(0,),
            ops=tuple(Op("r", (0,), (angle * sign, math.pi / 2)) for sign in signs),
        )
        for angle, signs in steps
    ]
    run_at = datetime(2026, 10, 1, tzinfo=UTC)
    return profile, simulate(profile, circuits, shots=10_000, seed=seed, run_at=run_at)


def test_an_interval_holds_a_peak_that_only_the_calibrated_test_accepts() -> None:
    profile, counts = zero_error_loops(389)
    assert {c.name: dict(c.counts) for c in counts.circuits} == {
        "r20": {"0": 9990, "1": 10},
        "r10": {"0": 9990, "1": 10},
    }
    result = compare(profile, counts)
    assert covers(result.gates, 0.404558) and covers(result.gates, 1.0), result.gates


def relaxed() -> Profile:
    return Profile.uniform(
        "relaxed",
        technology="superconducting",
        num_qubits=1,
        one_qubit_error=0.0014,
        readout_error=0.025,
        t1_us=80,
        t2_us=150,
        one_qubit_ns=40,
    )


def test_a_flat_likelihood_below_the_relaxation_floor_stays_outside_the_interval() -> None:
    profile = relaxed()
    counts = simulate(
        scaled(profile, 14, 1.5), plan(profile), shots=1_000_000, seed=2, run_at=LATER
    )
    result = compare(profile, counts)
    assert isinstance(result.gates, ErrorFactor) and result.gates.bound is None, result.gates
    assert 13.8 < result.gates.low < 14 < result.gates.high < 14.2, result.gates


def test_a_drawn_maximum_does_not_stop_on_the_flat_likelihood_below_the_relaxation_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch, held=True)
    profile = relaxed()
    counts = simulate(scaled(profile, 3, 1), plan(profile), shots=4000, seed=1, run_at=LATER)
    compare(profile, counts)
    assert_each_held_maximum_reaches_the_grid(found)


BELOW_THE_FLOORS = math.log(0.1)


def two_floors(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, np.ndarray, np.ndarray]:
    profile = Profile.uniform(
        "floors",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.0010854862521506102,
        two_qubit_error=0.01786004603558759,
        readout_error=0.029542449455023528,
        t1_us=77.11015151161024,
        t2_us=154.22030302322048,
        one_qubit_ns=40.0,
        two_qubit_ns=300.0,
    )
    truth = scaled(profile, 9.355373806925966, 1.323293984127582)
    counts = simulate(truth, plan(profile), shots=4000, seed=877647690, run_at=LATER)
    floors = np.log(fit._floor_factors(profile, counts.circuits))
    assert len(floors) == 2 and BELOW_THE_FLOORS < floors.min(), floors
    found = drawn_maxima(monkeypatch)
    compare(profile, counts)
    ((fitted, _, _),) = found
    held = drawn_maxima(monkeypatch, held=True)
    fitted.accepts("gate", BELOW_THE_FLOORS)
    ((_, draws, top),) = held
    return fitted, draws, top


def test_a_drawn_maximum_climbs_past_a_dip_at_a_second_relaxation_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted, draws, top = two_floors(monkeypatch)
    assert_each_held_maximum_reaches_the_grid([(fitted, draws, top)])


def test_a_search_for_the_best_gate_factor_is_not_below_one_climb_over_the_whole_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted, draws, _ = two_floors(monkeypatch)
    readout, gates = np.random.default_rng(2).uniform(fit._LO, fit._HI, (2, draws.shape[1]))
    span = fit._spacing(fitted.windows()[0].gate)
    lowest = fitted.pieces[0][0]

    def f(x: np.ndarray, which: np.ndarray, _: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fitted.surface.loglik_each(x, readout[which], draws[:, which]), x

    start = np.clip(gates, lowest, fit._HI)
    top, _ = f(start, np.arange(len(start)), start)
    _, whole, _ = fit._climb(f, start, top, start, span, lowest, fit._HI)
    best, _ = fitted._free_max("readout", readout, draws, gates, span)
    assert (best >= whole - 1e-9).all(), float((whole - best).max())


OUTSIDE_THE_WINDOWS = (
    (-1.5089295577086173, 1.5430845964228301),
    (0.4571615349216772, 2.4815694559131183),
    (1.2567214137920466, 1.8300462113745555),
    (0.14759337990252686, 2.6524716840987277),
    (2.881123362250198, 0.6309881845440236),
    (-1.9649966714728615, -1.7911162174376014),
)


def test_a_drawn_maximum_outside_every_window_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    found = drawn_maxima(monkeypatch, held=True)
    pauli = [0.007148428050196102, 0.011771866353600793, 0.05507875016297703]
    profile = one_qubit("outside", {"r": {"pauli": pauli}})
    one = (Op("r", (0,), (1.56557853051866, 0.8152115973567066)),)
    six = tuple(Op("r", (0,), angles) for angles in OUTSIDE_THE_WINDOWS)
    counts = written(
        profile, [("c0", one, {"0": 50021, "1": 49979}), ("c1", six, {"0": 48278, "1": 51722})]
    )
    compare(profile, counts)
    assert_each_held_maximum_reaches_the_grid(found)


def test_a_drawn_maximum_climbs_from_a_grid_point_at_the_end_of_the_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = drawn_maxima(monkeypatch, held=True)
    profile = Profile.uniform(
        "u2",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.0012171509148863648,
        two_qubit_error=0.014014778079902932,
        readout_error=0.0070824785095691175,
    )
    truth = scaled(profile, 5.0839364920584655, 0.4400056532854046)
    counts = simulate(truth, plan(profile), shots=50, seed=79320368, run_at=LATER)
    compare(profile, counts)
    assert_each_held_maximum_reaches_the_grid(found)


def test_a_gate_response_equal_at_both_ends_of_the_range_still_moves() -> None:
    profile, counts = two_peaks(0, last=EQUAL_ENDS, truth=5.0)
    assert dict(counts.circuits[0].counts) == {"0": 529106, "1": 470894}
    result = compare(profile, counts)
    assert covers(result.gates, 5.0), result.gates
    assert result.p_value is None and result.deviance < 1e-3


def test_intervals_cover_a_gate_response_equal_at_both_ends() -> None:
    hits = sum(
        covers(compare(*two_peaks(seed, last=EQUAL_ENDS, truth=5.0)).gates, 5.0)
        for seed in range(100)
    )
    assert hits >= 93, hits


def dense_pair() -> Profile:
    return one_qubit(
        "dense-pair", {"x": {"avg_infidelity": 0.0}}, readout={"p1_given_0": 0.3, "p0_given_1": 0}
    )


def test_the_maximum_follows_the_shots_to_the_exact_factor() -> None:
    profile = dense_pair()
    counts = {"0": 3490151819, "1": 1509848181}
    result = compare(
        profile, written(profile, [("readout1", (), counts), ("readout2", (), counts)])
    )
    assert abs(result.readout.factor - 1.0079) < 1e-5, result.readout
    assert result.deviance < 0.01 and result.dof == 1 and result.p_value >= 0.01
    assert "within shot noise on every circuit" in str(result)


def test_p_values_on_dense_counts_spread_over_the_whole_range() -> None:
    profile, rng, shots = dense_pair(), np.random.default_rng(7), 5_000_000_000
    p_values = []
    for _ in range(40):
        ones = [int(n) for n in rng.binomial(shots, 0.3, size=2)]
        circuits = [(f"readout{i}", (), {"0": shots - n, "1": n}) for i, n in enumerate(ones)]
        p_values.append(compare(profile, written(profile, circuits)).p_value)
    low, high = np.percentile(p_values, [25, 75])
    assert high - low > 0.3, (low, high)


MOST_SHOTS = 10_000_000_000


def test_the_search_follows_a_ridge_to_a_maximum_far_from_the_grid_peak() -> None:
    profile = one_qubit(
        "ridge", {"x": {"avg_infidelity": 0.01}}, readout={"p1_given_0": 0.3, "p0_given_1": 0}
    )
    empty = {"0": 669337, "1": 3330663}
    circuits = [("xx", XX, {"0": 654400, "1": 3345600}), ("e1", (), empty), ("e2", (), empty)]
    result = compare(profile, written(profile, circuits))
    assert result.deviance < 1e-3, result.deviance
    assert result.gates.factor == pytest.approx(1.13002, rel=1e-3), result.gates
    assert "within shot noise on every circuit" in str(result)


def orthogonal() -> Profile:
    return Profile.model_validate(
        {
            "noisevault": "1.0",
            "device": {"name": "orthogonal", "technology": "superconducting", "num_qubits": 2},
            "connectivity": "all_to_all",
            "gates": {"x": {"avg_infidelity": 0.01}},
            "qubits": [{"index": 1, "readout": {"p1_given_0": 0.3, "p0_given_1": 0}}],
        }
    )


def orthogonal_counts(
    circuits: Sequence[tuple[str, Sequence[Op], dict[str, int]]],
) -> MeasuredCounts:
    data = written(orthogonal(), circuits).to_dict()
    for entry in data["circuits"][1:]:
        entry["qubits"] = [1]
    return MeasuredCounts.model_validate(data)


def test_a_held_factor_gets_the_other_factor_refitted_to_the_likelihood_tolerance() -> None:
    profile = orthogonal()
    xx = ("xx", XX, {"0": 9_776_842_646, "1": 223_157_354})
    empty = {"0": 1_673_342_748, "1": 8_326_657_252}
    counts = orthogonal_counts([xx, ("empty1", (), empty), ("empty2", (), empty)])
    gates = compare(profile, counts).gates
    alone = compare(profile, written(profile, [xx])).gates
    half = math.log(alone.high / alone.low) / 2
    for end, expected in ((gates.low, alone.low), (gates.high, alone.high)):
        assert abs(math.log(end / expected)) < 0.05 * half, (gates, alone)


def test_an_interval_narrower_than_any_fixed_step_keeps_its_width() -> None:
    zeros = round(MOST_SHOTS * 0.7**3)
    counts = {"0": zeros, "1": MOST_SHOTS - zeros}
    profile = dense_pair()
    circuits = [(f"readout{i}", (), counts) for i in range(1000)]
    result = compare(profile, written(profile, circuits)).readout
    frequency = zeros / MOST_SHOTS

    def lr(factor: float) -> float:
        zero = 0.7**factor
        terms = zeros * math.log(frequency / zero) + (MOST_SHOTS - zeros) * math.log(
            (1 - frequency) / (1 - zero)
        )
        return 2 * 1000 * terms

    assert 3.6 < lr(result.low) < 5 and 3.6 < lr(result.high) < 5, result


def test_nodes_follow_the_shots_below_any_fixed_gap() -> None:
    profile, ops = one_qubit("gap", {"x": {"avg_infidelity": 0.2}}), (Op("x", (0,)),) * 3

    def probabilities(factor: float) -> np.ndarray:
        return reference(scaled(profile, factor), ops, 1, unknown_gates="error")

    ones = round(MOST_SHOTS * probabilities(1.73663)[1])
    observed = np.array([MOST_SHOTS - ones, ones])
    circuits = [(f"x{i}", ops, {"0": MOST_SHOTS - ones, "1": ones}) for i in range(50)]
    result = compare(profile, written(profile, circuits)).gates

    def lr(factor: float) -> float:
        return 100 * float(
            np.sum(observed * np.log(observed / (MOST_SHOTS * probabilities(factor))))
        )

    assert 3.6 < lr(result.low) < 5 and 3.6 < lr(result.high) < 5, result
    assert lr(result.factor) < 0.04, result


def test_a_flat_gate_axis_does_not_stop_the_readout_search() -> None:
    zeros = 6_980_294_000
    xx = ("xx", XX, {"0": 3911, "1": 89})
    counts = orthogonal_counts([xx, ("empty", (), {"0": zeros, "1": MOST_SHOTS - zeros})])
    result = compare(orthogonal(), counts)
    exact = math.log(zeros / MOST_SHOTS) / math.log(0.7)
    assert result.readout.factor == pytest.approx(exact, rel=1e-6), result.readout
    assert result.deviance < 0.01, result.deviance


def narrow_ridge(shots: int) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit("narrow", {"x": {"avg_infidelity": 0.01}}, readout={"error": 0.01})
    ones = round(shots * reference(profile, XX, 1, unknown_gates="error")[1])
    xx = ("xx", XX, {"0": shots - ones, "1": ones})
    return profile, written(profile, [xx, ("readout", (), {"0": 3960, "1": 40})])


def test_every_drawn_maximum_is_the_likelihood_at_its_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = []
    draw_max = fit._Fit.draw_max

    def recorded(self: Any, draws: np.ndarray, windows: Any = ()) -> Any:
        best = draw_max(self, draws, windows)
        found.append((self.surface, draws, best))
        return best

    monkeypatch.setattr(fit._Fit, "draw_max", recorded)
    compare(*narrow_ridge(100_000))
    for surface, draws, (top, gate, readout) in found:
        reached = [
            surface.loglik_at([g], [r], draws[:, k])[0]
            for k, (g, r) in enumerate(zip(gate, readout, strict=True))
        ]
        np.testing.assert_allclose(top, reached, rtol=1e-12)


def test_a_ridge_narrower_than_the_grid_keeps_the_readout_interval_of_its_readout_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = []
    draw_max = fit._Fit.draw_max

    def recorded(self: Any, draws: np.ndarray, windows: Any = ()) -> Any:
        best = draw_max(self, draws, windows)
        if not windows:
            found.append(fit._saturated(draws, self.surface.slices) - best[0])
        return best

    monkeypatch.setattr(fit._Fit, "draw_max", recorded)
    profile, counts = narrow_ridge(10_000_000)
    joint = compare(profile, counts).readout
    (gap,) = found
    assert -1e-6 <= gap.min() and gap.max() <= 2 * fit.ASCENT_TOL, (gap.min(), gap.max())
    alone = compare(profile, written(profile, [("readout", (), {"0": 3960, "1": 40})])).readout
    half = math.log(alone.high / alone.low) / 2
    for end, expected in ((joint.low, alone.low), (joint.high, alone.high)):
        assert abs(math.log(end / expected)) < 0.1 * half, (joint, alone)


def test_unequal_shots_leave_both_factors_to_their_intervals() -> None:
    profile, counts = narrow_ridge(MOST_SHOTS)
    circuits = counts.circuits
    observed = np.concatenate([c.vector() for c in circuits]).astype(float)
    center = fit._exact(profile, circuits, 1.0, 1.0)
    shots = np.array([MOST_SHOTS, 4000.0])
    info = fit._fisher(profile, circuits, shots, center, 1.0, 1.0)
    eigen = np.linalg.eigvalsh(info)
    assert eigen[0] < 1e-6 * eigen[1]
    surface = fit._Surface.cached(profile, circuits)
    assert fit._identify(surface, observed, info) == {"gate": None, "readout": None}
    assert fit._rank(info) == 2


SPARSE_SHOTS, SPARSE_ERROR = 4000, 0.00075


def one_binomial(ones: int) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit(
        "sparse-binomial", {"x": {"avg_infidelity": 0.0}}, readout={"error": SPARSE_ERROR}
    )
    return profile, written(profile, [("readout", (), {"0": SPARSE_SHOTS - ones, "1": ones})])


def misread(factor: float) -> float:
    return scale_readout((SPARSE_ERROR, SPARSE_ERROR), factor)[0]


def binomial(ones: int, p: float) -> float:
    return math.comb(SPARSE_SHOTS, ones) * p**ones * (1 - p) ** (SPARSE_SHOTS - ones)


@pytest.mark.parametrize("truth", [0.5, 1.0, 2.0, 5.0])
def test_one_sparse_binomial_covers_the_true_factor_over_every_error_count(truth: float) -> None:
    weights = {ones: binomial(ones, misread(truth)) for ones in range(60)}
    coverage = sum(
        weight * covers(compare(*one_binomial(ones)).readout, truth)
        for ones, weight in weights.items()
        if weight > 1e-12
    )
    assert coverage >= 0.95, coverage


def test_a_sparse_interval_reaches_every_factor_the_exact_binomial_test_accepts() -> None:
    def lr(ones: int, factor: float) -> float:
        def loglik(p: float) -> float:
            return ones * math.log(p) + (SPARSE_SHOTS - ones) * math.log1p(-p)

        lowest, highest = (misread(f) for f in fit.FACTOR_RANGE)
        return 2 * (
            loglik(min(max(ones / SPARSE_SHOTS, lowest), highest)) - loglik(misread(factor))
        )

    def tail(factor: float) -> float:
        observed = lr(8, factor)
        return sum(
            binomial(k, misread(factor)) for k in range(60) if lr(k, factor) >= observed - 1e-9
        )

    result = compare(*one_binomial(8)).readout
    accepted = [f for f in np.geomspace(0.5, 8, 81) if tail(f) > 1 - fit.LEVEL]
    slack = fit.END_TOL * math.log(result.high / result.low) / 2
    assert math.log(result.low / min(accepted)) <= slack, (result, min(accepted))
    assert math.log(max(accepted) / result.high) <= slack, (result, max(accepted))


def test_two_runs_of_one_plan_build_the_surface_once(monkeypatch: pytest.MonkeyPatch) -> None:
    built = []
    build = fit._Surface.build.__func__

    def counting(cls: type, base: Profile, circuits: Sequence[PlannedCircuit]) -> Any:
        built.append(circuits)
        return build(cls, base, circuits)

    monkeypatch.setattr(fit._Surface, "build", classmethod(counting))
    monkeypatch.setattr(fit._Surface, "_built", type(fit._Surface._built)())
    profile = toy()
    circuits = [PlannedCircuit(name="xx", qubits=(0,), ops=XX)]
    for seed in (1, 2):
        compare(profile, simulate(profile, circuits, shots=4000, seed=seed, run_at=LATER))
    assert len(built) == 1


def test_the_surface_is_the_reference_at_every_node_and_a_distribution_between() -> None:
    kingston = nv.load(KINGSTON)
    circuits = plan(kingston)
    surface = fit._Surface.cached(kingston, circuits)
    readouts = cycle((surface.readout[0], 0.0, surface.readout[-1]))
    for node, readout in zip(surface.gate_nodes, readouts, strict=False):
        truth = scaled(kingston, math.exp(node), math.exp(readout))
        expected = np.concatenate(
            [
                reference(truth, c.ops, len(c.qubits), layout=c.qubits, unknown_gates="error")
                for c in circuits
            ]
        )
        assert np.abs(surface.probs_at([node], [readout])[0] - expected).max() < 1e-12
    between = surface.probs_at(
        (surface.gate_nodes[:-1] + surface.gate_nodes[1:]) / 2,
        np.zeros(len(surface.gate_nodes) - 1),
    )
    assert between.min() >= 0
    for part in surface.slices:
        assert np.abs(between[:, part].sum(axis=1) - 1).max() < 1e-12


def floor_counts(zero: int, one: int) -> tuple[Profile, MeasuredCounts]:
    profile = one_qubit(
        "idle",
        {"id": {"avg_infidelity": 0.001, "duration_ns": 100}},
        idle={"t1_us": 100, "t2_us": 200},
    )
    one_id, two_ids = (Op("id", (0,)),), (Op("id", (0,)), Op("id", (0,)))
    return profile, written(
        profile,
        [("one_id", one_id, {"0": zero, "1": one}), ("two_ids", two_ids, {"0": zero + one})],
    )


def test_zero_probability_cells_give_finite_likelihoods_in_the_fit_and_every_draw() -> None:
    profile, counts = floor_counts(4000, 0)
    (floor,) = fit._floor_factors(profile, counts.circuits)
    result = compare(profile, counts)
    assert math.isfinite(result.deviance) and result.dof == 1 and result.p_value is not None
    assert "NaN" not in json.dumps(result.to_dict())
    assert result.gates.factor == pytest.approx(floor) and result.gates.bound == "lower"
    above = compare(*floor_counts(3999, 1))
    assert above.gates.factor > floor * 1.01
    assert "NaN" not in json.dumps(above.to_dict())


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.filterwarnings("error")
def test_a_gate_climb_between_floors_with_an_impossible_outcome_gives_no_warning() -> None:
    gates = {
        "id": {"avg_infidelity": 0.001, "duration_ns": 100},
        "z": {"avg_infidelity": 0.0005, "duration_ns": 100},
    }
    profile = one_qubit("impossible", gates, idle={"t1_us": 100, "t2_us": 200})
    one_id, one_z = (Op("id", (0,)),), (Op("z", (0,)),)
    counts = written(
        profile, [("id", one_id, {"0": 999, "1": 1}), ("z", one_z, {"0": 999, "1": 1})]
    )
    assert len(fit._floor_factors(profile, counts.circuits)) == 2
    result = compare(profile, counts)
    assert isinstance(result.gates, ErrorFactor) and result.p_value is not None


def test_a_narrow_peak_that_rules_out_a_drawn_set_gives_no_warning() -> None:
    profile, counts = floor_counts(100_000_000, 0)
    (floor,) = fit._floor_factors(profile, counts.circuits)
    result = compare(profile, counts)
    assert result.gates.factor == pytest.approx(floor) and result.gates.bound == "lower"


@pytest.mark.parametrize(
    ("ref", "dof"),
    [("ibm_kingston@2026-04-15", 38), ("ibm_fez@2025-02-26", 30), ("ibm_boston@2026-04-17", 26)],
)
def test_degrees_of_freedom_count_the_outcomes_the_profile_supports(ref: str, dof: int) -> None:
    profile = nv.load(ref)
    run_at = max(RUN_AT, profile.device.calibrated_at)
    result = compare(profile, simulate(profile, plan(profile), shots=4000, seed=3, run_at=run_at))
    assert result.dof == dof


def test_a_readout_only_file_has_no_degrees_of_freedom_and_is_not_tested() -> None:
    profile = toy()
    result = compare(profile, written(profile, [("readout", (), {"0": 3960, "1": 40})]))
    assert (result.dof, result.dispersion, result.p_value) == (0, 1, None)
    assert "fit             not testable (no degrees of freedom left after fitting)" in str(result)


def test_a_flat_gate_axis_keeps_the_readout_estimate_and_an_upper_gate_bound() -> None:
    kingston = nv.load(KINGSTON)
    truth = scaled(kingston, 0.05, 1.0)
    result = compare(kingston, simulate(truth, plan(kingston), shots=4000, seed=5, run_at=RUN_AT))
    assert covers(result.readout, 1.0), result.readout
    assert isinstance(result.gates, ErrorFactor) and result.gates.bound == "lower"
    assert result.gates.low is None and result.gates.high < 1
    lowest_floor = min(fit._floor_factors(kingston, plan(kingston)))
    assert result.gates.factor == pytest.approx(lowest_floor)


def test_a_gate_axis_flat_at_the_estimate_is_not_a_collinearity() -> None:
    gates = {"rz": {"virtual": True}, "sx": {"avg_infidelity": 1e-4, "duration_ns": 100}}
    idle = {"t1_us": 111, "t2_us": 222}
    profile = one_qubit("slow", gates, readout={"error": 0.01}, idle=idle)
    circuits = plan(profile)
    result = compare(profile, simulate(profile, circuits, shots=4000, seed=0, run_at=LATER))
    assert isinstance(result.gates, ErrorFactor) and result.gates.bound == "lower"
    assert result.gates.factor == pytest.approx(1.0)
    assert covers(result.readout, 1.0), result.readout
    (floor,) = fit._floor_factors(profile, circuits)
    assert 2 < floor < 4
    surface = fit._Surface.cached(profile, circuits)
    expected = np.concatenate(
        [
            reference(scaled(profile, floor, 1.0), c.ops, 1, layout=c.qubits, unknown_gates="error")
            for c in circuits
        ]
    )
    assert np.abs(surface.probs_at([math.log(floor)], [0.0])[0] - expected).max() < 1e-12


def test_a_gate_that_barely_moves_the_only_circuit_leaves_the_readout_interval() -> None:
    readout = {"p1_given_0": 0.005, "p0_given_1": 0.07}
    profile = one_qubit("faint", {"x": {"pauli": [1e-6, 1e-5, 2e-3]}}, readout=readout)
    ops = (Op("x", (0,)),)
    ones = round(100_000 * reference(profile, ops, 1, unknown_gates="error")[1])
    result = compare(profile, written(profile, [("x", ops, {"0": 100_000 - ones, "1": ones})]))
    assert result.gates == NoEstimate("the counts do not constrain the gate factor")
    assert covers(result.readout, 1.0) and result.readout.high / result.readout.low < 1.1


def test_a_probability_change_below_any_fixed_cutoff_still_moves_the_gate_factor() -> None:
    profile = one_qubit("tiny", {"ry": {"pauli": [0, 0, 0.01]}})
    ops = (Op("ry", (0,), (7e-5,)),) * 2
    counts = written(profile, [(f"c{k}", ops, {"0": 9_999_999_959, "1": 41}) for k in range(10)])
    result = compare(profile, counts)
    assert isinstance(result.gates, ErrorFactor) and result.gates.low > 1, result.gates


def test_a_change_within_the_rounding_error_does_not_move_a_circuit() -> None:
    profile = one_qubit("dephased", {"ry": {"pauli": [0, 0, 0]}, "rz": {"pauli": [0, 0, 0.02]}})
    ops = (Op("ry", (0,), (1.0,)), *(Op("rz", (0,), (0.3,)),) * 5)
    result = compare(profile, written(profile, [("rz5", ops, {"0": 7702, "1": 2298})]))
    assert result.gates == NoEstimate("no circuit's outcomes move with gate error")


def test_a_slope_within_the_rounding_error_takes_no_degree_of_freedom() -> None:
    readout = {"p1_given_0": 0.01, "p0_given_1": 0.02}
    profile = one_qubit("stationary", {"ry": {"avg_infidelity": 0.0}}, readout=readout)
    ops = (Op("ry", (0,), (2 * math.asin(math.sqrt(1 / 3)),)),)
    result = compare(profile, written(profile, [("third", ops, {"0": 2677, "1": 1323})]))
    assert result.readout == NoEstimate("only 0 shots respond to readout error")
    assert result.dof == 1 and result.p_value is not None, (result.dof, result.p_value)


def test_x_then_x_counts_identify_neither_factor() -> None:
    profile = toy()
    counts = simulate(
        profile, [PlannedCircuit(name="xx", qubits=(0,), ops=XX)], shots=4000, seed=2, run_at=LATER
    )
    result = compare(profile, counts)
    same = NoEstimate("gate error and readout error move these counts the same way")
    assert (result.gates, result.readout) == (same, same)
    center = fit._exact(profile, counts.circuits, 1.0, 1.0)
    eigen = np.linalg.eigvalsh(fit._fisher(profile, counts.circuits, [4000], center, 1.0, 1.0))
    assert eigen[0] < fit.SEPARABLE * eigen[1]
    assert (result.dof, result.p_value) == (0, None)
    assert "not testable (no degrees of freedom left after fitting)" in str(result)


def test_readout_counts_with_no_observed_error_give_only_an_upper_end() -> None:
    profile = toy()
    result = compare(profile, written(profile, [("readout", (), {"0": 4000})]))
    assert isinstance(result.readout, ErrorFactor)
    assert (result.readout.bound, result.readout.low) == ("lower", None)
    assert result.readout.high is not None


def test_notes_name_what_the_factors_cannot_scale_or_charge() -> None:
    profile = one_qubit("odd", {"x": {"pauli": [0.1, 0.0, 0.1]}}, readout={"error": 0.01})
    profile = profile.model_copy(
        update={"device": {**profile.to_dict()["device"], "num_qubits": 3}}
    )
    ops = (Op("x", (0,)), Op("x", (1,)), Op("x", (2,)), Op("delay", (0,), (100.0,)))
    counts = {"111": 3400, "011": 200, "101": 200, "110": 200}
    result = compare(profile, written(profile, [("three_x", ops, counts)]))
    assert result.to_dict()["notes"] == [
        "x on qubits 0, 1 and 2 is not scaled (it has a negative Pauli-Lindblad rate)",
        "delays on qubit 0 add no idle error (no T1 or T2 stated)",
    ]
    assert result.gates == NoEstimate("no circuit's outcomes move with gate error")
    lines = str(result).split("\n")
    note = lines.index("note            x on qubits 0, 1 and 2 is not scaled")
    assert lines[note + 1 : note + 3] == [
        "                (it has a negative Pauli-Lindblad rate)",
        "                delays on qubit 0 add no idle error (no T1 or T2 stated)",
    ]


def test_a_saved_comparison_names_every_qubit_and_its_summary_shortens_the_list() -> None:
    profile = one_qubit("odd", {"x": {"pauli": [0.1, 0.0, 0.1]}}, readout={"error": 0.01})
    profile = profile.model_copy(
        update={"device": {**profile.to_dict()["device"], "num_qubits": 6}}
    )
    ops = (*(Op("x", (q,)) for q in range(6)), *(Op("delay", (q,), (100.0,)) for q in range(6)))
    result = compare(profile, written(profile, [("six_x", ops, {"111111": 4000})]))
    assert result.to_dict()["notes"] == [
        "x on qubits 0, 1, 2, 3, 4 and 5 is not scaled (it has a negative Pauli-Lindblad rate)",
        "delays on qubits 0, 1, 2, 3, 4 and 5 add no idle error (no T1 or T2 stated)",
    ]
    assert {type(note) for note in result.to_dict()["notes"]} == {str}
    lines = str(result).split("\n")
    note = lines.index("note            x on qubits 0, 1, 2 and 3 more is not scaled")
    assert lines[note + 1 : note + 4] == [
        "                (it has a negative Pauli-Lindblad rate)",
        "                delays on qubits 0, 1, 2 and 3 more add no idle error",
        "                (no T1 or T2 stated)",
    ]


def excess_readout(seed: int) -> MeasuredCounts:
    kingston = nv.load(KINGSTON)
    data = kingston.to_dict()
    record = next(q for q in data["qubits"] if q["index"] == 150)
    a, b = kingston.table.qubit(150).readout
    record["readout"] = {"p1_given_0": 3 * a, "p0_given_1": 3 * b}
    truth = Profile.from_dict(data)
    return rebound(simulate(truth, plan(kingston), shots=4000, seed=seed, run_at=RUN_AT), kingston)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_excess_readout_error_on_one_qubit_is_a_poor_fit(seed: int) -> None:
    result = compare(nv.load(KINGSTON), excess_readout(seed))
    assert result.p_value < 0.01
    assert "no one pair of factors fits every circuit" in str(result)


def test_counts_simulated_from_the_factors_fit_within_shot_noise() -> None:
    result = compare(nv.load(KINGSTON), load_counts(EXAMPLE))
    assert result.p_value >= 0.01


def fez_with_impossible_shots(n: int) -> tuple[Profile, MeasuredCounts]:
    fez = nv.load("ibm_fez@2025-02-26")
    run_at = datetime(2025, 2, 27, 11, 42, tzinfo=UTC)
    counts = simulate(fez, plan(fez), shots=4000, seed=7, run_at=run_at)
    return fez, moved(counts, "readout", "0000", "1000", n)


def test_shots_the_profile_rules_out_set_p_to_zero_and_count_in_the_tvd() -> None:
    fez, counts = fez_with_impossible_shots(9)
    result = compare(fez, counts)
    assert result.p_value == 0
    assert {s.name: s.impossible for s in result.circuits}["readout"] == 9
    stated = np.concatenate(
        [
            reference(fez, c.ops, len(c.qubits), layout=c.qubits, unknown_gates="error")
            for c in counts.circuits
        ]
    )
    for c, score, start in zip(
        counts.circuits, result.circuits, np.cumsum([0, 16, 8, 4]), strict=True
    ):
        part = stated[start : start + 2 ** len(c.qubits)]
        assert score.tvd_profile == pytest.approx(0.5 * np.abs(c.vector() / c.shots - part).sum())
    assert "qubit 136 has P(1|0) = 0, and 9 readout shots read it as 1" in str(result)
    assert result.fitted_profile().unmodeled_error.fit.impossible_shots == 9


def test_counts_the_profile_rules_out_entirely_identify_neither_factor() -> None:
    fez, counts = fez_with_impossible_shots(0)
    data = counts.to_dict()
    data["circuits"] = [
        {**c, "counts": {"1000": 4000}} for c in data["circuits"] if c["name"] == "readout"
    ]
    result = compare(fez, MeasuredCounts.model_validate(data))
    assert result.gates == result.readout == NoEstimate("the profile rules out every shot")
    assert result.p_value == 0 and result.impossible_shots == 4000


def test_a_ruled_out_fit_names_the_qubit_of_a_profile_with_no_readout() -> None:
    profile = one_qubit("noro", {"x": {"avg_infidelity": 0.001}})
    counts = written(profile, [("readout", (), {"0": 3990, "1": 10}), ("xx", XX, {"0": 4000})])
    result = compare(profile, counts)
    assert result.ruled_out == ("qubit 0 has P(1|0) = 0, and 10 readout shots read it as 1",)


def test_an_outcome_with_a_very_small_probability_stays_in_the_fit() -> None:
    profile = Profile.uniform(
        "tiny", technology="trapped_ion", num_qubits=1, one_qubit_error=0, readout_error=1e-14
    )
    result = compare(profile, written(profile, [("idle", (), {"0": 99999, "1": 1})]))
    assert (result.impossible_shots, result.ruled_out) == (0, ())
    assert math.isfinite(result.deviance)
    assert result.p_value is not None and result.p_value > 0


def test_shots_that_leave_the_fit_carry_no_information() -> None:
    profile = Profile.model_validate(
        {
            "noisevault": "1.0",
            "device": {"name": "pair", "technology": "superconducting", "num_qubits": 2},
            "connectivity": "all_to_all",
            "gates": {"x": {"avg_infidelity": 0.01}},
            "qubits": [
                {"index": 0, "readout": {"error": 0.01}},
                {"index": 1, "readout": {"error": 0.0}},
            ],
        }
    )
    xx = ("xx", XX, {"0": 3862, "1": 138})
    result = compare(profile, written(profile, [xx, ("blank", (), {"01": 4000})]))
    same = NoEstimate("gate error and readout error move these counts the same way")
    assert (result.gates, result.readout) == (same, same)
    assert (result.impossible_shots, result.dof) == (4000, 0)


def refused(profile: Profile, counts: MeasuredCounts) -> str:
    with pytest.raises(CountsError) as caught:
        compare(profile, counts)
    message = str(caught.value)
    assert "\n" not in message
    return message


def test_counts_planned_from_another_calibration_are_refused() -> None:
    kingston = nv.load(KINGSTON)
    data = kingston.to_dict()
    data["qubits"][0]["t1_us"] = data["qubits"][0].get("t1_us", 100) + 1
    edited = Profile.from_dict(data)
    message = refused(edited, load_counts(EXAMPLE))
    assert f"planned from nv:{kingston.fingerprint[:12]}" in message
    assert f"nv list` to find nv:{kingston.fingerprint[:12]}" in message


def test_counts_from_another_backend_are_refused() -> None:
    counts = load_counts(EXAMPLE).model_copy(update={"backend": "ibm_fez"})
    assert "ran on ibm_fez, but the profile describes ibm_kingston" in refused(
        nv.load(KINGSTON), counts
    )


def test_counts_that_ran_before_their_calibration_are_refused() -> None:
    counts = load_counts(EXAMPLE).model_copy(update={"run_at": "2026-04-01T00:00:00Z"})
    assert "ran at 2026-04-01 00:00Z, before the calibration" in refused(nv.load(KINGSTON), counts)


def test_an_op_the_profile_does_not_calibrate_on_its_qubits_is_refused() -> None:
    kingston = nv.load(KINGSTON)
    data = load_counts(EXAMPLE).to_dict()
    data["circuits"][0]["ops"].append(["cz", [0, 2], []])
    message = refused(kingston, MeasuredCounts.model_validate(data))
    assert message.startswith("circuit ghz_chain: cz on qubits 148-150: ")


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("measure", "run the circuits on qubits that the profile can measure"),
        ("delay", "nv compare scores only ops the profile calibrates on their qubits"),
    ],
)
def test_a_measurement_or_delay_the_profile_disables_is_refused(name: str, hint: str) -> None:
    profile = one_qubit("off", {"x": {"avg_infidelity": 0.01}, name: {"disabled": True}})
    wait = ("wait", (Op("x", (0,)), Op("delay", (0,), (100.0,))), {"0": 40, "1": 3960})
    message = refused(profile, written(profile, [wait]))
    assert message == f"circuit wait: {name} on qubit 0 is disabled in this profile; {hint}"


def test_profile_compare_is_compare_and_import_noisevault_leaves_the_fit_unloaded() -> None:
    profile = scaled(toy(), 1.5, 1.2)
    counts = written(toy(), [("readout", (), {"0": 3960, "1": 40})])
    assert profile.compare(counts).to_dict() == compare(profile, counts).to_dict()
    probe = "import sys, noisevault; print('noisevault.compare' in sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert loaded.stdout.strip() == "False"


def test_the_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    kingston, counts = nv.load(KINGSTON), load_counts(EXAMPLE)
    first, second = compare(kingston, counts), compare(kingston, counts)
    assert first.to_dict() == second.to_dict()
    a = first.fitted_profile().save(tmp_path / "a.json").read_bytes()
    b = second.fitted_profile().save(tmp_path / "b.json").read_bytes()
    assert a == b
    fitted = Profile.load(tmp_path / "a.json")
    again = compare(fitted, counts)
    assert (again.gates, again.readout) == (first.gates, first.readout)
    assert fitted.uncorrected().fingerprint == counts.profile.fingerprint


def test_a_gate_factor_that_is_not_identified_has_nothing_to_save() -> None:
    profile = toy()
    xx = PlannedCircuit(name="xx", qubits=(0,), ops=XX)
    neither = compare(profile, simulate(profile, [xx], shots=4000, seed=2, run_at=LATER))
    with pytest.raises(
        NoiseVaultError,
        match="^gate and readout factors are not identified, so there is nothing to save$",
    ):
        neither.fitted_profile()
    readout_only = compare(profile, written(profile, [("readout", (), {"0": 3960, "1": 40})]))
    with pytest.raises(
        NoiseVaultError, match="^the gate factor is not identified, so there is nothing to save$"
    ):
        readout_only.fitted_profile()


def test_a_readout_factor_that_is_not_identified_is_left_out_of_the_fitted_profile() -> None:
    profile = Profile.uniform(
        "quiet", technology="superconducting", num_qubits=1, one_qubit_error=0.002
    )
    circuits = [PlannedCircuit(name="mirror", qubits=(0,), ops=(Op("sx", (0,)),) * 4)]
    result = compare(profile, simulate(profile, circuits, shots=4000, seed=4, run_at=LATER))
    assert result.readout == NoEstimate("the measured qubits state no readout error")
    unmodeled = result.fitted_profile().unmodeled_error
    assert unmodeled.readout is None and unmodeled.gates.factor == pytest.approx(
        result.gates.factor, rel=1e-5
    )


@pytest.mark.parametrize(
    ("estimate", "words"),
    [
        (ErrorFactor(factor=1.84, low=1.54, high=2.12), "x1.84 (95% interval 1.54 to 2.12)"),
        (
            ErrorFactor(factor=0.096, high=0.311, bound="lower"),
            "x0.096 (95% interval, at most 0.311)",
        ),
        (ErrorFactor(factor=20.0, low=11.2, bound="upper"), "x20 (95% interval, at least 11.2)"),
        (
            ErrorFactor(factor=1.00783, low=1.00109, high=1.0146),
            "x1.008 (95% interval 1.001 to 1.015)",
        ),
        (ErrorFactor(factor=1.0, low=1.0, high=1.0004), "x1 (95% interval 1 to 1.0004)"),
        (ErrorFactor(factor=1.0004), "x1"),
    ],
)
def test_an_estimate_reads_with_the_fewest_digits_that_tell_its_values_apart(
    estimate: ErrorFactor, words: str
) -> None:
    assert estimate.describe() == words


def layout(result: Comparison) -> list[str]:
    lines = result.summary(counts_file="run.counts.json").split("\n")
    assert all(len(line) <= 80 for line in lines), max(lines, key=len)
    assert lines[3] == "" and lines[4].startswith("circuit ")
    table_end = lines.index("", 4)
    rows = lines[5:table_end]
    assert len(rows) == len(result.circuits)
    impossible = result.impossible_shots > 0
    assert lines[4].endswith("  impossible shots") == impossible
    for row in rows:
        fitted, noise = (float(v) for v in row.split()[3:5])
        assert row.endswith("  beyond noise") == (not impossible and fitted > noise), row
    block = lines[table_end + 1 :]
    block = block[: block.index("")] if "" in block else block
    labels = {
        "gate errors",
        "readout errors",
        "fit",
        "evidence",
        "split",
        "held-out",
        "not held out",
        "next",
        "note",
        "",
    }
    assert all(line[:16].rstrip() in labels and line[16] != " " for line in block), block
    fitted = isinstance(result.gates, ErrorFactor) or isinstance(result.readout, ErrorFactor)
    assert (lines[-3:] == list(fit.NOTE)) == fitted
    return lines


def test_a_good_fit_reads_as_designed() -> None:
    lines = layout(compare(nv.load(KINGSTON), load_counts(EXAMPLE)))
    short = nv.load(KINGSTON).short_fingerprint
    assert lines[0] == f"ibm_kingston@2026-04-15 {short} on qubits 148-149-150-151"
    assert lines[1].startswith("counts run.counts.json, simulated, sha256:")
    assert lines[2] == "run 2026-04-16 09:30Z, 26 h after calibration"
    assert lines[4] == "circuit       shots  profile TVD  fitted TVD  noise TVD 95%"
    assert any(line.startswith("gate errors     x") for line in lines)
    assert any(line.startswith("readout errors  x") for line in lines)
    assert any(line.startswith("fit             within shot noise") for line in lines)


def test_a_poor_fit_puts_the_verdict_first_and_names_the_circuits_below() -> None:
    result = compare(nv.load(KINGSTON), excess_readout(0))
    lines = layout(result)
    flagged = [row.split()[0] for row in lines[5:9] if row.endswith("  beyond noise")]
    verdict = lines.index(f"fit             beyond shot noise (p = {result.p_value:.2g})")
    assert flagged and lines[verdict + 1 : verdict + 3] == [
        f"                on {', '.join(flagged[:-1])} and {flagged[-1]}"
        if len(flagged) > 1
        else f"                on {flagged[0]}",
        "                no one pair of factors fits every circuit",
    ]


def poor(result: Comparison, scores: Sequence[tuple[str, float, float]]) -> Comparison:
    rows = tuple(
        CircuitScore(name, (0, 1), 4000, 0.05, fitted, noise, 0) for name, fitted, noise in scores
    )
    return replace(result, circuits=rows, p_value=0.0025)


def test_the_flag_follows_the_printed_values() -> None:
    result = poor(
        compare(nv.load(KINGSTON), load_counts(EXAMPLE)),
        [("tied", 0.00412, 0.00408), ("over", 0.0050, 0.0041), ("under", 0.0031, 0.0040)],
    )
    lines = layout(result)
    assert lines[5] == "tied      4000       0.0500      0.0041         0.0041"
    assert lines[6].endswith("0.0050         0.0041  beyond noise")
    assert "                on over" in lines


def test_a_node_profile_built_without_revalidation_equals_the_validated_one() -> None:
    kingston = nv.load(KINGSTON)
    built, validated = (
        fit._scaled_without_revalidation(kingston, 1.37, 0.8),
        scaled(kingston, 1.37, 0.8),
    )
    assert built.fingerprint == validated.fingerprint
    assert built.to_dict() == validated.to_dict()
    for c in plan(kingston):
        for q in c.qubits:
            assert built.table.qubit(q) == validated.table.qubit(q)
        for op in c.ops:
            if op.name != "delay":
                qubits = [c.qubits[i] for i in op.qubits]
                assert built.table.gate(op.name, qubits) == validated.table.gate(op.name, qubits)


def test_a_ruled_out_fit_adds_the_impossible_column_and_names_the_qubit() -> None:
    lines = layout(compare(*fez_with_impossible_shots(9)))
    assert (
        lines[4] == "circuit       shots  profile TVD  fitted TVD  noise TVD 95%  impossible shots"
    )
    assert "fit             ruled out (p = 0)" in lines
    assert "                the fit uses the other 15991 shots" in lines


def test_factors_the_counts_do_not_identify_print_no_note() -> None:
    profile = toy()
    counts = simulate(
        profile, [PlannedCircuit(name="xx", qubits=(0,), ops=XX)], shots=4000, seed=2, run_at=LATER
    )
    lines = layout(compare(profile, counts))
    assert lines[0] == f"toy nv:{profile.fingerprint[:12]} on qubit 0"
    assert lines[2] == "run 2026-10-01 12:00Z, calibration age unknown (the profile has no date)"
    assert lines[-8:] == [
        "gate errors     not identified",
        "readout errors  not identified",
        "                gate error and readout error move these counts the same way",
        "fit             not testable (no degrees of freedom left after fitting)",
        "evidence        simulated",
        "split           no held-out split",
        "next            add a circuit with no gates, which only readout error moves.",
        "                The circuits from noisevault.counts.plan() include one.",
    ]


def test_a_saved_interval_keeps_the_digits_that_tell_its_values_apart() -> None:
    profile = one_qubit("precise", {"x": {"avg_infidelity": 0.2}})
    x = (Op("x", (0,)),)
    counts = written(
        profile, [(f"x{i}", x, {"0": 2012082172, "1": 7987917828}) for i in range(300)]
    )
    result = compare(profile, counts)
    assert isinstance(result.gates, ErrorFactor)
    full = (result.gates.factor, result.gates.low, result.gates.high)
    saved = result.fitted_profile().unmodeled_error.gates
    assert (saved.factor, saved.low, saved.high) == tuple(float(f"{v:.7g}") for v in full)
    assert saved.low < saved.factor < saved.high
    apart = ErrorFactor(factor=1.84123456, low=1.54123456, high=2.12123456)
    saved = replace(result, gates=apart).fitted_profile().unmodeled_error.gates
    assert (saved.factor, saved.low, saved.high) == (1.84123, 1.54123, 2.12123)


def fit_lines(result: Comparison) -> list[str]:
    lines = layout(result)
    start = next(i for i, line in enumerate(lines) if line.startswith("fit "))
    end = start + 1
    while end < len(lines) and lines[end].startswith(" " * 16):
        end += 1
    return [line[16:] for line in lines[start:end]]


UNREACHED = "no factors from 0.05 to 20 give the measured frequencies"


def test_a_fit_that_misses_the_frequencies_is_tested_with_no_degrees_of_freedom() -> None:
    profile = toy()
    held = compare(profile, written(profile, [("readout", (), {"0": 3200, "1": 800})]))
    assert isinstance(held.readout, ErrorFactor) and held.readout.bound == "upper"
    assert (held.dof, held.p_value) == (0, pytest.approx(1 / (1 + fit.RESAMPLES)))
    assert fit_lines(held) == ["beyond shot noise (p = 0.0025)", "on readout", UNREACHED]
    near = compare(profile, written(profile, [("readout", (), {"0": 3999, "1": 1})]))
    assert isinstance(near.readout, ErrorFactor) and near.readout.bound == "lower"
    assert near.dof == 0 and near.deviance < fit.CHI2_95 and near.p_value is not None
    p = f"p = {near.p_value:.2g}"
    assert fit_lines(near) == [f"within shot noise on every circuit ({p})", UNREACHED]
    peaks, counts = two_peaks(0, last=EQUAL_ENDS)
    beyond = {"0": 542129, "1": 457871}
    inside = compare(peaks, written(peaks, [("r4", counts.circuits[0].ops, beyond)]))
    assert isinstance(inside.gates, ErrorFactor) and inside.gates.bound is None
    assert (inside.dof, inside.p_value) == (0, pytest.approx(1 / (1 + fit.RESAMPLES)))
    assert fit_lines(inside) == ["beyond shot noise (p = 0.0025)", "on r4", UNREACHED]


def one_sparse_qubit_beside(trivial: int) -> tuple[Profile, MeasuredCounts]:
    profile = Profile.model_validate(
        {
            "noisevault": "1.0",
            "device": {"name": "sparse-pair", "technology": "superconducting", "num_qubits": 2},
            "connectivity": "all_to_all",
            "gates": {"x": {"avg_infidelity": 0.0}},
            "qubits": [{"index": 1, "readout": {"error": 0.00075}}],
        }
    )
    sparse = [("sparse", (), {"0": 3992, "1": 8})]
    data = written(profile, sparse + [(f"exact{i}", (), {"0": 4000}) for i in range(trivial)])
    data = data.to_dict()
    data["circuits"][0]["qubits"] = [1]
    return profile, MeasuredCounts.model_validate(data)


def test_circuits_with_one_possible_count_leave_the_exact_interval_unchanged() -> None:
    alone = compare(*one_sparse_qubit_beside(0))
    beside = compare(*one_sparse_qubit_beside(64))
    assert isinstance(alone.readout, ErrorFactor) and alone.readout.bound is None
    assert beside.readout == alone.readout


def test_exact_enumeration_lists_each_combination_of_counts_once_with_its_probability() -> None:
    probs = np.array([0.9, 0.1, 1.0, 0.0, 0.7, 0.3])
    slices = (slice(0, 2), slice(2, 4), slice(4, 6))
    outcomes = fit._enumerated(probs, slices, np.array([3, 5, 3]))
    assert outcomes is not None
    listed = dict(zip(map(tuple, outcomes.counts.T.astype(int)), outcomes.weights, strict=True))

    def binomial(k: int, q: float) -> float:
        return math.comb(3, k) * q**k * (1 - q) ** (3 - k)

    expected = {
        (3 - a, a, 5, 0, 3 - b, b): binomial(a, 0.1) * binomial(b, 0.3)
        for a in range(4)
        for b in range(4)
    }
    assert len(listed) == outcomes.counts.shape[1] == len(expected)
    assert listed == pytest.approx(expected, rel=1e-12)


def with_effect(allow: str) -> Profile:
    effect = {"type": "coherent_overrotation", "gate": "x", "angle_rad": 0.4, "allow": allow}
    return one_qubit(
        "effect", {"x": {"avg_infidelity": 0.01}}, readout={"error": 0.01}, effects=[effect]
    )


@pytest.mark.parametrize("allow", ["exact", "approximate"])
def test_an_effect_the_reference_cannot_leave_out_refuses_the_comparison(allow: str) -> None:
    profile = with_effect(allow)
    counts = written(profile, [("x", (Op("x", (0,)),), {"0": 20, "1": 980})])
    with pytest.raises(UnsupportedEffect) as caught:
        compare(profile, counts)
    assert str(caught.value) == (
        f"effect coherent_overrotation on x asks for allow='{allow}', but the reference"
        " simulator does not model effects yet; set allow to 'omit' to leave the effect out"
    )


def test_an_omitted_effect_is_named_in_the_notes_and_the_summary() -> None:
    profile = with_effect("omit")
    result = compare(profile, written(profile, [("x", (Op("x", (0,)),), {"0": 20, "1": 980})]))
    note = (
        "the reference simulator leaves out effect coherent_overrotation on x, because the"
        " profile sets allow to 'omit'"
    )
    assert result.to_dict()["notes"] == [note]
    lines = layout(result)
    start = next(i for i, line in enumerate(lines) if line.startswith("note "))
    assert " ".join(line[16:] for line in lines[start : start + 2]) == note


def test_sol_case_unresolved_tiny_probability_is_not_called_impossible() -> None:
    profile = Profile.model_validate(
        {
            "noisevault": "1.0",
            "device": {"name": "sol-noiseless", "technology": "trapped_ion", "num_qubits": 1},
            "connectivity": "all_to_all",
            "gates": {"rx": {"avg_infidelity": 0.0}},
            "readout": {"error": 0.0},
        }
    )
    ops = (Op("rx", (0,), (4e-8,)),)
    counts = written(profile, [("rx_tiny", ops, {"0": 999, "1": 1})])
    surface = fit._Surface.cached(profile, counts.circuits)
    assert list(surface.proven_zero) == [False, False]
    assert list(surface.supported) == [True, False]
    assert list(surface.unresolved) == [False, True]

    result = compare(profile, counts)
    assert result.impossible_shots == 0
    assert result.unresolved_shots == 1
    assert result.ruled_out == ()
    assert math.isfinite(result.deviance)
    assert result.p_value is not None and result.p_value > 0
    text = str(result)
    assert "ruled out (p = 0)" not in text
    assert "probability 0" not in text
    assert "unresolved probability range" in text

    exact = fit._exact(profile, counts.circuits, None, None)
    assert exact[1] > 0.0
    rng_probs = np.where(surface.viable, np.maximum(exact, 0.0), 0.0)
    assert rng_probs[1] == pytest.approx(4e-16, rel=1e-6)


def test_suite_counts_fit_train_only_and_score_held_out_separately() -> None:
    from noisevault.suite import role, suite

    profile = Profile.uniform(
        "suite-pair",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1)],
    )
    truth = scaled(profile, 2.0, 1.5)
    full = simulate(truth, suite(profile), shots=2000, seed=5, run_at=RUN_AT)
    train_only = full.select([c.name for c in full.circuits if role(c.name) == "train"])

    res_full = compare(profile, full)
    res_train = compare(profile, train_only)

    assert res_full.fit_on == "train"
    assert res_full.split_note is None
    assert [c.name for c in res_full.circuits] == [c.name for c in train_only.circuits]
    assert res_full.gates == res_train.gates
    assert res_full.readout == res_train.readout
    assert res_full.p_value == res_train.p_value
    assert res_full.deviance == pytest.approx(res_train.deviance)
    assert res_full.dof == res_train.dof

    assert res_full.held_out is not None
    expected_held = [c.name for c in full.circuits if role(c.name) in ("test_near", "test_far")]
    assert [c.name for c in res_full.held_out.circuits] == expected_held
    assert all(c.role in ("test_near", "test_far") for c in res_full.held_out.circuits)
    assert res_full.held_out.mean_tvd_fitted < res_full.held_out.mean_tvd_profile
    assert res_full.held_out.mean_brier_fitted < res_full.held_out.mean_brier_profile

    edited = full.to_dict()
    for c in edited["circuits"]:
        if role(c["name"]) in ("test_near", "test_far"):
            c["counts"] = {"00": c["shots"]}
    res_edited = compare(profile, MeasuredCounts.model_validate(edited))
    assert res_edited.gates == res_full.gates
    assert res_edited.readout == res_full.readout
    assert res_edited.p_value == res_full.p_value
    assert res_edited.held_out is not None
    assert res_edited.held_out.mean_tvd_fitted != pytest.approx(res_full.held_out.mean_tvd_fitted)

    lines = layout(res_full)
    assert any(line.startswith("split           train fit") for line in lines)
    assert any(line.startswith("held-out        log gain ") for line in lines)
    assert any(line.strip().startswith("calibration TVD ") for line in lines)


def test_hardware_class_c_suppresses_intervals_and_p_value_while_simulator_runs_normally() -> None:
    kingston = nv.load(KINGSTON)
    sim_counts = load_counts(EXAMPLE)
    sim_res = compare(kingston, sim_counts)
    assert sim_res.qualification is not None
    assert sim_res.qualification.device_type == "simulator"
    assert sim_res.qualification.suppress_inference is False
    assert isinstance(sim_res.gates, ErrorFactor) and sim_res.gates.low is not None
    assert sim_res.p_value is not None

    hw_data = sim_counts.to_dict()
    hw_data["source"] = "hardware"
    hw_data["execution"]["client"] = "unknown-runner 0.1"
    hw_data["execution"]["options"] = {}
    hw_c = MeasuredCounts.model_validate(hw_data)
    res_c = compare(kingston, hw_c)

    assert res_c.qualification is not None
    assert res_c.qualification.device_type == "qpu"
    assert res_c.qualification.evidence_class == "C"
    assert res_c.qualification.suppress_inference is True
    assert isinstance(res_c.gates, ErrorFactor)
    assert res_c.gates.factor == pytest.approx(sim_res.gates.factor, rel=1e-6)
    assert (res_c.gates.low, res_c.gates.high, res_c.gates.bound) == (None, None, None)
    assert isinstance(res_c.readout, ErrorFactor)
    assert (res_c.readout.low, res_c.readout.high, res_c.readout.bound) == (None, None, None)
    assert res_c.p_value is None
    assert all(s.shot_noise_95 is None for s in res_c.circuits)
    assert all(c["shot_noise_95"] is None for c in res_c.to_dict()["circuits"])

    text = str(res_c)
    assert "descriptive only (hardware class C)" in text
    assert "class C, descriptive only" in text
    assert "noise TVD 95%" not in text
    assert "beyond noise" not in text
    with pytest.raises(NoiseVaultError, match="hardware class C"):
        res_c.fitted_profile()

    hw_a_data = sim_counts.to_dict()
    hw_a_data["source"] = "hardware"
    hw_a_data["execution"]["client"] = "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2"
    hw_a_data["execution"]["options"] = {}
    res_a = compare(kingston, MeasuredCounts.model_validate(hw_a_data))
    assert res_a.qualification is not None and res_a.qualification.evidence_class == "A"
    assert isinstance(res_a.gates, ErrorFactor) and res_a.gates.low is not None
    assert res_a.p_value is not None
    assert "evidence        class A (per-shot)" in str(res_a)


def test_suite_counts_with_wide_clifford_held_out_still_fit_train_and_score_simulatable() -> None:
    from noisevault.suite import suite

    kingston = nv.load(KINGSTON)
    circuits = [c for c in suite(kingston) if len(c.qubits) <= 4]
    sim = simulate(kingston, circuits, shots=200, seed=7, run_at=RUN_AT)
    data = sim.to_dict()
    wide_qubits = [
        q for q in range(kingston.device.num_qubits) if not kingston.table.qubit(q).disabled
    ][:20]
    data["circuits"].append(
        {
            "name": "clifford_n20_d4",
            "qubits": wide_qubits,
            "ops": [],
            "shots": 200,
            "counts": {"0" * 20: 200},
        }
    )
    res = compare(kingston, MeasuredCounts.model_validate(data))
    assert res.fit_on == "train"
    assert res.held_out is not None
    assert "clifford_n20_d4" not in [c.name for c in res.held_out.circuits]
    assert len(res.held_out.circuits) >= 2


def _suite_pair() -> Profile:
    return Profile.uniform(
        "suite-pair",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1)],
    )


def test_suite_counts_with_no_train_circuit_refuse_a_fit_and_point_to_nv_score() -> None:
    from noisevault.suite import suite

    profile = _suite_pair()
    full = simulate(profile, suite(profile), shots=200, seed=3, run_at=RUN_AT)
    names = [
        c.name
        for c in full.circuits
        if (c.name.startswith("deep_") and c.name.endswith("_s2")) or c.name == "axis_d64"
    ]
    assert "axis_d64" in names and len(names) > 1

    with pytest.raises(CountsError, match="no train circuit") as caught:
        compare(profile, full.select(names))
    assert "nv score" in (caught.value.hint or "")


def test_held_out_values_compare_the_unchanged_calibration_with_the_fit() -> None:
    from noisevault.counts import program_hash
    from noisevault.suite import ideal_result, role, suite

    profile = _suite_pair()
    full = simulate(scaled(profile, 2.0, 1.5), suite(profile), shots=2000, seed=5, run_at=RUN_AT)

    res = compare(profile, full)
    h = res.held_out

    assert h is not None and h.circuits_scored == len(h.circuits) >= 2
    assert h.log_gain == pytest.approx(h.mean_log_loss_profile - h.mean_log_loss_fitted)
    assert h.log_gain > 0
    assert h.quadratic_gain == pytest.approx(h.mean_brier_profile - h.mean_brier_fitted)
    assert h.quadratic_gain > 0
    gate, readout = res.gates.factor, res.readout.factor
    errors = {}
    for c in full.circuits:
        if role(c.name) not in ("test_near", "test_far"):
            continue
        try:
            ideal = ideal_result(c)
        except NoiseVaultError:
            continue
        fitted = fit._exact(profile, [c], gate, readout)
        errors[c.name] = abs(c.counts.get(ideal, 0) / c.shots - fitted[int(ideal, 2)])
    worst = max(errors, key=errors.__getitem__)
    assert h.worst_ideal_circuit == worst
    assert h.worst_ideal_error == pytest.approx(errors[worst], abs=1e-12)
    data = res.to_dict()["held_out"]
    assert data["baseline"] == "unchanged_calibration" and data["supplied_corrected"] is False
    assert data["log_gain"] == h.log_gain and data["worst_ideal_circuit"] == worst
    text = str(res)
    assert f"log gain {h.log_gain:+.4f} nats per shot against the unchanged calibration" in text
    assert f"worst ideal-result error {h.worst_ideal_error:.4f} on {worst}" in text
    qual = res.qualification
    assert qual.factors_identified is True and "fit_not_run" not in qual.ineligible_reasons
    assert qual.split_valid and qual.interval_eligible

    corrected = compare(scaled(profile, 1.3, 1.1), full)
    assert corrected.held_out.supplied_corrected is True
    assert corrected.held_out.mean_log_loss_profile == pytest.approx(h.mean_log_loss_profile)
    assert "the supplied profile without its factors" in " ".join(str(corrected).split())

    saved = res.fitted_profile().unmodeled_error.fit
    trained = [c for c in full.circuits if role(c.name) == "train"]
    assert saved.fit_circuits == tuple(c.name for c in trained)
    assert saved.fit_programs == tuple(program_hash(c) for c in trained)
    assert saved.root_counts == full.sha256 and saved.split_id is None
    assert saved.qubits == tuple(dict.fromkeys(q for c in trained for q in c.measured_qubits))


def test_a_fit_on_one_part_of_a_split_records_the_split() -> None:
    from noisevault.counts import counts_lineage
    from noisevault.suite import suite

    profile = _suite_pair()
    full = simulate(scaled(profile, 2.0, 1.5), suite(profile), shots=2000, seed=5, run_at=RUN_AT)
    train, _ = full.split(0.5, seed=1)

    saved = compare(profile, train).fitted_profile().unmodeled_error.fit

    assert saved.counts == train.sha256 and saved.root_counts == full.sha256
    assert saved.split_id == counts_lineage(train)["split_id"]
    assert saved.split_partition == "first"
    assert saved.split_counts == train.sha256
    assert saved.split_other_counts == _flipped_partition_sha256(train)
    unsplit = compare(profile, full).fitted_profile().unmodeled_error.fit
    assert unsplit.split_counts is None and unsplit.split_other_counts is None
    assert unsplit.fit_shots == tuple(
        c.shots for c in full.circuits if c.name in unsplit.fit_circuits
    )


def test_a_held_out_circuit_with_a_training_program_is_not_scored() -> None:
    from noisevault.suite import role, suite

    profile = _suite_pair()
    circuits = list(suite(profile))
    trained = next(c for c in circuits if role(c.name) == "train" and c.ops)
    circuits.append(trained.model_copy(update={"name": "qubits_copy"}))
    counts = simulate(profile, circuits, shots=500, seed=2, run_at=RUN_AT)

    res = compare(profile, counts)

    assert res.held_out_overlap == ("qubits_copy",)
    assert res.held_out is not None
    assert "qubits_copy" not in [c.name for c in res.held_out.circuits]
    assert "held_out_overlap" in res.qualification.ineligible_reasons
    assert not res.qualification.split_valid and not res.qualification.interval_eligible
    assert res.to_dict()["held_out_overlap"] == ["qubits_copy"]
    assert "qubits_copy not scored: the same program as a training circuit" in " ".join(
        str(res).split()
    )


def test_wide_test_circuits_that_no_exact_score_runs_leave_the_split_unscored() -> None:
    from noisevault.suite import role, suite

    pair = _suite_pair()
    line = Profile.uniform(
        "line-20",
        technology="superconducting",
        num_qubits=20,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(q, q + 1) for q in range(19)],
    )
    trained = [c for c in suite(pair) if role(c.name) == "train"]
    data = simulate(scaled(line, 2.0, 1.5), trained, shots=1000, seed=3, run_at=RUN_AT).to_dict()
    for name in ("clifford_a", "clifford_b"):
        data["circuits"].append(
            {
                "name": name,
                "qubits": list(range(20)),
                "ops": [],
                "shots": 1000,
                "counts": {"0" * 20: 1000},
            }
        )
    counts = MeasuredCounts.model_validate(data)

    res = compare(line, counts)

    assert res.held_out is None and res.held_out_too_wide == ("clifford_a", "clifford_b")
    qual = res.qualification
    assert "held_out_not_scored" in qual.ineligible_reasons
    assert not qual.split_valid and not qual.interval_eligible
    assert "more than 10 qubits" in " ".join(str(res).split())
    saved = res.fitted_profile().unmodeled_error.fit
    assert set(saved.qubits) <= {0, 1} and len(counts.qubits) == 20


if __name__ == "__main__":
    for file, made in example_counts().items():
        print(regenerate_counts(made, file))


HELD_FAR = ["ghz_chain", "mirror", "single_qubit"]


def test_a_selection_of_held_out_suite_circuits_is_never_a_training_set(tmp_path: Path) -> None:
    base = nv.load(KINGSTON)
    counts = load_counts(SUITE_EXAMPLE)
    selected = counts.select(HELD_FAR)
    reloaded = load_counts(selected.save(tmp_path / "far.counts.json"))
    first, _ = counts.split(0.5, seed=3)

    for part in (selected, reloaded, first.select(HELD_FAR), reloaded.split(0.5, seed=1)[0]):
        with pytest.raises(CountsError, match="no train circuit") as raised:
            base.compare(part)
        assert raised.value.hint == "score the fixed profile on these counts with nv score"


def test_a_suite_selection_with_a_train_circuit_fits_on_its_train_circuits_only() -> None:
    base = nv.load(KINGSTON)
    part = load_counts(SUITE_EXAMPLE).select(["readout", "readout_1", "deep_d24_s0", "mirror"])

    comparison = base.compare(part)

    assert comparison.fit_on == "train" and comparison.split_note is None
    assert [s.name for s in comparison.circuits] == ["readout", "readout_1", "deep_d24_s0"]
    assert comparison.held_out is not None
    assert [(c.name, c.role) for c in comparison.held_out.circuits] == [("mirror", "test_far")]


def test_a_selection_of_a_plan_run_still_fits_on_all_of_its_circuits() -> None:
    base = nv.load(KINGSTON)
    part = load_counts(EXAMPLE).select(["mirror", "readout"])

    comparison = base.compare(part)

    assert comparison.fit_on == "all" and comparison.split_note == "no held-out split"
    assert comparison.held_out is None


def _with_role(counts: MeasuredCounts, name: str, value: str) -> MeasuredCounts:
    data = counts.to_dict()
    data["execution"]["options"]["lineage"]["circuit_roles"][name] = value
    return MeasuredCounts.model_validate(data)


def test_a_recorded_role_that_differs_from_the_role_of_its_name_stops_the_fit() -> None:
    base = nv.load(KINGSTON)
    counts = load_counts(SUITE_EXAMPLE)
    first, _ = counts.split(0.5, seed=3)
    cases = [
        (first, "deep_d24_s2", "train", "test_near"),
        (counts.select(HELD_FAR), "ghz_chain", "train", "test_far"),
        (first, "readout", "test_far", "train"),
        (first, "mirror", "unknown", "test_far"),
    ]

    for part, name, value, expected in cases:
        edited = _with_role(part, name, value)
        with pytest.raises(CountsError) as raised:
            base.compare(edited)
        assert str(raised.value).startswith(
            f"circuit {name!r} has conflicting recorded role {value!r} (expected {expected!r})"
        )


def test_a_fit_on_a_selection_of_a_split_part_records_the_split() -> None:
    base = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    split_id = first.execution.options["lineage"]["split_id"]

    for fitted, partition, half in (
        (first.select(["readout", "readout_1", "deep_d24_s0"]), "first", first),
        (
            second.select(["readout", "deep_d24_s0", "mirror"]).select(["readout", "deep_d24_s0"]),
            "second",
            second,
        ),
    ):
        profile = base.compare(fitted).fitted_profile()
        assert profile.unmodeled_error is not None and profile.unmodeled_error.fit is not None
        recorded = profile.unmodeled_error.fit
        assert (recorded.split_id, recorded.split_partition) == (split_id, partition)
        assert recorded.split_counts == half.sha256
        assert recorded.split_other_counts == _flipped_partition_sha256(half)
        used = [next(c for c in fitted.circuits if c.name == n) for n in recorded.fit_circuits]
        assert recorded.fit_shots == tuple(c.shots for c in used)
        assert recorded.fit_counts_hashes == tuple(circuit_counts_hash(c) for c in used)

    # A selection with an invalid split digest or split parameter gives a fit with no split.
    for key, value in (
        ("split_counts_sha256", "sha256:short"),
        ("split_other_partition_sha256", "sha256:" + "0" * 64),
        ("split_seed", 4),
        ("split_fraction", True),
        ("split_id", "sha256:" + "0" * 64),
    ):
        data = first.select(["readout", "readout_1", "deep_d24_s0"]).to_dict()
        lineage = data["execution"]["options"]["lineage"]
        if key == "split_other_partition_sha256":
            value = lineage["split_counts_sha256"]
        lineage[key] = value
        fit = base.compare(MeasuredCounts.model_validate(data)).fitted_profile().unmodeled_error
        assert (fit.fit.split_id, fit.fit.split_counts, fit.fit.split_other_counts) == (None,) * 3
        assert fit.fit.fit_shots is not None and fit.fit.fit_counts_hashes is not None
