from __future__ import annotations

import numpy as np
import pytest

from noisevault.counts import PlannedCircuit, program_hash
from noisevault.design import (
    Price,
    _variances,
    design,
    information,
    permute_circuits,
    select_paid_tests,
)
from noisevault.errors import NoiseVaultError
from noisevault.profile import Profile
from noisevault.reference import Op
from noisevault.suite import role, suite


@pytest.fixture(scope="module")
def device() -> Profile:
    return Profile.uniform(
        "pair",
        technology="trapped_ion",
        num_qubits=2,
        one_qubit_error=5e-4,
        two_qubit_error=8e-3,
        readout_error=5e-3,
    )


@pytest.fixture(scope="module")
def circuits(device: Profile) -> tuple:
    return suite(device)


def test_a_deeper_circuit_tells_more_about_the_gate_factor(device, circuits):
    by_name = {c.name: c for c in circuits}
    family = sorted(
        (c for c in circuits if c.name.startswith("deep_") and c.name.endswith("_s0")),
        key=lambda c: len(c.ops),
    )
    found = [information(device, c, gate_factor=1.0)[0, 0] for c in family]
    assert found == sorted(found)
    assert found[-1] > 1.5 * found[0]
    assert information(device, by_name["readout"])[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert information(device, by_name["readout"])[1, 1] > 0


def test_the_information_is_a_symmetric_matrix_with_no_negative_eigenvalue(device, circuits):
    for circuit in circuits[:6]:
        info = information(device, circuit)
        assert info == pytest.approx(info.T)
        assert np.linalg.eigvalsh(info).min() >= -1e-9


def test_a_design_keeps_the_readout_circuits_and_a_test_circuit_within_the_budget(device, circuits):
    price = Price(task=0.30, shot=0.08)
    found = design(device, circuits, budget=320.0, price=price)

    names = [c.name for c in found.circuits]
    assert {"readout", "readout_1"} <= set(names)
    assert sum(role(name) == "test_near" for name in names) == 1
    assert any(name.startswith(("deep_", "pair", "qubit")) for name in names)
    assert found.cost == pytest.approx(price.cost(len(names), found.shots))
    assert found.cost <= 320.0
    assert price.cost(len(names), found.shots + 1) > 320.0
    assert 0 < found.gate_error < 0.2
    assert 0 < found.readout_error


def test_a_larger_budget_gives_a_smaller_predicted_error(device, circuits):
    price = Price(task=0.30, shot=0.0235, one_task=True)
    small = design(device, circuits, budget=100.0, price=price)
    large = design(device, circuits, budget=400.0, price=price)

    assert large.gate_error < small.gate_error
    assert large.cost <= 400.0


def test_one_task_for_all_circuits_pays_the_task_price_one_time():
    assert Price(0.30, 0.01, one_task=True).cost(5, 100) == pytest.approx(5.30)
    assert Price(0.30, 0.01).cost(5, 100) == pytest.approx(6.50)


def test_a_budget_below_the_smallest_design_is_refused(device, circuits):
    with pytest.raises(NoiseVaultError, match="does not pay 100 shots"):
        design(device, circuits, budget=5.0, price=Price(task=0.30, shot=0.08))


def _two_x_gates(readout_error: float) -> np.ndarray:
    profile = Profile.uniform(
        "one",
        technology="superconducting",
        num_qubits=1,
        one_qubit_error=0.01,
        readout_error=readout_error,
    )
    circuit = PlannedCircuit(name="xs", qubits=(0,), ops=(Op("x", (0,)), Op("x", (0,))))
    return information(profile, circuit)


def test_one_binary_probability_identifies_neither_factor():
    for readout_error in (1e-9, 1e-3, 0.01):
        assert _variances(_two_x_gates(readout_error)) == (None, None)


def test_a_factor_with_zero_information_leaves_the_other_factor_identified():
    gate, readout = _variances(np.array([[0.02, 0.0], [0.0, 0.0]]))
    assert gate == pytest.approx(50.0) and readout is None
    gate, readout = _variances(np.array([[0.0, 0.0], [0.0, 0.01]]))
    assert gate is None and readout == pytest.approx(100.0)
    gate, readout = _variances(np.array([[2.0, 1e-5], [1e-5, 1e-9]]))
    assert gate is not None and readout is not None
    assert gate == pytest.approx(1e-9 / (2e-9 - 1e-10))


def test_a_design_keeps_to_a_limit_of_circuits_and_of_total_shots(device, circuits):
    price = Price(task=0.30, shot=0.001, one_task=True)

    found = design(device, circuits, budget=50.0, price=price, max_circuits=5, max_total_shots=2000)

    assert len(found.circuits) <= 5
    assert len(found.circuits) * found.shots <= 2000
    with pytest.raises(NoiseVaultError, match="limit of 3 circuits"):
        design(device, circuits, budget=50.0, price=price, max_circuits=3)
    with pytest.raises(NoiseVaultError, match="limit of 300 shots"):
        design(device, circuits, budget=50.0, price=price, max_total_shots=300)


def test_task_fees_above_the_budget_pay_no_shots_also_when_shots_are_free(device, circuits):
    with pytest.raises(NoiseVaultError, match="does not pay 100 shots"):
        design(device, circuits, budget=1.0, price=Price(task=0.30, shot=0.0))


def test_a_profile_with_no_readout_error_gives_the_readout_axis_zero_information():
    profile = Profile.uniform(
        "one", technology="superconducting", num_qubits=1, one_qubit_error=0.01
    )
    circuit = PlannedCircuit(name="xs", qubits=(0,), ops=(Op("x", (0,)), Op("x", (0,))))

    info = information(profile, circuit)

    assert info[0, 0] > 0
    assert info[0, 1] == info[1, 0] == info[1, 1] == 0
    gate, readout = _variances(info)
    assert gate == pytest.approx(1 / info[0, 0]) and readout is None


def test_max_shots_limits_the_shots_of_each_circuit(device, circuits):
    found = design(
        device, circuits, budget=1000.0, price=Price(task=0.0, shot=0.001), max_shots=500
    )
    assert found.shots == 500


def test_a_design_leaves_out_each_circuit_above_10_qubits(device, circuits):
    wide = PlannedCircuit(name="clifford_n20_d3", qubits=tuple(range(20)), ops=())
    narrow_tests = sum(role(c.name) in ("test_near", "test_far") for c in circuits)
    price = Price(task=0.30, shot=0.08)

    found = design(device, (*circuits, wide), budget=320.0, price=price, tests=narrow_tests)

    assert role(wide.name) == "test_far"
    assert wide.name not in [c.name for c in found.circuits]
    assert any(role(c.name) == "test_far" for c in found.circuits)
    with pytest.raises(NoiseVaultError, match=f"fewer than tests={narrow_tests + 1}"):
        design(device, (*circuits, wide), budget=320.0, price=price, tests=narrow_tests + 1)


def test_tests_shortfall_raises_and_zero_tests_is_preserved(device, circuits):
    price = Price(task=0.30, shot=0.01, one_task=True)

    zero = design(device, circuits, budget=50.0, price=price, tests=0)
    assert all(role(c.name) == "train" for c in zero.circuits)
    assert zero.identified

    with pytest.raises(NoiseVaultError, match="negative"):
        design(device, circuits, budget=50.0, price=price, tests=-1)

    only_one_test = [c for c in circuits if role(c.name) == "train" or c.name == "ghz_chain"]
    duplicated = [*only_one_test, next(c for c in circuits if c.name == "ghz_chain")]
    with pytest.raises(NoiseVaultError, match="only 1 test circuits, fewer than tests=2"):
        design(device, duplicated, budget=50.0, price=price, tests=2)


def test_full_training_set_identifies_both_factors_and_records_factor_circuits(device, circuits):
    price = Price(task=0.30, shot=0.01, one_task=True)
    found = design(device, circuits, budget=100.0, price=price, tests=2)

    assert found.identified
    assert found.gate_error is not None and found.readout_error is not None
    assert "readout" in found.readout_circuits
    assert "readout" not in found.gate_circuits
    assert any(name.startswith("deep_") for name in found.gate_circuits)

    no_readout = Profile.uniform(
        "no_ro",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=1e-3,
        two_qubit_error=1e-2,
    )
    partial = design(no_readout, suite(no_readout), budget=100.0, price=price, tests=1)
    assert partial.gate_error is not None
    assert partial.readout_error is None
    assert not partial.identified
    assert partial.readout_circuits == ()

    one = Profile.uniform(
        "one", technology="superconducting", num_qubits=1, one_qubit_error=0.01, readout_error=0.01
    )
    xs = PlannedCircuit(name="pair0_d2_s0", qubits=(0,), ops=(Op("x", (0,)), Op("x", (0,))))
    rank1 = design(one, (xs,), budget=50.0, price=price, tests=0)
    assert rank1.gate_error is None and rank1.readout_error is None
    assert not rank1.identified


@pytest.fixture(scope="module")
def fresh(device: Profile) -> tuple:
    return suite(device, fresh=7)


def test_paid_tests_are_the_middle_fixed_test_and_the_fresh_test_of_the_same_depth(circuits, fresh):
    fixed, new = select_paid_tests(circuits, fresh)

    deep = sorted(
        (c for c in circuits if c.name.startswith("deep_") and c.name.endswith("_s2")),
        key=lambda c: int(c.name.split("_d")[1].split("_")[0]),
    )
    assert fixed == deep[(len(deep) - 1) // 2]
    assert new.name == fixed.name.replace("_s2", "_f7")
    assert len(new.qubits) == len(fixed.qubits)
    assert program_hash(new) != program_hash(fixed)
    assert select_paid_tests(circuits, fresh) == (fixed, new)


def test_a_fresh_test_with_the_fixed_program_is_rejected_for_the_next_depth(circuits, fresh):
    fixed, same_depth = select_paid_tests(circuits, fresh)
    assert (fixed.name, same_depth.name) == ("deep_d24_s2", "deep_d24_f7")
    # Depths 16 and 32 are one step from 24 on the grid. The copy of the fixed program at 24
    # does not qualify, and of the two steps the shallower one wins.
    renamed = {
        "deep_d24_f7": fixed.model_copy(update={"name": "deep_d24_f7"}),
        "deep_d12_f7": next(c for c in fresh if c.name == "deep_d12_f7"),
        "deep_d48_f7": next(c for c in fresh if c.name == "deep_d48_f7"),
    }
    changed = (
        renamed["deep_d24_f7"],
        renamed["deep_d48_f7"].model_copy(update={"name": "deep_d32_f7"}),
        renamed["deep_d12_f7"].model_copy(update={"name": "deep_d16_f7"}),
    )

    _, new = select_paid_tests(circuits, changed)

    assert new.name == "deep_d16_f7"
    with pytest.raises(NoiseVaultError, match="with another program"):
        select_paid_tests(circuits, changed[:1])


def test_a_fresh_test_more_than_one_depth_step_away_does_not_qualify(circuits, fresh):
    fixed, _ = select_paid_tests(circuits, fresh)
    far = tuple(c for c in fresh if not c.name.endswith("_f7") or c.name == "deep_d48_f7")
    assert fixed.name == "deep_d24_s2"

    with pytest.raises(NoiseVaultError, match="no deep test on 2 qubits within one depth step"):
        select_paid_tests(circuits, far)


def test_a_tie_of_depth_goes_to_the_first_circuit_name(circuits, fresh):
    _, new = select_paid_tests(circuits, fresh)
    other = new.model_copy(update={"name": new.name.replace("_f7", "_f3")})

    _, chosen = select_paid_tests(circuits, (*fresh, other))

    assert chosen.name == other.name


def test_paid_tests_need_a_fixed_test_of_the_width(circuits, fresh):
    with pytest.raises(NoiseVaultError, match="no test circuit of seed 2 on 3 qubits"):
        select_paid_tests(circuits, fresh, width=3)
    no_fixed = tuple(c for c in circuits if not c.name.endswith("_s2"))
    with pytest.raises(NoiseVaultError, match="no test circuit of seed 2"):
        select_paid_tests(no_fixed, fresh)


def test_a_permutation_of_circuits_is_reproducible_and_reversible(circuits):
    permuted, permutation, inverse = permute_circuits(circuits, 11)

    assert sorted(permutation) == list(range(len(circuits)))
    assert permuted == tuple(circuits[i] for i in permutation)
    assert tuple(permuted[inverse[j]] for j in range(len(circuits))) == tuple(circuits)
    assert permute_circuits(circuits, 11) == (permuted, permutation, inverse)
    assert permute_circuits(circuits, 12)[1] != permutation
    assert permute_circuits((), 1) == ((), (), ())
    with pytest.raises(NoiseVaultError, match="seed -1 is negative"):
        permute_circuits(circuits, -1)
