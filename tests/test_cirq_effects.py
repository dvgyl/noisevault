"""Leakage, atom loss and erasure in the Cirq export, against analytic results."""

import contextlib
import warnings

import numpy as np
import pytest
from conftest import require

cirq = require("cirq")

from noisevault.errors import NoiseApproximationWarning, UnsupportedEffect  # noqa: E402
from noisevault.frameworks.cirq import HeraldedErasure  # noqa: E402
from noisevault.profile import Profile  # noqa: E402

q0, q1, q2 = cirq.LineQubit.range(3)
CIRQ = tuple(int(part) for part in cirq.__version__.split(".")[:2])
# From Cirq 1.8 on, a simulator made with noise=model is refused.
simulator_noise = pytest.mark.skipif(CIRQ >= (1, 8), reason="noise=model needs Cirq before 1.8")


def refused_from_cirq_1_8():
    """The context of a call to a simulator made with noise=model: from Cirq 1.8 on, a refusal."""
    if CIRQ >= (1, 8):
        return pytest.raises(UnsupportedEffect, match="the noise of a single moment")
    return contextlib.nullcontext()


def _atoms(*effects: dict, noise: float = 0.0, **gates) -> Profile:
    return Profile.uniform(
        "atoms",
        technology="neutral_atom",
        num_qubits=4,
        one_qubit_error=noise,
        two_qubit_error=noise,
        effects=effects,
        **gates,
    )


def _within_5_sigma(rate: float, expected: float, shots: int) -> None:
    sigma = np.sqrt(max(expected * (1 - expected), 1e-12) / shots)
    assert abs(rate - expected) < 5 * sigma + 1e-12, (rate, expected)


def test_an_unheralded_erasure_leaves_the_exact_mixed_state():
    model = _atoms({"type": "erasure", "gate": "x", "prob": 0.3}).to_cirq()
    rho = cirq.DensityMatrixSimulator().simulate(cirq.Circuit(cirq.X(q0)).with_noise(model))
    # X|0> = |1>; an erasure with probability p leaves (1 - p)|1><1| + p I/2.
    expected = np.diag([0.15, 0.85])
    np.testing.assert_allclose(rho.final_density_matrix, expected, atol=1e-6)


@pytest.mark.parametrize("with_noise", [True, pytest.param(False, marks=simulator_noise)])
@pytest.mark.parametrize("simulator", [cirq.DensityMatrixSimulator, cirq.Simulator])
def test_a_heralded_erasure_heralds_with_its_prob_and_randomizes_the_qubit(simulator, with_noise):
    model = _atoms({"type": "erasure", "gate": "x", "prob": 0.25, "heralded": True}).to_cirq()
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key="m"))
    shots = 600
    if with_noise:
        result = simulator(seed=5).run(circuit.with_noise(model), repetitions=shots)
    else:
        result = simulator(noise=model, seed=5).run(circuit, repetitions=shots)
    herald = result.measurements["herald_erasure_m0_q0"][:, 0].astype(bool)
    bit = result.measurements["m"][:, 0].astype(bool)
    _within_5_sigma(herald.mean(), 0.25, shots)
    assert bit[~herald].all()
    _within_5_sigma(bit[herald].mean(), 0.5, int(herald.sum()))


@pytest.mark.parametrize("simulator", [cirq.DensityMatrixSimulator, cirq.Simulator])
def test_consecutive_heralded_gates_get_a_key_for_each_moment(simulator):
    model = _atoms({"type": "erasure", "gate": "x", "prob": 1.0, "heralded": True}).to_cirq()
    circuit = cirq.Circuit(cirq.X(q0), cirq.X(q0), cirq.measure(q0, key="m"))

    def heralds(sim, circuit) -> dict[str, list]:
        records = sim.run(circuit, repetitions=3).records  # a repeated key gives two instances
        return {key: value.tolist() for key, value in records.items() if key != "m"}

    each_once = {f"herald_erasure_m{moment}_q0": [[[1]]] * 3 for moment in (0, 1)}
    assert heralds(simulator(seed=1), circuit.with_noise(model)) == each_once
    with refused_from_cirq_1_8():
        assert heralds(simulator(noise=model, seed=1), circuit) == each_once


def test_each_qubit_of_a_two_qubit_gate_gets_its_own_herald():
    model = _atoms({"type": "erasure", "gate": "cz", "prob": 0.1, "heralded": True}).to_cirq()
    noisy = cirq.Circuit(cirq.CZ(q0, q1), cirq.CZ(q1, q2)).with_noise(model)
    heralds = [op.gate for op in noisy.all_operations() if isinstance(op.gate, HeraldedErasure)]
    assert [(h.p, h.key) for h in heralds] == [
        (0.1, "herald_erasure_m0_q0"),
        (0.1, "herald_erasure_m0_q1"),
        (0.1, "herald_erasure_m1_q1"),
        (0.1, "herald_erasure_m1_q2"),
    ]


def test_two_heralds_on_one_place_get_distinct_keys():
    model = _atoms(
        {"type": "erasure", "gate": "x", "prob": 0.1, "heralded": True},
        {"type": "erasure", "gate": "x", "prob": 0.2, "heralded": True},
    ).to_cirq()
    noisy = cirq.Circuit(cirq.X(q0)).with_noise(model)
    assert cirq.measurement_key_names(noisy) == {"herald_erasure_m0_q0", "herald_erasure_m0_q0_1"}


def test_readout_loss_acts_before_the_readout_flip_and_the_measurement():
    profile = _atoms(
        {"type": "atom_loss", "on": "readout", "prob": 0.2, "heralded": True}, readout_error=0.1
    )
    noisy = cirq.Circuit(cirq.measure(q0, key="m")).with_noise(profile.to_cirq())
    ops = list(noisy.all_operations())
    assert isinstance(ops[0].gate, HeraldedErasure) and ops[0].gate.key == "herald_atom_loss_m0_q0"
    assert cirq.is_measurement(ops[-1]) and ops[-1].gate.key == "m"
    assert profile.to_cirq(readout=False).noisy_operation(cirq.measure(q0)) == cirq.measure(q0)


def test_a_wait_gate_turns_an_idle_rate_into_a_probability():
    model = _atoms({"type": "erasure", "on": "idle", "rate_per_s": 2e3}).to_cirq()
    wait = cirq.WaitGate(cirq.Duration(micros=100)).on(q0)
    noisy = cirq.Circuit(cirq.X(q0), wait).with_noise(model)
    rho = cirq.DensityMatrixSimulator().simulate(noisy)
    p = 1 - np.exp(-2e3 * 100e-6)
    np.testing.assert_allclose(rho.final_density_matrix, np.diag([p / 2, 1 - p / 2]), atol=1e-6)


def test_cirq_and_stim_agree_on_the_measured_flip_rate():
    stim = require("stim")
    profile = _atoms({"type": "leakage", "gate": "cz", "prob": 0.08}, noise=2e-3)
    circuit = cirq.Circuit(cirq.X(q0), cirq.CZ(q0, q1), cirq.measure(q0, q1, key="m"))
    unmeasured = circuit[:-1].with_noise(profile.to_cirq(readout=False))
    rho = cirq.DensityMatrixSimulator().simulate(unmeasured)
    probs = np.real(np.diag(rho.final_density_matrix))
    noisy = profile.to_stim(stim.Circuit("X 0\nCZ 0 1\nM 0 1"), readout="none")
    flips = noisy.compile_sampler(seed=6).sample(400_000)
    # The Pauli twirl keeps the flip rates of each qubit in Z, so both give the same marginals.
    _within_5_sigma(flips[:, 0].mean(), probs[2] + probs[3], 400_000)
    _within_5_sigma(flips[:, 1].mean(), probs[1] + probs[3], 400_000)


def test_the_report_states_how_each_effect_is_treated():
    model = _atoms(
        {"type": "erasure", "gate": "cz", "prob": 0.01, "heralded": True},
        {"type": "atom_loss", "on": "readout", "prob": 0.01},
        {"type": "erasure", "on": "idle", "rate_per_s": 10.0},
        {"type": "crosstalk_zz", "on": "idle", "strength_hz": 1e3},
    ).to_cirq(readout=False)
    lines = model.report.summary().splitlines()
    (exact,) = [line for line in lines if line.startswith("exact")]
    assert "effect erasure on cz: a heralded erasure (the qubit becomes I/2)" in exact
    assert "effect erasure on idle: an erasure (the qubit becomes I/2)" in exact
    (omitted,) = [line for line in lines if line.startswith("omitted")]
    assert "effect atom_loss on readout (the cirq export adds no readout error)" in omitted
    assert "effect crosstalk_zz on idle," in omitted


def test_an_idle_erasure_on_a_qubit_with_relaxation_is_approximated():
    effect = {"type": "erasure", "on": "idle", "rate_per_s": 1e6, "allow": "exact"}
    with pytest.raises(UnsupportedEffect, match="after the relaxation of each idle time"):
        _atoms(effect, t1_us=1, t2_us=2).to_cirq()
    # The export applies all relaxation of a wait first. Two waits of half the time thus give
    # another state: the order matters, so the report does not call the effect exact.
    model = _atoms({**effect, "allow": "approximate"}, t1_us=1, t2_us=2).to_cirq()
    assert "approximated: effect erasure on idle" in model.report.summary()

    def excited(*nanos: int) -> float:
        waits = [cirq.WaitGate(cirq.Duration(nanos=t)).on(q0) for t in nanos]
        rho = cirq.DensityMatrixSimulator().simulate(cirq.Circuit(waits).with_noise(model))
        return float(rho.final_density_matrix[1, 1].real)

    # One wait of T1: relaxation keeps |0>, then the erasure gives p / 2 with p = 1 - 1/e.
    assert excited(1000) == pytest.approx((1 - np.exp(-1)) / 2, abs=1e-6)
    assert excited(500, 500) < excited(1000) - 0.04
    _atoms(effect).to_cirq()  # without T1 and T2, the erasure alone is exact


def test_approximated_atom_loss_does_not_meet_allow_exact():
    effect = {"type": "atom_loss", "gate": "cz", "prob": 0.01, "allow": "exact"}
    with pytest.raises(UnsupportedEffect, match="the cirq export approximates it as an erasure"):
        _atoms(effect).to_cirq()


def test_leakage_counted_in_a_locus_record_adds_nothing_there():
    data = _atoms({"type": "leakage", "gate": "cz", "prob": 0.05}, noise=1e-3).to_dict()
    data["calibrations"] = [{"gate": "cz", "qubits": [0, 1], "includes": ["leakage"]}]
    model = Profile.from_dict(data).to_cirq()
    noisy = cirq.Circuit(cirq.CZ(q0, q1), cirq.CZ(q1, q2)).with_noise(model)
    depolarized = [
        op.qubits for op in noisy.all_operations() if isinstance(op.gate, cirq.DepolarizingChannel)
    ]
    assert depolarized == [(q1,), (q2,)]
    assert "loci whose record lists leakage" in model.report.summary()


def test_herald_keys_skip_the_circuits_own_keys():
    model = _atoms({"type": "erasure", "gate": "x", "prob": 0.1, "heralded": True}).to_cirq()
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key="herald_erasure_m0_q0"))
    keys = cirq.measurement_key_names(circuit.with_noise(model))
    assert keys == {"herald_erasure_m0_q0", "herald_erasure_m0_q0_1"}


def test_run_refuses_a_measurement_only_circuit_that_it_would_simulate_one_time():
    profile = _atoms({"type": "erasure", "on": "readout", "prob": 0.5, "heralded": True})
    circuit = cirq.Circuit(cirq.measure(q0, key="m"))
    model = profile.to_cirq()
    noisy = circuit.with_noise(model)  # no error here, and the next call reuses the result
    if CIRQ < (1, 8):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kept = cirq.Simulator(noise=model, seed=1).simulate(circuit)
        assert "herald_erasure_m0_q0" in kept.measurements
        refusal = "one simulation"
    else:
        refusal = "the noise of a single moment"
        with pytest.raises(UnsupportedEffect, match=refusal):
            cirq.Simulator(noise=model, seed=1).simulate(circuit)
    for simulator in (cirq.Simulator, cirq.DensityMatrixSimulator):
        for _ in range(2):  # the second call reuses the noisy circuit and must refuse again
            with pytest.raises(UnsupportedEffect, match=refusal) as refused:
                simulator(noise=model, seed=1).run(circuit, repetitions=5)
            assert "with_noise" in refused.value.hint
    result = cirq.Simulator(seed=1).run(noisy, repetitions=2000)
    _within_5_sigma(result.measurements["herald_erasure_m0_q0"].mean(), 0.5, 2000)
    _within_5_sigma(result.measurements["m"].mean(), 0.25, 2000)  # an erasure gives 1 half the time


@pytest.mark.parametrize("gate", ["measure", "reset"])
def test_an_effect_on_measure_or_reset_is_omitted_with_the_target_to_use(gate):
    data = _atoms().to_dict()
    data["gates"][gate] = {}
    data["effects"] = [{"type": "erasure", "gate": gate, "prob": 0.5}]
    model = Profile.from_dict(data).to_cirq()
    assert f"use on: readout or on: idle, not gate: {gate}" in model.report.summary()
    data["effects"][0]["allow"] = "exact"
    with pytest.raises(UnsupportedEffect, match="use on: readout"):
        Profile.from_dict(data).to_cirq()


def test_a_gate_with_typical_noise_takes_the_effects_of_the_typical_gate():
    data = _atoms({"type": "erasure", "gate": "cz", "prob": 0.2, "heralded": True}).to_dict()
    data["gates"] = {"h": data["gates"]["h"], "cz": data["gates"]["cz"]}
    model = Profile.from_dict(data).to_cirq()
    with pytest.warns(NoiseApproximationWarning, match="noise of cz"):
        noisy = cirq.Circuit(cirq.CNOT(q0, q1)).with_noise(model)
    assert cirq.measurement_key_names(noisy) == {"herald_erasure_m0_q0", "herald_erasure_m0_q1"}


def test_a_certain_heralded_erasure_leaves_the_mixed_state():
    model = _atoms({"type": "erasure", "gate": "x", "prob": 1.0, "heralded": True}).to_cirq()
    noisy = cirq.Circuit(cirq.X(q0)).with_noise(model)
    out = cirq.DensityMatrixSimulator(seed=1).simulate(noisy)
    np.testing.assert_allclose(out.final_density_matrix, np.eye(2) / 2, atol=1e-6)
    assert out.measurements["herald_erasure_m0_q0"].tolist() == [1]


def test_a_herald_from_noisy_operation_skips_the_key_of_its_operation():
    model = _atoms({"type": "erasure", "on": "readout", "prob": 1.0, "heralded": True}).to_cirq()
    noisy = cirq.Circuit(model.noisy_operation(cirq.measure(q0, key="herald_erasure_q0")))
    assert cirq.measurement_key_names(noisy) == {"herald_erasure_q0", "herald_erasure_q0_1"}
    result = cirq.Simulator(seed=1).run(noisy, repetitions=3)
    assert result.measurements["herald_erasure_q0_1"].tolist() == [[1]] * 3
