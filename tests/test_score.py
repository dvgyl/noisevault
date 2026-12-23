from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import noisevault as nv
from noisevault.cli import app
from noisevault.counts import (
    MeasuredCounts,
    PlannedCircuit,
    counts_lineage,
    load_counts,
    plan,
    simulate,
)
from noisevault.errors import CountsError
from noisevault.profile import Profile
from noisevault.reference import Op, probabilities
from noisevault.score import (
    LEVEL,
    LeftOut,
    _grouped,
    age_text,
    paired,
    probe_report,
    rank,
    rule_phrase,
    rule_test,
    score,
)
from noisevault.suite import role, suite

KINGSTON = "ibm_kingston@2026-04-15"
RUN_AT = datetime(2026, 4, 16, 9, 30, tzinfo=UTC)
HOURS_3 = timedelta(hours=3)
slow = pytest.mark.skipif(
    os.environ.get("NOISEVAULT_SLOW") != "1", reason="set NOISEVAULT_SLOW=1 to run (2 minutes)"
)
runner = CliRunner()


def scaled(profile: Profile, gate: float | None = None, readout: float | None = None) -> Profile:
    factors = {k: {"factor": v} for k, v in (("gates", gate), ("readout", readout)) if v}
    return profile.model_copy(update={"unmodeled_error": factors})


def one_qubit(readout_error: float | None) -> Profile:
    return Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=1,
        one_qubit_error=0.01,
        readout_error=readout_error,
    )


def toy_one_qubit() -> Profile:
    return Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=1,
        one_qubit_error=0.01,
        readout_error=0.02,
    )


FLIPS = (PlannedCircuit(name="flips", qubits=(0,), ops=(Op("x", (0,)),) * 9),)


def written(profile: Profile, circuits: Sequence[tuple[str, dict[str, int]]]) -> MeasuredCounts:
    """Counts of circuits with no ops on qubit 0, bound to ``profile``."""
    return MeasuredCounts.model_validate(
        {
            "nv_counts": "1.0",
            "source": "simulated",
            "profile": {"id": profile.id, "fingerprint": profile.calibration_fingerprint},
            "backend": profile.device.name,
            "run_at": RUN_AT.isoformat(),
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
                    "qubits": [0],
                    "ops": [],
                    "shots": sum(counts.values()),
                    "counts": counts,
                }
                for name, counts in circuits
            ],
        }
    )


def kingston_counts(shots: int = 4000, seed: int = 1) -> MeasuredCounts:
    kingston = nv.load(KINGSTON)
    truth = scaled(kingston, 1.8, 1.3)
    return simulate(truth, plan(kingston), shots=shots, seed=seed, run_at=RUN_AT)


def test_scores_equal_the_formulas_on_one_qubit() -> None:
    profile = one_qubit(0.1)
    counts = written(profile, [("readout", {"0": 70, "1": 30}), ("again", {"0": 9, "1": 1})])
    result = score(profile, counts)
    p = np.array([0.9, 0.1])
    for c, (n0, n1) in zip(result.circuits, [(70, 30), (9, 1)], strict=True):
        f = np.array([n0, n1]) / (n0 + n1)
        assert c.probabilities == pytest.approx(p, abs=1e-15)
        assert c.log_score == pytest.approx(f @ np.log(p), abs=1e-12)
        assert c.quadratic_score == pytest.approx(2 * f @ p - p @ p, abs=1e-12)
        assert c.excess == pytest.approx(f @ np.log(f / p), abs=1e-12)
        assert c.ruled_out == 0
    assert result.shots == 110
    assert result.log_score == pytest.approx((79 * math.log(0.9) + 31 * math.log(0.1)) / 110)
    expected = (100 * result.circuits[0].excess + 10 * result.circuits[1].excess) / 110
    assert result.excess == pytest.approx(expected, abs=1e-12)
    assert result.same_calibration and result.calibration_age is None


def test_paired_equals_the_formulas_on_one_qubit() -> None:
    a, b = one_qubit(0.1), one_qubit(0.2)
    counts = written(a, [("readout", {"0": 70, "1": 30}), ("again", {"0": 9, "1": 1})])
    test = paired(score(a, counts), score(b, counts))
    pa, pb = np.array([0.9, 0.1]), np.array([0.8, 0.2])
    for rule, s in (
        (test.log, np.log),
        (test.quadratic, lambda p: 2 * p - p @ p),
    ):
        d = s(pa) - s(pb)
        total = variance = 0.0
        for n in (np.array([70, 30]), np.array([9, 1])):
            f = n / n.sum()
            total += n @ d
            variance += n.sum() * (f @ d**2 - (f @ d) ** 2)
        z = total / math.sqrt(variance)
        assert rule.outcome == "tested"
        assert rule.difference == pytest.approx(total / 110, abs=1e-12)
        assert rule.standard_error == pytest.approx(math.sqrt(variance) / 110, abs=1e-12)
        assert rule.z == pytest.approx(z, abs=1e-12)
        assert rule.p_value == pytest.approx(math.erfc(abs(z) / math.sqrt(2)), abs=1e-12)
        assert rule.better == "neither"
        assert rule.reason == (
            "diagnostic_only" if rule.p_value < 0.05 else "insufficient_evidence"
        )
        assert rule.to_dict()["diagnostic"] == "approximate_normal"
    assert test.log.difference < 0 and test.better == "neither"


def test_the_true_model_scores_higher_than_a_wrong_one() -> None:
    kingston = nv.load(KINGSTON)
    counts = simulate(scaled(kingston, 1.8), plan(kingston), shots=200_000, seed=3, run_at=RUN_AT)
    truth, wrong = score(scaled(kingston, 1.8), counts), score(kingston, counts)
    assert truth.log_score > wrong.log_score
    assert truth.quadratic_score > wrong.quadratic_score
    assert truth.excess < wrong.excess
    assert truth.p_value > 0.05 > wrong.p_value
    test = paired(truth, wrong)
    assert test.log.difference > 0 and test.log.p_value < 0.05
    assert test.better == "neither" and test.log.reason == "diagnostic_only"


def test_excess_of_the_true_model_is_shot_noise() -> None:
    counts = kingston_counts()
    truth = score(scaled(nv.load(KINGSTON), 1.8, 1.3), counts)
    assert 0 < truth.excess < truth.excess_noise_95
    assert 0 < truth.excess_noise_mean < truth.excess_noise_95
    assert truth.p_value > 0.05
    again = score(scaled(nv.load(KINGSTON), 1.8, 1.3), counts)
    assert again.p_value == truth.p_value and again.excess_noise_95 == truth.excess_noise_95


def test_a_profile_of_another_date_and_device_scores_the_counts() -> None:
    counts = kingston_counts()
    kingston = nv.load(KINGSTON)
    later = kingston.model_copy(
        update={"device": kingston.device.model_copy(update={"calibrated_at": RUN_AT + HOURS_3})}
    )
    result = score(later, counts)
    assert result.calibration_age == -HOURS_3 and age_text(result) == "-3 h"
    assert result.same_device
    fez = score(nv.load("ibm_fez"), counts)
    assert not fez.same_calibration and not fez.same_device and age_text(fez) == "other device"
    assert math.isfinite(fez.quadratic_score)


def test_a_wrong_reading_on_a_qubit_with_readout_error_0_rules_out_the_profile() -> None:
    exact, honest = one_qubit(0.0), one_qubit(0.05)
    counts = written(exact, [("readout", {"0": 95, "1": 5})])
    ruled = score(exact, counts)
    assert ruled.ruled_out == 5 and ruled.circuits[0].ruled_out == 5
    assert ruled.log_score == -math.inf and ruled.excess == math.inf and ruled.p_value == 0
    assert ruled.to_dict()["log_score"] is None and ruled.to_dict()["excess"] is None
    test = paired(ruled, score(honest, counts))
    assert test.log.outcome == "ruled_out" and test.log.z is None and test.log.better == "neither"
    assert test.log.reason == "a_ruled_out" and test.log.difference is None
    assert test.quadratic.outcome == "tested" and math.isfinite(test.quadratic.z or math.nan)
    assert test.quadratic.better == "neither"
    assert test.better == "neither"
    json.dumps(test.to_dict(), allow_nan=False)


@pytest.mark.parametrize("ruled_first", [True, False])
def test_a_ruled_out_forecast_is_named_in_either_input_order(ruled_first: bool) -> None:
    exact, honest = one_qubit(0.0), one_qubit(0.05)
    counts = written(exact, [("readout", {"0": 95, "1": 5})])
    ruled, kept = score(exact, counts), score(honest, counts)
    a, b = (ruled, kept) if ruled_first else (kept, ruled)

    test = paired(a, b)

    reason = "a_ruled_out" if ruled_first else "b_ruled_out"
    assert test.log.outcome == "ruled_out" and test.log.reason == reason
    assert test.better == test.log.better == test.quadratic.better == "neither"
    names = ("zero", "honest") if ruled_first else ("honest", "zero")
    text = test.summary(names)
    assert (
        "log score: zero is ruled out: it gives probability 0 to 5 measured shots. This does not"
        " show that honest is accurate" in " ".join(text.split())
    )
    assert "verdict: none, zero is ruled out" in text
    assert rule_phrase(test.log, test, *names).startswith("zero is ruled out")
    data = test.to_dict()
    assert data["log"]["reason"] == data["reason"] == reason
    assert data["log"]["difference"] is None and data["better"] == "neither"
    assert data["quadratic"]["better"] == "neither"


def test_with_both_models_ruled_out_the_log_difference_is_undefined() -> None:
    counts = written(one_qubit(0.0), [("readout", {"0": 90, "1": 10})])
    zero = score(one_qubit(0.0), counts)
    none = score(one_qubit(None), counts)
    test = paired(zero, none)
    assert test.log.outcome == "both_ruled_out" and test.log.better == "neither"
    assert test.log.reason == "both_ruled_out" and test.log.difference is None
    assert test.to_dict()["log"]["difference"] is None
    assert test.quadratic.outcome == "identical" and test.better == "neither"
    assert "both models are ruled out" in test.summary(("zero", "none"))


def test_identical_models_give_no_difference() -> None:
    profile = one_qubit(0.1)
    counts = written(profile, [("readout", {"0": 70, "1": 30})])
    test = paired(score(profile, counts), score(profile, counts))
    assert test.log.outcome == test.quadratic.outcome == "identical"
    assert test.log.z is None and test.better == "neither"


def test_shots_with_one_outcome_still_test_models_that_expect_another_outcome() -> None:
    # 100 of 100 shots read 0. That is more likely with a readout error of 0.1 than of 0.2.
    counts = written(one_qubit(0.1), [("readout", {"0": 100})])
    test = paired(score(one_qubit(0.1), counts), score(one_qubit(0.2), counts))
    assert test.log.outcome == "tested"
    assert test.log.z is not None and test.log.z > 3
    assert test.better == "neither" and test.log.reason == "diagnostic_only"
    # The outcome 1 has no shot. Its part of the variance is (0 + 3) / 100 times its squared
    # deviation from the mean score difference.
    d0, d1 = math.log(0.9 / 0.8), math.log(0.1 / 0.2)
    error = math.sqrt(100 * 0.03 * (d1 - d0) ** 2)
    assert test.log.z == pytest.approx(100 * d0 / error, rel=1e-9)
    assert test.quadratic.outcome == "tested" and test.quadratic.difference != 0


def test_the_log_rule_gives_no_test_when_one_model_excludes_an_outcome_the_other_expects() -> None:
    counts = written(one_qubit(0.1), [("readout", {"0": 100})])
    test = paired(score(one_qubit(0.1), counts), score(one_qubit(0.0), counts))
    assert test.log.outcome == "unbounded" and test.log.z is None
    assert test.log.reason == "support_conflict"
    # The conflict is on the outcome 1, which no shot showed. Each shot read 0.
    assert test.log.difference == pytest.approx(math.log(0.9), rel=1e-12)
    assert test.quadratic.outcome == "tested"
    # The quadratic rule never decides for the log rule.
    assert test.better == test.log.better == "neither"


def two_qubits(error_0: float, error_1: float) -> Profile:
    """Two qubits with a symmetric readout error each."""
    data = Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.01,
        two_qubit_error=0.02,
        readout_error=0.1,
    ).to_dict()
    data["qubits"] = [
        {"index": q, "readout": {"p1_given_0": e, "p0_given_1": e}}
        for q, e in enumerate((error_0, error_1))
    ]
    return Profile.model_validate(data)


def test_a_rare_outcome_that_few_runs_show_does_not_make_the_test_reject_too_often() -> None:
    # Both models have the same expected log score under these true probabilities. Model b
    # gives the rare outcome of qubit 0 almost no probability, and most runs do not show it.
    a, b = two_qubits(0.001, 0.1), two_qubits(1e-12, 0.10001)
    truth = (4.8276755196e-5, 0.100004999926)
    rng = np.random.default_rng(42)
    runs, alarms = 300, 0
    for _ in range(runs):
        ones = [int(rng.binomial(2000, p)) for p in truth]
        counts = written(a, [("q0", {"0": 2000 - ones[0], "1": ones[0]})]).model_copy(
            update={
                "circuits": [
                    {"name": f"q{q}", "qubits": [q], "ops": [], "shots": 2000, "counts": found}
                    for q, found in enumerate({"0": 2000 - k, "1": k} for k in ones)
                ]
            }
        )
        test = paired(score(a, counts), score(b, counts)).log
        assert test.better == "neither"
        assert test.p_value is not None and math.isfinite(test.p_value)
        alarms += test.p_value < LEVEL
    assert alarms == 0


def test_an_outcome_that_both_models_call_almost_impossible_does_not_give_a_false_verdict() -> None:
    # Both models have the same expected log score under these true probabilities. Qubit 1
    # reads wrong in 1 of 20,000 shots, and model a gives that outcome almost no probability.
    a, b = two_qubits(2e-8, 1e-8 * math.exp(-700)), two_qubits(1e-8, 1e-8)
    truth = (0.05, 4.951051361071759e-5)
    rng = np.random.default_rng(42)
    runs, alarms = 300, 0
    for _ in range(runs):
        ones = [int(rng.binomial(2000, p)) for p in truth]
        counts = written(a, [("q0", {"0": 2000})]).model_copy(
            update={
                "circuits": [
                    {"name": f"q{q}", "qubits": [q], "ops": [], "shots": 2000, "counts": found}
                    for q, found in enumerate({"0": 2000 - k, "1": k} for k in ones)
                ]
            }
        )
        test = paired(score(a, counts), score(b, counts)).log
        assert test.better == "neither"
        assert test.p_value is not None and math.isfinite(test.p_value)
        alarms += test.p_value < LEVEL
    assert alarms == 0


def test_a_model_far_from_shots_with_one_outcome_loses_the_test() -> None:
    # 10,000 of 10,000 shots read 0. A readout error of 0.1 is then very unlikely.
    near, far = one_qubit(1e-12), one_qubit(0.1)
    counts = written(near, [("readout", {"0": 10_000})])
    test = paired(score(near, counts), score(far, counts))
    assert test.log.outcome == "tested" and test.log.better == "neither"
    assert test.log.reason == "diagnostic_only" and test.log.difference > 0
    assert test.log.z is not None and test.log.z > 10


def test_rare_outcomes_of_a_circuit_count_as_one_outcome_in_the_log_rule() -> None:
    measured = np.array([1990, 10, 0, 0])
    a = np.array([0.99, 0.0098, 1.5e-4, 5e-5])
    b = np.array([0.99, 0.0099, 2e-5, 8e-5])
    grouped = _grouped(measured, a, b)
    assert [list(part) for part in grouped] == [
        [1990, 10, 0],
        [0.99, 0.0098, pytest.approx(2e-4)],
        [0.99, 0.0099, pytest.approx(1e-4)],
    ]
    one_rare = _grouped(np.array([1990, 10, 0]), a[:3], b[:3])
    assert len(one_rare[0]) == 3


def test_a_very_small_probability_gives_a_finite_excess() -> None:
    profile = two_qubits(1e-320, 0.1)
    counts = written(profile, [("readout", {"0": 99, "1": 1})])
    forecast = score(profile, counts)
    assert forecast.ruled_out == 0
    assert forecast.excess == pytest.approx(7.3122708746, rel=1e-9)
    assert math.isfinite(forecast.excess_noise_95)


def test_split_refuses_a_circuit_with_more_shots_than_the_sampler_divides() -> None:
    counts = written(one_qubit(0.1), [("readout", {"0": 900_000_000, "1": 100_000_000})])
    with pytest.raises(CountsError, match="split divides at most 999999999 shots"):
        counts.split(0.5, seed=0)


def test_paired_refuses_forecasts_of_different_counts_or_circuits() -> None:
    profile = one_qubit(0.1)
    first = written(profile, [("readout", {"0": 70, "1": 30}), ("again", {"0": 9, "1": 1})])
    second = written(profile, [("readout", {"0": 71, "1": 29}), ("again", {"0": 9, "1": 1})])
    with pytest.raises(CountsError, match="different counts"):
        paired(score(profile, first), score(profile, second))
    with pytest.raises(CountsError, match="different circuits"):
        paired(score(profile, first), score(profile, first, circuits=["again"]))


def test_score_of_named_circuits_only() -> None:
    profile = one_qubit(0.1)
    counts = written(profile, [("readout", {"0": 70, "1": 30}), ("again", {"0": 9, "1": 1})])
    result = profile.score(counts, circuits=["again"])
    assert [c.name for c in result.circuits] == ["again"] and result.shots == 10
    with pytest.raises(CountsError, match="no circuit 'agian'"):
        score(profile, counts, circuits=["agian"])


def test_a_profile_that_cannot_simulate_a_circuit_is_refused() -> None:
    counts = kingston_counts()
    with pytest.raises(CountsError, match="circuit ghz_chain") as info:
        score(one_qubit(0.1), counts)
    # The error keeps its first cause, so a caller can give both classes.
    assert type(info.value.__cause__).__name__ == "LayoutError"


def test_select_keeps_the_named_circuits_in_run_order() -> None:
    counts = kingston_counts()
    chosen = counts.select(["readout", "ghz_chain"])
    assert [c.name for c in chosen.circuits] == ["ghz_chain", "readout"]
    assert chosen.circuits[0] == counts.circuits[0]
    assert chosen.profile == counts.profile and chosen.run_at == counts.run_at
    assert chosen.sha256 != counts.sha256
    with pytest.raises(CountsError, match="no circuit"):
        counts.select(["nothing"])


def test_split_divides_each_circuit_and_the_parts_sum_to_the_counts() -> None:
    counts = kingston_counts()
    first, second = counts.split(0.3, seed=5)
    for whole, x, y in zip(counts.circuits, first.circuits, second.circuits, strict=True):
        assert x.shots == round(0.3 * whole.shots) and x.shots + y.shots == whole.shots
        assert (x.vector() + y.vector() == whole.vector()).all()
        assert (x.name, x.qubits, x.ops) == (whole.name, whole.qubits, whole.ops)
    assert counts.split(0.3, seed=5) == (first, second)
    assert counts.split(0.3, seed=6)[0].sha256 != first.sha256
    assert len({counts.sha256, first.sha256, second.sha256}) == 3


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.5, 1.5, math.nan, 0.0001, 0.9999])
def test_split_refuses_a_part_with_no_shots(fraction: float) -> None:
    with pytest.raises(CountsError):
        kingston_counts().split(fraction, seed=1)


def test_parts_have_the_sha256_of_their_saved_file_and_still_bind(tmp_path: Path) -> None:
    profile = toy_one_qubit()
    counts = simulate(profile, (*FLIPS, *plan(profile)), shots=2000, seed=2, run_at=RUN_AT)
    first, _ = counts.split(0.5, seed=1)
    chosen = counts.select(["flips"])
    for part in (first, chosen):
        loaded = load_counts(part.save(tmp_path / "part.counts.json"))
        assert loaded.sha256 == part.sha256 and loaded == part
    assert profile.compare(chosen).counts is chosen
    assert profile.compare(first).counts is first


def test_held_out_shots_test_a_model_fitted_on_the_other_shots() -> None:
    profile = toy_one_qubit()
    circuits = (*FLIPS, *plan(profile))
    truth = scaled(profile, 3.0, 2.0)
    counts = simulate(truth, circuits, shots=20_000, seed=4, run_at=RUN_AT)
    train, held_out = counts.split(0.5, seed=1)
    fitted = profile.compare(train).fitted_profile()
    forecast = score(fitted, held_out)
    result = paired(forecast, score(profile, held_out))
    assert forecast.training_overlap is None
    assert result.log.outcome == "tested" and result.log.difference > 0
    assert result.log.reason == "diagnostic_only" and result.better == "neither"


def _probs(profile: Profile, circuits: Sequence[PlannedCircuit]) -> list[np.ndarray]:
    return [
        probabilities(profile, c.ops, len(c.qubits), layout=c.qubits, unknown_gates="error")
        for c in circuits
    ]


@slow
def test_the_log_rule_test_rejects_at_its_level_and_finds_a_wrong_model() -> None:
    toy = Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.02,
        two_qubit_error=0.05,
        readout_error=0.02,
    )
    circuits = (
        PlannedCircuit(name="bell", qubits=(0, 1), ops=(Op("h", (0,)), Op("cx", (0, 1)))),
        PlannedCircuit(
            name="flip",
            qubits=(0, 1),
            ops=(Op("x", (0,)), Op("x", (1,)), Op("cx", (0, 1)), Op("cx", (0, 1))),
        ),
    )
    truth = scaled(toy, 1.5)
    exact = _probs(truth, circuits)

    def divergence(factor: float) -> float:
        model = _probs(scaled(toy, factor), circuits)
        return sum(float(t @ np.log(t / m)) for t, m in zip(exact, model, strict=True))

    below, low, high = 1.1, 1.5, 20.0
    target = divergence(below)
    while high - low > 1e-9:
        middle = (low + high) / 2
        low, high = (middle, high) if divergence(middle) < target else (low, middle)
    above = (low + high) / 2
    assert divergence(above) == pytest.approx(target, rel=1e-6)

    models = {"truth": truth, "below": scaled(toy, below), "above": scaled(toy, above)}
    models["plain"] = toy
    sets, size_rejects, power_rejects = 2000, 0, 0
    for seed in range(sets):
        counts = simulate(truth, circuits, shots=4000, seed=seed, run_at=RUN_AT)
        scored = {name: score(model, counts) for name, model in models.items()}
        size_rejects += paired(scored["below"], scored["above"]).log.reason == "diagnostic_only"
        found = paired(scored["truth"], scored["plain"]).log
        power_rejects += found.reason == "diagnostic_only" and (found.z or 0.0) > 0
    size, power = size_rejects / sets, power_rejects / sets
    print(f"type-I error {size:.4f}, power {power:.4f}, factors {below} and {above:.4f}")
    assert 0.03 <= size <= 0.07
    assert power >= 0.95


def test_nv_score_prints_one_row_per_model_best_first(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    kingston = nv.load(KINGSTON)
    truth = scaled(kingston, 1.8, 1.3).save("truth.json")
    counts = kingston_counts().save("run.counts.json")
    args = ["score", KINGSTON, "ibm_fez", str(truth), str(counts)]
    result = runner.invoke(app, args, env={"COLUMNS": "120"})
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == f"counts {counts}, simulated, sha256:{load_counts(counts).sha256[7:19]}"
    assert lines[1] == "run 2026-04-16 09:30Z on ibm_kingston, qubits 148-149-150-151"
    head, *rows = lines[3:7]
    assert (
        head.split()
        == "model fingerprint age log score excess noise 95% quadratic ruled out".split()
    )
    assert [row.split()[0] for row in rows] == [str(truth), KINGSTON, "ibm_fez"]
    assert rows[0].split()[2:4] == ["26", "h"] and "other device" in rows[2]
    assert rows[2].split()[-1] != "0" and rows[2].split()[-5:-3] == ["-inf", "inf"]
    assert f"{KINGSTON} against {truth}:" in lines
    text = " ".join(result.stdout.split())
    assert (
        f"log score: ibm_fez is ruled out: it gives probability 0 to {rows[2].split()[-1]}"
        f" measured shots. This does not show that {truth} is accurate" in text
    )
    assert "verdict: none, ibm_fez is ruled out" in text and "is better" not in text
    narrow = runner.invoke(app, args, env={"COLUMNS": "80"})
    assert max(len(line) for line in narrow.stdout.splitlines()) <= 80


def test_nv_score_json_holds_every_number(tmp_path: Path) -> None:
    counts = kingston_counts().save(tmp_path / "run.counts.json")
    result = runner.invoke(app, ["score", "ibm_fez", KINGSTON, str(counts), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert [m["ref"] for m in data["models"]] == [KINGSTON, "ibm_fez"]
    best = data["models"][0]
    assert best["same_calibration"] and best["draws"] == 200 and len(best["circuits"]) == 4
    assert data["models"][1]["log_score"] is None and data["models"][1]["ruled_out"] > 0
    (test,) = data["paired"]
    assert test["best"] == KINGSTON and test["other"] == "ibm_fez"
    assert test["log"]["outcome"] == "ruled_out" and test["better"] == "neither"
    assert test["log"]["reason"] == test["reason"] == "b_ruled_out"
    assert test["quadratic"]["better"] == "neither"
    assert test["quadratic"]["diagnostic"] == "approximate_normal"
    assert data["counts"] == load_counts(counts).sha256


def _with_a_stated_zero(tmp_path: Path) -> tuple[Path, Path, int]:
    """The Kingston profile with P(1|0) of exactly 0 on the first qubit of its chain, and counts
    of a device that reads that qubit wrong."""
    kingston = nv.load(KINGSTON)
    chain = plan(kingston)[0].qubits
    data = kingston.to_dict()
    readout = data["qubits"][chain[0]]["readout"]
    readout.pop("error", None)
    readout.update({"p1_given_0": 0.0, "p0_given_1": 0.01})
    stated = Profile.model_validate(data)
    truth = scaled(stated.floored(), readout=30.0)
    counts = simulate(truth, plan(stated, chain), shots=4000, seed=3, run_at=RUN_AT)
    return (
        stated.save(tmp_path / "stated.json"),
        counts.save(tmp_path / "run.counts.json"),
        chain[0],
    )


def test_nv_score_names_a_stated_zero_and_floor_replaces_it(tmp_path: Path) -> None:
    stated, counts, qubit = _with_a_stated_zero(tmp_path)

    plain = runner.invoke(app, ["score", str(stated), str(counts), "--json"])
    floored = runner.invoke(app, ["score", str(stated), str(counts), "--floor", "--json"])
    text = runner.invoke(app, ["score", str(stated), str(counts)], env={"COLUMNS": "200"})

    assert plain.exit_code == floored.exit_code == text.exit_code == 0, plain.output
    first, second = json.loads(plain.stdout), json.loads(floored.stdout)
    assert first["floor"] is False and second["floor"] is True
    assert first["zero_readout_qubits"] == {str(stated): [qubit]}
    assert first["models"][0]["ruled_out"] > 0 and first["models"][0]["log_score"] is None
    assert second["models"][0]["ruled_out"] == 0 and second["models"][0]["log_score"] < 0
    assert f"hint: a readout error of exactly 0 is stated by {stated} on 1 qubit {qubit}" in (
        " ".join(text.stderr.split())
    )
    assert "--floor" in text.stderr


def test_nv_score_gives_no_hint_for_a_zero_on_a_qubit_that_the_counts_do_not_measure(
    tmp_path: Path,
) -> None:
    kingston = nv.load(KINGSTON)
    measured = set(plan(kingston)[0].qubits)
    other = next(q for q in range(kingston.device.num_qubits) if q not in measured)
    data = kingston.to_dict()
    data["qubits"][other]["readout"] = {"error": 0.0}
    profile = Profile.model_validate(data).save(tmp_path / "zero.json")
    counts = kingston_counts().save(tmp_path / "run.counts.json")

    result = runner.invoke(app, ["score", str(profile), str(counts)])

    assert result.exit_code == 0, result.output
    assert "hint" not in result.stderr


def test_nv_score_wants_the_counts_file_last(tmp_path: Path) -> None:
    counts = kingston_counts().save(tmp_path / "run.counts.json")
    result = runner.invoke(app, ["score", str(counts), KINGSTON], env={"COLUMNS": "80"})
    assert result.exit_code == 1
    assert "nv score takes the profiles first and the counts file last" in result.stderr


def test_rank_puts_ruled_out_models_last_by_quadratic_score() -> None:
    counts = written(one_qubit(0.0), [("readout", {"0": 90, "1": 10})])
    named = [
        ("none", score(one_qubit(None), counts)),
        ("far", score(one_qubit(0.4), counts)),
        ("near", score(one_qubit(0.1), counts)),
        ("zero", score(one_qubit(0.0), counts)),
    ]
    ranking = rank(named)
    assert [name for name, _ in ranking.models][:2] == ["near", "far"]
    assert {name for name, _ in ranking.models[2:]} == {"none", "zero"}
    assert len(ranking.tests) == 3


def test_the_scoring_page_shows_the_output_of_a_current_run(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "scoring.md").read_text(encoding="utf-8")
    shown = page.split("```text\n$ nv score ", 1)[1].split("\n```", 1)[0]
    command, expected = shown.split("\n", 1)
    shutil.copy(root / "examples" / "kingston-simulated.counts.json", tmp_path)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["score", *command.split()], env={"COLUMNS": "80"})
    assert result.exit_code == 0, result.output
    assert result.stdout.rstrip("\n") == expected, result.stdout


def test_select_gives_the_forecast_of_the_named_circuits_with_no_new_simulation(
    monkeypatch,
) -> None:
    kingston = nv.load(KINGSTON)
    counts = kingston_counts(shots=500)
    whole = score(kingston, counts)
    monkeypatch.setattr(
        "noisevault.score.outcome_probabilities", lambda *a, **k: pytest.fail("simulated")
    )

    part = whole.select(["readout", "mirror"])

    monkeypatch.undo()
    assert part == score(kingston, counts, circuits=["mirror", "readout"])
    assert [c.name for c in part.circuits] == ["mirror", "readout"]
    with pytest.raises(CountsError, match="no circuit 'missing'"):
        whole.select(["missing"])
    with pytest.raises(CountsError, match="names no circuit"):
        whole.select([])


def two_qubit_device() -> Profile:
    return Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.01,
        two_qubit_error=0.02,
        readout_error=0.03,
    )


def run_of(
    profile: Profile, circuits: Sequence[tuple[str, int, Sequence[Op], dict[str, int]]]
) -> MeasuredCounts:
    """Counts of circuits made by hand: name, number of qubits, ops and counts."""
    data = written(profile, [("readout", {"0": 1})]).to_dict()
    data["circuits"] = [
        {
            "name": name,
            "qubits": list(range(n)),
            "ops": [[op.name, list(op.qubits), list(op.params)] for op in ops],
            "shots": sum(counts.values()),
            "counts": counts,
        }
        for name, n, ops, counts in circuits
    ]
    return MeasuredCounts.model_validate(data)


def x_times(repeats: int) -> list[Op]:
    return [Op("x", (q,)) for _ in range(repeats) for q in (0, 1)]


READOUT = ("readout", 2, (), {"00": 90, "01": 6, "10": 4})
AXIS_D4 = ("axis_d4", 2, x_times(4), {"00": 80, "01": 10, "10": 6, "11": 4})
AXIS_D8 = ("axis_d8", 2, x_times(8), {"00": 50, "01": 20, "10": 22, "11": 8})
WIDE = ("clifford_n12_d1", 12, (), {"0" * 12: 10})


def test_score_leaves_out_probe_and_wide_circuits_and_names_them() -> None:
    profile = two_qubit_device()
    counts = run_of(profile, [READOUT, AXIS_D4, WIDE])

    result = score(profile, counts)

    assert [c.name for c in result.circuits] == ["readout"]
    assert result.left_out == (LeftOut("axis_d4", "probe"), LeftOut("clifford_n12_d1", "too_wide"))
    assert result.to_dict()["left_out"] == [
        {"name": "axis_d4", "reason": "probe"},
        {"name": "clifford_n12_d1", "reason": "too_wide"},
    ]
    assert result.summary().splitlines()[-2:] == [
        "1 probe circuit left out: axis_d4",
        "1 circuit on more than 10 qubits left out: clifford_n12_d1",
    ]
    assert paired(result, score(scaled(profile, readout=2.0), counts)).log.outcome == "tested"


def test_named_circuits_keep_a_probe_circuit_and_refuse_a_wide_one() -> None:
    profile = two_qubit_device()
    counts = run_of(profile, [READOUT, AXIS_D4, WIDE])

    named = score(profile, counts, circuits=["readout", "axis_d4"])

    assert [c.name for c in named.circuits] == ["readout", "axis_d4"] and named.left_out == ()
    with pytest.raises(CountsError, match="circuit clifford_n12_d1 has 12 qubits"):
        score(profile, counts, circuits=["readout", "clifford_n12_d1"])
    with pytest.raises(CountsError, match="different circuits"):
        paired(score(profile, counts), named)
    with pytest.raises(CountsError, match="only probe circuits") as info:
        score(profile, counts.select(["axis_d4", "clifford_n12_d1"]))
    assert info.value.hint == "name the circuits to score with circuits="


def test_the_summary_names_the_circuit_with_the_largest_excess() -> None:
    result = score(nv.load(KINGSTON), kingston_counts())
    top = max(result.circuits, key=lambda c: c.excess)
    assert result.summary().splitlines()[-1] == f"largest excess {top.name} ({top.excess:.5f})"
    one = result.select([top.name])
    assert "largest excess" not in one.summary()


def test_counts_of_only_wide_circuits_give_the_wide_circuit_error() -> None:
    profile = two_qubit_device()
    counts = run_of(profile, [READOUT, WIDE]).select(["clifford_n12_d1"])
    with pytest.raises(CountsError) as info:
        score(profile, counts)
    assert info.value.message == (
        "circuit clifford_n12_d1 has 12 qubits, more than the 10 that score can simulate"
    )


def test_a_long_list_of_left_out_circuits_is_cut() -> None:
    profile = two_qubit_device()
    wide = [(f"w{i}", 12, (), {"0" * 12: 1}) for i in range(6)]
    result = score(profile, run_of(profile, [READOUT, *wide]))
    assert result.summary().splitlines()[-1] == (
        "6 circuits on more than 10 qubits left out: w0, w1, w2, w3 and 2 more"
    )


def wrong_forecast(profile: Profile, ops: Sequence[Op], ideal: str) -> list[float]:
    """The forecast fraction of wrong bits of each of 2 qubits, from the outcome probabilities."""
    probs = probabilities(profile, list(ops), 2, layout=(0, 1), readout=True)
    keys = ["00", "01", "10", "11"]
    return [
        sum(p for key, p in zip(keys, probs, strict=True) if key[i] != ideal[i]) for i in range(2)
    ]


def test_the_probe_report_equals_a_hand_computation() -> None:
    profile = two_qubit_device()
    counts = run_of(profile, [READOUT, AXIS_D4, AXIS_D8])

    report = probe_report(profile, counts)

    assert report is not None and report == profile.probe_report(counts)
    d4, d8 = report.circuits
    assert (d4.name, d4.qubits, d4.shots, d4.ideal_result) == ("axis_d4", (0, 1), 100, "00")
    assert d4.measured == pytest.approx(0.80) and d8.measured == pytest.approx(0.50)
    probs = probabilities(profile, x_times(4), 2, layout=(0, 1), readout=True)
    assert d4.forecast == pytest.approx(probs[0])
    measured = {"axis_d4": [0.10, 0.14], "axis_d8": [0.30, 0.28]}
    for c, ops in ((d4, x_times(4)), (d8, x_times(8))):
        assert [q.qubit for q in c.wrong_bits] == [0, 1]
        assert [q.ideal_bit for q in c.wrong_bits] == ["0", "0"]
        assert [q.measured for q in c.wrong_bits] == pytest.approx(measured[c.name])
        forecast = wrong_forecast(profile, ops, "00")
        assert [q.forecast for q in c.wrong_bits] == pytest.approx(forecast)
        assert [q.baseline for q in c.wrong_bits] == pytest.approx([0.04, 0.06])
    growth = report.growth
    assert growth is not None
    assert (growth.fewer, growth.more, growth.gates) == ("axis_d4", "axis_d8", 2)
    assert growth.qubits == (0, 1)
    assert growth.ratios == pytest.approx([0.26 / 0.06, 0.22 / 0.08])
    assert report.left_out == ()
    data = report.to_dict()
    assert data["growth"]["ratios"][0] == {"qubit": 0, "ratio": pytest.approx(0.26 / 0.06)}
    assert data["circuits"][1]["wrong_bits"][1]["measured"] == pytest.approx(0.28)
    text = " ".join(report.summary("toy").split())
    assert "a systematic rotation error gives about 4, and an error with no direction" in text
    narrow = report.summary("toy", width=46).splitlines()
    table = narrow[narrow.index("wrong bits, measured / forecast") :]
    assert max(map(len, table)) <= 46
    assert [line.split()[2:] for line in narrow if line.startswith("qubit")] == [
        ["axis_d4"],
        ["axis_d8", "growth"],
    ]


def test_growth_has_no_ratio_where_the_fewer_gates_give_no_wrong_bits_above_baseline() -> None:
    profile = two_qubit_device()
    at_baseline = ("axis_d4", 2, x_times(4), {"00": 90, "01": 6, "10": 4})
    report = probe_report(profile, run_of(profile, [READOUT, at_baseline, AXIS_D8]))
    assert report is not None and report.growth is not None
    assert report.growth.ratios == (None, None)
    rows = [line.split() for line in report.summary().splitlines() if line[:2] in ("0 ", "1 ")]
    assert [row[-1] for row in rows] == ["-", "-"]
    no_readout = probe_report(profile, run_of(profile, [AXIS_D4, AXIS_D8]))
    assert no_readout is not None and no_readout.growth is not None
    assert [q.baseline for q in no_readout.circuits[0].wrong_bits] == [None, None]
    assert no_readout.growth.ratios == pytest.approx([0.30 / 0.10, 0.28 / 0.14])


def test_a_probe_circuit_whose_ideal_result_is_not_all_0() -> None:
    profile = two_qubit_device()
    ops = [Op("x", (0,)), Op("sx", (1,)), Op("sx", (1,))]
    periodic = ("periodic_d2", 2, ops, {"11": 90, "01": 5, "10": 3, "00": 2})
    uncertain = ("periodic_d3", 2, [Op("h", (0,))], {"00": 5, "10": 5})

    report = probe_report(profile, run_of(profile, [READOUT, periodic, uncertain, WIDE]))

    assert report is not None and report.growth is None
    (c,) = report.circuits
    assert c.ideal_result == "11" and c.measured == pytest.approx(0.90)
    assert [q.ideal_bit for q in c.wrong_bits] == ["1", "1"]
    assert [q.measured for q in c.wrong_bits] == pytest.approx([0.07, 0.05])
    assert [q.forecast for q in c.wrong_bits] == pytest.approx(wrong_forecast(profile, ops, "11"))
    assert report.left_out == (LeftOut("periodic_d3", "no_ideal_result"),)
    assert "1 circuit with no certain result left out: periodic_d3" in report.summary()


def test_counts_with_no_probe_circuit_that_the_simulator_runs_give_no_probe_report() -> None:
    profile = two_qubit_device()
    wide_probe = ("axis_d64", 12, (), {"0" * 12: 10})
    assert probe_report(profile, run_of(profile, [READOUT, wide_probe])) is None
    assert probe_report(profile, run_of(profile, [READOUT])) is None


def toy_suite_run(tmp_path: Path) -> tuple[Path, Path]:
    """A profile of a small device and simulated counts of its deep circuit set."""
    device = Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=3,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1), (1, 2)],
    )
    counts = simulate(scaled(device, 1.5), suite(device), shots=1000, seed=1, run_at=RUN_AT)
    return device.save(tmp_path / "toy.json"), counts.save(tmp_path / "run.counts.json")


def test_nv_score_of_a_deep_circuit_set_prints_the_probe_report(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    profile, counts = (path.name for path in toy_suite_run(tmp_path))

    shown = {
        columns: runner.invoke(app, ["score", profile, counts], env={"COLUMNS": columns})
        for columns in ("100", "80")
    }

    for columns, result in shown.items():
        assert result.exit_code == 0, result.output
        lines = result.stdout.splitlines()
        assert max(len(line) for line in lines) <= int(columns), result.stdout
        text = " ".join(result.stdout.split())
        assert "3 probe circuits left out: periodic_d8, axis_d64, axis_d256" in text
        assert f"probe circuits, not in the score; forecast by {profile}" in text
        assert any(line.split()[:3] == ["axis_d64", "1000", "000"] for line in lines)
        assert "a systematic rotation error gives about 16" in text


def test_nv_score_with_a_wide_circuit_scores_the_others(tmp_path: Path) -> None:
    profile = two_qubit_device()
    path = run_of(profile, [READOUT, AXIS_D4, AXIS_D8, WIDE]).save(tmp_path / "run.counts.json")
    saved = profile.save(tmp_path / "toy.json")

    result = runner.invoke(app, ["score", str(saved), str(path)], env={"COLUMNS": "80"})

    assert result.exit_code == 0, result.output
    assert "run 2026-04-16 09:30Z on toy, qubits 0-1" in result.stdout.splitlines()
    assert "1 circuit on more than 10 qubits left out: clifford_n12_d1" in result.stdout
    assert "growth" in result.stdout


def test_nv_score_json_holds_the_probe_report_of_the_best_profile(tmp_path: Path) -> None:
    profile, counts = toy_suite_run(tmp_path)
    worse = scaled(Profile.load(profile), 4.0).save(tmp_path / "worse.json")

    result = runner.invoke(app, ["score", str(worse), str(profile), str(counts), "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    best = data["models"][0]
    assert data["probes"]["ref"] == best["ref"] == str(profile)
    assert data["probes"]["fingerprint"] == best["fingerprint"]
    names = [c["name"] for c in data["probes"]["circuits"]]
    assert names == ["periodic_d8", "axis_d64", "axis_d256"]
    assert data["probes"]["growth"]["gates"] == 4
    assert {item["reason"] for item in best["left_out"]} == {"probe"}


def test_nv_score_prints_no_probe_section_for_counts_with_no_probe_circuit(tmp_path: Path) -> None:
    counts = kingston_counts().save(tmp_path / "run.counts.json")

    text = runner.invoke(app, ["score", KINGSTON, str(counts)], env={"COLUMNS": "100"})
    data = runner.invoke(app, ["score", KINGSTON, str(counts), "--json"])

    assert text.exit_code == data.exit_code == 0, text.output
    assert "probe circuits" not in text.stdout and "left out" not in text.stdout
    assert json.loads(data.stdout)["probes"] is None


def test_only_a_complete_probe_name_of_the_suite_is_a_probe() -> None:
    profile = two_qubit_device()
    counts = run_of(
        profile,
        [
            READOUT,
            ("axis_custom", 2, x_times(4), {"00": 80, "01": 10, "10": 6, "11": 4}),
            ("periodic_test", 2, x_times(2), {"00": 90, "01": 6, "10": 4}),
            AXIS_D4,
        ],
    )

    result = score(profile, counts)

    assert [c.name for c in result.circuits] == ["readout", "axis_custom", "periodic_test"]
    assert result.left_out == (LeftOut("axis_d4", "probe"),)
    assert role("axis_d64") == role("periodic_d48") == "probe"
    assert role("axis_custom") == role("axis_d") == role("periodic_d8x") == "test_far"


def test_nv_score_prints_the_ranking_when_the_profile_cannot_simulate_a_probe(
    tmp_path: Path,
) -> None:
    kingston = nv.load(KINGSTON)
    not_native = [Op("h", (0,)), Op("h", (0,))]
    probe = ("axis_d4", 2, not_native, {"00": 80, "01": 10, "10": 6, "11": 4})
    counts = run_of(kingston, [READOUT, probe]).save(tmp_path / "run.counts.json")

    text = runner.invoke(app, ["score", KINGSTON, str(counts)], env={"COLUMNS": "200"})
    data = runner.invoke(app, ["score", KINGSTON, str(counts), "--json"])

    assert text.exit_code == data.exit_code == 0, text.output
    assert "1 probe circuit left out: axis_d4" in text.stdout
    assert "probe circuits, not in the score" not in text.stdout
    warning = "warning: no probe report: circuit axis_d4: h on qubit 0: h is not defined"
    assert warning in text.stderr and warning in data.stderr
    found = json.loads(data.stdout)
    assert found["probes"] is None and len(found["models"]) == 1


def test_nv_score_says_when_a_profile_has_no_value_for_a_floor(tmp_path: Path) -> None:
    exact = Profile.uniform(
        "exact",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.01,
        two_qubit_error=0.02,
        readout_error=0.0,
    )
    path = exact.save(tmp_path / "exact.json")
    counts = run_of(exact, [("readout", 2, (), {"00": 100})]).save(tmp_path / "run.counts.json")

    assert exact.floored() is exact
    for extra in ([], ["--floor"]):
        result = runner.invoke(app, ["score", str(path), str(counts), *extra])
        assert result.exit_code == 0, result.output
        hint = " ".join(result.stderr.split())
        assert f"hint: {path} states no readout error above 0." in hint
        assert "--floor has no value to replace a 0" in hint
        assert "Add --floor" not in hint


def test_nv_score_floor_gives_the_probe_forecast_of_the_floored_profile(tmp_path: Path) -> None:
    data = nv.load(KINGSTON).to_dict()
    data["qubits"][0]["readout"] = {"error": 0.0}
    stated = Profile.model_validate(data)
    saved = stated.save(tmp_path / "stated.json")
    path = run_of(stated, [READOUT, AXIS_D4, AXIS_D8]).save(tmp_path / "run.counts.json")

    plain = runner.invoke(app, ["score", str(saved), str(path), "--json"])
    floored = runner.invoke(app, ["score", str(saved), str(path), "--json", "--floor"])

    assert plain.exit_code == floored.exit_code == 0, plain.output
    first, second = json.loads(plain.stdout)["probes"], json.loads(floored.stdout)["probes"]
    assert first["fingerprint"] == stated.fingerprint
    assert second["fingerprint"] == stated.floored().fingerprint
    expected = probe_report(stated.floored(), load_counts(path))
    assert expected is not None
    wrong = expected.circuits[0].wrong_bits[0].forecast
    assert second["circuits"][0]["wrong_bits"][0]["forecast"] == pytest.approx(wrong)
    assert first["circuits"][0]["wrong_bits"][0]["forecast"] != pytest.approx(wrong)


def test_hardware_class_c_suppresses_score_p_value_and_paired_inference(tmp_path: Path) -> None:
    kingston = nv.load(KINGSTON)
    sim_counts = kingston_counts(shots=500)
    sim_forecast = score(kingston, sim_counts)
    assert sim_forecast.evidence_class == "A"
    assert sim_forecast.p_value is not None and sim_forecast.excess_noise_95 is not None

    hw_c_data = sim_counts.to_dict()
    hw_c_data["source"] = "hardware"
    hw_c_data["execution"]["client"] = "unknown-runner 0.1"
    hw_c_data["execution"]["options"] = {}
    hw_c = MeasuredCounts.model_validate(hw_c_data)

    fc = score(kingston, hw_c)
    assert fc.evidence_class == "C"
    assert fc.qualification is not None and fc.qualification.suppress_inference is True
    assert fc.p_value is None
    assert fc.excess_noise_mean is None
    assert fc.excess_noise_95 is None
    assert math.isfinite(fc.log_score) and math.isfinite(fc.quadratic_score)
    assert "hardware class C, p-value suppressed" in fc.summary()
    assert "evidence class C, descriptive only" in fc.summary()
    assert fc.select([fc.circuits[0].name]).p_value is None

    truth_fc = score(scaled(kingston, 1.8, 1.3), hw_c)
    pair = paired(truth_fc, fc)
    assert pair.log.outcome == "descriptive" and pair.log.p_value is None and pair.log.z is None
    assert pair.quadratic.outcome == "descriptive" and pair.quadratic.p_value is None
    assert pair.better == "neither"
    assert pair.log.reason == pair.quadratic.reason == "class_c_hardware"
    assert pair.log.standard_error is None and pair.quadratic.standard_error is None
    assert "hardware class C, p-value suppressed" in pair.summary()
    json.dumps(pair.to_dict(), allow_nan=False)

    saved = hw_c.save(tmp_path / "hw_c.counts.json")
    truth_path = scaled(kingston, 1.8, 1.3).save(tmp_path / "truth.json")
    cli_text = runner.invoke(
        app, ["score", KINGSTON, str(truth_path), str(saved)], env={"COLUMNS": "120"}
    )
    cli_json = runner.invoke(app, ["score", KINGSTON, str(truth_path), str(saved), "--json"])
    assert cli_text.exit_code == cli_json.exit_code == 0, cli_text.output
    assert "evidence class C, descriptive only" in cli_text.stdout
    assert "noise 95%" not in cli_text.stdout
    assert "hardware class C, p-value suppressed" in cli_text.stdout
    payload = json.loads(cli_json.stdout)
    assert payload["evidence_class"] == "C"
    assert all(m["p_value"] is None and m["excess_noise_95"] is None for m in payload["models"])
    assert payload["paired"][0]["log"]["p_value"] is None


def test_hardware_class_a_prints_evidence_class_and_keeps_p_values(tmp_path: Path) -> None:
    kingston = nv.load(KINGSTON)
    hw_a_data = kingston_counts(shots=500).to_dict()
    hw_a_data["source"] = "hardware"
    hw_a_data["execution"]["client"] = "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2"
    hw_a_data["execution"]["options"] = {}
    hw_a = MeasuredCounts.model_validate(hw_a_data)
    fc = score(kingston, hw_a)
    assert fc.evidence_class == "A" and fc.p_value is not None
    assert "evidence class A (per-shot)" in fc.summary()
    saved = hw_a.save(tmp_path / "hw_a.counts.json")
    cli_text = runner.invoke(app, ["score", KINGSTON, str(saved)], env={"COLUMNS": "120"})
    assert cli_text.exit_code == 0, cli_text.output
    assert "evidence class A (per-shot)" in cli_text.stdout
    assert "noise 95%" in cli_text.stdout


def test_rule_test_narrower_identical_check_separates_constant_shift_and_grouped_rare() -> None:
    measured = np.array([50, 50])
    probs_a = np.array([0.5, 0.5])
    probs_b = np.array([0.25, 0.25])
    shift = rule_test("log", [(measured, probs_a, probs_b)], np.log, group_rare=False)
    assert shift.outcome == "tested"
    assert shift.difference == pytest.approx(math.log(2.0), rel=1e-12)
    # A standard error of 0 is no proof: the result keeps the difference and gives no test.
    assert shift.standard_error is None and shift.z is None and shift.p_value is None
    assert shift.better == "neither" and shift.reason == "numerical_failure"
    json.dumps(shift.to_dict(), allow_nan=False)

    shift_b = rule_test("log", [(measured, probs_b, probs_a)], np.log, group_rare=False)
    assert shift_b.outcome == "tested" and shift_b.better == "neither" and shift_b.z is None
    dummy = paired(
        score(one_qubit(0.1), written(one_qubit(0.1), [("r", {"0": 10})])),
        score(one_qubit(0.1), written(one_qubit(0.1), [("r", {"0": 10})])),
    )
    phrase = rule_phrase(shift_b, dummy, "model_a", "model_b")
    assert "model_b scores higher" in phrase and "no winner, no valid standard error" in phrase
    assert "is better" not in phrase

    rare_a = np.array([0.99, 0.009, 0.001])
    rare_b = np.array([0.99, 0.001, 0.009])
    grouped_res = rule_test(
        "log", [(np.array([100, 0, 0]), rare_a, rare_b)], np.log, group_rare=True
    )
    assert grouped_res.outcome == "tested"
    assert grouped_res.difference == 0.0
    assert grouped_res.p_value is None
    assert grouped_res.better == "neither" and grouped_res.reason == "insufficient_evidence"


def test_the_binary_counterexample_gives_no_winner_for_any_number_of_rare_shots() -> None:
    # Both forecasts have the same expected log score when the second outcome has probability
    # q. The approximate normal test alone would pick a side in about 13% of runs.
    a, b = np.array([0.999, 0.001]), np.array([0.995, 0.005])
    r, s = math.log(0.999 / 0.995), math.log(0.001 / 0.005)
    q = r / (r - s)
    assert q == pytest.approx(0.002486622829672029, rel=1e-12)
    assert (1 - q) * r + q * s == pytest.approx(0.0, abs=1e-15)
    shots = 2000

    def binomial(k: int) -> float:
        logs = math.lgamma(shots + 1) - math.lgamma(k + 1) - math.lgamma(shots - k + 1)
        return math.exp(logs + k * math.log(q) + (shots - k) * math.log1p(-q))

    normal_sides, false_share = set(), 0.0
    for k in range(shots + 1):
        test = rule_test("log", [(np.array([shots - k, k]), a, b)], np.log, group_rare=True)
        assert test.better == "neither"
        if test.p_value is not None and test.p_value < 0.05:
            assert test.reason == "diagnostic_only"
            normal_sides.add(("a" if test.z > 0 else "b", k))
            false_share += binomial(k)
        else:
            assert test.reason == "insufficient_evidence"
    assert {k for side, k in normal_sides if side == "a"} == {0, 1, 2}
    assert min(k for side, k in normal_sides if side == "b") == 12
    assert false_share == pytest.approx(0.12660699 + 0.00517643, abs=2e-8)
    at_two = rule_test("log", [(np.array([shots - 2, 2]), a, b)], np.log, group_rare=True)
    assert at_two.p_value == pytest.approx(0.03543, abs=5e-6)


def _fit_data(seed: int = 4) -> tuple[Profile, MeasuredCounts]:
    profile = toy_one_qubit()
    circuits = (*FLIPS, *plan(profile))
    return profile, simulate(
        scaled(profile, 3.0, 2.0), circuits, shots=20_000, seed=seed, run_at=RUN_AT
    )


def test_a_profile_fitted_on_the_scored_shots_shows_the_training_improvement_only() -> None:
    profile, data = _fit_data()
    fit = profile.compare(data).fitted_profile()

    reused = score(fit, data)
    test = paired(reused, score(profile, data))

    assert reused.training_overlap == "reused" and reused.to_dict()["training_overlap"] == "reused"
    for rule in (test.log, test.quadratic):
        assert rule.outcome == "training_reuse" and rule.reason == "training_reuse"
        assert rule.standard_error is None and rule.z is None and rule.p_value is None
        assert rule.better == "neither"
    assert test.log.difference > 0 and test.better == "neither"
    text = " ".join(test.summary(("fit", "calibration")).split())
    assert "training improvement only" in text and "p =" not in text
    assert "the profile was fitted on shots of these counts" in " ".join(reused.summary().split())
    data_dict = test.to_dict()
    assert data_dict["reason"] == "training_reuse" and data_dict["log"]["p_value"] is None
    json.dumps(data_dict, allow_nan=False)
    ranking = rank([("fit", reused), ("calibration", score(profile, data))])
    assert "note on fit: the profile was fitted on shots" in " ".join(ranking.summary().split())


def test_complementary_split_shots_test_a_fit_and_other_splits_share_its_shots() -> None:
    profile, data = _fit_data()
    train, test_part = data.split(0.5, seed=1)
    fit = profile.compare(train).fitted_profile()

    held = score(fit, test_part)
    result = paired(held, score(profile, test_part))

    assert held.training_overlap is None
    assert result.log.outcome == "tested" and result.log.p_value is not None
    assert score(fit, train).training_overlap == "reused"
    assert score(fit, data).training_overlap == "reused"
    # The second part of another split holds shots of the first part of this split.
    _, other_second = data.split(0.5, seed=2)
    overlapping = score(fit, other_second)
    assert overlapping.training_overlap == "reused"
    assert paired(overlapping, score(profile, other_second)).log.reason == "training_reuse"
    # Another run at the same time on the same calibration and device can be a copy of the
    # fitted counts, so its overlap is unknown. A run at another time shares no shot.
    _, fresh = _fit_data(seed=5)
    assert score(fit, fresh).training_overlap == "unknown"
    later = fresh.to_dict() | {"run_at": "2026-04-17T09:30:00Z"}
    assert score(fit, MeasuredCounts.model_validate(later)).training_overlap is None


def test_a_fit_with_no_lineage_warns_that_an_overlap_is_unknown() -> None:
    profile, data = _fit_data()
    fit = profile.compare(data).fitted_profile()
    block = fit.to_dict()["unmodeled_error"]
    for key in (
        "root_counts",
        "split_id",
        "split_partition",
        "split_counts",
        "split_other_counts",
        "input_circuits",
        "fit_circuits",
        "fit_programs",
        "fit_shots",
        "fit_counts_hashes",
    ):
        block["fit"].pop(key, None)
    legacy = fit.model_copy(update={"unmodeled_error": block})
    _, fresh = _fit_data(seed=5)
    _, held = data.split(0.5, seed=1)

    unknown = score(legacy, fresh)

    assert unknown.training_overlap == "unknown"
    assert "records no lineage" in unknown.summary()
    assert "not an independent validation" in " ".join(unknown.summary().split())
    assert score(legacy, data).training_overlap == "reused"
    assert score(legacy, held).training_overlap == "reused"


def test_a_supplied_qualification_never_lifts_the_class_c_suppression() -> None:
    from dataclasses import replace

    from noisevault.qualification import qualify_run

    kingston = nv.load(KINGSTON)
    sim_counts = kingston_counts(shots=500)
    hw_c_data = sim_counts.to_dict()
    hw_c_data["source"] = "hardware"
    hw_c_data["execution"]["client"] = "unknown-runner 0.1"
    hw_c_data["execution"]["options"] = {}
    hw_c = MeasuredCounts.model_validate(hw_c_data)
    permissive = qualify_run(sim_counts)
    assert permissive.evidence_class == "A" and not permissive.suppress_inference

    forecast = score(kingston, hw_c, qualification=permissive)

    assert forecast.evidence_class == "C" and forecast.qualification.suppress_inference
    assert forecast.p_value is None and forecast.excess_noise_95 is None
    pair = paired(score(scaled(kingston, 1.8, 1.3), hw_c, qualification=permissive), forecast)
    assert pair.log.reason == "class_c_hardware" and pair.log.p_value is None
    stricter = replace(permissive, evidence_class="C", device_type="qpu")
    assert score(kingston, sim_counts, qualification=stricter).p_value is None


def test_training_overlap_edge_cases_partition_root_and_selected_half() -> None:
    from noisevault.score import training_overlap

    profile, data = _fit_data()
    train, test_part = data.split(0.5, seed=1)
    fit = profile.compare(train).fitted_profile()

    # 1. An invalid partition label such as "third" must never clear reuse.
    bad_part_raw = test_part.to_dict()
    bad_part_raw["execution"]["options"]["lineage"]["partition"] = "third"
    bad_part = MeasuredCounts.model_validate(bad_part_raw)
    assert training_overlap(fit, bad_part) == "reused"

    # 2. A fit that keeps fit_programs but lacks root_counts cannot clear reuse against the root.
    no_root_block = fit.to_dict()["unmodeled_error"]
    no_root_block["fit"].pop("root_counts", None)
    no_root_fit = fit.model_copy(update={"unmodeled_error": no_root_block})
    assert training_overlap(no_root_fit, data) == "unknown"

    # 3. select() on a complementary half preserves split identity and remains independent.
    selected_half = test_part.select([test_part.circuits[0].name])
    assert training_overlap(fit, selected_half) is None
    assert training_overlap(fit, train.select([train.circuits[0].name])) == "reused"


SUITE_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "kingston-suite-simulated.counts.json"
)
HELD_FAR = ["ghz_chain", "mirror", "single_qubit"]


@cache
def _suite_fit() -> tuple[MeasuredCounts, Profile]:
    counts = load_counts(SUITE_EXAMPLE)
    return counts, nv.load(KINGSTON).compare(counts).fitted_profile()


def test_the_overlap_follows_the_scored_circuits_for_named_and_selected_circuits() -> None:
    from noisevault.score import training_overlap

    counts, fit = _suite_fit()
    # The fit used the train circuits of these counts. The test_far circuits share no shot.
    for names, expected in ((HELD_FAR, None), (["readout", *HELD_FAR], "reused")):
        named = score(fit, counts, circuits=names)
        selected = score(fit, counts.select(names))
        assert named.training_overlap == selected.training_overlap == expected
        assert score(fit, counts).select(names).training_overlap == expected
    assert training_overlap(fit, counts) == "reused"
    held = score(fit, counts, circuits=HELD_FAR)
    assert held.p_value is not None and held.excess_noise_95 is not None


def test_a_copy_of_the_fitted_counts_with_one_changed_option_gives_an_unknown_overlap() -> None:
    counts, fit = _suite_fit()
    data = counts.to_dict()
    data["execution"]["options"]["note"] = "copied"
    copy = MeasuredCounts.model_validate(data)
    assert copy.sha256 != counts.sha256 and counts_lineage(copy) is None

    found = score(fit, copy)

    assert found.training_overlap == "unknown"
    assert "not an independent validation" in " ".join(found.summary().split())
    # The held-out circuits of the copy share no program with the fit.
    assert score(fit, copy, circuits=HELD_FAR).training_overlap is None
    # A run at another time is another run.
    data["run_at"] = "2026-04-17T09:30:00Z"
    assert score(fit, MeasuredCounts.model_validate(data)).training_overlap is None


def test_a_forecast_of_its_own_training_shots_gives_no_test_in_text_or_json() -> None:
    kingston = nv.load(KINGSTON)
    first, _ = kingston_counts(shots=400).split(0.5, seed=3)
    fit = kingston.compare(first).fitted_profile()

    reused = score(fit, first)

    assert reused.training_overlap == "reused"
    assert reused.p_value is None
    assert reused.excess_noise_mean is None and reused.excess_noise_95 is None
    payload = reused.to_dict()
    for key in ("p_value", "excess_noise_mean", "excess_noise_95"):
        assert payload[key] is None
    json.dumps(payload, allow_nan=False)
    text = " ".join(reused.summary().split())
    assert "descriptive only (training reuse, no test)" in text
    for shown in ("p =", "at 95%", "shot noise"):
        assert shown not in text
    assert reused.select([reused.circuits[0].name]).p_value is None

    calibration = score(kingston, first)
    ranking = rank([("fit", reused), ("calibration", calibration)])
    table = ranking.summary(width=200).splitlines()
    assert "noise 95%" in next(line for line in table if line.startswith("model"))
    assert "-" in next(line for line in table if line.startswith("fit")).split()
    models = {m["ref"]: m for m in ranking.to_dict()["models"]}
    assert models["fit"]["p_value"] is None and models["calibration"]["p_value"] is not None


def test_a_support_conflict_on_an_unseen_outcome_keeps_the_finite_mean_difference() -> None:
    counts = written(one_qubit(0.05), [("readout", {"0": 100})])
    exact, noisy = score(one_qubit(0.0), counts), score(one_qubit(0.05), counts)

    test = paired(exact, noisy)

    log = test.log
    assert log.outcome == "unbounded" and log.reason == "support_conflict"
    assert log.difference == pytest.approx(math.log(1 / 0.95), rel=1e-12)
    assert log.difference == pytest.approx(0.05129329438755, abs=1e-13)
    assert log.standard_error is None and log.z is None and log.p_value is None
    assert log.better == test.better == "neither"
    assert paired(noisy, exact).log.difference == pytest.approx(-math.log(1 / 0.95), rel=1e-12)
    assert test.quadratic.difference == pytest.approx(0.005, rel=1e-9)
    phrase = rule_phrase(log, test, "exact", "noisy")
    assert "no difference" not in phrase
    assert "mean difference 0.05129 per shot" in phrase and "support conflict" in phrase
    assert "no difference" not in test.summary(("exact", "noisy"))
    assert test.to_dict()["log"]["difference"] == pytest.approx(math.log(1 / 0.95))


TRAIN = ["readout", "readout_1", "deep_d24_s0"]


def test_a_fit_on_a_selection_of_one_split_part_keeps_the_split_for_the_other_part() -> None:
    from noisevault.score import training_overlap

    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    fit = kingston.compare(first.select(TRAIN)).fitted_profile()

    assert fit.unmodeled_error is not None and fit.unmodeled_error.fit is not None
    recorded = fit.unmodeled_error.fit
    assert recorded.split_id == counts_lineage(first)["split_id"]
    assert recorded.split_partition == "first"
    held = score(fit, second)
    assert held.training_overlap is None and held.p_value is not None
    assert training_overlap(fit, second.select(TRAIN)) is None
    assert score(fit, first).training_overlap == "reused"


def test_a_fit_on_a_split_part_of_a_selection_keeps_the_split_for_the_other_part() -> None:
    kingston = nv.load(KINGSTON)
    picked = load_counts(SUITE_EXAMPLE).select([*TRAIN, *HELD_FAR])
    first, second = picked.split(0.5, seed=3)
    fit = kingston.compare(first.select(TRAIN)).fitted_profile()

    assert score(fit, second).training_overlap is None
    assert score(fit, second.select(HELD_FAR)).training_overlap is None
    assert score(fit, first).training_overlap == "reused"
    # Another split of the same selection is not the other part of the fitted split.
    assert score(fit, picked.split(0.5, seed=4)[1]).training_overlap == "reused"


def test_fit_programs_that_contradict_the_fitted_counts_withhold_the_test() -> None:
    counts, fit = _suite_fit()
    data = fit.to_dict()
    recorded = data["unmodeled_error"]["fit"]
    assert recorded["counts"] == counts.sha256 and recorded["fit_circuits"] == TRAIN
    recorded["fit_programs"] = ["sha256:" + "0" * 64 for _ in recorded["fit_programs"]]
    edited = Profile.model_validate(data)

    found = score(edited, counts)

    assert found.training_overlap == "reused"
    assert found.p_value is None and found.excess_noise_95 is None
    # The genuine fit keeps its test on the held-out circuits of the same counts.
    held = score(fit, counts, circuits=HELD_FAR)
    assert held.training_overlap is None and held.p_value is not None


def test_fitted_names_that_contradict_their_programs_withhold_the_held_out_test() -> None:
    counts, fit = _suite_fit()
    data = fit.to_dict()
    # The true train programs, under the names of the held-out circuits.
    data["unmodeled_error"]["fit"]["fit_circuits"] = HELD_FAR
    edited = Profile.model_validate(data)

    found = score(edited, counts, circuits=HELD_FAR)

    assert found.training_overlap == "reused" and found.p_value is None

    # Tampered fit_programs also withhold the test on the complementary split half.
    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    split_fit = kingston.compare(first.select(TRAIN)).fitted_profile().to_dict()
    split_fit["unmodeled_error"]["fit"]["fit_programs"] = [
        "sha256:" + "0" * 64 for _ in split_fit["unmodeled_error"]["fit"]["fit_programs"]
    ]
    tampered = Profile.model_validate(split_fit)
    assert score(tampered, second).training_overlap == "reused"
    assert score(tampered, second).p_value is None


def _edited_split_fit(edit: dict[str, list[str]]) -> tuple[Profile, MeasuredCounts, MeasuredCounts]:
    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    data = kingston.compare(first.select(TRAIN)).fitted_profile().to_dict()
    data["unmodeled_error"]["fit"].update(edit)
    return Profile.model_validate(data), first, second


@pytest.mark.parametrize(
    ("edit", "half"),
    [
        ({"fit_circuits": ["bad1", "bad2", "bad3"], "fit_programs": ["sha256:" + "0" * 64] * 3}, 0),
        ({"fit_circuits": ["nonexistent", *TRAIN[1:]]}, 1),
        ({"fit_circuits": ["bad1", "bad2", "bad3"]}, 1),
        ({"fit_programs": ["sha256:" + "0" * 64] * 3}, 0),
    ],
)
def test_a_fit_record_that_a_full_split_half_contradicts_withholds_the_test(
    edit: dict[str, list[str]], half: int
) -> None:
    edited, *halves = _edited_split_fit(edit)

    found = score(edited, halves[half])

    # Each half of the split holds every circuit of the run, so the fitted names and programs
    # must all be there.
    assert found.training_overlap == "reused"
    assert found.p_value is None and found.excess_noise_95 is None


def test_a_full_split_half_of_the_root_checks_a_fit_on_a_selection_of_the_root() -> None:
    root = load_counts(SUITE_EXAMPLE)
    data = nv.load(KINGSTON).compare(root.select(TRAIN)).fitted_profile().to_dict()
    data["unmodeled_error"]["fit"]["fit_circuits"] = ["bad1", "bad2", "bad3"]
    data["unmodeled_error"]["fit"]["fit_programs"] = ["sha256:" + "0" * 64] * 3
    edited = Profile.model_validate(data)

    for half in root.split(0.5, seed=3):
        assert score(edited, half).training_overlap == "reused"
        assert score(edited, half).p_value is None


def test_the_genuine_split_fit_keeps_its_test_on_disjoint_shots() -> None:
    fit, first, second = _edited_split_fit({})
    root = load_counts(SUITE_EXAMPLE)

    assert score(fit, first).training_overlap == "reused"
    for held in (second, second.select(HELD_FAR), first.select(HELD_FAR)):
        found = score(fit, held)
        assert found.training_overlap is None and found.p_value is not None
    assert score(fit, root.select(HELD_FAR)).training_overlap is None
    # A tampered fit record also fails on selections and nested splits via root_programs.
    edited, first, _ = _edited_split_fit(
        {"fit_circuits": ["bad1", "bad2", "bad3"], "fit_programs": ["sha256:" + "0" * 64] * 3}
    )
    for target in (
        first.select(HELD_FAR),
        first.select(["readout", "mirror"]),
        first.split(0.5, seed=1)[0],
    ):
        found = score(edited, target)
        assert found.training_overlap == "reused" and found.p_value is None


def test_a_forged_split_partition_label_never_hides_training_reuse() -> None:
    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    fit_full = kingston.compare(first).fitted_profile()
    fit_sub = kingston.compare(first.select(TRAIN)).fitted_profile()

    # Flip only partition="first" -> "second" on first (exact same training shots).
    data = first.to_dict()
    data["execution"]["options"]["lineage"]["partition"] = "second"
    forged_first = MeasuredCounts.model_validate(data)
    for fit in (fit_full, fit_sub):
        found = score(fit, forged_first)
        assert found.training_overlap == "reused" and found.p_value is None

    # Flip partition on first.select(TRAIN) too.
    sub_data = first.select(TRAIN).to_dict()
    sub_data["execution"]["options"]["lineage"]["partition"] = "second"
    forged_sub = MeasuredCounts.model_validate(sub_data)
    for fit in (fit_full, fit_sub):
        found = score(fit, forged_sub)
        assert found.training_overlap == "reused" and found.p_value is None

    # Deleting a split parameter alongside a forged partition still withholds the test.
    no_seed_data = first.to_dict()
    no_seed_data["execution"]["options"]["lineage"]["partition"] = "second"
    del no_seed_data["execution"]["options"]["lineage"]["seed"]
    forged_no_seed = MeasuredCounts.model_validate(no_seed_data)
    for fit in (fit_full, fit_sub):
        found = score(fit, forged_no_seed)
        assert found.training_overlap == "reused" and found.p_value is None

    # The genuine complementary half keeps its held-out test.
    for fit in (fit_full, fit_sub):
        assert score(fit, second).training_overlap is None
        assert score(fit, second).p_value is not None


def _relabeled(counts: MeasuredCounts, *, drop: str | None = None) -> MeasuredCounts:
    """``counts`` with the other partition label, and without the lineage key ``drop``."""
    data = counts.to_dict()
    lineage = data["execution"]["options"]["lineage"]
    lineage["partition"] = "second" if lineage["partition"] == "first" else "first"
    if drop is not None:
        del lineage[drop]
    return MeasuredCounts.model_validate(data)


@cache
def _split_fits() -> tuple[MeasuredCounts, MeasuredCounts, Profile, Profile]:
    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    fit_sub = kingston.compare(first.select(TRAIN)).fitted_profile()
    fit_full = kingston.compare(first).fitted_profile()
    return first, second, fit_sub, fit_full


@pytest.mark.parametrize(
    ("fit_on", "forged"),
    [
        # A relabeled selection of the fitted half, after a fit on a selection of that half.
        ("sub", lambda first: _relabeled(first.select(["readout"]))),
        ("sub", lambda first: _relabeled(first.select(["readout", "mirror"]))),
        ("sub", lambda first: _relabeled(first.select(["readout", "readout_1"]))),
        # A relabeled selection of a selection, after a fit on the whole half.
        (
            "full",
            lambda first: _relabeled(first.select(["readout", "readout_1"]).select(["readout"])),
        ),
        # A relabeled half, then a selection of it.
        ("sub", lambda first: _relabeled(first).select(["readout"])),
        ("full", lambda first: _relabeled(first).select(["readout"])),
        ("full", lambda first: _relabeled(first).select(["readout", "mirror"]).select(["readout"])),
        # A relabeled selection without one of its split digests.
        (
            "sub",
            lambda first: _relabeled(first.select(["readout"]), drop="split_counts_sha256"),
        ),
        (
            "sub",
            lambda first: _relabeled(
                first.select(["readout"]), drop="split_other_partition_sha256"
            ),
        ),
    ],
)
def test_a_relabeled_selection_of_the_fitted_half_withholds_the_test(
    fit_on: str, forged: Callable[[MeasuredCounts], MeasuredCounts]
) -> None:
    first, _, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full

    found = score(fit, forged(first))

    assert found.training_overlap == "reused"
    assert found.p_value is None and found.excess_noise_95 is None


def test_a_selection_without_split_digests_withholds_the_test_on_shared_programs() -> None:
    first, second, fit_sub, _ = _split_fits()
    for key in ("split_counts_sha256", "split_other_partition_sha256"):
        data = second.select(["readout"]).to_dict()
        del data["execution"]["options"]["lineage"][key]
        found = score(fit_sub, MeasuredCounts.model_validate(data))
        assert found.training_overlap == "reused" and found.p_value is None
    # A selection with disjoint programs shares no shot without any split record.
    data = second.select(HELD_FAR).to_dict()
    del data["execution"]["options"]["lineage"]["split_counts_sha256"]
    assert score(fit_sub, MeasuredCounts.model_validate(data)).training_overlap is None


def test_a_fit_without_a_split_digest_withholds_the_test_on_the_other_half() -> None:
    first, second, fit_sub, _ = _split_fits()
    data = fit_sub.to_dict()
    del data["unmodeled_error"]["fit"]["split_counts"]
    legacy = Profile.model_validate(data)

    for target in (second, second.select(["readout"])):
        found = score(legacy, target)
        assert found.training_overlap == "reused" and found.p_value is None
    assert score(legacy, second.select(HELD_FAR)).training_overlap is None


@pytest.mark.parametrize("fit_on", ["sub", "full"])
def test_the_other_half_and_its_selections_keep_the_test(fit_on: str) -> None:
    first, second, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full
    held = [
        second,
        second.select(HELD_FAR),
        second.select(["readout"]),
        second.select(["readout", "readout_1"]).select(["readout"]),
    ]
    if fit_on == "sub":
        held.append(first.select(HELD_FAR))

    for target in held:
        found = score(fit, target)
        assert found.training_overlap is None and found.p_value is not None


def test_a_fit_on_a_nested_split_half_keeps_the_test_on_the_other_nested_half() -> None:
    first, _, _, _ = _split_fits()
    low, high = first.split(0.5, seed=2)
    fit = nv.load(KINGSTON).compare(low.select(TRAIN)).fitted_profile()
    assert fit.unmodeled_error.fit.split_counts == low.sha256

    for target in (high, high.select(["readout"])):
        found = score(fit, target)
        assert found.training_overlap is None and found.p_value is not None
    for target in (_relabeled(low), _relabeled(low.select(["readout"])), first):
        assert score(fit, target).training_overlap == "reused"


def _edited(counts: MeasuredCounts, edit: Callable[[dict, dict], object]) -> MeasuredCounts:
    """``counts`` after ``edit(lineage, data)`` changes its dictionary, validated again."""
    data = counts.to_dict()
    edit(data["execution"]["options"]["lineage"], data)
    return MeasuredCounts.model_validate(data)


def _outer_split_id(first: MeasuredCounts) -> str:
    return counts_lineage(first)["split_id"]


def _nested_claims_outer_split(first: MeasuredCounts) -> MeasuredCounts:
    # Shots of the fitted readout circuit, from a nested split, with the outer split_id.
    nested = first.split(0.5, seed=1)[1].select(["readout"])
    return _edited(nested, lambda lineage, _: lineage.update(split_id=_outer_split_id(first)))


def _relabeled_with_a_made_up_half(first: MeasuredCounts) -> MeasuredCounts:
    return _edited(
        first.select(["readout", "readout_1"]).select(["readout"]),
        lambda lineage, _: lineage.update(
            partition="second", split_counts_sha256="sha256:" + "0" * 64
        ),
    )


def _relabeled_without_a_seed_then_selected(first: MeasuredCounts) -> MeasuredCounts:
    def edit(lineage: dict, _: dict) -> None:
        lineage["partition"] = "second"
        del lineage["seed"]

    return _edited(first, edit).select(["readout"])


def _list_partition(first: MeasuredCounts) -> MeasuredCounts:
    return _edited(first.select(["readout"]), lambda lineage, _: lineage.update(partition=[]))


def _relabeled_copy_of_the_half(first: MeasuredCounts) -> MeasuredCounts:
    def edit(lineage: dict, data: dict) -> None:
        lineage["partition"] = "second"
        data["execution"]["options"]["comment"] = "copy"

    return _edited(first, edit)


def _two_made_up_digests(first: MeasuredCounts) -> MeasuredCounts:
    return _edited(
        first.select(["readout"]),
        lambda lineage, _: lineage.update(
            partition="second",
            split_counts_sha256="sha256:" + "0" * 64,
            split_other_partition_sha256="sha256:" + "1" * 64,
        ),
    )


def _nested_shots_with_rewritten_records(first: MeasuredCounts) -> MeasuredCounts:
    # 1,000 shots of the 2,000 fitted readout shots, with every record of the outer second
    # half and one shot moved to another outcome, so no digest or histogram matches the fit.
    outer = counts_lineage(first)

    def edit(lineage: dict, data: dict) -> None:
        lineage.update(
            split_id=outer["split_id"],
            partition="second",
            split_parent_sha256=outer["parent_counts_sha256"],
            split_fraction=outer["fraction"],
            split_seed=outer["seed"],
            split_algorithm=outer["algorithm"],
            split_counts_sha256="sha256:" + "0" * 64,
            split_other_partition_sha256="sha256:" + "1" * 64,
        )
        histogram = data["circuits"][0]["counts"]
        most, least = max(histogram, key=histogram.get), min(histogram, key=histogram.get)
        histogram[most] -= 1
        histogram[least] += 1

    nested = first.split(0.5, seed=1)[1].select(["readout"])
    assert nested.circuits[0].shots == 1000
    return _edited(nested, edit)


SPLIT_FORGERIES = {
    "nested split with the outer split_id": _nested_claims_outer_split,
    "relabeled selection with a made-up half digest": _relabeled_with_a_made_up_half,
    "relabeled half without a seed, then selected": _relabeled_without_a_seed_then_selected,
    "partition that is a list": _list_partition,
    "relabeled copy of the fitted half": _relabeled_copy_of_the_half,
    "selection with two made-up digests": _two_made_up_digests,
    "nested shots with rewritten records": _nested_shots_with_rewritten_records,
}


@pytest.mark.parametrize("fit_on", ["sub", "full"])
@pytest.mark.parametrize("forgery", list(SPLIT_FORGERIES))
def test_a_forged_split_record_never_gives_a_test_on_fitted_shots(
    fit_on: str, forgery: str
) -> None:
    first, _, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full

    found = score(fit, SPLIT_FORGERIES[forgery](first))

    assert found.training_overlap == "reused"
    assert found.p_value is None and found.excess_noise_95 is None


def test_a_selection_that_names_the_fitted_half_as_the_other_half_withholds_the_test() -> None:
    first, second, fit_sub, _ = _split_fits()
    fitted_half = fit_sub.unmodeled_error.fit.split_counts
    forged = _edited(
        second.select(["readout"]),
        lambda lineage, _: lineage.update(split_other_partition_sha256=fitted_half),
    )
    assert score(fit_sub, forged).training_overlap == "reused"


def test_genuine_halves_with_an_equal_histogram_withhold_the_test() -> None:
    # Two genuine halves can give one histogram by chance. The check then withholds the test.
    first, second, fit_sub, _ = _split_fits()
    fitted = first.select(["readout"]).circuits[0]
    copied = _edited(
        second.select(["readout"]),
        lambda _, data: data["circuits"][0].update(counts=dict(fitted.counts)),
    )
    assert score(fit_sub, copied).training_overlap == "reused"
    assert score(fit_sub, second.select(["readout"])).training_overlap is None


def test_the_shots_of_a_scored_circuit_must_complete_the_fitted_split() -> None:
    # 2,000 fitted shots and 1,998 scored shots make 3,998, and split gives 1,999 of them to
    # the first half, not 2,000.
    first, second, fit_sub, _ = _split_fits()

    def drop_two_shots(_: dict, data: dict) -> None:
        histogram = data["circuits"][0]["counts"]
        histogram[max(histogram, key=histogram.get)] -= 2
        data["circuits"][0]["shots"] -= 2

    found = score(fit_sub, _edited(second.select(["readout"]), drop_two_shots))
    assert found.training_overlap == "reused"


@cache
def _fits_on_the_second_half() -> tuple[MeasuredCounts, MeasuredCounts, Profile, Profile]:
    kingston = nv.load(KINGSTON)
    first, second = load_counts(SUITE_EXAMPLE).split(0.5, seed=3)
    fit_sub = kingston.compare(second.select(TRAIN)).fitted_profile()
    fit_full = kingston.compare(second).fitted_profile()
    return first, second, fit_sub, fit_full


@pytest.mark.parametrize("fit_on", ["sub", "full"])
def test_a_fit_on_the_second_half_keeps_the_test_on_the_first_half(fit_on: str) -> None:
    first, second, fit_sub, fit_full = _fits_on_the_second_half()
    fit = fit_sub if fit_on == "sub" else fit_full
    assert fit.unmodeled_error.fit.split_partition == "second"
    held = [
        first,
        first.select(HELD_FAR),
        first.select(["readout"]),
        first.select(["readout", "readout_1"]).select(["readout"]),
    ]
    if fit_on == "sub":
        held.append(second.select(HELD_FAR))

    for target in held:
        found = score(fit, target)
        assert found.training_overlap is None and found.p_value is not None
    for target in (second, second.select(["readout"]), _relabeled(second.select(["readout"]))):
        assert score(fit, target).training_overlap == "reused"


def test_a_saved_fit_without_the_new_split_fields_reads_and_withholds_the_test() -> None:
    first, second, fit_sub, _ = _split_fits()
    for key in ("split_other_counts", "fit_shots", "fit_counts_hashes"):
        data = fit_sub.to_dict()
        del data["unmodeled_error"]["fit"][key]
        legacy = Profile.model_validate(data)
        assert Profile.from_dict(json.loads(legacy.to_json())) == legacy

        for target in (second, second.select(["readout"])):
            found = score(legacy, target)
            assert found.training_overlap == "reused" and found.p_value is None
        assert score(legacy, second.select(HELD_FAR)).training_overlap is None


@pytest.mark.parametrize("fit_on", ["sub", "full"])
@pytest.mark.parametrize("deleted", ["parent_counts_sha256", "op", "root_counts_sha256"])
def test_a_damaged_lineage_record_withholds_tests_on_training_shots(
    fit_on: str, deleted: str
) -> None:
    from noisevault.errors import CountsError

    kingston = nv.load(KINGSTON)
    first, _, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full

    for original in (first, first.select(["readout"])):
        data = original.to_dict()
        del data["execution"]["options"]["lineage"][deleted]
        edited = MeasuredCounts.model_validate(data)
        found = score(fit, edited)
        pair = paired(found, score(kingston, edited))
        assert found.training_overlap == "reused"
        assert found.p_value is None and found.excess_noise_95 is None
        assert pair.log.p_value is None

    # Disjoint held-out circuits still keep their test, while compare() refuses damaged lineage.
    held_data = first.select(HELD_FAR).to_dict()
    del held_data["execution"]["options"]["lineage"][deleted]
    held_edited = MeasuredCounts.model_validate(held_data)
    assert score(fit, held_edited).training_overlap is None
    with pytest.raises(CountsError, match="damaged lineage"):
        kingston.compare(held_edited)


def test_unhashable_op_and_overflow_fraction_withhold_tests_without_raising() -> None:
    first, _, fit_sub, fit_full = _split_fits()
    for fit in (fit_sub, fit_full):
        for target in (
            _edited(first, lambda lineage, _: lineage.__setitem__("op", {})),
            _edited(
                first,
                lambda lineage, _: lineage.update(partition="second", fraction=10**309),
            ),
            _edited(
                first.select(["readout"]),
                lambda lineage, _: lineage.update(partition="second", split_fraction=10**309),
            ),
        ):
            found = score(fit, target)
            assert found.training_overlap == "reused" and found.p_value is None


@pytest.mark.parametrize("fit_on", ["sub", "full"])
@pytest.mark.parametrize(
    "mode",
    ["truncate", "flip_digit", "short_string", "empty", "uppercase", "null_lineage"],
)
def test_a_mutated_or_null_root_lineage_still_withholds_tests_on_training_shots(
    fit_on: str, mode: str
) -> None:
    kingston = nv.load(KINGSTON)
    first, second, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full
    root_sha = counts_lineage(first)["root_counts_sha256"]
    other_last = "0" if root_sha[-1] != "0" else "1"

    def mutate(counts: MeasuredCounts) -> MeasuredCounts:
        data = counts.to_dict()
        if mode == "null_lineage":
            data["execution"]["options"]["lineage"] = None
            return MeasuredCounts.model_validate(data)
        line = data["execution"]["options"]["lineage"]
        replacements = {
            "truncate": root_sha[:-1],
            "flip_digit": root_sha[:-1] + other_last,
            "short_string": "x",
            "empty": "",
            "uppercase": root_sha.upper(),
        }
        line["root_counts_sha256"] = replacements[mode]
        return MeasuredCounts.model_validate(data)

    for original in (first, first.select(["readout"])):
        edited = mutate(original)
        found = score(fit, edited)
        pair = paired(found, score(kingston, edited))
        assert found.training_overlap == "reused"
        assert found.p_value is None and found.excess_noise_95 is None
        assert pair.log.p_value is None

    # Disjoint held-out circuits and genuine opposite halves still keep their tests.
    assert score(fit, mutate(first.select(HELD_FAR))).training_overlap is None
    held = score(fit, second)
    assert held.training_overlap is None and held.p_value is not None
    assert score(fit, second.select(["readout"])).training_overlap is None


def test_a_partial_fit_missing_root_counts_still_withholds_narrow_paired_wide_and_cli_tests(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from noisevault.cli import app
    from noisevault.events import score_wide

    kingston = nv.load(KINGSTON)
    first, second, fit_sub, _ = _split_fits()
    data = fit_sub.to_dict()
    del data["unmodeled_error"]["fit"]["root_counts"]
    partial = Profile.from_dict(data)

    for target in (
        first,
        first.select(["readout"]),
        first.select(TRAIN[:2]).select(["readout"]),
    ):
        found = score(partial, target)
        pair = paired(found, score(kingston, target))
        assert found.training_overlap == "reused"
        assert found.p_value is None and found.excess_noise_95 is None
        assert pair.log.p_value is None and pair.log.reason == "training_reuse"

    # Wide scorer shares the same reuse gate.
    wide = score_wide(
        {"fit": partial, "base": kingston},
        first,
        circuits=["readout"],
        samples=2000,
        seed=0,
    )
    fit_model = next(m for m in wide.models if m.name == "fit")
    assert fit_model.training_overlap == "reused"
    assert fit_model.rate_p == () and fit_model.events_margin is None
    assert len(wide.tests) == 1
    assert wide.tests[0].bit.reason == "training_reuse" and wide.tests[0].bit.p_value is None

    # CLI JSON output (paired against base calibration) also withholds the test on the partial fit.
    prof_path = tmp_path / "partial.profile.json"
    base_path = tmp_path / "base.profile.json"
    counts_path = tmp_path / "first.counts.json"
    prof_path.write_text(partial.to_json(), encoding="utf-8")
    base_path.write_text(kingston.to_json(), encoding="utf-8")
    first.save(counts_path)
    res = CliRunner().invoke(
        app, ["score", str(prof_path), str(base_path), str(counts_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    (cli_pair,) = payload["paired"]
    assert cli_pair["reason"] == "training_reuse" and cli_pair["log"]["p_value"] is None
    cli_fit = next(m for m in payload["models"] if m["ref"] == str(prof_path))
    assert cli_fit["training_overlap"] == "reused" and cli_fit["p_value"] is None

    # Disjoint held-out circuits still keep their test; opposite half cannot verify without root.
    assert score(partial, first.select(HELD_FAR)).training_overlap is None
    assert score(partial, second).training_overlap == "reused"


@pytest.mark.parametrize("fit_on", ["sub", "full"])
def test_a_nested_split_of_a_training_selection_with_mutated_root_withholds_tests(
    fit_on: str,
) -> None:
    kingston = nv.load(KINGSTON)
    first, second, fit_sub, fit_full = _split_fits()
    fit = fit_sub if fit_on == "sub" else fit_full

    child = first.select(["readout"]).split(0.5, seed=8)[0]
    deep_child = child.split(0.5, seed=9)[0]
    for target in (child, deep_child):
        data = target.to_dict()
        line = data["execution"]["options"]["lineage"]
        h = line["root_counts_sha256"]
        line["root_counts_sha256"] = h[:-1] + ("0" if h[-1] != "0" else "1")
        edited = MeasuredCounts.model_validate(data)
        found = score(fit, edited)
        pair = paired(found, score(kingston, edited))
        assert found.training_overlap == "reused"
        assert found.p_value is None and found.excess_noise_95 is None
        assert pair.log.p_value is None

    # Disjoint nested split and genuine opposite half keep their tests.
    held_child = first.select(HELD_FAR).split(0.5, seed=8)[0]
    assert score(fit, held_child).training_overlap is None
    assert score(fit, second).training_overlap is None
    assert score(fit, second.select(["readout"])).training_overlap is None


def test_a_fit_with_a_one_digit_changed_root_still_withholds_tests_on_its_original_suite(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from noisevault.cli import app
    from noisevault.events import score_wide

    root = load_counts(SUITE_EXAMPLE)
    kingston = nv.load(KINGSTON)
    good = kingston.compare(root.select(TRAIN)).fitted_profile()
    data = good.to_dict()
    h = data["unmodeled_error"]["fit"]["root_counts"]
    data["unmodeled_error"]["fit"]["root_counts"] = h[:-1] + ("0" if h[-1] != "0" else "1")
    bad = Profile.from_dict(data)

    # Full suite, named training circuits, Forecast.select, and file selection all withhold tests.
    whole = score(bad, root)
    assert whole.training_overlap == "reused"
    assert whole.p_value is None and whole.excess_noise_95 is None
    assert paired(whole, score(kingston, root)).log.p_value is None

    named = score(bad, root, circuits=TRAIN)
    assert named.training_overlap == "reused" and named.p_value is None
    selected_fc = whole.select(TRAIN)
    assert selected_fc.training_overlap == "reused" and selected_fc.p_value is None
    assert score(bad, root.select(TRAIN)).training_overlap == "reused"

    # Wide scorer and CLI also withhold tests.
    wide = score_wide(
        {"fit": bad, "base": kingston}, root, circuits=["readout"], samples=2000, seed=0
    )
    fit_model = next(m for m in wide.models if m.name == "fit")
    assert fit_model.training_overlap == "reused"
    assert fit_model.rate_p == () and fit_model.events_margin is None
    assert wide.tests[0].bit.reason == "training_reuse" and wide.tests[0].bit.p_value is None

    prof_path = tmp_path / "bad.profile.json"
    base_path = tmp_path / "base.profile.json"
    counts_path = tmp_path / "root.counts.json"
    prof_path.write_text(bad.to_json(), encoding="utf-8")
    base_path.write_text(kingston.to_json(), encoding="utf-8")
    root.save(counts_path)
    res = CliRunner().invoke(
        app, ["score", str(prof_path), str(base_path), str(counts_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    (cli_pair,) = payload["paired"]
    assert cli_pair["reason"] == "training_reuse" and cli_pair["log"]["p_value"] is None

    # Disjoint held-out circuits still keep their test.
    held = score(bad, root, circuits=HELD_FAR)
    assert held.training_overlap is None and held.p_value is not None

    # A lineage-bearing fit whose overlap is unknown uses a neutral warning, not "no lineage".
    copy_data = root.to_dict()
    copy_data["execution"]["options"]["note"] = "copied"
    copy_counts = MeasuredCounts.model_validate(copy_data)
    unknown = score(good, copy_counts)
    assert unknown.training_overlap == "unknown"
    text = " ".join(unknown.summary().split())
    assert "records no lineage" not in text
    assert "does not resolve whether they share shots" in text
    assert "not an independent validation" in text


def test_a_mixed_input_or_deeper_selection_fit_still_withholds_tests_after_a_one_digit_root_edit(
    tmp_path: Path,
) -> None:
    from itertools import combinations

    from typer.testing import CliRunner

    from noisevault.cli import app
    from noisevault.events import score_wide

    suite = load_counts(SUITE_EXAMPLE)
    base = nv.load(KINGSTON)

    def flip(h: str) -> str:
        return h[:-1] + ("0" if h[-1] != "0" else "1")

    # Every selection of the suite containing all three training circuits (all 16 subsets)
    # withholds tests on the original suite after a 1-digit root_counts edit.
    others = [c.name for c in suite.circuits if c.name not in TRAIN]
    checked = 0
    for r in range(len(others) + 1):
        for extra in combinations(others, r):
            names = [*TRAIN, *extra]
            sel = suite.select(names)
            good = base.compare(sel).fitted_profile()
            assert list(good.unmodeled_error.fit.input_circuits) == [c.name for c in sel.circuits]
            data = good.to_dict()
            data["unmodeled_error"]["fit"]["root_counts"] = flip(
                data["unmodeled_error"]["fit"]["root_counts"]
            )
            bad = Profile.from_dict(data)
            assert score(bad, suite).training_overlap == "reused", names
            assert score(bad, suite, circuits=TRAIN).training_overlap == "reused", names
            assert score(bad, suite).select(TRAIN).training_overlap == "reused", names
            checked += 1
    assert checked == 16

    # Check mixed input [*TRAIN, "mirror"] across paired, wide, CLI, and held-out controls,
    # both with input_circuits and as a legacy profile without input_circuits, plus depth-2.
    inp = suite.select([*TRAIN, "mirror"])
    good_mix = base.compare(inp).fitted_profile()
    deep = inp.select(TRAIN)
    good_deep = base.compare(deep).fitted_profile()

    for label, prof, drop_input in (
        ("mixed_with_input_circuits", good_mix, False),
        ("mixed_legacy_without_input_circuits", good_mix, True),
        ("depth2_without_input_circuits", good_deep, True),
    ):
        data = prof.to_dict()
        data["unmodeled_error"]["fit"]["root_counts"] = flip(
            data["unmodeled_error"]["fit"]["root_counts"]
        )
        if drop_input:
            data["unmodeled_error"]["fit"].pop("input_circuits", None)
        edited = Profile.from_dict(data)

        whole = score(edited, suite)
        assert whole.training_overlap == "reused", label
        assert whole.p_value is None and whole.excess_noise_95 is None, label
        assert paired(whole, score(base, suite)).log.p_value is None, label
        assert paired(whole, score(base, suite)).quadratic.p_value is None, label
        assert score(edited, suite, circuits=TRAIN).training_overlap == "reused", label
        assert whole.select(TRAIN).training_overlap == "reused", label
        assert score(edited, suite.select(TRAIN)).training_overlap == "reused", label

        # Mirror (held out even though it was in inp) and HELD_FAR keep valid tests.
        mirror_fc = score(edited, suite, circuits=["mirror"])
        assert mirror_fc.training_overlap is None and mirror_fc.p_value is not None, label
        far_fc = score(edited, suite, circuits=HELD_FAR)
        assert far_fc.training_overlap is None and far_fc.p_value is not None, label

        wide = score_wide(
            {"fit": edited, "base": base}, suite, circuits=["readout"], samples=2000, seed=0
        )
        fit_model = next(m for m in wide.models if m.name == "fit")
        assert fit_model.training_overlap == "reused", label
        assert fit_model.rate_p == () and fit_model.events_margin is None, label
        assert wide.tests[0].bit.p_value is None, label

    # CLI JSON also reports training_reuse for the mixed-input edited profile.
    mix_data = good_mix.to_dict()
    mix_data["unmodeled_error"]["fit"]["root_counts"] = flip(
        mix_data["unmodeled_error"]["fit"]["root_counts"]
    )
    mix_bad = Profile.from_dict(mix_data)
    prof_path = tmp_path / "mix_bad.profile.json"
    base_path = tmp_path / "base.profile.json"
    counts_path = tmp_path / "suite.counts.json"
    prof_path.write_text(mix_bad.to_json(), encoding="utf-8")
    base_path.write_text(base.to_json(), encoding="utf-8")
    suite.save(counts_path)
    res = CliRunner().invoke(
        app, ["score", str(prof_path), str(base_path), str(counts_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["paired"][0]["log"]["outcome"] == "training_reuse"

    # A changed-option copy of suite stays unknown even for a mixed-input fit.
    copy_data = suite.to_dict()
    copy_data["execution"]["options"]["note"] = "copied"
    copy_counts = MeasuredCounts.model_validate(copy_data)
    assert score(good_mix, copy_counts).training_overlap == "unknown"
