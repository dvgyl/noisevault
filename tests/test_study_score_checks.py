from __future__ import annotations

import math

import numpy as np
import pytest

from noisevault.profile import Profile
from noisevault.score import LEVEL, RuleTest, rule_test
from noisevault.suite import role
from study import score_checks


@pytest.fixture(scope="module")
def hidden() -> dict:
    return score_checks.hidden_check(jobs=300, seed=3)


def test_the_hidden_device_gives_the_two_models_the_same_expected_score() -> None:
    truth = score_checks.hidden_truth()
    a = score_checks.hidden_model(score_checks.A_RARE)
    b = score_checks.hidden_model(score_checks.B_RARE)
    assert truth.sum() == pytest.approx(1.0)
    assert score_checks.B_RARE < truth[1] < score_checks.A_RARE
    assert abs(float(truth @ (np.log(a) - np.log(b)))) < 1e-15


def test_step_2_holds_the_level_and_step_1_takes_it_away(hidden: dict) -> None:
    verdicts = hidden["verdicts"]
    diagnostic = hidden["diagnostic_verdicts"]
    # With no shot of R, step 1 hides R in the normal diagnostic,
    # while descriptive default declares zero winners.
    assert diagnostic["steps 1 and 2"]["b"] > 0.8
    assert verdicts["steps 1 and 2"] == {"a": 0.0, "b": 0.0}
    assert verdicts["no step"]["b"] > 0.8
    assert verdicts["step 2 only"] == {"a": 0.0, "b": 0.0}
    assert diagnostic["step 2 only"] == {"a": 0.0, "b": 0.0}
    assert hidden["difference_rare"] == pytest.approx(math.log(0.0004 / 1e-12))


def test_a_result_that_no_shot_showed_misleads_only_the_natural_test() -> None:
    a, b = 0.001, 1e-12
    wrong = score_checks.matched_wrong(a, b)
    expected = wrong * math.log(a / b) + (1 - wrong) * math.log((1 - a) / (1 - b))
    assert wrong == pytest.approx(4.8276755196e-5, rel=1e-9)
    assert expected == pytest.approx(0.0, abs=1e-15)
    found = score_checks.unseen_check(jobs=200, shots=2000, seed=42)
    assert found["truth"][1] == pytest.approx(0.100004999926, rel=1e-9)
    assert found["verdicts"]["steps 1 and 2"] == {"a": 0.0, "b": 0.0}
    assert found["diagnostic_verdicts"] == {"steps 1 and 2": {"a": 0.0, "b": 0.0}}
    assert found["verdicts"]["no step"]["a"] == 0.0
    assert found["verdicts"]["no step"]["b"] > 0.85
    assert found["verdicts"]["no step"]["b"] == pytest.approx(1 - found["occurred"], abs=0.02)


def test_the_unseen_diagnostic_gives_an_alarm_when_the_counts_favor_a() -> None:
    # The positive control of the unseen case. It has the two models of ``unseen_check`` and
    # 2,000 shots on each circuit. The first circuit reads wrong in 5 shots: model a expects 2
    # wrong readouts and model b expects almost none. The second circuit reads wrong in 200
    # shots, as the two models expect.
    circuits = score_checks.unseen_circuits([5, 200], 2000)
    test = rule_test("log", circuits, np.log, group_rare=True)
    assert test.p_value == pytest.approx(0.0281, abs=1e-4)
    assert test.p_value < LEVEL
    assert score_checks._diagnostic_direction(test) == "a"
    assert test.better == "neither"

    swapped = [(counts, b, a) for counts, a, b in circuits]
    test = rule_test("log", swapped, np.log, group_rare=True)
    assert score_checks._diagnostic_direction(test) == "b"


def test_the_unseen_check_counts_the_alarms_of_a_device_that_favors_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This device reads wrong in 1 of 100 shots on each circuit. Model b gives a wrong readout
    # of the first circuit almost no probability, so the diagnostic must favor model a.
    monkeypatch.setattr(score_checks, "matched_wrong", lambda a, b: 0.01)
    found = score_checks.unseen_check(jobs=20, shots=2000, seed=42)
    assert found["diagnostic_verdicts"]["steps 1 and 2"] == {"a": 1.0, "b": 0.0}
    assert found["verdicts"]["steps 1 and 2"] == {"a": 0.0, "b": 0.0}


def _tested(p_value: float | None, difference: float | None, reason: str) -> RuleTest:
    return RuleTest("log", "tested", difference, 0.01, 2.0, p_value, "neither", reason)


@pytest.mark.parametrize(
    ("p_value", "difference", "reason", "side"),
    [
        (math.nextafter(LEVEL, 0), 0.1, "diagnostic_only", "a"),
        (math.nextafter(LEVEL, 0), -0.1, "diagnostic_only", "b"),
        (0.0, -0.1, "pooling_sensitive", "b"),
        (LEVEL, 0.1, "insufficient_evidence", "neither"),
        (LEVEL, -0.1, "insufficient_evidence", "neither"),
        (0.01, 0.0, "diagnostic_only", "neither"),
        (None, 0.1, "support_conflict", None),
        (None, None, "a_ruled_out", None),
        (math.nan, 0.1, "numerical_failure", None),
        (-0.01, 0.1, "diagnostic_only", None),
        (1.5, 0.1, "insufficient_evidence", None),
        (math.inf, 0.1, "insufficient_evidence", None),
        (-math.inf, 0.1, "diagnostic_only", None),
        (False, 0.1, "diagnostic_only", None),
        (True, 0.1, "insufficient_evidence", None),
        (0.01, False, "diagnostic_only", None),
        (0.01, True, "diagnostic_only", None),
    ],
)
def test_an_alarm_is_a_valid_p_value_below_the_level(
    p_value: float | None, difference: float | None, reason: str, side: str | None
) -> None:
    assert score_checks._diagnostic_direction(_tested(p_value, difference, reason)) == side


def test_a_job_with_no_diagnostic_is_not_a_job_with_no_alarm() -> None:
    alarm, quiet = _tested(0.01, 0.1, "diagnostic_only"), _tested(0.5, 0.1, "insufficient_evidence")
    missing = _tested(None, 0.1, "support_conflict")
    assert score_checks._alarm_shares("form", [alarm, quiet]) == {"a": 0.5, "b": 0.0}
    with pytest.raises(ValueError, match="form: 1 of 3 jobs have no normal diagnostic"):
        score_checks._alarm_shares("form", [alarm, quiet, missing])


@pytest.mark.parametrize(
    ("p_value", "difference"),
    [
        (-0.01, 0.1),
        (1.5, 0.1),
        (math.inf, 0.1),
        (-math.inf, 0.1),
        (math.nan, 0.1),
        (False, 0.1),
        (True, 0.1),
        (0.01, False),
        (0.01, True),
    ],
)
def test_a_job_with_an_invalid_diagnostic_stops_the_count(
    p_value: float, difference: float
) -> None:
    quiet = _tested(0.5, 0.1, "insufficient_evidence")
    invalid = _tested(p_value, difference, "diagnostic_only")
    with pytest.raises(ValueError, match="form: 1 of 2 jobs have no normal diagnostic"):
        score_checks._alarm_shares("form", [quiet, invalid])


def test_the_natural_test_adds_the_circuits() -> None:
    one = (np.array([900, 100]), np.array([1.0, -1.0]))
    flat = (np.array([10, 0]), np.array([0.5, 9.0]))
    assert score_checks.natural_verdict_of([flat, flat]) == "neither"
    assert score_checks.natural_verdict_of([one, flat]) == "a"


def test_the_natural_test_has_no_verdict_with_no_variance() -> None:
    assert score_checks.natural_verdict(np.array([10, 0]), np.array([0.5, 9.0])) == "neither"
    assert score_checks.natural_verdict(np.array([900, 100]), np.array([1.0, -1.0])) == "a"


def test_the_smallest_difference_meets_the_hoeffding_bound() -> None:
    low, high = score_checks.shot_range()
    assert low == pytest.approx(4 * math.log(0.99 / 0.99988))
    assert high == pytest.approx(4 * math.log(0.01 / 0.00012))
    t = score_checks.smallest_difference(high - low, 1250)
    assert 2 * math.exp(-2 * 1250 * t**2 / (high - low) ** 2) == pytest.approx(LEVEL)
    assert round(t, 3) == 0.681


def test_safe_report_gives_both_shot_numbers() -> None:
    text = score_checks.safe_report()
    assert "width 17.73" in text
    assert "36250 shots" in text and "verdict 0.126" in text


def _device() -> Profile:
    return Profile.uniform(
        "toy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.01,
        two_qubit_error=0.02,
        readout_error=0.03,
        connectivity=[(0, 1)],
    )


@pytest.fixture(scope="module")
def chain() -> dict:
    profile = _device()
    return score_checks.chain_check(profile, (0, 1), fresh=5, shots=200, jobs=2)


def test_the_chain_circuits_leave_out_the_probe_circuits() -> None:
    circuits = score_checks.chain_circuits(_device(), (0, 1), fresh=5)
    assert circuits
    assert all(set(c.qubits) <= {0, 1} and role(c.name) != "probe" for c in circuits)
    assert "deep_d8_f5" in [c.name for c in circuits]


def test_the_matched_factor_gives_the_same_expected_loss(chain: dict) -> None:
    assert chain["above"] > score_checks.TRUTH
    assert chain["loss_above"] == pytest.approx(chain["loss_below"], rel=1e-6)


def test_the_chain_check_counts_the_diagnostic_alarms(chain: dict) -> None:
    # Two jobs of 200 shots. Below against above gives an alarm in job 0 only (p = 0.037, then
    # 0.75), and so does the truth against near (p = 0.002, then 0.51). The truth against plain
    # gives an alarm in both jobs.
    names = ("level", "power_near", "wrong_near", "power_plain")
    assert tuple(chain[name] for name in names) == (0.5, 0.5, 0.0, 1.0)
    assert chain["verdicts"] == {
        "below and above": {"a": 0.0, "b": 0.0},
        "truth and near": {"a": 0.0, "b": 0.0},
        "truth and plain": {"a": 0.0, "b": 0.0},
    }


def test_the_chain_check_stops_when_a_diagnostic_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A near model equal to the truth gives identical forecasts, which have no diagnostic.
    monkeypatch.setattr(score_checks, "NEAR", score_checks.TRUTH)
    with pytest.raises(ValueError, match="truth and near: 2 of 2 jobs have no normal diagnostic"):
        score_checks.chain_check(_device(), (0, 1), fresh=5, shots=200, jobs=2)


def test_the_chain_report_labels_the_alarms_and_the_winners() -> None:
    text = score_checks.chain_report(_device(), (0, 1), fresh=5, shots=200, jobs=2)
    lines = text.splitlines()
    assert "level (normal diagnostic alarm between below and above): 0.5000" in lines
    assert (
        "power (normal diagnostic alarm), truth against near (1.4): 0.5000;"
        " alarm for the wrong model: 0.0000"
    ) in lines
    assert "power (normal diagnostic alarm), truth against plain (1.0): 1.0000" in lines
    for pair in ("below and above", "truth and near", "truth and plain"):
        assert f"descriptive winner, {pair}: 0.0000" in lines


def test_a_result_that_the_truth_cannot_give_adds_no_loss() -> None:
    truth, model = [np.array([0.5, 0.5, 0.0])], [np.array([0.25, 0.75, 0.0])]
    by_hand = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert score_checks.divergence(truth, model) == pytest.approx(by_hand)
    assert score_checks.divergence(truth, [np.array([0.5, 0.0, 0.5])]) == math.inf


def test_a_readout_error_of_0_still_gives_two_models_with_the_same_loss() -> None:
    profile = Profile.uniform(
        "exact_readout",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.01,
        two_qubit_error=0.02,
        readout_error=0.0,
        connectivity=[(0, 1)],
    )
    circuits = score_checks.chain_circuits(profile, (0, 1), fresh=5)
    above, target = score_checks.matched_factor(profile, circuits)
    exact = score_checks.outcome_probabilities(
        score_checks.gate_factor(profile, score_checks.TRUTH), circuits
    )
    found = score_checks.outcome_probabilities(score_checks.gate_factor(profile, above), circuits)
    assert target > 0 and above > score_checks.TRUTH
    assert score_checks.divergence(exact, found) == pytest.approx(target, rel=1e-6)


def test_the_check_refuses_when_no_factor_has_the_same_loss(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # With errors near full depolarization, no factor up to the limit loses as much as 1.2.
    profile = Profile.uniform(
        "noisy",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.49,
        two_qubit_error=0.74,
        readout_error=0.03,
        connectivity=[(0, 1)],
    )
    circuits = score_checks.chain_circuits(profile, (0, 1), fresh=5)
    with pytest.raises(ValueError, match="no gate factor from 1.5 to 20.0 has the expected"):
        score_checks.matched_factor(profile, circuits)


def test_the_plain_model_has_no_correction_of_the_profile(chain: dict) -> None:
    corrected = score_checks.gate_factor(_device(), score_checks.TRUTH)
    again = score_checks.chain_check(corrected, (0, 1), fresh=5, shots=200, jobs=2)
    assert again == chain


def test_main_runs_one_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert score_checks.main(["hidden", "--jobs", "20", "--shots", "500"]) == 0
    out = capsys.readouterr().out
    assert "500 shots, 20 jobs, seed 11" in out
    assert out.count("descriptive winner") == out.count("normal diagnostic alarm") == 2
    assert out.count("natural test verdict") == 1


def test_main_stops_when_a_diagnostic_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two equal models give identical forecasts, which have no diagnostic.
    monkeypatch.setattr(score_checks, "B_RARE", score_checks.A_RARE)
    assert score_checks.main(["hidden", "--jobs", "20"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "steps 1 and 2: 20 of 20 jobs have no normal diagnostic" in captured.err


def _rows(check: str, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """The label and the values of each result line of a check with its default options."""
    assert score_checks.main([check]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if ": for a " in line]
    return dict(line.split(": ", 1) for line in lines)


NO_JOB = "for a 0.0000, for b 0.0000, all 0.0000 (0 of 4000 jobs)"


def test_the_unseen_report_gives_the_published_numbers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # docs/scoring.md gives these numbers.
    assert _rows("unseen", capsys) == {
        "steps 1 and 2, descriptive winner": NO_JOB,
        "steps 1 and 2, normal diagnostic alarm": NO_JOB,
        "no step, natural test verdict": (
            "for a 0.0000, for b 0.9175, all 0.9175 (3670 of 4000 jobs)"
        ),
    }


def test_the_hidden_report_gives_the_published_numbers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # docs/scoring.md gives these numbers.
    assert _rows("hidden", capsys) == {
        "steps 1 and 2, descriptive winner": NO_JOB,
        "steps 1 and 2, normal diagnostic alarm": (
            "for a 0.0000, for b 0.9545, all 0.9545 (3818 of 4000 jobs)"
        ),
        "step 2 only, descriptive winner": NO_JOB,
        "step 2 only, normal diagnostic alarm": NO_JOB,
        "no step, natural test verdict": (
            "for a 0.0000, for b 0.9570, all 0.9570 (3828 of 4000 jobs)"
        ),
    }
