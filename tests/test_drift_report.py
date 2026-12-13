from __future__ import annotations

import contextlib
import io
import json
import shutil
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fake_ibm import FakeIBM, load_script, noisy_fake

import noisevault as nv
from noisevault.compare import compare
from noisevault.counts import load_counts, plan, simulate
from noisevault.diff import diff

campaign = load_script("ibm_campaign")
drift = load_script("drift_report")

WEEKS = (date(2026, 11, 2), date(2026, 11, 9), date(2026, 11, 16))
# IBM recalibrates before weeks 2 and 3: (error scale, calibration time). Each time is in the
# past, because counts must run after their calibration.
RECALIBRATIONS = {
    date(2026, 11, 9): (1.5, datetime(2026, 1, 12, 6, tzinfo=UTC)),
    date(2026, 11, 16): (0.8, datetime(2026, 1, 19, 6, tzinfo=UTC)),
}


@dataclass
class Weeks:
    root: Path
    report: dict[str, Any]


@pytest.fixture(scope="module")
def weeks(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Weeks]:
    """Three weekly campaign runs on a fake ibm_fez. IBM recalibrates before weeks 2 and 3."""
    folder = tmp_path_factory.mktemp("drift")
    root = folder / "campaign"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("NOISEVAULT_HOME", str(folder / "nv_home"))
        ibm = FakeIBM(monkeypatch, {"ibm_fez": noisy_fake()})
        for week in WEEKS:
            if week in RECALIBRATIONS:
                ibm.recalibrate("ibm_fez", *RECALIBRATIONS[week])
            account = ibm.account(campaign)
            run = campaign.Campaign(
                root=root, account=account, budget=campaign.Budget(None, 0.0), shots=2000
            )
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                statuses = run.run(["ibm_fez"], week)
            assert {s.state for s in statuses} == {"collected"}, statuses
        yield Weeks(root, drift.report(root))


def _runs(report: dict[str, Any], device: str, series: str) -> list[dict[str, Any]]:
    return [r for r in report["devices"][device]["runs"] if r["series"] == series]


def _changes(report: dict[str, Any], device: str, series: str) -> list[dict[str, Any]]:
    return [c for c in report["devices"][device]["changes"] if c["series"] == series]


def test_each_run_of_the_campaign_has_a_gate_and_a_readout_factor(weeks: Weeks) -> None:
    for kind in ("best", "median"):
        runs = _runs(weeks.report, "ibm_fez", kind)
        assert [r["date"] for r in runs] == [w.isoformat() for w in WEEKS]
        for run in runs:
            week = weeks.root / "ibm_fez" / run["date"]
            chains = json.loads((week / "chains.json").read_text())
            fit = run["fit"]
            assert run["profile"] == "execution" and run["copies"] == 1
            assert fit["state"] == "fitted"
            assert fit["qubits"] == run["chain"] == chains[kind]["qubits"]
            for axis in ("gates", "readout"):
                factor = fit[axis]
                assert "not_identified" not in factor, factor
                assert factor["factor"] > 0


def test_consecutive_runs_of_a_series_show_the_change_of_their_execution_profiles(
    weeks: Weeks,
) -> None:
    changes = _changes(weeks.report, "ibm_fez", "best")
    assert [(c["from_date"], c["to_date"]) for c in changes] == [
        ("2026-11-02", "2026-11-09"),
        ("2026-11-09", "2026-11-16"),
    ]
    for change, scale in zip(changes, (1.5, 0.8), strict=True):
        assert change["profiles"] == ["execution", "execution"]
        assert not change["identical"]
        medians = {m["metric"]: m for m in change["medians"]}
        assert medians["error_1q"]["relative"] == pytest.approx(scale - 1, abs=0.02)
        assert medians["readout_error"]["relative"] == pytest.approx(scale - 1, abs=0.02)
        assert change["qubits"] and len(change["qubits"]) <= drift.TOP
        assert change["summary"].startswith("ibm_fez@")


def test_each_fit_is_the_nv_compare_fit_of_the_counts_on_their_bound_profile(
    weeks: Weeks,
) -> None:
    for run in weeks.report["devices"]["ibm_fez"]["runs"]:
        week = weeks.root / "ibm_fez" / run["date"]
        profile = nv.load(week / f"{run['series']}.profile.json")
        counts = load_counts(week / f"{run['series']}.counts.json")
        expected = compare(profile, counts).to_dict()
        assert run["counts_sha256"] == counts.sha256
        assert run["fit"] == {"state": "fitted", **{k: expected[k] for k in drift.FIT_KEYS}}


def test_main_writes_json_and_markdown(weeks: Weeks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        assert drift.main(["--root", str(weeks.root), "-o", str(out)]) == 0
    data = json.loads((out / "drift.json").read_text())
    assert data["nv_drift"] == drift.REPORT_FORMAT
    assert data["noisevault"] == nv.__version__
    assert list(data["devices"]) == ["ibm_fez"]
    assert (out / "drift.md").read_text() == drift.markdown(data)
    assert printed.getvalue() == f"wrote {out / 'drift.json'}\nwrote {out / 'drift.md'}\n"


def test_a_pending_job_a_planning_profile_and_appledouble_files_show_in_the_report(
    weeks: Weeks, tmp_path: Path
) -> None:
    root = tmp_path / "campaign"
    shutil.copytree(weeks.root / "ibm_fez" / "2026-11-02", root / "ibm_fez" / "2026-11-02")
    week = root / "ibm_fez" / "2026-11-02"
    (week / "median.counts.json").rename(week / "median.job.json")
    (week / "best.profile.json").unlink()
    (week / "._best.counts.json").write_bytes(b"")
    (week / "._best-deep.counts.json").write_bytes(b"")
    (root / "ibm_fez" / "._2026-11-09").mkdir()
    found = drift.report(root)["devices"]["ibm_fez"]
    (run,) = found["runs"]
    assert found["waiting"] == [{"date": "2026-11-02", "series": "median"}]
    assert run["series"] == "best" and run["profile"] == "planning"
    assert found["changes"] == [] and found["unread"] == []
    text = drift.markdown(drift.report(root))
    assert "| planning only |" in text
    assert "| 2026-11-02 | median | | | submitted | | |" in text
    assert "No series has two runs yet." in text


def test_main_names_a_missing_campaign_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert drift.main(["--root", str(tmp_path / "none")]) == 1
    assert capsys.readouterr().err.startswith(f"error: no campaign folder {tmp_path / 'none'}\n")


def test_damaged_files_give_errors_and_the_report_goes_on(weeks: Weeks, tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    for name in ("2026-11-02", "2026-11-09"):
        shutil.copytree(weeks.root / "ibm_fez" / name, root / "ibm_fez" / name)
    week = root / "ibm_fez" / "2026-11-09"
    (week / "best.profile.json").write_text("[]")
    (week / "median.counts.json").write_text("{")
    found = drift.report(root)["devices"]["ibm_fez"]
    (best,) = [r for r in found["runs"] if r["series"] == "best" and r["date"] == "2026-11-09"]
    assert best["profile"] == "damaged" and best["fit"]["state"] == "error"
    assert "best.profile.json" in best["fit"]["error"]
    (unread,) = found["unread"]
    assert (unread["date"], unread["series"]) == ("2026-11-09", "median")
    assert str(root) not in unread["error"]
    (change,) = [c for c in found["changes"] if c["series"] == "best"]
    assert change["error"] == "a run of the two has no profile"
    assert "Not compared: a run of the two has no profile." in drift.markdown(drift.report(root))


# The deep series: synthetic runs of a 4-qubit device, with a chain change and a missing week.

DEEP_WEEKS = {
    date(2026, 11, 16): (1.0, [0, 1]),
    date(2026, 11, 23): (1.4, [0, 1]),
    # No run in the week of 2026-11-30.
    date(2026, 12, 7): (0.7, [2, 3]),
}
MEDIAN_CHAIN = [1, 2]


def _ibm_profile(scale: float, when: datetime) -> nv.Profile:
    profile = nv.Profile.uniform(
        "ibm_fez",
        technology="superconducting",
        num_qubits=4,
        one_qubit_error=0.002 * scale,
        two_qubit_error=0.02 * scale,
        readout_error=0.02 * scale,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1), (1, 2), (2, 3)],
    )
    device = profile.device.model_copy(update={"vendor": "ibm", "calibrated_at": when})
    return profile.model_copy(update={"device": device})


def _deep_run(folder: Path, kind: str, profile: nv.Profile, chain: list[int], seed: int) -> None:
    when = profile.device.calibrated_at
    assert when is not None
    counts = simulate(profile, plan(profile, chain), shots=400, seed=seed, run_at=when + HOUR)
    counts.save(folder / f"{kind}.counts.json")
    profile.save(folder / f"{kind}.profile.json")


HOUR = timedelta(hours=3)


@pytest.fixture(scope="module")
def deep(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("deep") / "campaign"
    for seed, (week, (scale, chain)) in enumerate(DEEP_WEEKS.items()):
        folder = root / "ibm_fez" / week.isoformat()
        folder.mkdir(parents=True)
        when = datetime(week.year, week.month, week.day, tzinfo=UTC)
        executed = _ibm_profile(scale, when)
        _ibm_profile(scale * 1.1, when - timedelta(days=1)).save(folder / "calibration.json")
        chains = {"best": {"qubits": chain}, "median": {"qubits": MEDIAN_CHAIN}}
        (folder / "chains.json").write_text(json.dumps(chains))
        _deep_run(folder, "best-deep", executed, chain, seed)
        _deep_run(folder, "median-deep", executed, MEDIAN_CHAIN, seed + 10)
    first = root / "ibm_fez" / "2026-11-16"
    shutil.copyfile(first / "best-deep.counts.json", first / "best-deep.counts.json.gz")
    (first / "._best-deep.counts.json").write_bytes(b"\0")
    second = root / "ibm_fez" / "2026-11-23"
    _deep_run(
        second, "best-trial", _ibm_profile(1.4, datetime(2026, 11, 24, tzinfo=UTC)), [0, 1], 9
    )
    (root / "ibm_fez" / "2026-12-07" / "median-deep.profile.json").unlink()
    return root


def test_the_deep_files_make_their_own_series_and_a_copy_is_one_run(deep: Path) -> None:
    found = drift.report(deep)
    runs = found["devices"]["ibm_fez"]["runs"]
    assert {r["series"] for r in runs} == {"best-deep", "median-deep"}
    best = _runs(found, "ibm_fez", "best-deep")
    assert [r["week"] for r in best] == ["2026-11-16", "2026-11-23", "2026-12-07"]
    assert [r["copies"] for r in best] == [2, 1, 1]
    assert [r["chain"] for r in best] == [[0, 1], [0, 1], [2, 3]]
    assert all(r["fit"]["state"] == "fitted" for r in best)
    assert all(r["profile_binds_counts"] is True for r in best)
    first = deep / "ibm_fez" / "2026-11-16"
    assert best[0]["counts_sha256"] == load_counts(first / "best-deep.counts.json").sha256
    assert (
        best[0]["calibration"] == nv.load(first / "best-deep.profile.json").calibration_fingerprint
    )
    assert best[0]["calibration"] != nv.load(first / "calibration.json").calibration_fingerprint


def test_a_trial_series_is_in_the_report_only_when_asked(deep: Path) -> None:
    found = drift.report(deep, trials=True)
    (trial,) = _runs(found, "ibm_fez", "best-trial")
    assert trial["week"] == "2026-11-23" and trial["profile"] == "execution"
    assert found["trials"] is True and drift.report(deep)["trials"] is False


def test_a_change_compares_execution_profiles_and_records_the_chain_change(deep: Path) -> None:
    found = drift.report(deep)
    first, second = _changes(found, "ibm_fez", "best-deep")
    assert (first["from"], first["to"]) == ("2026-11-16", "2026-11-23")
    assert first["chain_before"] == first["chain_after"] == [0, 1]
    assert first["qubits_changed"] is False and first["shared_qubits"] == 2
    assert first["missing_weeks"] == []
    week = deep / "ibm_fez"
    expected = diff(
        nv.load(week / "2026-11-16" / "best-deep.profile.json"),
        nv.load(week / "2026-11-23" / "best-deep.profile.json"),
        top=drift.TOP,
    )
    assert {k: first[k] for k in expected.to_dict()} == expected.to_dict()
    medians = {m["metric"]: m for m in first["medians"]}
    assert medians["error_1q"]["relative"] == pytest.approx(0.4, abs=1e-6)

    assert (second["from"], second["to"]) == ("2026-11-23", "2026-12-07")
    assert second["missing_weeks"] == ["2026-11-30"]
    assert second["chain_before"] == [0, 1] and second["chain_after"] == [2, 3]
    assert second["qubits_changed"] is True and second["shared_qubits"] == 0
    assert second["profiles"] == ["execution", "execution"]
    assert first["execution_profile_drift"] is second["execution_profile_drift"] is True
    text = drift.markdown(found)
    assert "| best-deep | 2026-11-23 | 2026-12-07 | 2026-11-30 | execution / execution |" in text
    assert "0-1 to 2-3, 0 of 2 shared" in text


def test_a_run_with_only_a_planning_profile_is_flagged(deep: Path) -> None:
    found = drift.report(deep)
    last = _runs(found, "ibm_fez", "median-deep")[-1]
    assert last["profile"] == "planning"
    planning = nv.load(deep / "ibm_fez" / "2026-12-07" / "calibration.json")
    assert last["calibration"] == planning.calibration_fingerprint
    assert last["profile_binds_counts"] is False
    change = _changes(found, "ibm_fez", "median-deep")[-1]
    assert change["profiles"] == ["execution", "planning"]
    assert change["qubits_changed"] is False and change["shared_qubits"] == 2
    # The planning calibration keeps its label, but it is not drift of the execution profile.
    assert change["execution_profile_drift"] is False
    assert change["excluded_reason"] == "planning_fallback"
    assert "medians" not in change and "summary" not in change and "identical" not in change
    text = drift.markdown(found)
    assert (
        "| median-deep | 2026-11-23 | 2026-12-07 | 2026-11-30 | execution / planning | the same |"
        " not compared |"
    ) in text
    assert "a run of the two has only the planning calibration" in text


def test_the_execution_profile_is_checked_against_the_counts_when_the_fit_fails(
    deep: Path, tmp_path: Path
) -> None:
    root = tmp_path / "campaign"
    shutil.copytree(deep / "ibm_fez" / "2026-12-07", root / "ibm_fez" / "2026-12-07")
    week = root / "ibm_fez" / "2026-12-07"
    # A profile of two qubits cannot fit counts on the chain 2-3.
    small = nv.Profile.uniform(
        "ibm_fez",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1)],
    )
    small.save(week / "best-deep.profile.json")
    (run,) = _runs(drift.report(root), "ibm_fez", "best-deep")
    assert run["profile"] == "execution" and run["fit"]["state"] == "error"
    assert run["profile_binds_counts"] is False


def test_the_json_output_holds_no_path_and_no_job_id(
    deep: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    week = deep / "ibm_fez" / "2026-11-23"
    data = json.loads((week / "median-deep.counts.json").read_text())
    data["execution"]["job_ids"] = ["d0secretjob123"]
    (week / "median-deep.counts.json").write_text(json.dumps(data))
    try:
        assert drift.main(["--root", str(deep), "--json"]) == 0
    finally:
        _deep_run(
            week,
            "median-deep",
            _ibm_profile(1.4, datetime(2026, 11, 23, tzinfo=UTC)),
            MEDIAN_CHAIN,
            11,
        )
    text = capsys.readouterr().out
    data = json.loads(text)
    assert data["nv_drift"] == drift.REPORT_FORMAT
    assert "d0secretjob123" not in text
    assert str(deep) not in text and str(deep.parent) not in text
    assert not (deep / "drift.json").exists()


def test_the_markdown_shows_bounds_unidentified_factors_and_escaped_errors() -> None:
    def fitted(gates: dict[str, Any], readout: dict[str, Any]) -> dict[str, Any]:
        return {"state": "fitted", "p_value": 0.5, "gates": gates, "readout": readout}

    def run(week: str, series: str, fit: dict[str, Any]) -> dict[str, Any]:
        return {"week": week, "series": series, "chain": [1, 2], "profile": "execution", "fit": fit}

    data = {
        "generated_at": "2026-11-09T00:00:00Z",
        "devices": {
            "ibm_fez": {
                "runs": [
                    run(
                        "2026-11-02",
                        "best-deep",
                        fitted(
                            {"factor": 1.2, "low": None, "high": 1.5, "bound": "lower"},
                            {"factor": 2.0, "low": 1.5, "high": None, "bound": "upper"},
                        ),
                    ),
                    run("2026-11-02", "median-deep", {"state": "error", "error": "a\\|b <c>"}),
                    run(
                        "2026-11-09",
                        "best-deep",
                        fitted({"not_identified": "x | y"}, {"factor": 1.0}),
                    ),
                ],
                "waiting": [{"date": "2026-11-09", "series": "median-deep"}],
                "unread": [],
                "changes": [],
            },
            "ibm_torino": {"runs": [], "waiting": [], "unread": [], "changes": []},
        },
    }
    lines = drift.markdown(data).splitlines()
    assert (
        "| 2026-11-02 | best-deep | 1-2 | execution | x1.2 (95% interval, at most 1.5) |"
        " x2 (95% interval, at least 1.5) | 0.5 |"
    ) in lines
    assert "| 2026-11-02 | median-deep | 1-2 | execution | a\\\\\\|b &lt;c&gt; | | |" in lines
    assert (
        "| 2026-11-09 | best-deep | 1-2 | execution | not identified: x \\| y | x1 | 0.5 |" in lines
    )
    assert "| 2026-11-09 | median-deep | | | submitted | | |" in lines
    assert "No runs yet." in lines
    for line in lines:
        if line.startswith("| 2026"):
            assert len(line.replace("\\|", "").split("|")) == 9, line
