"""study.ibm_replay: the weekly IBM runs with the current full-input fit."""

from __future__ import annotations

import functools
import json
import math
import shutil
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import noisevault as nv
from noisevault.compare import compare
from noisevault.counts import MeasuredCounts, PlannedCircuit, load_counts, simulate
from noisevault.profile import iso_z as iso
from noisevault.suite import role, suite
from study import ibm_replay

DEVICES = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
WEEK_1 = date(2026, 11, 16)
WEEK_2 = date(2026, 11, 23)
# A small part of the suite keeps each fit fast: 5 train and 3 held-out circuits.
KEEP = (
    "readout",
    "readout_1",
    "deep_d3_s0",
    "deep_d3_s1",
    "pair0_d4_s0",
    "deep_d3_s2",
    "deep_d3_f202647",
    "ghz_chain",
)
EVIDENCE = {"execution_calibration_bound": True, "executed_mapping_verified": True}
CLIENT = "qiskit-ibm-runtime 0.49.0 SamplerV2, qiskit 2.5.2"
# The start of each fixture job ID. Each independent run has its own job: the seed of the run
# ends the ID.
JOB_ID = "d4secretjob"


def _profile(device: str, when: datetime) -> nv.Profile:
    profile = nv.Profile.uniform(
        device,
        technology="superconducting",
        num_qubits=4,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1), (1, 2), (2, 3)],
    )
    update = {"vendor": "ibm", "calibrated_at": when}
    return profile.model_copy(update={"device": profile.device.model_copy(update=update)})


@functools.cache
def _circuits(chain: tuple[int, ...]) -> tuple[PlannedCircuit, ...]:
    base = _profile("ibm_fez", datetime(2026, 11, 16, tzinfo=UTC))
    return tuple(c for c in suite(base, list(chain), fresh=202647) if c.name in KEEP)


def _save_run(
    folder: Path,
    name: str,
    device: str,
    run_at: datetime,
    *,
    chain: tuple[int, ...] = (0, 1),
    shots: int = 200,
    options: dict[str, Any] | None = None,
    evidence: bool = True,
    seed: int = 1,
) -> MeasuredCounts:
    """Save ``<name>.counts.json`` and its execution profile in ``folder``. The job ID of the run
    is ``JOB_ID`` and the seed."""
    profile = _profile(device, run_at - timedelta(hours=2))
    found = simulate(profile, _circuits(chain), shots=shots, seed=seed, run_at=run_at)
    data = found.to_dict()
    data["source"] = "hardware"
    data["execution"]["client"] = CLIENT
    data["execution"]["job_ids"] = [f"{JOB_ID}{seed:04d}"]
    known = {"default_shots": shots, **(EVIDENCE if evidence else {})}
    data["execution"]["options"] = known | (options or {})
    counts = MeasuredCounts.model_validate(data)
    folder.mkdir(parents=True, exist_ok=True)
    counts.save(folder / f"{name}.counts.json")
    profile.save(folder / f"{name}.profile.json")
    return counts


@dataclass
class Campaign:
    root: Path
    data: dict[str, Any]
    shas: dict[str, str]
    analysis: dict[str, Any]


def _frozen_row(sha: str, run: dict[str, Any], scale: float, chain: str | None = None) -> dict:
    row = run["row"]
    return {
        "counts_sha256": sha,
        "device": run["device"],
        "chain": chain or run["chain"],
        "trial": False,
        "marked": False,
        "run_at": run["run_at"],
        "fits": {
            "two_factor": {
                axis: {"factor": row[axis]["factor"] * scale} for axis in ("gates", "readout")
            }
            | {"p_value": 0.01}
        },
    }


@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> Campaign:
    root = tmp_path_factory.mktemp("replay") / "campaign"
    shas: dict[str, str] = {}
    start = datetime(2026, 11, 17, 3, tzinfo=UTC)
    for i, device in enumerate(DEVICES):
        folder = root / device / WEEK_1.isoformat()
        for j, chain in enumerate(("best", "median")):
            evidence = (device, chain) != ("ibm_marrakesh", "median")
            when = start + timedelta(minutes=10 * i + j)
            counts = _save_run(
                folder, f"{chain}-deep", device, when, seed=10 * i + j, evidence=evidence
            )
            shas[f"{device}/{chain}"] = counts.sha256
    fez_1 = root / "ibm_fez" / WEEK_1.isoformat()
    shas["trial"] = _save_run(
        fez_1, "best-trial", "ibm_fez", start + timedelta(days=2), seed=40
    ).sha256
    shas["early"] = _save_run(
        root / "ibm_fez" / "2026-11-12",
        "best-deep",
        "ibm_fez",
        datetime(2026, 11, 12, 4, tzinfo=UTC),
        seed=41,
    ).sha256
    fez_2 = root / "ibm_fez" / WEEK_2.isoformat()
    week_2 = datetime(2026, 11, 24, 3, tzinfo=UTC)
    shas["week2/best"] = _save_run(fez_2, "best-deep", "ibm_fez", week_2, seed=42).sha256
    # The negative control: 400 shots of each circuit where the job asked for 1250.
    shas["short"] = _save_run(
        fez_2,
        "median-deep",
        "ibm_fez",
        week_2 + timedelta(minutes=1),
        shots=400,
        options={"default_shots": 1250},
        seed=43,
    ).sha256
    kingston_2 = root / "ibm_kingston" / WEEK_2.isoformat()
    shas["no_profile"] = _save_run(kingston_2, "best-deep", "ibm_kingston", week_2, seed=44).sha256
    (kingston_2 / "best-deep.profile.json").unlink()
    (fez_1 / "._best-deep.counts.json").write_bytes(b"\0")

    data = ibm_replay.replay(root, as_of=datetime(2026, 12, 1, tzinfo=UTC))
    by_sha = {r["counts_sha256"]: r for r in data["runs"]}
    rows = [
        _frozen_row(shas["ibm_fez/best"], by_sha[shas["ibm_fez/best"]], math.exp(0.1)),
        _frozen_row(shas["ibm_kingston/best"], by_sha[shas["ibm_kingston/best"]], 1.0, "median"),
        {
            "counts_sha256": "sha256:" + "f" * 64,
            "device": "ibm_fez",
            "chain": "best",
            "trial": False,
            "run_at": "2026-11-12T04:00:00Z",
        },
    ]
    return Campaign(root, data, shas, {"nv_study_analysis": "2", "rows": rows})


def _run(campaign: Campaign, key: str) -> dict[str, Any]:
    sha = campaign.shas[key]
    (found,) = [r for r in campaign.data["runs"] if r["counts_sha256"] == sha]
    return found


def test_a_complete_week_gives_six_scheduled_runs_with_held_out_scores(campaign: Campaign) -> None:
    for device in DEVICES:
        for chain in ("best", "median"):
            run = _run(campaign, f"{device}/{chain}")
            assert (run["device"], run["chain"], run["cohort"]) == (device, chain, "scheduled")
            assert run["planned_week"] == run["week"] == WEEK_1.isoformat()
            assert run["execution_profile"] == "beside" and run["profile_binds_counts"] is True
            assert run["test_circuits_in_fit"] == 0
            assert run["layout"]["chain"] == [0, 1]
            row = run["row"]
            assert row["fit_on"] == "train" and row["held_out"]["circuits"] == 3
            assert row["scheduled_role"] == "scheduled"
            assert row["run_counts"] == run["counts_sha256"]
    eligible = _run(campaign, "ibm_fez/best")["row"]
    assert eligible["interval_eligible"] is True, eligible["ineligible_reasons"]
    ledger = campaign.data["slot_ledger"]
    week_1 = [s for s in ledger["slots"] if s["week"] == WEEK_1.isoformat()]
    assert {s["state"] for s in week_1} == {"complete"} and len(week_1) == 6


def test_the_fit_is_the_current_compare_and_holds_no_test_circuit(campaign: Campaign) -> None:
    folder = campaign.root / "ibm_fez" / WEEK_1.isoformat()
    counts = load_counts(folder / "best-deep.counts.json")
    result = compare(nv.load(folder / "best-deep.profile.json"), counts)
    assert all(role(c.name) == "train" for c in result.circuits)
    row = _run(campaign, "ibm_fez/best")["row"]
    assert row["gates"]["factor"] == pytest.approx(result.gates.factor, rel=1e-5)
    assert row["readout"]["factor"] == pytest.approx(result.readout.factor, rel=1e-5)


def test_missing_execution_evidence_is_recorded_and_not_made_eligible(campaign: Campaign) -> None:
    run = _run(campaign, "ibm_marrakesh/median")
    assert run["layout"]["executed_mapping"] == "unknown"
    row = run["row"]
    assert row["calibration_binding"] == "missing"
    assert {"calibration_missing", "missing_executed_mapping"} <= set(row["ineligible_reasons"])
    assert row["interval_eligible"] is False

    lost = _run(campaign, "no_profile")
    assert lost["execution_profile"] == "missing" and lost["profile_binds_counts"] is None
    assert lost["device"] == "ibm_kingston" and lost["cohort"] == "scheduled"
    assert lost["test_circuits_in_fit"] is None
    row = lost["row"]
    assert row["gates"] is None and row["held_out"] is None
    assert {"missing_calibration_evidence", "fit_not_run"} <= set(row["ineligible_reasons"])
    assert row["interval_eligible"] is False


def test_a_shot_shortfall_of_400_of_1250_is_rejected(campaign: Campaign) -> None:
    row = _run(campaign, "short")["row"]
    assert "shot_shortfall" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False


def test_early_and_trial_runs_are_separate_from_the_scheduled_runs(campaign: Campaign) -> None:
    early, trial = _run(campaign, "early"), _run(campaign, "trial")
    assert early["cohort"] == "early" and early["row"]["scheduled_role"] == "early"
    assert trial["cohort"] == "trial" and trial["row"]["scheduled_role"] == "trial"
    assert campaign.data["cohorts"] == {"scheduled": 9, "early": 1, "trial": 1, "unknown": 0}
    assert early["row"]["interval_eligible"] is False and trial["row"]["interval_eligible"] is False
    assert campaign.data["slot_ledger"]["runs_outside_slots"] == 0
    eligible = campaign.data["interval_eligible"]
    assert eligible > 0
    assert campaign.data["coverage"] == {
        "historical": {"early": 1, "trial": 1},
        "main": {"runs": 9, "contradictory": 0, "interval_eligible": eligible},
        "unknown": 0,
    }
    text = ibm_replay.markdown(campaign.data)
    assert "Historical coverage, which never qualifies: 1 early and 1 trial runs." in text
    assert f"Main qualification: {eligible} of 9 scheduled runs are eligible" in text


def test_a_slot_with_no_file_is_missing_in_the_ledger(campaign: Campaign) -> None:
    ledger = campaign.data["slot_ledger"]
    week_2 = {
        (s["device"], s["chain"]): s["state"]
        for s in ledger["slots"]
        if s["week"] == WEEK_2.isoformat()
    }
    assert week_2 == {
        ("ibm_kingston", "best"): "unscorable",
        ("ibm_kingston", "median"): "missing",
        ("ibm_fez", "best"): "complete",
        ("ibm_fez", "median"): "complete",
        ("ibm_marrakesh", "best"): "missing",
        ("ibm_marrakesh", "median"): "missing",
    }
    # The week of 2026-11-30 holds as_of, and 5 weeks follow it.
    assert ledger["states"]["registered"]["pending"] == 6
    assert ledger["states"]["registered"]["future"] == 30


def test_copies_of_a_file_give_the_same_run(campaign: Campaign, tmp_path: Path) -> None:
    source = campaign.root / "ibm_fez" / WEEK_1.isoformat()
    root = tmp_path / "campaign"
    folder = root / "ibm_fez" / WEEK_1.isoformat()
    folder.mkdir(parents=True)
    for name in ("best-deep.counts.json", "best-deep.profile.json"):
        shutil.copy(source / name, folder / name)
    counts = load_counts(folder / "best-deep.counts.json")
    counts.save(folder / "best-deep.counts.json.gz")
    (root / "copies").mkdir()
    shutil.copy(source / "best-deep.counts.json", root / "copies" / "best-deep.counts.json")

    data = ibm_replay.replay(root, as_of=datetime(2026, 12, 1, tzinfo=UTC))

    (run,) = data["runs"]
    assert data["files"] == 3 and data["copies_removed"] == 2 and run["copies"] == 3
    original = _run(campaign, "ibm_fez/best")
    assert run["contradictory"] is False
    assert {k: v for k, v in run.items() if k != "copies"} == {
        k: v for k, v in original.items() if k != "copies"
    }


def test_the_join_with_the_frozen_analysis_gives_the_difference_of_the_fits(
    campaign: Campaign,
) -> None:
    data = ibm_replay.replay(
        campaign.root,
        campaign.analysis,
        analysis_sha256="sha256:" + "a" * 64,
        as_of=datetime(2026, 12, 1, tzinfo=UTC),
    )
    by_sha = {r["counts_sha256"]: r for r in data["runs"]}
    fez = by_sha[campaign.shas["ibm_fez/best"]]["frozen"]
    assert fez["cohort_agrees"] and fez["chain_agrees"]
    assert fez["ln_gates_difference"] == pytest.approx(-0.1)
    assert fez["ln_readout_difference"] == pytest.approx(-0.1)
    assert by_sha[campaign.shas["ibm_fez/best"]]["row"]["interval_eligible"] is True
    kingston_run = by_sha[campaign.shas["ibm_kingston/best"]]
    kingston = kingston_run["frozen"]
    assert kingston["chain_agrees"] is False
    assert kingston["ln_gates_difference"] == pytest.approx(0.0)
    assert kingston_run["contradictory"] is True and kingston_run["conflicts"] == ["chain"]
    assert kingston_run["row"]["interval_eligible"] is False
    assert "contradictory_attempt" in kingston_run["row"]["ineligible_reasons"]
    # The frozen row gives another chain for the counts of the Kingston best slot, so the
    # replay cannot tell which slot the run fills. The slot is unmatched, not complete.
    assert _slot(data, WEEK_1.isoformat(), "ibm_kingston", "best")["state"] == "unmatched"
    assert _slot(data, WEEK_1.isoformat(), "ibm_fez", "best")["state"] == "complete"
    assert data["slot_ledger"]["states"]["registered"]["unmatched"] == 1
    assert by_sha[campaign.shas["early"]]["frozen"] is None
    assert data["frozen_only"] == ["sha256:" + "f" * 64]
    assert campaign.analysis["rows"][0]["fits"]["two_factor"]["p_value"] == 0.01
    text = ibm_replay.markdown(data)
    assert "## Difference from the frozen fit" in text
    assert "| ibm_fez | best | 2026-11-16 | yes | -0.1000 | -0.1000 |" in text
    assert "Frozen rows with no replayed run: 1." in text


def test_main_writes_public_output_with_no_path_job_id_or_counts(
    campaign: Campaign, tmp_path: Path
) -> None:
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(campaign.analysis))
    out = tmp_path / "out"
    assert (
        ibm_replay.main([str(campaign.root), "--out", str(out), "--analysis", str(analysis)]) == 0
    )
    text = (out / "replay.json").read_text() + (out / "replay.md").read_text()
    data = json.loads((out / "replay.json").read_text())
    assert data["analysis"].startswith("sha256:")
    assert JOB_ID not in text and "job_ids" not in text
    assert str(campaign.root) not in text and str(tmp_path) not in text
    assert ".counts.json" not in text and ".profile.json" not in text
    for run in data["runs"]:
        assert set(run["row"]) == set(ibm_replay.ROW_FIELDS)
        assert "counts" not in run and "circuits" not in run["row"]


def _one_run(root: Path, **options: Any) -> MeasuredCounts:
    """Fez, best-deep in the folder of 2026-11-16, executed on 17 November."""
    folder = root / "ibm_fez" / WEEK_1.isoformat()
    when = datetime(2026, 11, 17, 3, tzinfo=UTC)
    return _save_run(folder, "best-deep", "ibm_fez", when, seed=50, options=options or None)


def _replayed(root: Path, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    (run,) = ibm_replay.replay(root, analysis, as_of=datetime(2026, 12, 1, tzinfo=UTC))["runs"]
    return run


def test_a_role_in_the_counts_that_differs_from_the_file_name_disqualifies_the_run(
    tmp_path: Path,
) -> None:
    _one_run(tmp_path / "control")
    control = _replayed(tmp_path / "control")
    assert control["cohort"] == "scheduled" and control["contradictory"] is False
    assert control["row"]["interval_eligible"] is True, control["row"]["ineligible_reasons"]

    _one_run(tmp_path / "trial", scheduled_role="trial")
    run = _replayed(tmp_path / "trial")
    assert (run["path_cohort"], run["stated_role"], run["cohort"]) == (
        "scheduled",
        "trial",
        "trial",
    )
    assert run["contradictory"] is True
    assert run["row"]["interval_eligible"] is False
    assert "contradictory_attempt" in run["row"]["ineligible_reasons"]

    _one_run(tmp_path / "agrees", scheduled_role="scheduled")
    assert _replayed(tmp_path / "agrees")["row"]["interval_eligible"] is True
    _one_run(tmp_path / "invalid", scheduled_role="main")
    invalid = _replayed(tmp_path / "invalid")
    assert invalid["cohort"] == "unknown" and invalid["row"]["interval_eligible"] is False


def test_a_frozen_row_of_another_chain_marked_as_a_trial_disqualifies_the_run(
    tmp_path: Path,
) -> None:
    # The run of the review: Fez 2026-11-16/best-deep, executed on 17 November with the role
    # trial. The frozen row of the same counts says trial, marked and chain median.
    counts = _one_run(tmp_path, scheduled_role="trial")
    frozen = {
        "counts_sha256": counts.sha256,
        "device": "ibm_fez",
        "chain": "median",
        "trial": True,
        "marked": True,
        "run_at": iso(counts.run_at),
    }
    run = _replayed(tmp_path, {"rows": [frozen]})
    assert run["cohort"] == "trial" and run["frozen"]["cohort_agrees"] is True
    assert run["frozen"]["chain_agrees"] is False and run["frozen"]["marked"] is True
    assert run["contradictory"] is True and run["conflicts"] == ["stated_role", "chain", "marked"]
    row = run["row"]
    assert row["interval_eligible"] is False
    assert {"contradictory_attempt", "calibration_transition"} <= set(row["ineligible_reasons"])


@pytest.mark.parametrize(
    ("changes", "conflicts", "reason"),
    [
        ({"marked": True}, ["marked"], "calibration_transition"),
        ({"trial": True}, ["cohort"], "contradictory_attempt"),
        ({"run_at": "2026-11-12T04:00:00Z"}, ["cohort", "time"], "contradictory_attempt"),
        ({"run_at": "2026-11-23T04:00:00Z"}, ["time"], "contradictory_attempt"),
        ({"chain": "median"}, ["chain"], "contradictory_attempt"),
    ],
    ids=["marked", "trial", "early", "other_week", "chain"],
)
def test_each_conflict_with_the_frozen_row_disqualifies_the_run(
    tmp_path: Path, changes: dict[str, Any], conflicts: list[str], reason: str
) -> None:
    counts = _one_run(tmp_path)
    frozen = {
        "counts_sha256": counts.sha256,
        "device": "ibm_fez",
        "chain": "best",
        "trial": False,
        "marked": False,
        "run_at": iso(counts.run_at),
    }
    assert _replayed(tmp_path, {"rows": [frozen]})["row"]["interval_eligible"] is True
    run = _replayed(tmp_path, {"rows": [frozen | changes]})
    assert run["conflicts"] == conflicts and run["contradictory"] is True
    assert run["row"]["interval_eligible"] is False
    assert reason in run["row"]["ineligible_reasons"]


def test_two_runs_that_claim_one_slot_are_both_disqualified(tmp_path: Path) -> None:
    _one_run(tmp_path)
    later = tmp_path / "ibm_fez" / "2026-11-18"
    _save_run(later, "best-deep", "ibm_fez", datetime(2026, 11, 18, 3, tzinfo=UTC), seed=51)
    data = ibm_replay.replay(tmp_path, as_of=datetime(2026, 12, 1, tzinfo=UTC))
    assert len(data["runs"]) == 2
    for run in data["runs"]:
        assert run["planned_week"] == WEEK_1.isoformat() and run["chain"] == "best"
        assert run["contradictory"] is True and run["conflicts"] == ["duplicate_identity"]
        assert run["row"]["interval_eligible"] is False
        assert "contradictory_attempt" in run["row"]["ineligible_reasons"]
    assert data["coverage"]["main"] == {"runs": 2, "contradictory": 2, "interval_eligible": 0}
    # A trial run in the same week is another kind of run, so it claims no scheduled slot.
    trial = tmp_path / "trial"
    _one_run(trial)
    _save_run(
        trial / "ibm_fez" / WEEK_1.isoformat(),
        "best-trial",
        "ibm_fez",
        datetime(2026, 11, 19, 3, tzinfo=UTC),
        seed=52,
    )
    runs = ibm_replay.replay(trial, as_of=datetime(2026, 12, 1, tzinfo=UTC))["runs"]
    assert [r["conflicts"] for r in runs] == [[], []]


def _clean_frozen(counts: MeasuredCounts, **changes: Any) -> dict[str, Any]:
    row = {
        "counts_sha256": counts.sha256,
        "device": "ibm_fez",
        "chain": "best",
        "trial": False,
        "marked": False,
        "run_at": iso(counts.run_at),
    }
    return row | changes


def _verdict(run: dict[str, Any]) -> tuple[Any, ...]:
    row = run["row"]
    return (
        row["interval_eligible"],
        run["contradictory"],
        run["conflicts"],
        row["ineligible_reasons"],
        run["frozen"],
        run["marked"],
    )


@pytest.mark.parametrize(
    ("changes", "conflicts", "reasons"),
    [
        (
            {"chain": "median", "trial": True, "marked": True},
            ["cohort", "chain", "frozen_rows", "marked"],
            {"contradictory_attempt", "calibration_transition"},
        ),
        ({"marked": True}, ["frozen_rows", "marked"], {"calibration_transition"}),
        ({"chain": "median"}, ["chain", "frozen_rows"], {"contradictory_attempt"}),
        ({"trial": True}, ["cohort", "frozen_rows"], {"contradictory_attempt"}),
        ({"device": "ibm_kingston"}, ["device", "frozen_rows"], {"contradictory_attempt"}),
    ],
    ids=["chain, trial and marked", "marked", "chain", "trial", "device"],
)
def test_two_frozen_rows_of_one_run_give_the_same_result_in_either_order(
    tmp_path: Path, changes: dict[str, Any], conflicts: list[str], reasons: set[str]
) -> None:
    counts = _one_run(tmp_path)
    clean = _clean_frozen(counts)
    other = clean | changes
    first = _replayed(tmp_path, {"rows": [clean, other]})
    second = _replayed(tmp_path, {"rows": [other, clean]})
    assert _verdict(first) == _verdict(second)
    assert first["row"]["interval_eligible"] is False and first["contradictory"] is True
    assert first["conflicts"] == conflicts
    assert reasons <= set(first["row"]["ineligible_reasons"])
    assert first["frozen"]["rows"] == 2 and first["frozen"]["rows_agree"] is False


def test_two_equal_frozen_rows_of_one_run_are_one_row(tmp_path: Path) -> None:
    counts = _one_run(tmp_path)
    clean = _clean_frozen(counts)
    run = _replayed(tmp_path, {"rows": [clean, dict(clean)]})
    assert run["row"]["interval_eligible"] is True, run["row"]["ineligible_reasons"]
    assert run["conflicts"] == [] and run["frozen"]["rows_agree"] is True


def test_a_frozen_row_of_another_device_disqualifies_the_run(tmp_path: Path) -> None:
    counts = _one_run(tmp_path)
    run = _replayed(tmp_path, {"rows": [_clean_frozen(counts, device="ibm_kingston")]})
    assert run["frozen"]["device_agrees"] is False
    assert run["conflicts"] == ["device"] and run["contradictory"] is True
    assert run["row"]["interval_eligible"] is False
    assert "contradictory_attempt" in run["row"]["ineligible_reasons"]


def _slot(data: dict[str, Any], week: str, device: str, chain: str) -> dict[str, Any]:
    (found,) = [
        s
        for s in data["slot_ledger"]["slots"]
        if (s["week"], s["device"], s["chain"]) == (week, device, chain)
    ]
    return found


def test_a_marked_run_is_marked_in_the_slot_ledger(tmp_path: Path) -> None:
    counts = _one_run(tmp_path)
    as_of = datetime(2026, 12, 1, tzinfo=UTC)
    clean = ibm_replay.replay(tmp_path, {"rows": [_clean_frozen(counts)]}, as_of=as_of)
    assert _slot(clean, WEEK_1.isoformat(), "ibm_fez", "best")["state"] == "complete"
    assert clean["runs"][0]["marked"] is False
    marked = ibm_replay.replay(
        tmp_path, {"rows": [_clean_frozen(counts, marked=True)]}, as_of=as_of
    )
    assert marked["runs"][0]["marked"] is True
    assert _slot(marked, WEEK_1.isoformat(), "ibm_fez", "best")["state"] == "marked"
    assert marked["slot_ledger"]["states"]["registered"]["marked"] == 1
    assert marked["slot_ledger"]["states"]["registered"]["complete"] == 0


@pytest.mark.parametrize(
    ("started", "status"),
    [
        (datetime(2026, 12, 7, 9, tzinfo=UTC), "early"),
        (datetime(2026, 12, 21, 9, tzinfo=UTC), "late"),
    ],
    ids=["7 December", "21 December"],
)
def test_a_run_of_another_week_in_a_week_folder_is_disqualified_and_credits_no_slot(
    tmp_path: Path, started: datetime, status: str
) -> None:
    planned = "2026-12-14"
    _save_run(tmp_path / "ibm_fez" / planned, "best-deep", "ibm_fez", started, seed=50)
    data = ibm_replay.replay(tmp_path, as_of=datetime(2026, 12, 28, tzinfo=UTC))
    (run,) = data["runs"]
    assert (run["planned_week"], run["week_status"]) == (planned, status)
    assert run["row"]["interval_eligible"] is False and run["contradictory"] is True
    assert run["conflicts"] == [f"{status}_execution"]
    assert "contradictory_attempt" in run["row"]["ineligible_reasons"]
    assert data["interval_eligible"] == 0
    slot = _slot(data, planned, "ibm_fez", "best")
    assert slot["state"] == status
    assert slot["runs"] == [
        {
            "counts_sha256": run["counts_sha256"],
            "run_at": run["run_at"],
            "start_week": run["week"],
        }
    ]
    # The week in which the job started gets no credit.
    assert _slot(data, run["week"], "ibm_fez", "best")["state"] == "missing"
    assert data["slot_ledger"]["states"]["registered"][status] == 1
    assert data["slot_ledger"]["states"]["registered"]["complete"] == 0
    assert data["slot_ledger"]["runs_outside_slots"] == 0


# The cases of the review of 13 December. Each one is a fresh folder with the Fez best run of the
# week of 16 November, replayed on 1 December.

AS_OF = datetime(2026, 12, 1, tzinfo=UTC)


def _fez_best(data: dict[str, Any]) -> dict[str, Any]:
    return _slot(data, WEEK_1.isoformat(), "ibm_fez", "best")


def _states(data: dict[str, Any]) -> dict[str, int]:
    return data["slot_ledger"]["states"]["registered"]


def test_a_mark_in_the_counts_marks_the_run_and_its_slot(tmp_path: Path) -> None:
    _one_run(tmp_path, marked=True)
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    (run,) = data["runs"]
    assert run["marked"] is True and run["row"]["interval_eligible"] is False
    assert "calibration_inconclusive" in run["row"]["ineligible_reasons"]
    assert _fez_best(data)["state"] == "marked"
    assert (_states(data)["marked"], _states(data)["complete"]) == (1, 0)


@pytest.mark.parametrize(
    "changes",
    [{"device": "ibm_kingston"}, {"run_at": "2026-11-17T03:01:00Z"}, {"chain": "median"}],
    ids=["device", "time", "chain"],
)
def test_conflicting_frozen_rows_leave_the_slot_unmatched_in_either_order(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    counts = _one_run(tmp_path)
    clean = _clean_frozen(counts)
    assert _fez_best(ibm_replay.replay(tmp_path, {"rows": [clean]}, as_of=AS_OF))["state"] == (
        "complete"
    )
    for rows in ([clean, clean | changes], [clean | changes, clean], [clean | changes]):
        data = ibm_replay.replay(tmp_path, {"rows": rows}, as_of=AS_OF)
        assert data["runs"][0]["row"]["interval_eligible"] is False
        assert _fez_best(data)["state"] == "unmatched"
        assert (_states(data)["unmatched"], _states(data)["complete"]) == (1, 0)


def test_a_conflict_comes_before_a_mark_in_the_slot_ledger(tmp_path: Path) -> None:
    counts = _one_run(tmp_path, marked=True)
    rows = [_clean_frozen(counts, chain="median", marked=True)]
    data = ibm_replay.replay(tmp_path, {"rows": rows}, as_of=AS_OF)
    assert data["runs"][0]["marked"] is True
    assert _fez_best(data)["state"] == "unmatched"


def test_a_run_in_the_folder_of_another_device_completes_no_slot(tmp_path: Path) -> None:
    folder = tmp_path / "ibm_kingston" / WEEK_1.isoformat()
    _save_run(folder, "best-deep", "ibm_fez", datetime(2026, 11, 17, 3, tzinfo=UTC), seed=50)
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    (run,) = data["runs"]
    assert run["device"] == "ibm_fez" and run["conflicts"] == ["folder_device"]
    assert run["contradictory"] is True and run["row"]["interval_eligible"] is False
    assert "contradictory_attempt" in run["row"]["ineligible_reasons"]
    assert data["interval_eligible"] == 0
    assert _fez_best(data)["state"] == "unmatched"
    assert _slot(data, WEEK_1.isoformat(), "ibm_kingston", "best")["state"] == "missing"
    assert _states(data)["complete"] == 0


def _rewrite(root: Path, source: str | None = None, **execution: Any) -> MeasuredCounts:
    """Change the execution record of the Fez best counts of ``_one_run``, validate it and save
    it over the file."""
    path = root / "ibm_fez" / WEEK_1.isoformat() / "best-deep.counts.json"
    data = load_counts(path).to_dict()
    data["execution"].update(execution)
    if source is not None:
        data["source"] = source
    counts = MeasuredCounts.model_validate(data)
    counts.save(path)
    return counts


@pytest.mark.parametrize(
    ("job_ids", "conflict"),
    [
        ([], "missing_job_id"),
        (["one", "two"], "multiple_job_ids"),
        ([" padded"], "missing_job_id"),
    ],
    ids=["none", "two", "padded"],
)
def test_a_run_needs_exactly_one_job_id_to_complete_a_slot(
    tmp_path: Path, job_ids: list[str], conflict: str
) -> None:
    _one_run(tmp_path)
    _rewrite(tmp_path, job_ids=job_ids)
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    (run,) = data["runs"]
    assert run["conflicts"] == [conflict] and run["contradictory"] is True
    assert run["row"]["interval_eligible"] is False
    assert "unreconciled_attempt" in run["row"]["ineligible_reasons"]
    assert data["coverage"]["main"] == {"runs": 1, "contradictory": 1, "interval_eligible": 0}
    assert _fez_best(data)["state"] == "unmatched"
    assert _states(data)["complete"] == 0


@pytest.mark.parametrize(
    ("changes", "conflicts"),
    [
        (
            {"source": "simulated", "client": "simulator", "job_ids": []},
            ["non_hardware_counts", "missing_job_id"],
        ),
        ({"source": "simulated", "client": "simulator"}, ["non_hardware_counts"]),
        ({"client": "qiskit 2.5.2 BackendSamplerV2"}, ["non_hardware_counts"]),
    ],
    ids=["simulated with no job", "simulated with a job", "other client"],
)
def test_counts_that_are_not_from_ibm_hardware_complete_no_slot(
    tmp_path: Path, changes: dict[str, Any], conflicts: list[str]
) -> None:
    _one_run(tmp_path)
    _rewrite(tmp_path, **changes)
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    (run,) = data["runs"]
    assert run["conflicts"] == conflicts
    assert run["row"]["interval_eligible"] is False
    assert "unreconciled_attempt" in run["row"]["ineligible_reasons"]
    assert data["interval_eligible"] == 0 and data["coverage"]["main"]["interval_eligible"] == 0
    assert _fez_best(data)["state"] == "unmatched"
    assert _states(data)["complete"] == 0


def test_an_execution_before_the_first_week_in_its_folder_is_an_early_run_of_its_slot(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "ibm_fez" / WEEK_1.isoformat()
    _save_run(folder, "best-deep", "ibm_fez", datetime(2026, 11, 13, 3, tzinfo=UTC), seed=50)
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    (run,) = data["runs"]
    assert (run["cohort"], run["planned_week"], run["week_status"]) == (
        "scheduled",
        WEEK_1.isoformat(),
        "early",
    )
    assert run["conflicts"] == ["early_execution"] and run["row"]["interval_eligible"] is False
    assert _fez_best(data)["state"] == "early"
    assert (_states(data)["early"], _states(data)["complete"]) == (1, 0)
    assert data["coverage"]["historical"]["early"] == 0
    # A run in the folder of 12 November belongs to no slot. It stays a historical early run.
    other = tmp_path / "other"
    _save_run(
        other / "ibm_fez" / "2026-11-12",
        "best-deep",
        "ibm_fez",
        datetime(2026, 11, 12, 4, tzinfo=UTC),
        seed=41,
    )
    data = ibm_replay.replay(other, as_of=AS_OF)
    (run,) = data["runs"]
    assert (run["cohort"], run["planned_week"], run["conflicts"]) == ("early", "2026-11-09", [])
    assert _fez_best(data)["state"] == "missing"
    assert _states(data)["early"] == 0 and data["coverage"]["historical"]["early"] == 1


# The case of the review of 13 December, round 4 (R4-3): a copy of the Fez best run as the median
# run of the week, with one more option. The two files have one job ID, the same circuits and the
# same histograms, but their counts SHA-256 values differ.


@pytest.mark.parametrize("job", [str, str.upper], ids=["same job ID", "job ID in capitals"])
def test_one_ibm_job_in_two_runs_fills_no_slot(tmp_path: Path, job: Any) -> None:
    best = _one_run(tmp_path)
    folder = tmp_path / "ibm_fez" / WEEK_1.isoformat()
    shutil.copy(folder / "best-deep.profile.json", folder / "median-deep.profile.json")
    data = best.to_dict()
    data["execution"]["options"]["comment"] = "copy"
    data["execution"]["job_ids"] = [job(best.execution.job_ids[0])]
    median = MeasuredCounts.model_validate(data)
    median.save(folder / "median-deep.counts.json")
    assert median.sha256 != best.sha256
    frozen = {"rows": [_clean_frozen(best), _clean_frozen(median, chain="median")]}
    for analysis in (None, frozen):
        found = ibm_replay.replay(tmp_path, analysis, as_of=AS_OF)
        assert found["coverage"]["main"] == {"runs": 2, "contradictory": 2, "interval_eligible": 0}
        assert found["interval_eligible"] == 0
        for run in found["runs"]:
            assert run["conflicts"] == ["duplicate_job_id"] and run["contradictory"] is True
            assert run["row"]["interval_eligible"] is False
            assert "contradictory_attempt" in run["row"]["ineligible_reasons"]
        for chain in ("best", "median"):
            assert _slot(found, WEEK_1.isoformat(), "ibm_fez", chain)["state"] == "unmatched"
        assert (_states(found)["unmatched"], _states(found)["complete"]) == (2, 0)
        # The output names no job.
        assert JOB_ID not in json.dumps(found).casefold()


def test_one_ibm_job_in_two_weeks_fills_no_slot(tmp_path: Path) -> None:
    best = _one_run(tmp_path)
    later = _save_run(
        tmp_path / "ibm_fez" / WEEK_2.isoformat(),
        "best-deep",
        "ibm_fez",
        datetime(2026, 11, 24, 3, tzinfo=UTC),
        seed=51,
    )
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    assert [r["conflicts"] for r in data["runs"]] == [[], []]
    assert _states(data)["complete"] == 2
    _rewrite(tmp_path, job_ids=list(later.execution.job_ids))
    data = ibm_replay.replay(tmp_path, as_of=AS_OF)
    assert best.sha256 not in {r["counts_sha256"] for r in data["runs"]}
    assert [r["conflicts"] for r in data["runs"]] == [["duplicate_job_id"]] * 2
    assert data["interval_eligible"] == 0
    for week in (WEEK_1, WEEK_2):
        assert _slot(data, week.isoformat(), "ibm_fez", "best")["state"] == "unmatched"
    assert _states(data)["complete"] == 0
