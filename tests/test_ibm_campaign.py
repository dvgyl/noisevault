from __future__ import annotations

import contextlib
import io
import json
import socket
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from conftest import require
from fake_ibm import FakeIBM, load_script, noisy_fake

import noisevault as nv
from noisevault import compat, wide
from noisevault.compare import compare
from noisevault.counts import load_counts, plan
from noisevault.errors import NoiseVaultError
from noisevault.suite import role, suite

campaign = load_script("ibm_campaign")

LIVE = Path(__file__).parent / "fixtures" / "ibm" / "live"
# The plan line of a job file, as the runner saves it before it submits.
PLAN_LINE = '{"planned": [{"name": "readout", "qubits": [0, 1], "ops": []}]}'
# A counts file of one circuit on four qubits, with ``counts`` in place of COUNTS.
COUNTS = (
    '{"run_at": "2026-10-27T09:00:00Z", "circuits": [{"name": "readout_1",'
    ' "qubits": [0, 1, 2, 3], "shots": 1250, "counts": COUNTS}]}'
)
MONDAY = date(2026, 11, 2)
THURSDAY = date(2026, 11, 5)
NEXT_MONDAY = date(2026, 11, 9)


def _run(
    root: Path,
    ibm: FakeIBM,
    today: date,
    *,
    wait: bool = True,
    reserve: float = 0.0,
    budget: bool = True,
    devices: tuple[str, ...] = ("ibm_fez",),
    **options: Any,
) -> list[Any]:
    account = ibm.account(campaign)
    run = campaign.Campaign(
        root=root,
        account=account,
        budget=campaign.Budget(account.remaining_s if budget else None, reserve),
        shots=2000,
        wait=wait,
        **options,
    )
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run.run(list(devices), today)


Sampler = Callable[[type], type]


@contextlib.contextmanager
def _fake_ibm(
    home: Path, backends: dict[str, Any] | None = None, sampler: Sampler | None = None
) -> Iterator[FakeIBM]:
    """A fake IBM account. ``sampler`` makes a sampler class from the recording sampler."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("NOISEVAULT_HOME", str(home))
        ibm = FakeIBM(monkeypatch, backends or {"ibm_fez": noisy_fake()})
        if sampler is not None:
            made = sampler(compat.ibm_sampler())
            monkeypatch.setattr(compat, "ibm_sampler", lambda: made)
        yield ibm


@dataclass
class TwoRuns:
    root: Path
    ibm: FakeIBM
    first: list[Any]
    first_jobs: list[str]
    rerun: list[Any]


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TwoRuns]:
    folder = tmp_path_factory.mktemp("campaign")
    with _fake_ibm(folder / "nv_home") as ibm:
        root = folder / "campaign"
        first = _run(root, ibm, MONDAY)
        first_jobs = list(ibm.submitted)
        rerun = _run(root, ibm, THURSDAY)
        yield TwoRuns(root, ibm, first, first_jobs, rerun)


def _states(statuses: list[Any]) -> list[tuple[str, str, str]]:
    return [(s.week, s.chain, s.state) for s in statuses]


def test_the_first_run_of_a_week_saves_counts_and_profiles_for_both_chains(
    two_runs: TwoRuns,
) -> None:
    week = two_runs.root / "ibm_fez" / "2026-11-02"
    assert _states(two_runs.first) == [
        ("2026-11-02", "best", "collected"),
        ("2026-11-02", "median", "collected"),
    ]
    assert len(two_runs.first_jobs) == 2
    names = {p.name for p in week.iterdir()}
    assert {
        "calibration.json",
        "chains.json",
        "best.counts.json",
        "best.profile.json",
        "median.counts.json",
        "median.profile.json",
    } <= names
    assert not any(name.endswith(".job.json") for name in names)
    for kind in campaign.CHAINS:
        counts = load_counts(week / f"{kind}.counts.json")
        profile = nv.load(week / f"{kind}.profile.json")
        assert counts.profile.fingerprint == profile.calibration_fingerprint
        assert counts.execution.job_ids[0] in two_runs.first_jobs
        assert compare(profile, counts).counts is counts


def test_the_counts_run_on_the_best_and_the_median_chain(two_runs: TwoRuns) -> None:
    week = two_runs.root / "ibm_fez" / "2026-11-02"
    profile = nv.load(week / "calibration.json")
    chains = campaign.pick_chains(profile)
    saved = json.loads((week / "chains.json").read_text())
    assert saved["calibration"] == profile.calibration_fingerprint
    for kind in campaign.CHAINS:
        assert tuple(saved[kind]["qubits"]) == chains[kind].qubits
        counts = load_counts(week / f"{kind}.counts.json")
        assert [c.qubits for c in counts.circuits] == [
            c.qubits for c in plan(profile, chains[kind].qubits)
        ]
    assert chains["best"].qubits == max((c.qubits for c in plan(profile)), key=len)
    assert chains["best"].error < chains["median"].error


def test_the_median_chain_is_the_median_of_the_chains_that_plan_the_same_circuits() -> None:
    profile = nv.from_qiskit_backend(noisy_fake())
    best, candidates = campaign.eligible_chains(profile)
    chains = campaign.pick_chains(profile)
    assert chains["best"] == best
    assert (chains["median"].error, chains["median"].qubits) == candidates[
        (len(candidates) - 1) // 2
    ]
    shape = campaign._shape(plan(profile))
    for _, path in candidates[:: max(1, len(candidates) // 10)]:
        assert campaign._shape(plan(profile, path)) == shape
    ranked = campaign._ranked_chains(profile, len(best.qubits))
    assert all(set(path) != set(best.qubits) for _, path in candidates)
    assert len(candidates) < len(ranked)


def test_a_rerun_in_the_same_week_submits_nothing(two_runs: TwoRuns) -> None:
    assert _states(two_runs.rerun) == [
        ("2026-11-02", "best", "done"),
        ("2026-11-02", "median", "done"),
    ]
    assert two_runs.ibm.submitted == two_runs.first_jobs
    assert not (two_runs.root / "ibm_fez" / "2026-11-05").exists()


def test_each_iso_week_has_its_own_folder(tmp_path: Path) -> None:
    device = tmp_path / "ibm_fez"
    assert campaign.week_folder(device, THURSDAY) == device / "2026-11-05"
    (device / "2026-11-02").mkdir(parents=True)
    (device / "._2026-11-03").mkdir()
    (device / "notes").mkdir()
    assert campaign.week_folder(device, THURSDAY) == device / "2026-11-02"
    assert campaign.week_folder(device, date(2026, 11, 8)) == device / "2026-11-02"
    assert campaign.week_folder(device, NEXT_MONDAY) == device / "2026-11-09"


def test_no_wait_submits_and_a_rerun_in_the_next_week_collects_first(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        submitted = _run(root, ibm, MONDAY, wait=False)
        assert [(s.chain, s.state, s.detail) for s in submitted] == [
            ("best", "submitted", "now"),
            ("median", "submitted", "now"),
        ]
        week = root / "ibm_fez" / "2026-11-02"
        assert (week / "best.job.json").exists() and (week / "median.job.json").exists()
        assert not (week / "best.counts.json").exists()
        jobs = list(ibm.submitted)

        later = _run(root, ibm, NEXT_MONDAY)
        assert _states(later) == [
            ("2026-11-02", "best", "collected"),
            ("2026-11-02", "median", "collected"),
            ("2026-11-09", "best", "collected"),
            ("2026-11-09", "median", "collected"),
        ]
        assert set(jobs) <= set(ibm.opened)
        assert len(ibm.submitted) == 4
        assert (week / "best.counts.json").exists() and not (week / "best.job.json").exists()


def test_the_budget_stops_a_job_that_does_not_fit(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        ibm.remaining = 6.0
        statuses = _run(tmp_path / "campaign", ibm, MONDAY)
        assert _states(statuses) == [
            ("2026-11-02", "median", "error"),
            ("2026-11-02", "best", "collected"),
        ]
        detail = statuses[0].detail
        assert "s is free (6.0 s left, " in detail and " s reserve), so the campaign" in detail
        assert "s for jobs that have not run yet" in detail
        assert len(ibm.submitted) == 1
        week = tmp_path / "campaign" / "ibm_fez" / "2026-11-02"
        assert not (week / "median.job.json").exists()

        ibm.remaining = 600.0
        again = _run(tmp_path / "campaign", ibm, THURSDAY)
        assert _states(again) == [
            ("2026-11-02", "best", "done"),
            ("2026-11-02", "median", "collected"),
        ]
        assert len(ibm.submitted) == 2


def test_the_reserve_counts_against_the_budget(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        statuses = _run(tmp_path / "campaign", ibm, MONDAY, reserve=598.0)
        assert [s.state for s in statuses] == ["error", "error"]
        assert "598 s reserve" in statuses[0].detail
        assert ibm.submitted == []


def test_an_unknown_budget_submits_nothing(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        ibm.remaining = None
        statuses = _run(tmp_path / "campaign", ibm, MONDAY)
        assert [s.state for s in statuses] == ["error", "error"]
        assert "--no-budget-check" in statuses[0].detail
        assert ibm.submitted == []


def test_a_job_that_cannot_be_collected_keeps_its_job_file(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        _run(root, ibm, MONDAY, wait=False)

        def lost(job_id: str) -> Any:
            raise ConnectionError("network is unreachable")

        ibm.open_job = lost  # type: ignore[method-assign]
        statuses = _run(root, ibm, THURSDAY)
        assert [s.state for s in statuses] == ["error", "error"]
        assert "network is unreachable" in statuses[0].detail
        assert (root / "ibm_fez" / "2026-11-02" / "best.job.json").exists()
        assert len(ibm.submitted) == 2


def test_the_status_table_lists_each_error() -> None:
    statuses = [
        campaign.Status("ibm_fez", "2026-11-02", "best", "collected", "job a"),
        campaign.Status("ibm_fez", "2026-11-02", "median", "error", "no time"),
    ]
    assert campaign.table(statuses) == (
        "device   week        chain   state\n"
        "ibm_fez  2026-11-02  best    collected\n"
        "ibm_fez  2026-11-02  median  error\n"
        "error: ibm_fez 2026-11-02 median: no time"
    )


@pytest.mark.parametrize("value", ["-1", "nan", "x"])
def test_the_reserve_must_be_seconds_of_zero_or_more(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        campaign._parser().parse_args(["ibm_fez", "--reserve", value])
    assert "is not a number of seconds of 0 or more" in capsys.readouterr().err


def test_the_budget_counts_jobs_of_earlier_runs_until_they_have_run(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        _run(root, ibm, MONDAY, wait=False)
        week = root / "ibm_fez" / "2026-11-02"
        estimates = [
            json.loads((week / f"{kind}.usage.json").read_text())["usage_s"]
            for kind in campaign.CHAINS
        ]
        first = list(ibm.submitted)
        ibm.remaining = sum(estimates) + 1.0
        statuses = _run(root, ibm, NEXT_MONDAY, wait=False)
        refused = [s for s in statuses if s.week == "2026-11-09"]
        assert [s.state for s in refused] == ["error", "error"]
        assert f"{sum(estimates):.1f} s for jobs that have not run yet" in refused[0].detail
        assert ibm.submitted == first

        for job_id in first:
            ibm.states[job_id] = "DONE"
        statuses = _run(root, ibm, NEXT_MONDAY, wait=False)
        assert [s.state for s in statuses if s.week == "2026-11-09"][:1] == ["submitted"]
        assert len(ibm.submitted) > len(first)


def test_a_job_file_saved_under_another_name_is_collected_and_blocks_a_new_job(
    tmp_path: Path,
) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        _run(root, ibm, MONDAY, wait=False)
        week = root / "ibm_fez" / "2026-11-02"
        job_id = ibm.submitted[0]
        (week / "best.job.json").rename(week / f"best.{job_id}.job.json")
        statuses = _run(root, ibm, THURSDAY)
        assert _states(statuses) == [
            ("2026-11-02", "best", "collected"),
            ("2026-11-02", "median", "collected"),
        ]
        assert len(ibm.submitted) == 2
        assert load_counts(week / "best.counts.json").execution.job_ids == (job_id,)
        assert not list(week.glob("*.job.json"))


def test_a_lock_of_another_run_stops_the_device(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        lock = root / "ibm_fez" / campaign.LOCK
        lock.parent.mkdir(parents=True)
        lock.write_text("another-computer 1\n")
        statuses = _run(root, ibm, MONDAY)
        assert [(s.week, s.state) for s in statuses] == [("-", "error")]
        assert "another campaign run may be at work on ibm_fez" in statuses[0].detail
        assert ibm.submitted == [] and lock.exists()


def test_a_lock_that_a_stopped_process_left_is_taken_over(tmp_path: Path) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        lock = root / "ibm_fez" / campaign.LOCK
        lock.parent.mkdir(parents=True)
        lock.write_text(f"{socket.gethostname()} 99999999\n")
        statuses = _run(root, ibm, MONDAY, wait=False)
        assert [s.state for s in statuses] == ["submitted", "submitted"]
        assert not lock.exists()


# On each live calibration, IBM disables every 1-qubit gate of one qubit but keeps its readout
# and its 2-qubit gates calibrated. The first real campaign failed on such a chain.
@pytest.mark.parametrize(
    ("name", "dead"),
    [("ibm_kingston-2026-11-09.json.gz", 113), ("ibm_fez-2026-11-09.json.gz", 149)],
)
def test_on_live_calibrations_both_chains_are_runnable_and_distinct(name: str, dead: int) -> None:
    profile = nv.load(LIVE / name)
    assert getattr(profile.table.gate("sx", (dead,)), "state", None) == "disabled"
    pairs = [pair for pair in profile.table.listed_pairs() if dead in pair]
    assert any(
        getattr(profile.table.gate("cz", pair), "state", None) == "calibrated" for pair in pairs
    )
    chains = campaign.pick_chains(profile)
    best, median = chains["best"].qubits, chains["median"].qubits
    assert best == max((c.qubits for c in plan(profile)), key=len)
    assert set(best) != set(median)
    assert campaign._shape(plan(profile, median)) == campaign._shape(plan(profile))
    _, candidates = campaign.eligible_chains(profile)
    assert all(dead not in path for _, path in candidates)
    assert all(dead not in path for _, path in campaign._ranked_chains(profile, len(best)))


def test_the_median_chain_is_the_nearest_candidate_that_the_backend_accepts() -> None:
    profile = nv.load(LIVE / "ibm_fez-2026-11-09.json.gz")
    _, candidates = campaign.eligible_chains(profile)
    middle = (len(candidates) - 1) // 2
    one = campaign.pick_chains(
        profile, lambda path: "off" if path == candidates[middle][1] else None
    )
    assert one["median"].qubits == candidates[middle - 1][1]
    refused = {candidates[middle][1], candidates[middle - 1][1]}
    chains = campaign.pick_chains(profile, lambda path: "off the grid" if path in refused else None)
    assert chains["median"].qubits == candidates[middle + 1][1]
    with pytest.raises(
        NoiseVaultError, match=r"refuses all \d+ candidates .*\(the last because off the grid\)"
    ):
        campaign.pick_chains(profile, lambda path: "off the grid")


class _NoTarget:
    """A backend that opens, but whose target IBM cannot load."""

    @property
    def target(self) -> Any:
        raise ConnectionError("network is unreachable")


@pytest.mark.parametrize("fails", ["open", "target"])
def test_a_backend_that_cannot_open_stops_the_chain_choice_at_once(
    tmp_path: Path, fails: str
) -> None:
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        opened: list[str] = []

        def unreachable(device: str, fractional: bool) -> Any:
            opened.append(device)
            if fails == "target":
                return _NoTarget()
            raise ConnectionError("network is unreachable")

        account = ibm.account(campaign)
        run = campaign.Campaign(
            root=tmp_path / "campaign",
            account=campaign.Account(
                account.pull, unreachable, account.open_job, account.remaining_s
            ),
            budget=campaign.Budget(None, 0.0),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            statuses = run.run(["ibm_fez"], MONDAY)
        assert [s.state for s in statuses] == ["error", "error"]
        assert statuses[0].detail.startswith(
            "could not open ibm_fez through your IBM Quantum account (network is unreachable)"
        )
        assert opened == ["ibm_fez"]
        assert not (tmp_path / "campaign" / "ibm_fez" / "2026-11-02" / "chains.json").exists()


def test_a_trial_run_is_one_more_run_on_the_chains_of_the_week(tmp_path: Path, monkeypatch) -> None:
    # The planner of the deep circuit set takes minutes, and this test is about the files.
    monkeypatch.setattr(campaign, "week_suite", lambda week: plan)
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        _run(root, ibm, MONDAY)
        account = ibm.account(campaign)
        trial = campaign.Campaign(
            root=root,
            account=account,
            budget=campaign.Budget(account.remaining_s, 0.0),
            shots=200,
            kinds=campaign.TRIAL_CHAINS,
        )
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statuses = trial.run(["ibm_fez"], THURSDAY)

    week = root / "ibm_fez" / "2026-11-02"
    assert _states(statuses) == [
        ("2026-11-02", "best-trial", "collected"),
        ("2026-11-02", "median-trial", "collected"),
    ]
    chains = json.loads((week / "chains.json").read_text())
    for kind in campaign.CHAINS:
        first = load_counts(week / f"{kind}.counts.json")
        again = load_counts(week / f"{kind}-trial.counts.json")
        assert again.qubits == first.qubits == tuple(chains[kind]["qubits"])
        assert again.sha256 != first.sha256


def test_a_suite_run_saves_the_deep_circuits_beside_the_compare_circuits(tmp_path: Path) -> None:
    require("stim")
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        _run(root, ibm, MONDAY)
        account = ibm.account(campaign)
        deep = campaign.Campaign(
            root=root,
            account=account,
            budget=campaign.Budget(account.remaining_s, 0.0),
            shots=200,
            kinds=campaign.SUITE_CHAINS,
        )
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statuses = deep.run(["ibm_fez"], THURSDAY)

    week = root / "ibm_fez" / "2026-11-02"
    assert _states(statuses) == [
        ("2026-11-02", "best-deep", "collected"),
        ("2026-11-02", "median-deep", "collected"),
    ]
    chains = json.loads((week / "chains.json").read_text())
    for kind in campaign.CHAINS:
        short = load_counts(week / f"{kind}.counts.json")
        counts = load_counts(week / f"{kind}-deep.counts.json")
        profile = nv.load(week / f"{kind}-deep.profile.json")
        names = [c.name for c in counts.circuits]
        made = [c.name for c in suite(profile, chains[kind]["qubits"], fresh=202645)]
        # The week 2026-11-02 is ISO week 45. Its job holds the test circuits of that week, and
        # the circuits are in a random order.
        assert sorted(names) == sorted(made) and names != made
        assert {c.name for c in short.circuits} < set(names)
        assert sum(name.endswith("_f202645") for name in names) == 3
        assert {role(name) for name in names} == {"train", "test_near", "test_far", "probe"}
        by_name = {c.name: c for c in counts.circuits}
        assert by_name["readout_1"].qubits == tuple(chains[kind]["qubits"])
        assert any(len(c.qubits) == 8 for c in counts.circuits if c.name.startswith("wide_"))
        assert counts.profile.fingerprint == profile.calibration_fingerprint
        assert all(c.shots == 200 for c in counts.circuits)
        clifford = {
            c.name.rsplit("_d", 1)[0]: c for c in counts.circuits if c.name.startswith("clifford_")
        }
        assert sorted(clifford) == ["clifford_n20", "clifford_n40", "clifford_n80"]
        for size, circuit in clifford.items():
            assert len(circuit.qubits) == int(size.removeprefix("clifford_n"))
            assert role(circuit.name) == "test_far"
            assert sum(circuit.counts.values()) == 200
            ideal = wide.ideal_bits(circuit)
            wrong = sum(
                k * sum(a != b for a, b in zip(key, ideal, strict=True))
                for key, k in circuit.counts.items()
            )
            assert wrong / (200 * len(ideal)) < 0.3


def _lose_the_first_reply(error: BaseException) -> Sampler:
    """IBM accepts the first job, and then ``error`` stops the reply."""

    def make(recording: type) -> type:
        lost: list[Any] = []

        class LostReply(recording):  # type: ignore[misc, valid-type]
            def run(self, pubs: Any, **options: Any) -> Any:
                job = super().run(pubs, **options)
                if not lost:
                    lost.append(job)
                    raise error
                return job

        return LostReply

    return make


def _http_error(status: int) -> BaseException:
    api = require("qiskit_ibm_runtime.api.exceptions")
    runtime = require("qiskit_ibm_runtime.exceptions")
    try:
        try:
            raise api.RequestsApiError(f"{status} error", status)
        except api.RequestsApiError as exc:
            raise runtime.IBMRuntimeError(f"Failed to run program: {exc}") from None
    except runtime.IBMRuntimeError as wrapped:
        return wrapped


def _refuse_the_first_job(recording: type) -> type:
    refused: list[bool] = []

    class Refusing(recording):  # type: ignore[misc, valid-type]
        def run(self, pubs: Any, **options: Any) -> Any:
            if not refused:
                refused.append(True)
                raise _http_error(400)
            return super().run(pubs, **options)

    return Refusing


def _break_the_first_setup(recording: type) -> type:
    broken: list[bool] = []

    class Broken(recording):  # type: ignore[misc, valid-type]
        def __init__(self, **options: Any) -> None:
            if not broken:
                broken.append(True)
                raise ValueError("unknown option")
            super().__init__(**options)

    return Broken


def _chains(statuses: list[Any]) -> list[tuple[str, str]]:
    return [(s.chain, s.state) for s in statuses]


def test_a_reply_lost_after_ibm_accepts_a_job_never_leads_to_a_second_job(tmp_path: Path) -> None:
    lost = _lose_the_first_reply(TimeoutError("read timed out"))
    with _fake_ibm(tmp_path / "nv_home", sampler=lost) as ibm:
        root = tmp_path / "campaign"
        week = root / "ibm_fez" / "2026-11-02"
        monday = _run(root, ibm, MONDAY)
        # The unconfirmed best job stops the median job of the same run.
        assert _chains(monday) == [("best", "error"), ("median", "error"), ("best", "error")]
        assert "IBM did not confirm the job (read timed out)" in monday[0].detail
        assert "a submission with no known outcome" in monday[1].detail
        assert json.loads((week / "best.job.json").read_bytes().splitlines()[-1]) == {
            "unconfirmed": "read timed out"
        }
        assert not (week / "median.usage.json").exists()
        thursday = _run(root, ibm, THURSDAY)
        assert _chains(thursday) == [("best", "unresolved"), ("best", "error")]
        assert "did not confirm" in thursday[1].detail
        assert len(ibm.submitted) == 1

        job_id = ibm.submitted[0]
        resolve = {"ibm_fez/2026-11-02/best": job_id}
        recovered = _run(root, ibm, THURSDAY, resolve=resolve, collect_only=True)
        assert _chains(recovered) == [("best", "collected")]
        assert load_counts(week / "best.counts.json").execution.job_ids == (job_id,)
        assert not (week / "best.job.json").exists()
        assert len(ibm.submitted) == 1
        later = _run(root, ibm, THURSDAY)
        assert _chains(later) == [("best", "done"), ("median", "collected")]
        assert len(ibm.submitted) == 2


def test_an_interrupted_submission_stops_the_campaign_and_blocks_a_second_job(
    tmp_path: Path,
) -> None:
    with _fake_ibm(tmp_path / "nv_home", sampler=_lose_the_first_reply(KeyboardInterrupt())) as ibm:
        root = tmp_path / "campaign"
        week = root / "ibm_fez" / "2026-11-02"
        with pytest.raises(KeyboardInterrupt):
            _run(root, ibm, MONDAY)
        assert json.loads((week / "best.job.json").read_bytes().splitlines()[-1]) == {
            "unconfirmed": "KeyboardInterrupt"
        }
        assert not (root / "ibm_fez" / campaign.LOCK).exists()
        assert len(ibm.submitted) == 1
        thursday = _run(root, ibm, THURSDAY)
        assert _chains(thursday) == [("best", "unresolved"), ("best", "error")]
        assert len(ibm.submitted) == 1


@pytest.mark.parametrize(
    ("sampler", "message"),
    [
        (_refuse_the_first_job, "IBM refused the job (\"Failed to run program: '400 error'\")"),
        (_break_the_first_setup, "could not set up the job (unknown option)"),
    ],
    ids=["refused", "before the provider call"],
)
def test_a_job_that_ibm_cannot_have_accepted_is_submitted_again_later(
    tmp_path: Path, sampler: Sampler, message: str
) -> None:
    with _fake_ibm(tmp_path / "nv_home", sampler=sampler) as ibm:
        root = tmp_path / "campaign"
        week = root / "ibm_fez" / "2026-11-02"
        monday = _run(root, ibm, MONDAY)
        assert _chains(monday) == [("best", "error"), ("median", "collected")]
        assert monday[0].detail.startswith(message)
        assert not (week / "best.job.json").exists()
        usage = json.loads((week / "best.usage.json").read_text())
        assert usage["disposition"] == campaign.NOT_SUBMITTED
        assert usage["detail"] == message
        assert len(ibm.submitted) == 1
        thursday = _run(root, ibm, THURSDAY)
        assert _chains(thursday) == [("median", "done"), ("best", "collected")]
        assert len(ibm.submitted) == 2


def test_a_usage_file_without_counts_or_a_job_blocks_the_chain_until_it_is_resolved(
    tmp_path: Path,
) -> None:
    root = tmp_path / "campaign"
    week = root / "ibm_fez" / "2026-11-02"
    week.mkdir(parents=True)
    (week / "best.usage.json").write_text('{"usage_s": 50.0}\n')
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        assert _chains(_run(root, ibm, MONDAY)) == [("best", "unresolved")]
        assert _chains(_run(root, ibm, THURSDAY)) == [("best", "unresolved")]
        assert ibm.submitted == []

        resolve = {"ibm_fez/2026-11-02/best": "none"}
        assert _run(root, ibm, THURSDAY, resolve=resolve, collect_only=True) == []
        assert json.loads((week / "best.usage.json").read_text()) == {
            "usage_s": 50.0,
            "disposition": campaign.NO_JOB_IN_ACCOUNT,
        }
        assert ibm.submitted == []
        later = _run(root, ibm, THURSDAY)
        assert _chains(later) == [("best", "collected"), ("median", "collected")]
        assert len(ibm.submitted) == 2


def test_a_resolution_never_submits_in_the_same_run(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    week = root / "ibm_fez" / "2026-11-02"
    week.mkdir(parents=True)
    (week / "best.usage.json").write_text('{"usage_s": 50.0}\n')
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        # A library caller that leaves out collect_only gets a recovery run all the same.
        resolved = _run(root, ibm, MONDAY, resolve={"ibm_fez/2026-11-02/best": "none"})
        assert resolved == [] and ibm.submitted == []
        assert not (week / "median.usage.json").exists()


def test_the_command_rejects_a_resolution_without_collect_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        campaign.main(["ibm_fez", "--resolve", "ibm_fez/2026-11-02/best=none"])
    assert stopped.value.code == 2
    assert "--resolve needs --collect-only" in capsys.readouterr().err


@pytest.mark.parametrize(
    "damage",
    [
        ("ibm_marrakesh/2026-10-26/median-deep.job.json", "{"),
        (
            "ibm_marrakesh/2026-10-26/median-deep.job.json",
            '{"planned": []}\n{"unconfirmed": "x"}\n',
        ),
        ("ibm_marrakesh/2026-10-26/median-deep.other.job.json", '{"job_id": "job-1"}\n'),
        (
            "ibm_marrakesh/2026-10-26/median-deep.usage.json",
            '{"usage_s": 3.0, "disposition": null}',
        ),
        ("ibm_marrakesh/2026-10-26/median-deep.usage.json", '{"usage_s": 3.0, "disposition": ""}'),
        (
            "ibm_marrakesh/2026-10-26/median-deep.job.json",
            PLAN_LINE + '\n{"job_id": "a", "job_id": "b"}\n',
        ),
        ("ibm_marrakesh/2026-10-26/median-deep.job.json", '{"job_id": "a"}\n'),
        ("ibm_marrakesh/2026-10-26/median-deep.job.json", '{"planned": []}\n{"job_id": "a"}\n'),
        (
            "ibm_marrakesh/2026-10-26/median-deep.counts.json",
            '{"run_at": "invalid", "circuits": [null]}',
        ),
        # The cases of the review of 13 December, round 4.
        (
            "ibm_marrakesh/2026-10-26/median-deep.usage.json",
            '{"usage_s": 3.0, "disposition": null, "disposition": "not submitted"}',
        ),
        (
            "ibm_marrakesh/2026-10-26/median-deep.usage.json",
            '{"usage_s": 3.0, "disposition": "not submitted", "disposition": null}',
        ),
        ("ibm_marrakesh/2026-10-26/median-deep.job.json", '{"planned": [null]}\n{"job_id": "x"}\n'),
        (
            "ibm_marrakesh/2026-10-26/median-deep.counts.json",
            COUNTS.replace("COUNTS", '{"not-bits": 1250}'),
        ),
        (
            "ibm_marrakesh/2026-10-26/median-deep.counts.json",
            COUNTS.replace("COUNTS", '{"0": 400, "11": 850}'),
        ),
    ],
    ids=[
        "truncated job",
        "unconfirmed job",
        "copy under another name",
        "null",
        "empty",
        "two ids in one line",
        "no plan",
        "empty plan",
        "damaged counts",
        "disposition null, then not submitted",
        "disposition not submitted, then null",
        "null plan item",
        "key that is no bit string",
        "keys of two widths",
    ],
)
def test_unknown_exposure_on_another_device_blocks_every_new_job(
    tmp_path: Path, damage: tuple[str, str]
) -> None:
    root = tmp_path / "campaign"
    path = root / damage[0]
    path.parent.mkdir(parents=True)
    path.write_text(damage[1])
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        statuses = _run(root, ibm, MONDAY, wait=False)
        assert ibm.submitted == []
    assert ("ibm_marrakesh", "2026-10-26", "median-deep", "unresolved") in [
        (s.device, s.week, s.chain, s.state) for s in statuses
    ]
    assert not (root / "ibm_fez" / "2026-11-02").exists()


def test_two_week_folders_of_one_iso_week_block_every_new_job(tmp_path: Path) -> None:
    # The frozen runner reads only the first folder of the week. A job in the second folder
    # would get a second job, so no chain of any device gets a new job.
    root = tmp_path / "campaign"
    (root / "ibm_fez" / "2026-11-02").mkdir(parents=True)
    second = root / "ibm_fez" / "2026-11-03"
    second.mkdir()
    (second / "best.job.json").write_text(PLAN_LINE + '\n{"job_id": "job-1"}\n')
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        statuses = _run(root, ibm, MONDAY, wait=False, devices=("ibm_fez", "ibm_kingston"))
        assert ibm.submitted == []
    found = [(s.device, s.week, s.chain, s.state) for s in statuses]
    for week in ("2026-11-02", "2026-11-03"):
        assert ("ibm_fez", week, campaign.DUPLICATE_WEEK, "unresolved") in found


def test_a_resolution_that_does_not_fit_the_folder_changes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    week = root / "ibm_fez" / "2026-11-02"
    week.mkdir(parents=True)
    (week / "best.usage.json").write_text('{"usage_s": 5.0}\n')
    (week / "median.job.json").write_text(PLAN_LINE + '\n{"job_id": "known"}\n')
    account = campaign.Account(
        pull=lambda device, at: pytest.fail("pulled"),
        open_backend=lambda device, fractional: pytest.fail("opened"),
        open_job=lambda job_id: pytest.fail("opened a job"),
        remaining_s=lambda: 600.0,
    )
    run = campaign.Campaign(
        root=root,
        account=account,
        budget=campaign.Budget(None, 0.0),
        resolve={"ibm_fez/2026-11-02/best": "job-1", "ibm_fez/2026-11-02/median": "none"},
        collect_only=True,
        wait=False,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        statuses = run.run(["ibm_fez"], MONDAY)
    assert [(s.chain, s.state, s.detail) for s in statuses] == [
        (
            "best",
            "error",
            "cannot resolve: the job file with the planned circuits is lost, so the campaign"
            " cannot collect the job",
        ),
        ("median", "error", "cannot resolve: the chain has no submission with no known outcome"),
        ("best", "unresolved", ""),
        ("median", "submitted", "earlier"),
    ]
    assert json.loads((week / "best.usage.json").read_text()) == {"usage_s": 5.0}
    assert (week / "median.job.json").exists()


@pytest.mark.parametrize(
    "record",
    [
        '{"usage_s": 50.0, "disposition": null, "disposition": "not submitted"}',
        '{"usage_s": 50.0, "disposition": "not submitted", "disposition": null}',
        '{"usage_s": 50.0, "usage_s": 1.0, "disposition": "not submitted"}',
    ],
    ids=["null, then not submitted", "not submitted, then null", "estimate two times"],
)
def test_a_usage_record_with_a_key_two_times_blocks_the_chain_and_keeps_its_reservation(
    tmp_path: Path, record: str
) -> None:
    root = tmp_path / "campaign"
    week = root / "ibm_fez" / "2026-11-02"
    week.mkdir(parents=True)
    (week / "best.usage.json").write_text(record + "\n")
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        assert _chains(_run(root, ibm, MONDAY)) == [("best", "unresolved")]
        assert ibm.submitted == []
        account = ibm.account(campaign)
        run = campaign.Campaign(root=root, account=account, budget=campaign.Budget(None, 0.0))
        assert run._reserved_s() == 50.0
        assert run._unknown() == [("ibm_fez", "2026-11-02", "best")]
        # The owner finds no job in the IBM account, and the next run submits the chain.
        resolve = {"ibm_fez/2026-11-02/best": "none"}
        assert _run(root, ibm, THURSDAY, resolve=resolve, collect_only=True) == []
        usage = json.loads((week / "best.usage.json").read_text())
        assert usage["disposition"] == campaign.NO_JOB_IN_ACCOUNT
        later = _run(root, ibm, THURSDAY)
        assert _chains(later) == [("best", "collected"), ("median", "collected")]
        assert len(ibm.submitted) == 2


@pytest.mark.parametrize(
    ("record", "reserved"),
    [
        ('{"usage_s": 14}', 14.0),
        ('{"usage_s": "14"}', 14.0),
        ('{"usage_s": 14, "usage_s": "x"}', 14.0),
        ('{"usage_s": 2, "usage_s": 14}', 14.0),
        ('{"usage_s": NaN}', campaign.UNKNOWN_USAGE_S),
        ('{"usage_s": -5}', campaign.UNKNOWN_USAGE_S),
        ('{"usage_s": true}', campaign.UNKNOWN_USAGE_S),
        ('{"detail": {"usage_s": 99}}', campaign.UNKNOWN_USAGE_S),
        ("{", campaign.UNKNOWN_USAGE_S),
        ("[14]", campaign.UNKNOWN_USAGE_S),
    ],
)
def test_the_reservation_of_a_usage_record_is_never_smaller_than_its_estimate(
    tmp_path: Path, record: str, reserved: float
) -> None:
    week = tmp_path / "ibm_fez" / "2026-11-02"
    week.mkdir(parents=True)
    (week / "best.usage.json").write_text(record + "\n")
    run = campaign.Campaign(root=tmp_path, account=None, budget=campaign.Budget(None, 0.0))
    assert run._unknown() == [("ibm_fez", "2026-11-02", "best")]
    assert run._reserved_s() == reserved


def test_the_budget_reserves_each_uncertain_job_once(tmp_path: Path) -> None:
    fez = tmp_path / "ibm_fez" / "2026-11-02"
    marrakesh = tmp_path / "ibm_marrakesh" / "2026-11-09"
    fez.mkdir(parents=True)
    marrakesh.mkdir(parents=True)
    (fez / "best.job.json").write_text("plan\n")
    (fez / "best.job-2.job.json").write_text("plan\n")
    (fez / "best.usage.json").write_text('{"usage_s": 7.0}\n')
    (fez / "median.usage.json").write_text('{"usage_s": 3.0, "disposition": "not submitted"}\n')
    (marrakesh / "best-deep.usage.json").write_text('{"usage_s": 11.0}\n')
    (marrakesh / "median-deep.usage.json").write_text('{"usage_s": 5.0}\n')
    (marrakesh / "median-deep.counts.json").write_text("{}\n")
    (marrakesh / "best-trial.job.json").write_text("plan\n")

    def no_status(job_id: str) -> Any:
        raise ConnectionError("no reply")

    account = campaign.Account(
        pull=lambda device, at: pytest.fail("pulled"),
        open_backend=lambda device, fractional: pytest.fail("opened"),
        open_job=no_status,
        remaining_s=lambda: 600.0,
    )
    run = campaign.Campaign(root=tmp_path, account=account, budget=campaign.Budget(None, 0.0))
    assert run._reserved_s() == 7.0 + 11.0 + 5.0 + campaign.UNKNOWN_USAGE_S


def test_damaged_counts_and_unconfirmed_jobs_keep_their_local_reservation(tmp_path: Path) -> None:
    fez = tmp_path / "ibm_fez" / "2026-12-14"
    fez.mkdir(parents=True)
    (fez / "best-deep.usage.json").write_text('{"usage_s": 14.0}\n')
    (fez / "best-deep.counts.json").write_text(
        COUNTS.replace("COUNTS", '{"not-bits": 1250}') + "\n"
    )
    (fez / "median-deep.usage.json").write_text('{"usage_s": 14.0}\n')
    (fez / "median-deep.job.json").write_text('{"planned": [null]}\n{"job_id": "x"}\n')

    class DoneJob:
        def status(self) -> str:
            return "DONE"

    account = campaign.Account(
        pull=lambda device, at: pytest.fail("pulled"),
        open_backend=lambda device, fractional: pytest.fail("opened"),
        open_job=lambda job_id: DoneJob(),
        remaining_s=lambda: 600.0,
    )
    run = campaign.Campaign(root=tmp_path, account=account, budget=campaign.Budget(None, 0.0))
    assert run._unknown() == [
        ("ibm_fez", "2026-12-14", "best-deep"),
        ("ibm_fez", "2026-12-14", "median-deep"),
    ]
    assert run._reserved_s() == 28.0

    # Valid counts and a confirmed DONE job release their reservations.
    (fez / "best-deep.counts.json").write_text(COUNTS.replace("COUNTS", '{"0000": 1250}') + "\n")
    (fez / "median-deep.job.json").write_text(PLAN_LINE + '\n{"job_id": "x"}\n')
    assert run._unknown() == []
    assert run._reserved_s() == 0.0


def test_a_device_that_leaves_the_campaign_keeps_its_last_jobs_and_gets_no_new_job(
    tmp_path: Path,
) -> None:
    backends = {"ibm_fez": noisy_fake(), "ibm_marrakesh": noisy_fake("FakeMarrakesh")}
    with _fake_ibm(tmp_path / "nv_home", backends) as ibm:
        root = tmp_path / "campaign"
        both = ("ibm_fez", "ibm_marrakesh")
        week_8 = _run(root, ibm, date(2027, 1, 4), wait=False, devices=both)
        assert [s.state for s in week_8] == ["submitted"] * 4
        week_9 = _run(root, ibm, date(2027, 1, 11))
    assert len(ibm.submitted) == 6
    assert [(s.device, s.week, s.chain, s.state) for s in week_9] == [
        ("ibm_fez", "2027-01-04", "best", "collected"),
        ("ibm_fez", "2027-01-04", "median", "collected"),
        ("ibm_fez", "2027-01-11", "best", "collected"),
        ("ibm_fez", "2027-01-11", "median", "collected"),
        ("ibm_marrakesh", "2027-01-04", "best", "collected"),
        ("ibm_marrakesh", "2027-01-04", "median", "collected"),
    ]
    assert sorted(p.name for p in (root / "ibm_marrakesh").iterdir() if p.is_dir()) == [
        "2027-01-04"
    ]


def test_no_new_job_after_the_last_week_and_collection_goes_on(tmp_path: Path) -> None:
    last = date(2027, 2, 1)
    with _fake_ibm(tmp_path / "nv_home") as ibm:
        root = tmp_path / "campaign"
        assert _run(root, ibm, last, collect_only=True) == []
        assert not (root / "ibm_fez" / "2027-02-01").exists()
        _run(root, ibm, last, wait=False, last_week=last)
        assert len(ibm.submitted) == 2
        later = _run(root, ibm, date(2027, 2, 8), last_week=last)
    assert len(ibm.submitted) == 2
    assert _states(later) == [
        ("2027-02-01", "best", "collected"),
        ("2027-02-01", "median", "collected"),
    ]
    assert not (root / "ibm_fez" / "2027-02-08").exists()


def test_the_options_for_recovery_and_the_last_week_are_parsed() -> None:
    args = campaign._parser().parse_args(
        [
            "ibm_fez",
            "--collect-only",
            "--last-week",
            "2027-02-01",
            "--resolve",
            "ibm_fez/2026-12-07/best-deep=none",
            "--resolve",
            "ibm_marrakesh/2027-01-04/median-deep=job-7",
        ]
    )
    assert args.collect_only and args.last_week == date(2027, 2, 1)
    assert dict(args.resolve) == {
        "ibm_fez/2026-12-07/best-deep": "none",
        "ibm_marrakesh/2027-01-04/median-deep": "job-7",
    }


@pytest.mark.parametrize(
    "value",
    [
        "ibm_fez/2026-12-07/best-deep",
        "ibm_fez/2026-12-7/best-deep=none",
        "ibm_fez/x/best=1",
        "ibm_fez/2026-12-07/other=none",
        "/2026-12-07/best=none",
        "../2026-12-07/best=none",
    ],
)
def test_a_resolution_must_name_a_device_a_week_and_a_chain(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        campaign._parser().parse_args(["ibm_fez", "--resolve", value])
    assert "is not DEVICE/WEEK/CHAIN=JOB_ID" in capsys.readouterr().err
