r"""Run the weekly nv compare campaign on IBM devices with one command.

    python scripts/ibm_campaign.py ibm_kingston ibm_fez

Run the script in a clone with the ``ibm`` extra. For each device, the script does these steps:

1. It pulls the current calibration through your IBM Quantum account.
2. It picks two chains: the best chain, which ``nv check`` and ``scripts/run_on_ibm.py`` use,
   and the median chain, the chain with the median error among all chains of the same length.
3. It reads the remaining QPU time of your instance. It submits a job only when IBM's estimate
   for the job, plus a reserve, fits in that time.
4. It submits one job per chain with the logic of ``scripts/run_on_ibm.py``. Then it waits for
   each job and saves the counts and the calibration that the counts bind to.

The files go in ``campaign/<device>/<date>/``. The date is the UTC day of the first run in that
ISO week. A rerun in the same week uses the same folder. It collects a submitted job and does
not submit a second job for a chain. A rerun also collects jobs from earlier weeks.

Each week folder holds these files:

    calibration.json        the calibration that the script planned from
    chains.json             the best and median chains, with their summed error
    best.counts.json        the counts of the best chain, for nv compare
    best.profile.json       the calibration that those counts bind to
    best.timing.json        how IBM scheduled each circuit, when IBM sends it
    best.job.json           the submitted job, until the script collects it
    best.usage.json         IBM's estimate of the QPU time of that job
    median.*                the same files for the median chain

A submission with no known outcome is a usage file with no counts, no confirmed job file and no
terminal disposition, a job file that is damaged or has no single job id that IBM confirmed, a
damaged counts file, or a ``.counts.json.gz`` file with no whole ``.counts.json`` beside it. IBM
may have accepted the job. While the campaign folder holds one, the script submits no new job on any
chain. ``--resolve`` records the outcome in a run with ``--collect-only``. Two week folders of one
device in one ISO week also stop every new job, until the owner moves their files into one folder.

The script needs an IBM Quantum account. Save the account with
``QiskitRuntimeService.save_account``, or put an API key in ``IBM_QUANTUM_TOKEN``.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import signal
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import run_on_ibm as runner  # noqa: E402

import noisevault as nv  # noqa: E402
from noisevault import check, layout  # noqa: E402
from noisevault.counts import PlannedCircuit, plan  # noqa: E402
from noisevault.errors import NoiseVaultError, install_hint  # noqa: E402
from noisevault.profile import Profile, file_bytes  # noqa: E402
from noisevault.suite import suite  # noqa: E402

CHAINS = ("best", "median")
# A job with the deep circuit set of noisevault.suite has its own files beside the files of the
# nv compare circuits: best-deep.counts.json runs on the chain of best.counts.json.
DEEP = "-deep"
SUITE_CHAINS = tuple(kind + DEEP for kind in CHAINS)
# A trial job is one more job with the deep circuit set in a week that has its jobs:
# best-trial.counts.json. It tests a change of the circuits on a device before the weekly run.
TRIAL = "-trial"
TRIAL_CHAINS = tuple(kind + TRIAL for kind in CHAINS)
DEFAULT_ROOT = Path("campaign")
DEFAULT_RESERVE_S = 20.0
CALIBRATION = "calibration.json"
CHAINS_FILE = "chains.json"
LOCK = ".lock"
UNKNOWN_USAGE_S = 10.0
FINAL_STATES = frozenset({"DONE", "ERROR", "CANCELLED"})
UNRESOLVED = "unresolved"
NO_JOB = "none"
# The terminal dispositions of a usage file: the owner found no job in the IBM account, or IBM
# cannot have accepted the job. The check before submission in .github/workflows/ibm-campaign.yml
# accepts these values and no other.
NO_JOB_IN_ACCOUNT = "no job in the IBM account"
NOT_SUBMITTED = "not submitted"
TERMINAL = (NO_JOB_IN_ACCOUNT, NOT_SUBMITTED)
# The chain name of a device and ISO week that has more than one week folder. The frozen code
# reads only the first folder of the week, so it can submit a chain that the other folder holds.
DUPLICATE_WEEK = "duplicate_week_folder"


@dataclass(frozen=True)
class Account:
    """The four things the campaign asks of an IBM Quantum account. Tests give fakes."""

    pull: Callable[[str, datetime | None], Profile]
    open_backend: Callable[[str, bool], Any]
    open_job: Callable[[str], Any]
    remaining_s: Callable[[], float | None]


@dataclass
class Budget:
    """IBM's estimate of each job, checked against the remaining QPU time before it submits.

    The usage that IBM reports does not include jobs that have not run yet. So the check also
    takes off ``reserved_s``, the estimates of the jobs in the campaign folder that have not run.
    """

    remaining_s: Callable[[], float | None] | None
    reserve_s: float

    def approve(self, usage_s: float, reserved_s: float) -> None:
        if self.remaining_s is None:
            return
        try:
            left = self.remaining_s()
        except Exception as exc:
            left, reason = None, f" ({runner._reason(exc)})"
        else:
            reason = ""
        if left is None:
            raise NoiseVaultError(
                f"could not read the remaining QPU time of your IBM Quantum instance{reason}, so"
                " the campaign did not submit a job",
                hint="run the campaign again. On a plan with no time limit, give --no-budget-check",
            )
        free = left - reserved_s - self.reserve_s
        if usage_s > free:
            raise NoiseVaultError(
                f"the job needs about {usage_s:.1f} s of QPU time, but only {max(free, 0):.1f} s"
                f" is free ({left:.1f} s left, {reserved_s:.1f} s for jobs that have not run yet,"
                f" {self.reserve_s:g} s reserve), so the campaign did not submit it",
                hint="run the campaign again when IBM's usage window gives more time, or give a"
                " smaller --reserve",
            )


@dataclass(frozen=True)
class Chain:
    qubits: tuple[int, ...]
    error: float


@dataclass(frozen=True)
class Status:
    device: str
    week: str
    chain: str
    state: str  # collected, submitted, done, unresolved, error
    detail: str = ""


@dataclass
class Campaign:
    root: Path
    account: Account
    budget: Budget
    shots: int = runner.DEFAULT_SHOTS
    wait: bool = True
    kinds: tuple[str, ...] = CHAINS
    collect_only: bool = False
    last_week: date | None = None
    resolve: dict[str, str] = field(default_factory=dict)
    statuses: list[Status] = field(default_factory=list)
    job_ids: dict[Path, str] = field(default_factory=dict)

    def run(self, devices: Sequence[str], today: date) -> list[Status]:
        """Submit this week's jobs on ``devices``, then collect the jobs of every device folder.

        A device folder that is not in ``devices`` is only collected, so a device that leaves the
        campaign keeps its last jobs. A run that resolves a submission submits nothing, and so
        does a run while any chain of the campaign folder has a submission with no known
        outcome."""
        submitting = not self.collect_only and not self.resolve and not self._closed(today)
        locked: list[str] = []
        try:
            resolving = [key.split("/")[0] for key in self.resolve]
            for device in dict.fromkeys([*devices, *self._devices_with_jobs(), *resolving]):
                try:
                    _lock(self.root / device)
                except NoiseVaultError as exc:
                    self.statuses.append(Status(device, "-", "-", "error", _message(exc)))
                    continue
                locked.append(device)
            self._resolve(locked)
            unknown = self._unknown()
            for device, week, kind in unknown:
                self.statuses.append(Status(device, week, kind, UNRESOLVED))
            submitted: list[Path] = []
            for device in locked:
                if submitting and not unknown and device in devices:
                    submitted += self._submit(device, today)
            for device in locked:
                for job in self._pending(device):
                    if self.wait:
                        self._collect(device, job)
                    else:
                        now = job in submitted
                        self._record(device, job, "submitted", "now" if now else "earlier")
        finally:
            for device in locked:
                _unlock(self.root / device)
        return self.statuses

    def _closed(self, today: date) -> bool:
        if self.last_week is None or _monday(today) <= _monday(self.last_week):
            return False
        _section(f"no new jobs after the week of {_monday(self.last_week)}. Collect only")
        return True

    def _devices_with_jobs(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return [
            p.name
            for p in sorted(self.root.iterdir())
            if p.is_dir() and not p.name.startswith(".") and any(self._pending(p.name))
        ]

    def _unknown(self) -> list[tuple[str, str, str]]:
        """Each chain of the campaign folder with a submission with no known outcome, as
        (device, week, chain): a damaged or unconfirmed job file, a damaged counts file, a
        compressed counts file with no whole ``.counts.json``, or an unresolved usage file. A job
        id that ``resolve`` gives in this run makes its job file known.

        Each folder of a device and ISO week with more than one week folder is unknown too, as
        (device, week, ``DUPLICATE_WEEK``), until the owner moves its files into one folder."""
        if not self.root.is_dir():
            return []
        found = set()
        for device in self.root.iterdir():
            if not device.is_dir() or device.name.startswith("."):
                continue
            by_week: dict[tuple[int, int], list[Path]] = {}
            for folder in device.iterdir():
                if _is_week(folder):
                    key = date.fromisoformat(folder.name).isocalendar()[:2]
                    by_week.setdefault(key, []).append(folder)
            for folders in by_week.values():
                if len(folders) > 1:
                    found.update((device.name, f.name, DUPLICATE_WEEK) for f in folders)
        patterns = (
            "*/*/*.job.json",
            "*/*/*.usage.json",
            "*/*/*.counts.json",
            "*/*/*.counts.json.gz",
        )
        for pattern in patterns:
            for path in self.root.glob(pattern):
                if path.name.startswith("._") or not _is_week(path.parent):
                    continue
                kind = path.name.split(".")[0]
                if path.name.endswith(".job.json"):
                    unknown = not _known_job(path) and path not in self.job_ids
                elif path.name.endswith(".counts.json"):
                    unknown = not _valid_counts(path)
                elif path.name.endswith(".counts.json.gz"):
                    unknown = not _valid_counts(path.with_name(path.name.removesuffix(".gz")))
                else:
                    resolved = any(p in self.job_ids for p in _job_files(path.parent, kind))
                    unknown = _unresolved(path.parent, kind) and not resolved
                if unknown:
                    found.add((path.parent.parent.name, path.parent.name, kind))
        return sorted(found)

    def _resolve(self, locked: Sequence[str]) -> None:
        """Record the outcome of each submission that ``resolve`` names: the id of the job that
        IBM shows, or ``none`` when IBM shows no job. The owner reads it in the IBM account."""
        for key, job_id in self.resolve.items():
            device, week, kind = key.split("/")
            folder = self.root / device / week
            jobs = _job_files(folder, kind)
            unknown = [job for job in jobs if _recorded_id(job) is None]
            if device not in locked:
                problem = "another run holds the lock of the device"
            elif _counts(folder, kind).exists():
                problem = "the chain has counts already"
            elif not unknown and not _unresolved(folder, kind):
                problem = "the chain has no submission with no known outcome"
            elif job_id != NO_JOB:
                if not unknown:
                    problem = "the job file with the planned circuits is lost, so the campaign"
                    problem += " cannot collect the job"
                else:
                    self.job_ids[unknown[0]] = job_id
                    continue
            elif len(unknown) < len(jobs):
                problem = "a job file records a job id, so a job exists"
            else:
                for job in unknown:
                    job.unlink()
                _dispose(folder, kind, NO_JOB_IN_ACCOUNT)
                continue
            self.statuses.append(Status(device, week, kind, "error", f"cannot resolve: {problem}"))

    def _submit(self, device: str, today: date) -> list[Path]:
        folder = week_folder(self.root / device, today)
        missing = [kind for kind in self.kinds if not _valid_counts(_counts(folder, kind))]
        for kind in self.kinds:
            if kind not in missing:
                self.statuses.append(Status(device, folder.name, kind, "done"))
        todo = []
        for kind in missing:
            if _job_files(folder, kind):
                continue
            if _unresolved(folder, kind):
                self.statuses.append(Status(device, folder.name, kind, UNRESOLVED))
                continue
            todo.append(kind)
        if not todo:
            return []
        _section(f"{device}: plan the week of {folder.name}")
        try:
            pulled = self.account.pull(device, None)
            chains = _chains_for_week(folder, pulled, self._refusal(device, pulled))
        except NoiseVaultError as exc:
            for kind in todo:
                self.statuses.append(Status(device, folder.name, kind, "error", _message(exc)))
            return []

        def calibration(at: datetime | None) -> Profile:
            return pulled if at is None else self.account.pull(device, at)

        submitted = []
        for kind in todo:
            chain = chains[kind.split("-")[0]]
            _section(f"{device}: submit the {kind} chain {_loci(chain.qubits)}")
            try:
                runner.run(
                    device=device,
                    shots=self.shots,
                    output=_counts(folder, kind),
                    pending=_job(folder, kind),
                    calibration=calibration,
                    open_backend=lambda fractional: self.account.open_backend(device, fractional),
                    open_job=self.account.open_job,
                    confirm=None,
                    layout=chain.qubits,
                    approve=functools.partial(self._approve, folder, kind),
                    wait=False,
                    keep_profile=True,
                    planner=week_suite(folder.name) if kind.endswith((DEEP, TRIAL)) else plan,
                )
            except runner.NotSubmitted as exc:
                _dispose(folder, kind, NOT_SUBMITTED, exc.message)
                self.statuses.append(Status(device, folder.name, kind, "error", _message(exc)))
                continue
            except NoiseVaultError as exc:
                self.statuses.append(Status(device, folder.name, kind, "error", _message(exc)))
                continue
            submitted.append(_job(folder, kind))
        return submitted

    def _refusal(self, device: str, pulled: Profile) -> Callable[[tuple[int, ...]], str | None]:
        """Why the backend cannot run a chain, from the checks that ``run_on_ibm.py`` makes
        before it submits, or None. Nothing is submitted."""
        backends: dict[bool, Any] = {}
        failed: list[BaseException] = []

        def open_backend(fractional: bool) -> Any:
            if fractional not in backends:
                try:
                    backend = self.account.open_backend(device, fractional)
                    # IBM loads these over the network. A failure here is the account's too.
                    backend.target  # noqa: B018
                    backend.configuration()
                    backends[fractional] = backend
                except Exception as exc:
                    failed.append(exc)
                    raise
            return backends[fractional]

        def refusal(path: tuple[int, ...]) -> str | None:
            try:
                runner.prepare(lambda at: pulled, open_backend, self.shots, path)
            except NoiseVaultError as exc:
                if failed:  # the account failed, not the chain, so stop the search
                    raise NoiseVaultError(
                        f"could not open {device} through your IBM Quantum account"
                        f" ({runner._reason(failed[0])})",
                        hint="run the campaign again. The campaign did not submit a job",
                    ) from None
                return exc.message
            return None

        return refusal

    def _approve(self, folder: Path, kind: str, batch: runner.Batch) -> None:
        """Submit only a chain with no counts and no job, within the budget. Save the estimate,
        so that the budget of a later run counts the job until it has run."""
        if _counts(folder, kind).exists() or _job_files(folder, kind) or _unresolved(folder, kind):
            raise NoiseVaultError(
                f"the {kind} chain of the week of {folder.name} has counts, a job or a submission"
                " with no known outcome already, so the campaign did not submit another job"
            )
        if self._unknown():
            raise NoiseVaultError(
                "the campaign folder has a submission with no known outcome, so the campaign did"
                " not submit another job",
                hint="find the job in your IBM Quantum account. Then run the campaign with"
                " --collect-only and --resolve",
            )
        self.budget.approve(batch.usage_s, self._reserved_s())
        usage = {"usage_s": batch.usage_s}
        _write(_usage(folder, kind), (json.dumps(usage) + "\n").encode("utf-8"))

    def _reserved_s(self) -> float:
        """The estimates of the jobs in the campaign folder that have not run yet, once for each
        chain of each week. A job whose status IBM does not give counts as not run, and so does a
        submission with no known outcome."""
        chains = {
            (path.parent, path.name.split(".")[0])
            for pattern in ("*/*/*.job.json", "*/*/*.usage.json")
            for path in self.root.glob(pattern)
            if not path.name.startswith("._") and _is_week(path.parent)
        }
        total = 0.0
        for folder, kind in sorted(chains):
            if _counts(folder, kind).exists():
                continue
            jobs = _job_files(folder, kind)
            if jobs and all(self._finished(job) for job in jobs):
                continue
            if not jobs and not _unresolved(folder, kind):
                continue
            total += _usage_s(folder, kind)
        return total

    def _finished(self, job: Path) -> bool:
        try:
            job_id = runner._job_id_in(job.read_bytes().splitlines(keepends=True))
            if job_id is None:
                return False
            status = self.account.open_job(job_id).status()
        except Exception:
            return False
        return str(getattr(status, "name", status)).upper() in FINAL_STATES

    def _pending(self, device: str) -> Iterator[Path]:
        folder = self.root / device
        if not folder.is_dir():
            return
        for week in sorted(p for p in folder.iterdir() if _is_week(p)):
            for kind in (*CHAINS, *SUITE_CHAINS, *TRIAL_CHAINS):
                yield from _job_files(week, kind)

    def _collect(self, device: str, job: Path) -> None:
        kind = job.name.split(".")[0]
        _section(f"{device}: collect the {kind} chain of the week of {job.parent.name}")
        try:
            measured = runner.run(
                device=device,
                shots=self.shots,
                output=_counts(job.parent, kind),
                pending=job,
                calibration=lambda at: self.account.pull(device, at),
                open_backend=lambda fractional: self.account.open_backend(device, fractional),
                open_job=self.account.open_job,
                confirm=None,
                collect_only=True,
                job_id=self.job_ids.get(job),
                keep_profile=True,
            )
        except NoiseVaultError as exc:
            # run_on_ibm.run turns Ctrl-C during the wait into this error. Stop the campaign too.
            if exc.message.startswith("stopped before the script saved"):
                raise KeyboardInterrupt from None
            self._record(device, job, "error", _message(exc))
            return
        assert measured is not None
        self._record(device, job, "collected", f"job {measured.execution.job_ids[0]}")

    def _record(self, device: str, job: Path, state: str, detail: str) -> None:
        kind = job.name.split(".")[0]
        self.statuses.append(Status(device, job.parent.name, kind, state, detail))


def _lock(device_folder: Path) -> None:
    """Take the lock of one device, so that two campaign runs cannot submit the same chain.

    A lock that a stopped process on this computer left behind is taken over."""
    device_folder.mkdir(parents=True, exist_ok=True)
    path = device_folder / LOCK
    owner = f"{socket.gethostname()} {os.getpid()}\n".encode()
    for _ in range(2):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            if _stale(path):
                path.unlink(missing_ok=True)
                continue
            raise NoiseVaultError(
                f"{path} exists, so another campaign run may be at work on {device_folder.name}",
                hint=f"if no other run is at work, delete {path}",
            ) from None
        with os.fdopen(fd, "wb") as handle:
            handle.write(owner)
        return
    raise NoiseVaultError(f"could not take the lock {path}", hint="run the campaign again")


def _stale(path: Path) -> bool:
    try:
        host, pid = path.read_text(encoding="utf-8").split()
        if host != socket.gethostname():
            return False
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except (OSError, ValueError):
        return False
    return False


def _unlock(device_folder: Path) -> None:
    (device_folder / LOCK).unlink(missing_ok=True)


def week_suite(week: str) -> runner.Planner:
    """The deep circuit set of the campaign week that starts on the date ``week``.

    The set has test circuits from a random stream of this week only, so each week tests new
    random circuits. The circuits run in a random order, which the week and the chain fix. A
    slow change of the device during a job then has no fixed relation to the kind of a circuit.
    The counts file lists the circuits in the order of the run.
    """
    year, number, _ = date.fromisoformat(week).isocalendar()
    fresh = 100 * year + number

    def planner(profile: Profile, chain: Sequence[int] | None = None) -> tuple[PlannedCircuit, ...]:
        circuits = suite(profile, chain, fresh=fresh)
        qubits = max((c.qubits for c in circuits), key=len) if chain is None else chain
        order = np.random.default_rng([fresh, *qubits]).permutation(len(circuits))
        return tuple(circuits[i] for i in order)

    return planner


def week_folder(device_folder: Path, today: date) -> Path:
    """The folder of ``today``'s ISO week: an existing folder of that week, else ``today``."""
    week = today.isocalendar()[:2]
    if device_folder.is_dir():
        for found in sorted(p for p in device_folder.iterdir() if _is_week(p)):
            if date.fromisoformat(found.name).isocalendar()[:2] == week:
                return found
    return device_folder / today.isoformat()


def pick_chains(
    profile: Profile, refusal: Callable[[tuple[int, ...]], str | None] = lambda path: None
) -> dict[str, Chain]:
    """The best chain, as ``plan`` picks it, and the median chain of the same length.

    The candidates are the connected chains of that length, other than the best chain, on which
    ``plan`` gives the same circuits as on the best chain: the same names, widths and gates,
    with other delays. The median chain is the candidate at the median of the summed error that
    ``suggest_layout`` minimizes. ``refusal`` gives the reason why the backend cannot run a
    chain, or None. When the backend refuses the median candidate, the next candidate outward
    from the median is the median chain.
    """
    best, candidates = eligible_chains(profile)
    middle = (len(candidates) - 1) // 2
    reason = None
    for i in sorted(range(len(candidates)), key=lambda i: (abs(i - middle), i)):
        error, path = candidates[i]
        reason = refusal(path)
        if reason is None:
            return {"best": best, "median": Chain(path, error)}
    raise NoiseVaultError(
        f"the backend refuses all {len(candidates)} candidates for the median chain of"
        f" {profile.id} (the last because {reason})"
    )


def eligible_chains(profile: Profile) -> tuple[Chain, list[tuple[float, tuple[int, ...]]]]:
    """The best chain, and every other chain with the circuits of the best chain, with its summed
    error, lowest error first."""
    best = plan(profile)
    shape = _shape(best)
    qubits = max((c.qubits for c in best), key=len)
    candidates = []
    for error, found in _ranked_chains(profile, len(qubits)):
        if set(found) == set(qubits):
            continue
        for path in (found, found[::-1]):
            try:
                planned = plan(profile, path)
            except NoiseVaultError:  # plan refuses the chain, so it is not a candidate
                continue
            if _shape(planned) == shape:
                candidates.append((error, path))
                break
    if not candidates:
        raise NoiseVaultError(
            f"{profile.id} has no chain of {len(qubits)} qubits other than the best chain with"
            " the circuits of the best chain"
        )
    return Chain(qubits, _error(profile, qubits)), candidates


def _shape(planned: Sequence[PlannedCircuit]) -> list[tuple[Any, ...]]:
    return [
        (
            c.name,
            len(c.qubits),
            [(op.name, op.qubits, op.params) for op in c.ops if op.name != "delay"],
        )
        for c in planned
    ]


def _ranked_chains(profile: Profile, n: int) -> list[tuple[float, tuple[int, ...]]]:
    table = profile.table
    if table.all_to_all:
        raise NoiseVaultError(
            f"{profile.id} connects every pair of qubits, so the median chain is not defined"
        )
    # A qubit without a usable 1-qubit gate or without a readout error adds no error to the sum,
    # so a chain through it would rank too low. IBM disables every 1-qubit gate on some qubits
    # but keeps their readout and their 2-qubit gates calibrated.
    usable = []
    for q in range(table.num_qubits):
        if table.qubit(q).disabled or not layout.can_measure(table, q):
            continue
        cost = layout._qubit_cost(table, q, ())
        if cost.no_gate == 0 and cost.no_readout == 0:
            usable.append(q)
    neighbors = {
        q: [
            b
            for b in nbs
            if check._usable_pair(profile, min(q, b), max(q, b))
            and layout._edge_cost(table, min(q, b), max(q, b)) is not None
        ]
        for q, nbs in layout._neighbors(table, usable).items()
    }
    found: list[tuple[float, tuple[int, ...]]] = []

    def grow(path: tuple[int, ...]) -> None:
        if len(path) == n:
            if path[0] < path[-1] or n == 1:
                found.append((_error(profile, path), path))
            return
        for nb in neighbors[path[-1]]:
            if nb not in path:
                grow((*path, nb))

    for q in usable:
        grow((q,))
    return sorted(found)


def _error(profile: Profile, path: Sequence[int]) -> float:
    """The summed error of ``suggest_layout``: 1-qubit gate, readout and 2-qubit gate."""
    table = profile.table
    total = sum(layout._qubit_cost(table, q, ()).error for q in path)
    for a, b in zip(path, path[1:], strict=False):
        edge = layout._edge_cost(table, min(a, b), max(a, b))
        total += 0.0 if edge is None else edge.error
    return total


def _chains_for_week(
    folder: Path, pulled: Profile, refusal: Callable[[tuple[int, ...]], str | None]
) -> dict[str, Chain]:
    """The chains of the week. The first run of the week picks them, and reruns keep them."""
    saved = folder / CHAINS_FILE
    if saved.exists():
        data = json.loads(saved.read_text(encoding="utf-8"))
        return {k: Chain(tuple(data[k]["qubits"]), data[k]["error"]) for k in CHAINS}
    chains = pick_chains(pulled, refusal)
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "calibration": pulled.calibration_fingerprint,
        **{k: {"qubits": list(c.qubits), "error": c.error} for k, c in chains.items()},
    }
    _write_new(folder / CALIBRATION, file_bytes(pulled, folder / CALIBRATION))
    _write_new(saved, (json.dumps(record, indent=1) + "\n").encode("utf-8"))
    return chains


def _write_new(path: Path, data: bytes) -> None:
    if not path.exists():
        _write(path, data)


def _write(path: Path, data: bytes) -> None:
    """Write the whole file, then move it into place, so a stopped run leaves no half file."""
    part = path.with_name(f"{path.name}.part")
    part.write_bytes(data)
    os.replace(part, path)


def _counts(folder: Path, kind: str) -> Path:
    return folder / f"{kind}.counts.json"


def _job(folder: Path, kind: str) -> Path:
    return folder / f"{kind}.job.json"


def _job_files(folder: Path, kind: str) -> list[Path]:
    """The job file of a chain, and the copies ``run_on_ibm.py`` saves under another name when
    the job file changed while it submitted."""
    copies = sorted(p for p in folder.glob(f"{kind}.*.job.json") if not p.name.startswith("._"))
    return [p for p in (_job(folder, kind), *copies) if p.exists()]


def _usage(folder: Path, kind: str) -> Path:
    return folder / f"{kind}.usage.json"


def _usage_record(folder: Path, kind: str) -> dict[str, Any] | None:
    """The usage record of a chain, or None when the file is missing. A file that is not JSON, is
    not an object or has a key two times in one object gives an empty record, with no
    disposition: the JSON reader keeps only the last of two values, so the outcome of the job is
    unknown. The check before submission in the IBM campaign workflow reads usage files in the
    same way."""
    try:
        data = json.loads(_usage(folder, kind).read_bytes(), object_pairs_hook=_unique_keys)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class _Pairs(list[tuple[str, Any]]):
    """The key and value pairs of one JSON object, in file order, with each repeated key."""


def _usage_s(folder: Path, kind: str) -> float:
    """The estimate of QPU time in the usage file of a chain. When ``usage_s`` is two times in
    the file, the larger value, so a damaged record never makes a reservation smaller. A file
    with no finite estimate of zero or more gives ``UNKNOWN_USAGE_S``."""
    try:
        pairs = json.loads(_usage(folder, kind).read_bytes(), object_pairs_hook=_Pairs)
    except (OSError, ValueError):
        return UNKNOWN_USAGE_S
    found = [
        _seconds_of(value)
        for key, value in (pairs if isinstance(pairs, _Pairs) else ())
        if key == "usage_s"
    ]
    return max((s for s in found if s is not None), default=UNKNOWN_USAGE_S)


def _seconds_of(value: Any) -> float | None:
    """The seconds of a recorded estimate: a number, or the text of a number, that is finite and
    zero or more. Any other value gives None."""
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _valid_counts(path: Path) -> bool:
    """True for a whole counts file: a JSON object with the start of the job, with its time zone,
    and a list of circuits. Each circuit has a name, its qubits, a positive number of shots and
    counts whose sum is that number, with a bit string of the measured width as each key. A file
    that is missing, cut short or not JSON gives False. The check before submission in the IBM
    campaign workflow reads counts files in the same way."""
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or not isinstance(data.get("run_at"), str):
        return False
    try:
        start = datetime.fromisoformat(data["run_at"].replace("Z", "+00:00"))
    except ValueError:
        return False
    circuits = data.get("circuits")
    return (
        start.tzinfo is not None
        and isinstance(circuits, list)
        and bool(circuits)
        and all(_whole_circuit(c) for c in circuits)
    )


def _whole_circuit(circuit: Any) -> bool:
    """True for a circuit of a counts file with a name, its qubits, a positive whole number of
    shots and counts that sum to the shots. Each key of the counts is a bit string of 0 and 1
    with one bit for each measured qubit, as ``noisevault.counts`` requires: the length of
    ``measured`` when the circuit gives it, else the length of ``qubits``."""
    if not isinstance(circuit, dict):
        return False
    name, shots, counts = circuit.get("name"), circuit.get("shots"), circuit.get("counts")
    if not isinstance(name, str) or not name or type(shots) is not int or shots <= 0:
        return False
    width = _measured_width(circuit)
    if width is None or not isinstance(counts, dict) or not counts:
        return False
    for key, value in counts.items():
        if len(key) != width or set(key) - {"0", "1"} or type(value) is not int or value < 0:
            return False
    return sum(counts.values()) == shots


def _indices(value: Any) -> bool:
    """True for a list of one or more whole numbers of zero or more."""
    return isinstance(value, list) and bool(value) and all(type(q) is int and q >= 0 for q in value)


def _measured_width(circuit: dict[str, Any]) -> int | None:
    """The number of bits in a counts key of ``circuit``, or None when its qubits or its
    measured qubits are not a list of qubit indices."""
    qubits, measured = circuit.get("qubits"), circuit.get("measured")
    if not _indices(qubits):
        return None
    if measured is None:
        return len(qubits)
    if not _indices(measured) or max(measured) >= len(qubits):
        return None
    return len(measured)


def _planned_circuit(item: Any) -> bool:
    """True for a circuit of the plan of a job file, as ``run_on_ibm.py`` saves it: an object
    with a name and the qubits of the circuit."""
    return (
        isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and bool(item["name"])
        and _indices(item.get("qubits"))
    )


def _unresolved(folder: Path, kind: str) -> bool:
    """True for a submission with no known outcome: a damaged counts file, a compressed counts
    file with no whole ``.counts.json`` (the frozen code reads only ``.counts.json``), or a usage
    file with no counts, no confirmed job file and no terminal disposition."""
    counts = _counts(folder, kind)
    if _valid_counts(counts):
        return False
    if counts.exists() or counts.with_name(counts.name + ".gz").exists():
        return True
    if any(_known_job(p) for p in _job_files(folder, kind)):
        return False
    record = _usage_record(folder, kind)
    return record is not None and record.get("disposition") not in TERMINAL


def _dispose(folder: Path, kind: str, disposition: str, detail: str | None = None) -> None:
    """Record that no job exists for the usage file of a chain, so the chain can be submitted.
    ``disposition`` is one of ``TERMINAL``. ``detail`` tells why."""
    assert disposition in TERMINAL, disposition
    record = _usage_record(folder, kind)
    if record is None:
        return
    record["disposition"] = disposition
    if detail is not None:
        record["detail"] = detail
    _write(_usage(folder, kind), (json.dumps(record) + "\n").encode("utf-8"))


def _confirmed_id(job: Path) -> str | None:
    """The job id of a whole job file that IBM confirmed, or None.

    A job file is JSON lines: the plan, then the job id, or a mark that IBM did not confirm the
    job. A line that is not a JSON object, a key two times in one line, no plan, an empty plan, a
    plan item that is not a circuit with a name and qubits, an empty or padded job id, a mark of
    no confirmation and two lines with a job id all give None. The check before submission in
    the IBM campaign workflow reads job files in the same way."""
    try:
        lines = job.read_bytes().splitlines()
    except OSError:
        return None
    record: dict[str, Any] = {}
    ids = 0
    for line in lines:
        try:
            entry = json.loads(line, object_pairs_hook=_unique_keys)
        except ValueError:
            return None
        if not isinstance(entry, dict):
            return None
        ids += "job_id" in entry
        record.update(entry)
    if ids != 1:
        return None
    planned = record.get("planned")
    if not isinstance(planned, list) or not planned or not all(map(_planned_circuit, planned)):
        return None
    job_id = record.get("job_id")
    if "unconfirmed" in record or not isinstance(job_id, str) or not job_id.strip():
        return None
    return job_id if job_id == job_id.strip() else None


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The JSON object of ``pairs``. A key two times in one object raises ValueError: the JSON
    reader would keep only its last value."""
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} is two times in one object")
        found[key] = value
    return found


def _known_job(job: Path) -> bool:
    """True for a job file of a known chain whose name and content agree on a confirmed job:
    ``<chain>.job.json``, or the copy ``<chain>.<job id>.job.json``."""
    kind, _, copy = job.name.removesuffix(".job.json").partition(".")
    job_id = _confirmed_id(job)
    return (
        kind in (*CHAINS, *SUITE_CHAINS, *TRIAL_CHAINS)
        and job_id is not None
        and copy in ("", job_id)
    )


def _recorded_id(job: Path) -> str | None:
    try:
        return runner._job_id_in(job.read_bytes().splitlines(keepends=True))
    except OSError:
        return None


def _monday(day: date) -> date:
    return date.fromordinal(day.toordinal() - day.weekday())


def _is_week(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return date.fromisoformat(path.name).isoformat() == path.name
    except ValueError:
        return False


def _loci(qubits: Sequence[int]) -> str:
    return "-".join(map(str, qubits))


def _message(exc: NoiseVaultError) -> str:
    return f"{exc.message}. Hint: {exc.hint}" if exc.hint else exc.message


def _section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def table(statuses: Sequence[Status]) -> str:
    rows = [("device", "week", "chain", "state")] + [
        (s.device, s.week, s.chain, s.state) for s in statuses
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)) for row in rows]
    lines = [line.rstrip() for line in lines]
    for s in statuses:
        if s.state == "error":
            lines.append(f"error: {s.device} {s.week} {s.chain}: {s.detail}")
    return "\n".join(lines)


def ibm_account() -> Account:
    service = runner._service()

    def remaining_s() -> float | None:
        usage = service.usage()
        if usage.get("usage_limit_reached"):
            return 0.0
        left = usage.get("usage_remaining_seconds")
        return None if left is None else float(left)

    return Account(
        pull=lambda device, at: nv.pull(device, source="ibm-account", at=at),
        open_backend=lambda device, fractional: service.backend(
            device, use_fractional_gates=fractional
        ),
        open_job=service.job,
        remaining_s=remaining_s,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.resolve and not args.collect_only:
        parser.error(
            "--resolve needs --collect-only: a recovery run records the outcome and collects"
            " known jobs, and submits no new job"
        )
    try:
        import qiskit_ibm_runtime  # noqa: F401
    except ImportError:
        return runner._fail("ibm_campaign.py needs qiskit-ibm-runtime", install_hint("ibm"))
    try:
        account = ibm_account()
    except NoiseVaultError as exc:
        return runner._fail(exc.message, exc.hint)
    campaign = Campaign(
        root=args.root,
        account=account,
        budget=Budget(None if args.no_budget_check else account.remaining_s, args.reserve),
        shots=args.shots,
        wait=not args.no_wait,
        kinds=TRIAL_CHAINS if args.trial else SUITE_CHAINS if args.suite else CHAINS,
        collect_only=args.collect_only,
        last_week=args.last_week,
        resolve=dict(args.resolve),
    )
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        statuses = campaign.run(args.devices, datetime.now(UTC).date())
    except KeyboardInterrupt:
        print("stopped. Run the same command again to collect the submitted jobs", file=sys.stderr)
        return 130
    print()
    print(table(statuses))
    return 1 if any(s.state in ("error", UNRESOLVED) for s in statuses) else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ibm_campaign.py",
        description="Run this week's nv compare jobs on IBM devices and collect earlier jobs.",
    )
    parser.add_argument("devices", metavar="DEVICE", nargs="+", help="IBM devices, such as ibm_fez")
    parser.add_argument(
        "--root",
        metavar="FOLDER",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"the campaign folder (default {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--shots",
        metavar="N",
        type=runner._positive,
        default=runner.DEFAULT_SHOTS,
        help=f"shots per circuit (default {runner.DEFAULT_SHOTS})",
    )
    parser.add_argument(
        "--reserve",
        metavar="SECONDS",
        type=_seconds,
        default=DEFAULT_RESERVE_S,
        help=f"QPU seconds to keep free (default {DEFAULT_RESERVE_S:g})",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="submit and stop. A rerun collects the jobs",
    )
    parser.add_argument(
        "--no-budget-check",
        action="store_true",
        help="submit without reading the remaining QPU time",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="run the deep circuit set of noisevault.suite on the two chains. The files are"
        " best-deep.* and median-deep.*, beside the files of the nv compare circuits",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="run the deep circuit set one more time in this week, on the chains of the week."
        " The files are best-trial.* and median-trial.*. Use it to test a change of the"
        " circuits on a device before the weekly run",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="submit nothing. Collect the jobs of every device folder",
    )
    parser.add_argument(
        "--last-week",
        metavar="DATE",
        type=date.fromisoformat,
        help="submit nothing after the ISO week of DATE. Collection continues",
    )
    parser.add_argument(
        "--resolve",
        metavar="DEVICE/WEEK/CHAIN=JOB_ID",
        type=_resolution,
        action="append",
        default=[],
        help="record the outcome of a submission with no job id: the job id that your IBM Quantum"
        f" account shows, which the campaign then collects, or {NO_JOB} when the account shows"
        " no job. Give it with --collect-only",
    )
    return parser


def _resolution(text: str) -> tuple[str, str]:
    key, _, job_id = text.partition("=")
    parts = key.split("/")
    kinds = (*CHAINS, *SUITE_CHAINS, *TRIAL_CHAINS)
    named = len(parts) == 3 and re.fullmatch(r"[a-z][a-z0-9_]*", parts[0]) is not None
    if not (
        named
        and parts[1] == _iso(parts[1])
        and parts[2] in kinds
        and job_id.strip() == job_id != ""
    ):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not DEVICE/WEEK/CHAIN=JOB_ID, such as ibm_fez/2026-12-07/best-deep=none"
        )
    return key, job_id


def _iso(text: str) -> str | None:
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds of 0 or more")
    return value


if __name__ == "__main__":
    sys.exit(main())
