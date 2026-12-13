"""Replay the weekly IBM runs with the current full-input fit of ``nv compare``.

    python -m study.ibm_replay campaign --out replay --analysis results/analysis.json

The script reads each ``best-deep``, ``median-deep``, ``best-trial`` and ``median-trial`` counts
file below the campaign folder, as ``.counts.json`` or ``.counts.json.gz``, with the execution
profile beside it (``<name>.profile.json``). It reads each run one time by the SHA-256 of its
counts, so a copy of a file is one run. For each run, it does these steps:

1. It gives the cohort of the run: ``trial`` for a trial file, ``scheduled`` for a run in a
   slot of the calendar of ``study.summarize``, ``early`` for another run before 2026-11-16,
   else ``unknown``. The planned week is the week of the folder date. When the counts record a
   role (``execution.options.scheduled_role``) that differs, the run is contradictory and takes
   the more restrictive cohort. A run in the folder of another device is contradictory too.
2. It runs ``nv compare`` on the full counts and the execution profile one time. The fit uses
   only the ``train`` circuits and scores the held-out circuits. The script checks that no test
   circuit is in the fit.
3. It makes the row of ``scripts/build_realism_table.py`` with the cohort. A run with no
   execution profile has no fit. Its row gives the reasons from the counts alone.

With ``--analysis``, the script joins each run to every row of the frozen study analysis with
the same counts SHA-256, and gives the difference between the two fits. The frozen analysis does
not change. The join uses all those rows, so their order changes nothing. A frozen row that
gives another device, cohort or chain, or marks the run, makes the run ineligible, and so do two
frozen rows of one run that differ. Two runs with different counts for one device, planned week,
chain and kind of run are both ineligible. Two runs with different counts that record one IBM job
are both ineligible too: the campaign submits one job for each chain.

A hardware run needs one job ID in its counts, from the SamplerV2 client of qiskit-ibm-runtime.
The attempt of the run is ``ibm_campaign:<job ID>``. Simulated counts, another client, no job ID
or more than one job ID give no attempt, so the run is ineligible and completes no slot.

A run whose job started in another UTC week than its planned week is ``early`` or ``late``. It
is ineligible, and the slot ledger gives that state to the slot of its planned week. A run of a
slot with a conflict or with no hardware attempt is ``unmatched`` in the ledger. A marked run,
from its counts or from the frozen analysis, is ``marked`` in the ledger.

The summary keeps the historical coverage (early and trial runs) apart from the scheduled runs
that can qualify.

The script writes ``replay.json`` and ``replay.md``. They hold derived values only: no counts, no
calibration value, no job ID and no path.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import noisevault as nv
from noisevault.compare import Comparison, compare
from noisevault.counts import MeasuredCounts, load_counts
from noisevault.errors import NoiseVaultError
from noisevault.profile import iso_z
from noisevault.qualification import _is_ibm_sampler_v2, qualify_run
from noisevault.suite import role
from study.summarize import FIRST_WEEK, SLOT_STATES, expected_slots, slot_ledger

FORMAT = "1"
COUNTS_NAME = re.compile(r"^(best|median)-(deep|trial)\.counts\.json(?:\.gz)?$")
TABLE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_realism_table.py"
HELD_OUT = ("test_near", "test_far")
# The cohorts from the most restrictive to the least. Only scheduled and spare runs can qualify.
RESTRICTIVE = ("unknown", "trial", "early", "spare", "scheduled")
HISTORICAL = ("early", "trial")
# The fields of a table row that the replay keeps. Each is a derived value.
ROW_FIELDS = (
    "device",
    "vendor",
    "date",
    "run_at",
    "source",
    "scheduled_role",
    "calibration",
    "shots",
    "fit_on",
    "split_note",
    "gates",
    "readout",
    "tvd_profile",
    "tvd_fitted",
    "held_out",
    "p_value",
    "dispersion",
    "deviance",
    "dof",
    "impossible_shots",
    "unresolved_shots",
    "run_counts",
    "count_origin",
    "evidence_class",
    "route",
    "device_type",
    "calibration_binding",
    "completion",
    "split_valid",
    "interval_eligible",
    "ineligible_reasons",
)


def counts_files(root: Path) -> list[Path]:
    """Each deep or trial counts file below ``root``, in a fixed order. AppleDouble files and
    folders (``._*``) are not counts."""
    return sorted(
        path
        for path in root.rglob("*")
        if COUNTS_NAME.match(path.name)
        and not any(part.startswith("._") for part in path.relative_to(root).parts)
        and path.is_file()
    )


def replay(
    root: Path,
    analysis: Mapping[str, Any] | None = None,
    *,
    analysis_sha256: str | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """The replay of each run below ``root``, joined to ``analysis`` when given.
    ``analysis_sha256`` is the SHA-256 of the analysis file."""
    copies: dict[str, list[tuple[Path, MeasuredCounts]]] = {}
    unread = []
    paths = counts_files(root)
    for path in paths:
        try:
            counts = load_counts(path)
        except (NoiseVaultError, OSError, ValueError) as exc:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            unread.append({"error": type(exc).__name__, "file": f"sha256:{digest}"})
            continue
        copies.setdefault(counts.sha256, []).append((path, counts))
    frozen = _frozen_rows(analysis)
    runs = [_replay_run(found, frozen) for found in copies.values()]
    runs.sort(key=lambda r: (r["device"] or "", r["run_at"], r["chain"] or ""))
    _reject_duplicate_identities(runs)
    _reject_shared_jobs(runs, {sha: found[0][1] for sha, found in copies.items()})
    replayed = {r["counts_sha256"] for r in runs}
    ledger = _ledger(runs, as_of)
    return {
        "nv_ibm_replay": FORMAT,
        "noisevault": nv.__version__,
        "generated_at": iso_z(datetime.now(UTC).replace(microsecond=0)),
        "analysis": None if analysis is None else analysis_sha256 or "given",
        "files": len(paths),
        "copies_removed": len(paths) - len(unread) - len(runs),
        "unread": unread,
        "cohorts": {
            cohort: sum(1 for r in runs if r["cohort"] == cohort)
            for cohort in ("scheduled", "early", "trial", "unknown")
        },
        "interval_eligible": sum(1 for r in runs if r["row"]["interval_eligible"]),
        "coverage": _coverage(runs),
        "runs": runs,
        "slot_ledger": ledger,
        "frozen_only": sorted(set(frozen) - replayed) if analysis is not None else [],
    }


def _replay_run(
    found: Sequence[tuple[Path, MeasuredCounts]],
    frozen: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    counts = found[0][1]
    names = {_name(path) for path, _ in found}
    chains = {chain for chain, _ in names}
    kinds = {kind for _, kind in names}
    trial = "trial" in kinds
    planned = {_planned_week(path) for path, _ in found} - {None}
    folders = {_folder_device(path) for path, _ in found} - {None}
    profiles = {}
    for path, _ in found:
        beside = path.with_name(path.name.split(".")[0] + ".profile.json")
        if beside.is_file():
            loaded = nv.load(beside)
            profiles[loaded.calibration_fingerprint] = loaded
    conflicts = [
        name
        for name, conflict in (
            ("file_names", len(names) > 1),
            ("planned_week", len(planned) > 1),
            ("execution_profile", len(profiles) > 1),
        )
        if conflict
    ]
    chain = chains.pop() if len(chains) == 1 else None
    when = counts.run_at.astimezone(UTC)
    week = _monday(when.date())
    planned_week = planned.pop() if len(planned) == 1 else week
    profile = next(iter(profiles.values())) if len(profiles) == 1 else None
    device = counts.profile.id if profile is None else profile.device.name
    if folders - {device}:
        conflicts.append("folder_device")
    by_path = _cohort(trial, when, planned_week, device, chain)
    stated = counts.execution.options.get("scheduled_role")
    cohort = by_path
    if stated is not None:
        recorded = stated if stated in RESTRICTIVE else "unknown"
        cohort = min(by_path, recorded, key=RESTRICTIVE.index)
        if recorded != by_path:
            conflicts.append("stated_role")
    contradictory = bool(conflicts)
    job_id, unverified = _hardware_job(counts)
    run: dict[str, Any] = {
        "counts_sha256": counts.sha256,
        "copies": len(found),
        "device": device,
        "chain": chain,
        "kind": kinds.pop() if len(kinds) == 1 else None,
        "cohort": cohort,
        "path_cohort": by_path,
        "stated_role": stated if stated is None or isinstance(stated, str) else "invalid",
        "planned_week": planned_week.isoformat(),
        "week": week.isoformat(),
        "week_status": "on_time"
        if week == planned_week
        else "early"
        if week < planned_week
        else "late",
        "run_at": iso_z(counts.run_at),
        "contradictory": contradictory,
        "execution_profile": "contradictory"
        if len(profiles) > 1
        else "beside"
        if profile
        else "missing",
        "profile_binds_counts": None
        if profile is None
        else profile.calibration_fingerprint == counts.profile.fingerprint,
    }
    result, row, error = _fit(counts, profile, cohort, contradictory, job_id)
    test_in_fit = None if result is None else _test_circuits_in_fit(result)
    if test_in_fit:
        row["interval_eligible"] = False
        row["ineligible_reasons"] = [*row["ineligible_reasons"], "held_out_overlap"]
    run["fit_error"] = error
    run["test_circuits_in_fit"] = test_in_fit
    run["layout"] = {
        "chain": _readout_chain(counts),
        "executed_mapping": "unknown"
        if "missing_executed_mapping" in row["ineligible_reasons"]
        else "verified",
    }
    run["row"] = row
    run["frozen"] = _sensitivity(frozen.get(counts.sha256, ()), run)
    run["conflicts"] = []
    if conflicts:
        _disqualify(run, conflicts, ["contradictory_attempt"])
    if unverified:
        _disqualify(run, unverified, ["unreconciled_attempt"])
    if run["week_status"] != "on_time":
        _disqualify(run, [f"{run['week_status']}_execution"], ["contradictory_attempt"])
    _reconcile(run)
    run["marked"] = (
        counts.execution.options.get("marked") is True
        or row.get("calibration_binding") == "transition"
        or (run["frozen"] is not None and run["frozen"]["marked"] is True)
    )
    return run


def _hardware_job(counts: MeasuredCounts) -> tuple[str | None, list[str]]:
    """The IBM job ID of hardware counts, and the conflicts that leave the run with no hardware
    attempt. Hardware counts come from the SamplerV2 client of qiskit-ibm-runtime and record
    exactly one job ID with no spaces around it."""
    found = []
    if counts.source == "simulated" or not _is_ibm_sampler_v2(counts.execution.client):
        found.append("non_hardware_counts")
    ids = counts.execution.job_ids
    if len(ids) > 1:
        found.append("multiple_job_ids")
    elif not ids or not ids[0].strip() or ids[0] != ids[0].strip():
        found.append("missing_job_id")
    return (None if found else ids[0]), found


def _reconcile(run: dict[str, Any]) -> None:
    """Make a run ineligible when a frozen row of it gives another device, cohort, chain or
    start time, when its frozen rows differ, or when one of them marks the run. The reasons
    say which."""
    found = run["frozen"]
    if found is None:
        return
    conflicts = [
        name
        for name, conflict in (
            ("device", not found["device_agrees"]),
            ("cohort", not found["cohort_agrees"]),
            ("chain", not found["chain_agrees"]),
            ("time", not found["time_agrees"]),
            ("frozen_rows", not found["rows_agree"]),
            ("marked", found["marked"] is True),
        )
        if conflict
    ]
    if not conflicts:
        return
    reasons = []
    if set(conflicts) - {"marked"}:
        reasons.append("contradictory_attempt")
    if "marked" in conflicts:
        reasons.append("calibration_transition")
    _disqualify(run, conflicts, reasons)


def _reject_duplicate_identities(runs: Sequence[dict[str, Any]]) -> None:
    """Make ineligible each run whose device, planned week, chain and kind of run another run
    with other counts has too: no file can tell which of them is the run of the slot."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for run in runs:
        key = (run["device"], run["planned_week"], run["chain"], run["kind"])
        groups.setdefault(key, []).append(run)
    for group in groups.values():
        if len(group) > 1:
            for run in group:
                _disqualify(run, ["duplicate_identity"], ["contradictory_attempt"])


def _reject_shared_jobs(
    runs: Sequence[dict[str, Any]], counts: Mapping[str, MeasuredCounts]
) -> None:
    """Make ineligible each run that records an IBM job ID that another run with other counts
    records too. The campaign submits one job for each chain, so one job cannot fill two slots.
    ``counts`` gives the counts of each run by their SHA-256. The job IDs stay in this function:
    the output names no job."""
    by_job: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        jobs = {_job_key(job) for job in counts[run["counts_sha256"]].execution.job_ids}
        for job in jobs - {""}:
            by_job.setdefault(job, []).append(run)
    for group in by_job.values():
        if len(group) > 1:
            for run in group:
                _disqualify(run, ["duplicate_job_id"], ["contradictory_attempt"])


def _job_key(job_id: str) -> str:
    """The IBM job ID in one form for comparison: no spaces around it and no capital letters."""
    return job_id.strip().casefold()


def _disqualify(run: dict[str, Any], conflicts: Sequence[str], reasons: Sequence[str]) -> None:
    run["contradictory"] = True
    run["conflicts"] = [*run["conflicts"], *(c for c in conflicts if c not in run["conflicts"])]
    row = run["row"]
    row["interval_eligible"] = False
    row["ineligible_reasons"] = [
        *row["ineligible_reasons"],
        *(r for r in reasons if r not in row["ineligible_reasons"]),
    ]


def _coverage(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The historical coverage apart from the main qualification. Historical runs (early and
    trial) never qualify. The main runs are the scheduled and spare runs."""
    main = [r for r in runs if r["cohort"] in ("scheduled", "spare")]
    return {
        "historical": {
            cohort: sum(1 for r in runs if r["cohort"] == cohort) for cohort in HISTORICAL
        },
        "main": {
            "runs": len(main),
            "contradictory": sum(1 for r in main if r["contradictory"]),
            "interval_eligible": sum(1 for r in main if r["row"]["interval_eligible"]),
        },
        "unknown": sum(1 for r in runs if r["cohort"] == "unknown"),
    }


def _fit(
    counts: MeasuredCounts,
    profile: nv.Profile | None,
    cohort: str,
    contradictory: bool,
    job_id: str | None,
) -> tuple[Comparison | None, dict[str, Any], str | None]:
    """The fit and the public table row of one run. With no profile, or a fit that fails, the
    row has the qualification of the counts alone. ``job_id`` is the IBM job of hardware
    counts. With no job, the row has no attempt record."""
    error = "no execution profile beside the counts" if profile is None else None
    if profile is not None:
        try:
            result = compare(profile, counts)
        except NoiseVaultError as exc:
            error = type(exc).__name__
        else:
            attempt = None
            if job_id is not None:
                attempt = {
                    "attempt_id": counts.execution.options.get("attempt_id")
                    or f"ibm_campaign:{job_id}",
                    "status": "collected",
                    "counts_sha256": counts.sha256,
                    "device": counts.backend,
                    "profile_fingerprint": profile.calibration_fingerprint,
                    "scheduled_role": cohort,
                    "route": "ibm_open",
                }
            table = _table_script().row(
                counts,
                result,
                scheduled_role=cohort,
                attempt=attempt,
                contradictory=contradictory,
            )
            return result, {key: table[key] for key in ROW_FIELDS}, None
    qual = qualify_run(counts)
    reasons = list(qual.ineligible_reasons)
    for reason in (
        "missing_calibration_evidence" if profile is None else None,
        "unknown_cohort" if cohort == "unknown" else None,
        "contradictory_attempt" if contradictory else None,
    ):
        if reason and reason not in reasons:
            reasons.append(reason)
    row = dict.fromkeys(ROW_FIELDS)
    row.update(
        {
            "run_at": iso_z(counts.run_at),
            "date": f"{counts.run_at:%Y-%m-%d}",
            "source": counts.source,
            "scheduled_role": cohort,
            "shots": sum(c.shots for c in counts.circuits),
            "run_counts": counts.sha256,
            **{k: v for k, v in qual.to_dict().items() if k in ROW_FIELDS},
            "interval_eligible": False,
            "ineligible_reasons": reasons,
        }
    )
    return None, row, error


def _test_circuits_in_fit(result: Comparison) -> int:
    """The number of held-out circuits among the circuits of the fit. A suite fit has none."""
    if result.fit_on != "train":
        return 0
    return sum(1 for c in result.circuits if role(c.name) in HELD_OUT)


def _cohort(
    trial: bool, when: datetime, planned_week: date, device: str | None, chain: str | None
) -> str:
    """A run in a slot of the calendar is scheduled, even when its job started before the first
    week: it is then an early run of that slot."""
    if trial:
        return "trial"
    slots = {s.key for s in expected_slots()}
    if (planned_week, device, chain) in slots:
        return "scheduled"
    return "early" if when < FIRST_WEEK else "unknown"


def _sensitivity(
    frozen: Sequence[Mapping[str, Any]], run: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The frozen fit of the run, and the ln of the current factor over the frozen factor.

    The run can have more than one frozen row. Each check holds only when it holds for every
    row, and a value is given only when every row gives it, so the order of the rows changes
    nothing."""
    if not frozen:
        return None
    row = run["row"]

    def one(values: Sequence[Any]) -> Any:
        distinct = {json.dumps(v, sort_keys=True, default=str) for v in values}
        return values[0] if len(distinct) == 1 else None

    twos = [(f.get("fits") or {}).get("two_factor") or {} for f in frozen]
    cohorts = [_frozen_cohort(f) for f in frozen]
    marks = [f.get("marked") for f in frozen]
    found: dict[str, Any] = {
        "rows": len(frozen),
        "rows_agree": one(list(frozen)) is not None,
        "device": one([f.get("device") for f in frozen]),
        "chain": one([f.get("chain") for f in frozen]),
        "run_at": one([f.get("run_at") for f in frozen]),
        "trial": any(bool(f.get("trial")) for f in frozen),
        "marked": True if any(m is True for m in marks) else one(marks),
        "cohort": one(cohorts),
        "device_agrees": all(f.get("device") == run["device"] for f in frozen),
        "cohort_agrees": all(c == run["cohort"] for c in cohorts),
        "chain_agrees": all(f.get("chain") == run["chain"] for f in frozen),
        "time_agrees": all(_same_time(f.get("run_at"), run["run_at"]) for f in frozen),
        "p_value": one([t.get("p_value") for t in twos]),
    }
    for axis in ("gates", "readout"):
        old = one([(t.get(axis) or {}).get("factor") for t in twos])
        new = (row.get(axis) or {}).get("factor")
        found[axis] = old
        found[f"ln_{axis}_difference"] = (
            math.log(new / old) if old and new and old > 0 and new > 0 else None
        )
    return found


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else None


def _same_time(recorded: Any, expected: str) -> bool:
    left, right = _parse_time(recorded), _parse_time(expected)
    return left is not None and right is not None and left == right


def _frozen_cohort(row: Mapping[str, Any]) -> str:
    if row.get("trial"):
        return "trial"
    when = _parse_time(row.get("run_at"))
    if when is None:
        return "unknown"
    return "early" if when < FIRST_WEEK else "scheduled"


def _frozen_rows(analysis: Mapping[str, Any] | None) -> dict[str, list[Mapping[str, Any]]]:
    """Every row of the frozen analysis by the SHA-256 of its counts."""
    found: dict[str, list[Mapping[str, Any]]] = {}
    for row in (analysis or {}).get("rows", ()):
        found.setdefault(row["counts_sha256"], []).append(row)
    return found


def _ledger(runs: Sequence[Mapping[str, Any]], as_of: datetime | None) -> dict[str, Any]:
    """The slot ledger of the scheduled runs. A run whose job started in its planned week is in
    the slot of that week. A run that started in another week gives the slot of its planned week
    the state ``early`` or ``late``, as the receipt of the study workflow does, and gives no
    credit to the slot of the week in which it started.

    A slot with one run takes the first state of the run that applies, in the order of the
    receipt: ``unmatched`` for a conflict other than a mark or for no hardware attempt,
    ``marked``, ``unscorable``, else ``complete``."""
    scheduled = [r for r in runs if r["cohort"] == "scheduled"]
    on_time = {r["counts_sha256"]: r for r in scheduled if r["week_status"] == "on_time"}
    ledger = slot_ledger(
        [_ledger_row(r) for r in on_time.values()],
        as_of,
        can_score=lambda row: bool(row["scorable"]),
    )
    for slot in ledger["slots"]:
        if slot["state"] in ("complete", "marked", "unscorable") and len(slot["runs"]) == 1:
            slot["state"] = _run_state(on_time[slot["runs"][0]["counts_sha256"]])
    by_slot = {(s["week"], s["device"], s["chain"]): s for s in ledger["slots"]}
    for run in scheduled:
        slot = by_slot.get((run["planned_week"], run["device"], run["chain"]))
        if run["week_status"] == "on_time" or slot is None:
            continue
        entry = {
            "counts_sha256": run["counts_sha256"],
            "run_at": run["run_at"],
            "start_week": run["week"],
        }
        claimed = slot["state"] in ("early", "late") or slot["runs"]
        slot["state"] = "duplicate" if claimed else run["week_status"]
        slot["runs"] = [*slot["runs"], entry]
    ledger["states"] = {
        name: {
            state: sum(
                1 for s in ledger["slots"] if s["registered"] is registered and s["state"] == state
            )
            for state in (*SLOT_STATES, "early", "unmatched")
        }
        for name, registered in (("registered", True), ("follow_up", False))
    }
    return ledger


def _run_state(run: Mapping[str, Any]) -> str:
    """The state of the slot of one run that started in its planned week."""
    if set(run["conflicts"]) - {"marked"}:
        return "unmatched"
    if run["marked"]:
        return "marked"
    if run["row"]["held_out"] is None:
        return "unscorable"
    return "complete"


def _ledger_row(run: Mapping[str, Any]) -> dict[str, Any]:
    row = run["row"]
    return {
        "device": run["device"],
        "chain": run["chain"],
        "run_at": run["run_at"],
        "counts_sha256": run["counts_sha256"],
        "vendor": "ibm",
        "scorable": row["held_out"] is not None,
        "marked": run["marked"],
    }


def _name(path: Path) -> tuple[str, str]:
    """The chain kind and the kind of run of a counts file name, such as ("best", "deep")."""
    found = COUNTS_NAME.match(path.name)
    assert found is not None
    chain, kind = found.groups()
    return chain, kind


def _readout_chain(counts: MeasuredCounts) -> list[int] | None:
    for circuit in counts.circuits:
        if circuit.name in ("readout", "readout_1"):
            return list(circuit.qubits)
    return None


def _planned_week(path: Path) -> date | None:
    try:
        return _monday(date.fromisoformat(path.parent.name))
    except ValueError:
        return None


def _folder_device(path: Path) -> str | None:
    """The device folder of a counts file in ``<device>/<YYYY-MM-DD>/``, or None for a file in
    any other folder."""
    return path.parent.parent.name if _planned_week(path) is not None else None


def _monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _table_script() -> ModuleType:
    name = "build_realism_table"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TABLE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def markdown(data: Mapping[str, Any]) -> str:
    cohorts = data["cohorts"]
    coverage = data["coverage"]
    lines = [
        "# IBM replay with the current fit",
        "",
        f"Generated {data['generated_at']} with noisevault {data['noisevault']}.",
        f"{len(data['runs'])} runs from {data['files']} files ({data['copies_removed']} copies"
        f" removed, {len(data['unread'])} not read): {cohorts['scheduled']} scheduled,"
        f" {cohorts['early']} early, {cohorts['trial']} trial, {cohorts['unknown']} unknown."
        f" {data['interval_eligible']} runs are eligible for an interval.",
        "",
        f"Historical coverage, which never qualifies: {coverage['historical']['early']} early and"
        f" {coverage['historical']['trial']} trial runs. Main qualification:"
        f" {coverage['main']['interval_eligible']} of {coverage['main']['runs']} scheduled runs are"
        f" eligible, {coverage['main']['contradictory']} are contradictory.",
        "",
        "| Device | Chain | Cohort | Week | Profile | Gate factor | Readout factor |"
        " Held-out circuits | Eligible | Reasons |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in data["runs"]:
        row = run["row"]
        held = row["held_out"]
        lines.append(
            f"| {run['device'] or '-'} | {run['chain'] or '-'} | {run['cohort']} | {run['week']} |"
            f" {run['execution_profile']} | {_factor(row['gates'])} | {_factor(row['readout'])} |"
            f" {'-' if held is None else held['circuits']} |"
            f" {'yes' if row['interval_eligible'] else 'no'} |"
            f" {', '.join(row['ineligible_reasons']) or '-'} |"
        )
    joined = [r for r in data["runs"] if r["frozen"] is not None]
    if data["analysis"] is not None:
        lines += [
            "",
            "## Difference from the frozen fit",
            "",
            f"Frozen analysis {data['analysis']}. The value is the ln of the current factor"
            " over the frozen factor. The frozen analysis does not change.",
            "",
            "| Device | Chain | Week | Cohort agrees | ln gates | ln readout |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for run in joined:
            f = run["frozen"]
            lines.append(
                f"| {run['device']} | {run['chain']} | {run['week']} |"
                f" {'yes' if f['cohort_agrees'] else 'no'} |"
                f" {_signed(f['ln_gates_difference'])} | {_signed(f['ln_readout_difference'])} |"
            )
        if data["frozen_only"]:
            lines += ["", f"Frozen rows with no replayed run: {len(data['frozen_only'])}."]
    return "\n".join(lines) + "\n"


def _factor(found: Mapping[str, Any] | None) -> str:
    if not found or found.get("factor") is None:
        return "-"
    return f"{found['factor']:.3g}"


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{value:+.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="the campaign folder")
    parser.add_argument("--out", type=Path, default=Path("replay"), help="the output folder")
    parser.add_argument("--analysis", type=Path, help="analysis.json of the frozen study")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"error: {args.root} is not a folder", file=sys.stderr)
        return 2
    analysis, digest = None, None
    if args.analysis is not None:
        raw = args.analysis.read_bytes()
        analysis, digest = json.loads(raw), "sha256:" + hashlib.sha256(raw).hexdigest()
    data = replay(args.root, analysis, analysis_sha256=digest)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    (args.out / "replay.json").write_text(text, encoding="utf-8")
    (args.out / "replay.md").write_text(markdown(data), encoding="utf-8")
    print(f"wrote the replay of {len(data['runs'])} runs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
