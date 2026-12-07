"""Build the realism table from a folder of counts files and attempt records.

The table holds one row per scheduled run. Each row records the device, vendor,
technology, date, evidence class, split, fitted factors, TVD shift, held-out score,
and fit result. The script writes JSON and Markdown output:

    python scripts/build_realism_table.py COUNTS_FOLDER -o docs/realism/table
    python scripts/build_realism_table.py --demo          # rebuild docs/realism/demo.*
    python scripts/build_realism_table.py --demo --check  # exit 1 if the demo is out of date

``-o docs/realism/table`` writes ``docs/realism/table.json`` and ``docs/realism/table.md``.
The script loads ``<stem>.profile.json`` beside each counts file, or falls back to
the matching catalog calibration fingerprint.

The table stores no file name, job id, or raw task id. Each scored row uses the
original counts SHA-256 as its key, and failed attempts use structured reason codes.

The demo simulates counts from bundled profiles with known factors. Every demo row is
"simulated", and the status column gives the factors that the simulation used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noisevault as nv  # noqa: E402
from noisevault.compare import NOTE, Comparison, FactorResult, NoEstimate  # noqa: E402
from noisevault.counts import MeasuredCounts, load_counts, plan, simulate  # noqa: E402
from noisevault.errors import NoiseVaultError  # noqa: E402
from noisevault.profile import POOR_FIT_P_VALUE, ErrorFactor, Profile, iso_z  # noqa: E402
from noisevault.qualification import (  # noqa: E402
    Qualification,
    qualify_attempt,
    qualify_run,
)

ScheduledRole = Literal["scheduled", "spare", "early"]

TABLE_FORMAT = "1"
DEMO = ROOT / "docs" / "realism" / "demo"
DEMO_SHOTS = 4000
# (catalog ref, run time, gate factor, readout factor, seed) of each simulated demo run.
DEMO_RUNS = (
    ("ibm_kingston@2026-04-15", datetime(2026, 4, 16, 9, 30, tzinfo=UTC), 1.6, 1.2, 1),
    ("ibm_kingston@2026-04-15", datetime(2026, 4, 23, 9, 30, tzinfo=UTC), 2.2, 1.3, 2),
    ("quantinuum_h1-1@2025-05-02", datetime(2025, 5, 3, 14, 0, tzinfo=UTC), 1.3, 1.0, 3),
    ("google_weber@2021-11-03", datetime(2021, 11, 4, 8, 0, tzinfo=UTC), 1.1, 1.5, 4),
)
COLUMNS = (
    "Device",
    "Vendor",
    "Technology",
    "Date",
    "Evidence",
    "Split",
    "Gate factor (95% interval)",
    "Readout factor (95% interval)",
    "Profile TVD -> fitted TVD",
    "Held-out score",
    "Fit",
    "Status",
)
_SAFE_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{12,64}$")


def counts_files(folder: Path) -> list[Path]:
    """The counts files in ``folder``, by name. AppleDouble files (``._*``) are not counts."""
    found = [*folder.glob("*.counts.json"), *folder.glob("*.counts.json.gz")]
    return sorted(p for p in found if not p.name.startswith("._"))


def attempt_files(folder: Path) -> list[Path]:
    """The attempt record files in ``folder``, by name. Skips AppleDouble files."""
    return sorted(p for p in folder.glob("*.attempt.json") if not p.name.startswith("._"))


def profile_for(path: Path, counts: MeasuredCounts) -> Profile:
    """The profile file beside the counts, or the catalog profile with their calibration."""
    stem = path.name.removesuffix(".gz").removesuffix(".json").removesuffix(".counts")
    beside = path.with_name(stem + ".profile.json")
    if beside.exists():
        return nv.load(str(beside))
    want = counts.profile
    for info in nv.profiles():
        if info.id != want.id:
            continue
        found = info.load()
        if found.calibration_fingerprint == want.fingerprint:
            return found.uncorrected()
    raise NoiseVaultError(
        f"{path}: no profile {want.id} nv:{want.fingerprint[:12]}",
        hint=f"put the profile file beside the counts as {beside.name}, or pull the calibration",
    )


def row(
    counts: MeasuredCounts,
    result: Comparison,
    *,
    qualification: Qualification | None = None,
    scheduled_role: ScheduledRole = "scheduled",
    replaces_date: str | None = None,
) -> dict[str, Any]:
    """Build one JSON table row keyed by original counts SHA-256 (``run_counts``).

    Hardware Class C rows strip confidence intervals and set ``p_value`` to None with no
    override.
    """
    profile = result.profile
    device = profile.device
    factors_identified = isinstance(result.gates, ErrorFactor) and isinstance(
        result.readout, ErrorFactor
    )
    if qualification is not None:
        qual = qualification
    elif result.qualification is not None:
        qual = result.qualification
    else:
        qual = qualify_run(counts, factors_identified=factors_identified)

    suppress = qual.suppress_inference
    interval_eligible = False if scheduled_role == "early" else qual.interval_eligible
    ineligible = list(qual.ineligible_reasons)
    if suppress:
        interval_eligible = False

    gates = _factor(result.gates, strip_interval=suppress)
    readout = _factor(result.readout, strip_interval=suppress)
    p_value = None if suppress else _rounded(result.p_value)

    simulated_with = None
    options = counts.execution.options
    if counts.source == "simulated" and "unmodeled_error" in options:
        # noisevault.counts.simulate records the factors it used, or null for none.
        block = options["unmodeled_error"] or {}
        simulated_with = {
            axis: (block.get(axis) or {}).get("factor", 1.0) for axis in ("gates", "readout")
        }

    fit_shots = sum(c.shots for c in result.circuits)
    tvd_profile = (
        _rounded(sum(c.shots * c.tvd_profile for c in result.circuits) / fit_shots)
        if fit_shots
        else None
    )
    tvd_fitted = (
        _rounded(sum(c.shots * c.tvd_fitted for c in result.circuits) / fit_shots)
        if fit_shots
        else None
    )
    held_out = None
    if result.held_out is not None:
        h = result.held_out
        held_out = {
            "circuits": len(h.circuits),
            "mean_tvd_profile": _rounded(h.mean_tvd_profile),
            "mean_tvd_fitted": _rounded(h.mean_tvd_fitted),
            "mean_brier_profile": _rounded(h.mean_brier_profile),
            "mean_brier_fitted": _rounded(h.mean_brier_fitted),
            "mean_log_loss_profile": _rounded(h.mean_log_loss_profile),
            "mean_log_loss_fitted": _rounded(h.mean_log_loss_fitted),
        }

    return {
        "device": profile.id,
        "vendor": device.vendor,
        "technology": device.technology,
        "date": f"{counts.run_at:%Y-%m-%d}",
        "run_at": iso_z(counts.run_at),
        "source": counts.source,
        "simulated_with": simulated_with,
        "scheduled_role": scheduled_role,
        "replaces_date": replaces_date,
        "calibration": {
            "id": profile.id,
            "fingerprint": profile.calibration_fingerprint,
            "calibrated_at": None if device.calibrated_at is None else iso_z(device.calibrated_at),
        },
        "qubits": list(counts.qubits),
        "shots": sum(c.shots for c in counts.circuits),
        "fit_on": result.fit_on,
        "split_note": result.split_note,
        "gates": gates,
        "readout": readout,
        "tvd_profile": tvd_profile,
        "tvd_fitted": tvd_fitted,
        "held_out": held_out,
        "p_value": p_value,
        "dispersion": _rounded(result.dispersion),
        "deviance": _rounded(result.deviance),
        "dof": result.dof,
        "impossible_shots": result.impossible_shots,
        "unresolved_shots": result.unresolved_shots,
        "counts": counts.sha256,
        "run_counts": counts.sha256,
        "count_origin": qual.count_origin,
        "evidence_class": qual.evidence_class,
        "route": qual.route,
        "device_type": qual.device_type,
        "calibration_binding": qual.calibration_binding,
        "completion": qual.completion,
        "split_valid": qual.split_valid,
        "interval_eligible": interval_eligible,
        "ineligible_reasons": ineligible,
    }


def attempt_row(attempt: Mapping[str, Any]) -> dict[str, Any]:
    """Build a descriptive row for a scheduled date that produced no counts file.

    Stores structured ``ineligible_reasons`` only. Never stores raw task IDs or file paths.
    """
    qual = qualify_attempt(attempt)
    raw_date = attempt.get("date")
    run_at = attempt.get("run_at") or attempt.get("planned_at")
    if isinstance(raw_date, str) and len(raw_date) >= 10:
        day = raw_date[:10]
    elif isinstance(run_at, str) and len(run_at) >= 10:
        day = run_at[:10]
    else:
        day = "unknown"
    role_raw = attempt.get("scheduled_role")
    scheduled_role: ScheduledRole = (
        role_raw if role_raw in ("scheduled", "spare", "early") else "scheduled"
    )
    replaces = attempt.get("replaces_date")
    replaces_date = replaces if isinstance(replaces, str) and len(replaces) >= 10 else None
    source = "simulated" if qual.device_type == "simulator" else "hardware"
    return {
        "device": str(attempt.get("device") or "unknown"),
        "vendor": attempt.get("vendor"),
        "technology": str(attempt.get("technology") or "other"),
        "date": day,
        "run_at": run_at if isinstance(run_at, str) else None,
        "source": source,
        "simulated_with": None,
        "scheduled_role": scheduled_role,
        "replaces_date": replaces_date,
        "calibration": None,
        "qubits": [],
        "shots": 0,
        "fit_on": None,
        "split_note": None,
        "gates": None,
        "readout": None,
        "tvd_profile": None,
        "tvd_fitted": None,
        "held_out": None,
        "p_value": None,
        "dispersion": None,
        "deviance": None,
        "dof": None,
        "impossible_shots": 0,
        "unresolved_shots": 0,
        "counts": None,
        "run_counts": None,
        "attempt_id": _safe_attempt_id(attempt),
        **qual.to_dict(),
    }


def summary_counts(
    rows: Sequence[Mapping[str, Any]],
    early_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compute deduplicated Count 1, Count 2, and per-device tallies."""
    main_dedup = _dedupe_rows(rows)
    early_dedup = _dedupe_rows(early_rows)
    all_rows = _dedupe_rows([*main_dedup, *early_dedup])

    count_1_vendors = sorted(
        {str(r["vendor"]) for r in all_rows if _is_hardware_scored(r) and r.get("vendor")}
    )
    qualified_main = [r for r in main_dedup if _is_qualified(r)]
    count_2_vendors = sorted({str(r["vendor"]) for r in qualified_main if r.get("vendor")})
    count_2_devices = sorted({str(r["device"]) for r in qualified_main if r.get("device")})
    count_2_technologies = sorted(
        {str(r["technology"]) for r in qualified_main if r.get("technology")}
    )

    by_device: dict[str, list[Mapping[str, Any]]] = {}
    for r in all_rows:
        by_device.setdefault(str(r.get("device") or "unknown"), []).append(r)

    per_device: dict[str, dict[str, int]] = {}
    for device in sorted(by_device):
        group = by_device[device]
        per_device[device] = {
            "attempted": len(group),
            "acquired": sum(1 for r in group if _is_acquired(r)),
            "qualified": sum(1 for r in group if _is_qualified(r)),
            "spare": sum(1 for r in group if r.get("scheduled_role") == "spare"),
            "distinct_dates": len(
                {r["date"] for r in group if r.get("date") and r["date"] != "unknown"}
            ),
            "distinct_runs": len(group),
        }

    return {
        "count_1_vendors": len(count_1_vendors),
        "count_1_vendor_names": count_1_vendors,
        "count_2_vendors": len(count_2_vendors),
        "count_2_vendor_names": count_2_vendors,
        "count_2_devices": len(count_2_devices),
        "count_2_technologies": len(count_2_technologies),
        "distinct_dates": len(
            {r["date"] for r in all_rows if r.get("date") and r["date"] != "unknown"}
        ),
        "distinct_runs": len(all_rows),
        "distinct_devices": len(by_device),
        "distinct_vendors": len({str(r["vendor"]) for r in all_rows if r.get("vendor")}),
        "per_device": per_device,
    }


def build(
    folder: Path,
    *,
    attempts: Sequence[Mapping[str, Any]] | None = None,
    early_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Fit ``nv compare`` on counts files and merge attempt records in ``folder``."""
    paths = counts_files(folder) if folder.is_dir() else []
    disk_attempts = (
        [json.loads(p.read_text(encoding="utf-8")) for p in attempt_files(folder)]
        if folder.is_dir()
        else []
    )
    all_attempts = [*disk_attempts, *(attempts or ())]
    if not paths and not all_attempts:
        raise NoiseVaultError(
            f"no counts files in {folder}", hint="give a folder with .counts.json files"
        )

    attempt_by_counts: dict[str, Mapping[str, Any]] = {}
    unmatched_attempts: list[Mapping[str, Any]] = []
    for item in all_attempts:
        linked = item.get("run_counts") or item.get("counts_sha256") or item.get("counts")
        if isinstance(linked, str) and _SAFE_DIGEST.fullmatch(linked):
            key = linked if linked.startswith("sha256:") else f"sha256:{linked}"
            attempt_by_counts[key] = item
        else:
            unmatched_attempts.append(item)

    by_key: dict[str, dict[str, Any]] = {}
    for path in paths:
        counts = load_counts(path)
        result = profile_for(path, counts).compare(counts)
        linked = attempt_by_counts.pop(counts.sha256, None)
        role_val: ScheduledRole = "scheduled"
        replaces_date = None
        if linked is not None:
            raw_role = linked.get("scheduled_role")
            if raw_role in ("scheduled", "spare", "early"):
                role_val = raw_role
            raw_replaces = linked.get("replaces_date")
            if isinstance(raw_replaces, str) and len(raw_replaces) >= 10:
                replaces_date = raw_replaces
        built = row(counts, result, scheduled_role=role_val, replaces_date=replaces_date)
        by_key[built["run_counts"]] = built

    rows = list(by_key.values())
    for item in [*attempt_by_counts.values(), *unmatched_attempts]:
        rows.append(attempt_row(item))

    rows.sort(key=_sort_key)
    early_list = sorted((dict(r) for r in early_rows), key=_sort_key)
    table: dict[str, Any] = {
        "realism_table": TABLE_FORMAT,
        "note": " ".join(NOTE),
        "summary": summary_counts(rows, early_list),
        "rows": rows,
    }
    if early_list:
        table["early_rows"] = early_list
    return table


def markdown(table: Mapping[str, Any], title: str) -> str:
    """Render ``table`` as public Markdown with Count 1/Count 2 headers and framing columns."""
    rows = list(table.get("rows", ()))
    early_rows = list(table.get("early_rows", ()))
    counts_summary = table.get("summary") or summary_counts(rows, early_rows)
    all_rows = [*rows, *early_rows]
    only_simulated = bool(all_rows) and all(r.get("source") == "simulated" for r in all_rows)

    lines = [
        f"# {title}",
        "",
        "Each row scores a profile on counts from one run with `nv compare`.",
        "A factor multiplies the error rates of the profile, so x2 means about twice the errors.",
        "A factor of 1 means that the calibration explains the counts.",
        "TVD (total variation distance) measures how far two probability distributions are apart.",
        "The gate factor, readout factor, and fit column come from the training split.",
        "The held-out column scores unseen test circuits on the fixed fitted forecast.",
        f"A p-value below {POOR_FIT_P_VALUE} means two factors do not explain every circuit.",
        "High shot counts give the fit test high statistical power, so small mismatches produce"
        " small p-values.",
        "",
    ]

    if only_simulated:
        lines += [
            "Every row is simulated.",
            "The counts come from a profile with known factors, not from a device.",
            "The status column gives the factors that the simulation used.",
            "",
        ]
    else:
        lines += _summary_block(counts_summary)

    if rows:
        lines += _markdown_table(rows)
    elif early_rows:
        lines.append("No weekly split-recorded runs qualify for the main table yet.")

    if early_rows:
        lines += [
            "",
            "## Early runs (suite v1, no held-out split)",
            "",
            "These early hardware runs used suite v1 or had no recorded held-out split.",
            "They are descriptive rows only and stay outside Count 2.",
            "",
            *_markdown_table(early_rows),
        ]

    lines += ["", "The JSON file beside this page holds each value with six significant digits."]
    return "\n".join(lines) + "\n"


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _summary_block(summary: Mapping[str, Any]) -> list[str]:
    c1 = summary["count_1_vendors"]
    c2_v = summary["count_2_vendors"]
    c2_d = summary["count_2_devices"]
    c2_t = summary["count_2_technologies"]
    lines = [
        f"- **Count 1 (hardware-scored vendors)** is {_plural(c1, 'vendor', 'vendors')}.",
        (
            f"- **Count 2 (interval-qualified)** covers {_plural(c2_v, 'vendor', 'vendors')},"
            f" {_plural(c2_d, 'device', 'devices')},"
            f" and {_plural(c2_t, 'technology', 'technologies')}."
        ),
        (
            "- **Deduplicated totals** cover"
            f" {_plural(summary['distinct_dates'], 'date', 'dates')},"
            f" {_plural(summary['distinct_runs'], 'run', 'runs')},"
            f" {_plural(summary['distinct_devices'], 'device', 'devices')},"
            f" and {_plural(summary['distinct_vendors'], 'vendor', 'vendors')}."
        ),
        "",
    ]
    per_device = summary.get("per_device") or {}
    if per_device:
        lines += [
            "| Device | Attempted | Acquired | Qualified | Spare | Dates | Runs |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for device, stats in sorted(per_device.items()):
            lines.append(
                f"| `{device}` | {stats['attempted']} | {stats['acquired']} |"
                f" {stats['qualified']} | {stats['spare']} | {stats['distinct_dates']} |"
                f" {stats['distinct_runs']} |"
            )
        lines.append("")
    return lines


def _markdown_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for r in rows:
        cells = (
            f"`{r['device']}`",
            r.get("vendor") or "unknown",
            str(r.get("technology") or "other").replace("_", " "),
            _date_cell(r),
            _evidence_cell(r),
            _split_cell(r),
            _factor_cell(r, "gates"),
            _factor_cell(r, "readout"),
            _tvd_cell(r),
            _held_out_cell(r),
            _fit_cell(r),
            _status_cell(r),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def demo(folder: Path) -> None:
    """Simulated counts files for the demo, written to ``folder``."""
    for i, (ref, run_at, gate, readout, seed) in enumerate(DEMO_RUNS):
        profile = nv.load(ref)
        truth = profile.model_copy(
            update={"unmodeled_error": {"gates": {"factor": gate}, "readout": {"factor": readout}}}
        )
        counts = simulate(truth, plan(profile), shots=DEMO_SHOTS, seed=seed, run_at=run_at)
        counts.save(folder / f"{i + 1:02d}-{profile.id}-{run_at:%Y%m%d}.counts.json")


def write(table: dict[str, Any], output: Path, title: str) -> dict[Path, bytes]:
    return {
        output.with_suffix(".json"): (json.dumps(table, indent=1) + "\n").encode("utf-8"),
        output.with_suffix(".md"): markdown(table, title).encode("utf-8"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.demo == (args.folder is not None):
        print("error: give a counts folder or --demo", file=sys.stderr)
        return 2
    if args.check and not args.demo:
        print("error: --check works only with --demo", file=sys.stderr)
        return 2
    try:
        if args.demo:
            with tempfile.TemporaryDirectory() as tmp:
                demo(Path(tmp))
                table = build(Path(tmp))
            files = write(table, args.output or DEMO, "Realism table demo")
        else:
            table = build(args.folder)
            output = args.output or args.folder / "realism"
            files = write(table, output, "Realism table")
    except NoiseVaultError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"hint: {exc.hint}", file=sys.stderr)
        return 1
    if args.check:
        stale = [p for p, data in files.items() if not p.exists() or p.read_bytes() != data]
        for path in stale:
            print(f"out of date: {path}", file=sys.stderr)
        if stale:
            print("hint: run python scripts/build_realism_table.py --demo", file=sys.stderr)
        return 1 if stale else 0
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"wrote {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_realism_table.py",
        description="Fit nv compare on each counts file and write the realism table.",
    )
    parser.add_argument("folder", metavar="FOLDER", nargs="?", type=Path, help="counts files")
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        type=Path,
        help="write PATH.json and PATH.md (default FOLDER/realism, or docs/realism/demo)",
    )
    parser.add_argument("--demo", action="store_true", help="build the table of simulated runs")
    parser.add_argument("--check", action="store_true", help="exit 1 if the demo is out of date")
    return parser


def _factor(result: FactorResult, *, strip_interval: bool = False) -> dict[str, Any]:
    if isinstance(result, NoEstimate):
        return {"not_identified": result.reason}
    if strip_interval:
        return {"factor": _rounded(result.factor), "low": None, "high": None, "bound": None}
    return {
        "factor": _rounded(result.factor),
        "low": _rounded(result.low),
        "high": _rounded(result.high),
        "bound": result.bound,
    }


def _rounded(value: float | None) -> float | None:
    """Six significant digits, so a difference in the last bits of a fit does not show."""
    return None if value is None else float(f"{value:.6g}")


def _row_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    digest = r.get("run_counts") or r.get("counts") or r.get("attempt_id")
    if digest:
        return ("id", digest)
    return ("meta", r.get("device"), r.get("date"), r.get("run_at"))


def _dedupe_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    seen: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for r in rows:
        seen[_row_key(r)] = r
    return list(seen.values())


def _sort_key(r: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(r.get("device") or ""),
        str(r.get("date") or ""),
        str(r.get("run_at") or ""),
        str(r.get("run_counts") or r.get("counts") or r.get("attempt_id") or ""),
    )


def _safe_attempt_id(attempt: Mapping[str, Any]) -> str:
    candidate = attempt.get("attempt_id") or attempt.get("manifest_sha256")
    if isinstance(candidate, str) and _SAFE_DIGEST.fullmatch(candidate):
        return candidate if candidate.startswith("sha256:") else f"sha256:{candidate}"
    raw = json.dumps(
        {
            "device": attempt.get("device"),
            "date": attempt.get("date"),
            "planned_at": attempt.get("planned_at") or attempt.get("run_at"),
            "route": attempt.get("route"),
        },
        sort_keys=True,
    )
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _device_type(r: Mapping[str, Any]) -> str:
    explicit = r.get("device_type")
    if explicit in ("qpu", "simulator"):
        return str(explicit)
    return "simulator" if r.get("source") == "simulated" else "qpu"


def _is_acquired(r: Mapping[str, Any]) -> bool:
    return (r.get("run_counts") is not None or r.get("counts") is not None) and r.get(
        "completion"
    ) != "failed"


def _is_hardware_scored(r: Mapping[str, Any]) -> bool:
    return _device_type(r) == "qpu" and r.get("source") != "simulated" and _is_acquired(r)


def _is_qualified(r: Mapping[str, Any]) -> bool:
    return (
        _is_hardware_scored(r)
        and r.get("interval_eligible") is True
        and r.get("scheduled_role") != "early"
    )


def _is_class_c_hardware(r: Mapping[str, Any]) -> bool:
    return _device_type(r) == "qpu" and r.get("evidence_class") == "C"


def _date_cell(r: Mapping[str, Any]) -> str:
    date_text = str(r.get("date") or "-")
    if r.get("scheduled_role") == "spare":
        replaces = r.get("replaces_date")
        return f"{date_text} (spare for {replaces})" if replaces else f"{date_text} (spare)"
    return date_text


def _evidence_cell(r: Mapping[str, Any]) -> str:
    if _device_type(r) == "simulator":
        return "simulated"
    ev = r.get("evidence_class")
    if ev == "A":
        return "class A (per-shot)"
    if ev == "B":
        return "class B (recovered from provider frequencies)"
    if ev == "C":
        return "class C (descriptive)"
    return "unknown"


def _split_cell(r: Mapping[str, Any]) -> str:
    if not _is_acquired(r):
        return "-"
    if r.get("held_out"):
        return "train / held-out"
    if r.get("fit_on") == "train":
        return "train only"
    return "no held-out split"


def _factor_cell(r: Mapping[str, Any], axis: str) -> str:
    factor = r.get(axis)
    if factor is None:
        return "-"
    if "not_identified" in factor:
        return "not identified"
    if _is_class_c_hardware(r):
        stripped = {"factor": factor["factor"], "low": None, "high": None, "bound": None}
        return ErrorFactor.model_validate(stripped).describe()
    shown = ErrorFactor.model_validate(factor).describe()
    return shown.replace(" (95% interval, ", " (").replace(" (95% interval ", " (")


def _tvd_cell(r: Mapping[str, Any]) -> str:
    prof, fitted = r.get("tvd_profile"), r.get("tvd_fitted")
    if prof is None or fitted is None:
        return "-"
    return f"{prof:.4f} -> {fitted:.4f}"


def _held_out_cell(r: Mapping[str, Any]) -> str:
    if not _is_acquired(r):
        return "-"
    held = r.get("held_out")
    if not held:
        return "not recorded" if r.get("fit_on") == "train" else "no held-out split"
    return f"TVD {held['mean_tvd_profile']:.4f} -> {held['mean_tvd_fitted']:.4f}"


def _fit_cell(r: Mapping[str, Any]) -> str:
    if not _is_acquired(r):
        return "-"
    if _is_class_c_hardware(r):
        return "descriptive only (class C)"
    p_value = r.get("p_value")
    if p_value is None:
        return "no test"
    if p_value == 0 and r.get("impossible_shots"):
        return "ruled out (p = 0)"
    if p_value >= POOR_FIT_P_VALUE:
        return f"within shot noise (p = {p_value:.2g})"
    return f"two factors do not explain every circuit (p = {p_value:.2g})"


def _status_cell(r: Mapping[str, Any]) -> str:
    if r.get("source") == "simulated":
        return _source(r)
    if r.get("scheduled_role") == "early":
        return "descriptive (early run)"
    if _is_qualified(r):
        return "qualified (spare)" if r.get("scheduled_role") == "spare" else "qualified"
    reasons = r.get("ineligible_reasons") or ()
    code_list = ", ".join(str(code) for code in reasons)
    if not _is_acquired(r):
        return f"failed ({code_list})" if code_list else "failed"
    return f"descriptive ({code_list})" if code_list else "descriptive"


def _source(r: Mapping[str, Any]) -> str:
    used = r.get("simulated_with")
    if r.get("source") != "simulated":
        return str(r.get("source") or "unknown")
    if used is None:
        return "simulated, factors unknown"
    return f"simulated, x{used['gates']:g} gates, x{used['readout']:g} readout"


if __name__ == "__main__":
    sys.exit(main())
