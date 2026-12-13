r"""Write a drift report from the folders of the weekly IBM campaign.

    python scripts/drift_report.py

The script reads ``campaign/<device>/<date>/``, which ``scripts/ibm_campaign.py`` writes. It
reads these counts files: ``best`` and ``median`` (the ``nv compare`` circuits), ``best-deep`` and
``median-deep`` (the deep circuit set), each as ``.counts.json`` or ``.counts.json.gz``. With
``--trials``, it also reads ``best-trial`` and ``median-trial``. Each name gives one series of a
device. For each device, the script does these steps:

1. It reads each counts file one time by its SHA-256, so a copy of a file is one run.
2. It fits the error factors of each run as ``nv compare`` does. The fit uses the execution
   profile beside the counts file (``<name>.profile.json``): the calibration that the counts bind
   to. When that file is not there, the fit uses the planning calibration ``calibration.json`` of
   the week folder, and the report says so. It also says whether the profile binds the counts,
   even when the fit fails.
3. For each two consecutive runs of a series, it compares the two execution profiles as
   ``nv diff`` does. A pair with a planning calibration keeps its labels, but it is not drift of
   the execution profile, so the script does not compare it. The script also gives the chain of
   each run and the qubits that the two chains share. A change of the chain changes the qubits
   under test, so it is not drift of one set of qubits.

The script writes ``drift.json`` and ``drift.md`` in the campaign folder. With ``--json``, it
writes the JSON report to standard output and no file. The report holds no job ID and no path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noisevault as nv  # noqa: E402
from noisevault.compare import compare  # noqa: E402
from noisevault.counts import MeasuredCounts, load_counts  # noqa: E402
from noisevault.diff import diff  # noqa: E402
from noisevault.errors import NoiseVaultError  # noqa: E402
from noisevault.profile import ErrorFactor, Profile, iso_z  # noqa: E402

CHAINS = ("best", "median")
WEEKLY = ("", "-deep")
TRIAL = "-trial"
CALIBRATION = "calibration.json"
CHAINS_FILE = "chains.json"
REPORT_FORMAT = "2.0"
TOP = 5
WEEK = timedelta(days=7)
FIT_KEYS = (
    "profile_id",
    "fingerprint",
    "calibration",
    "counts",
    "source",
    "run_at",
    "calibration_age_hours",
    "qubits",
    "gates",
    "readout",
    "dispersion",
    "p_value",
    "impossible_shots",
)


def report(
    root: Path, devices: Sequence[str] | None = None, *, trials: bool = False
) -> dict[str, Any]:
    """The drift report of every device folder under ``root``, or of ``devices`` only."""
    if devices is None:
        devices = sorted(p.name for p in _folders(root) if _weeks(p))
    return {
        "nv_drift": REPORT_FORMAT,
        "noisevault": nv.__version__,
        "generated_at": iso_z(datetime.now(UTC).replace(microsecond=0)),
        "trials": trials,
        "devices": {device: _device(root / device, trials) for device in devices},
    }


def _device(folder: Path, trials: bool) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    waiting, unread = [], []
    for week in _weeks(folder):
        for kind in _kinds(trials):
            files = _counts_files(week, kind)
            if not files:
                if (week / f"{kind}.job.json").exists():
                    waiting.append({"date": week.name, "series": kind})
                continue
            for path in files:
                try:
                    counts = _read_counts(path)
                except NoiseVaultError as exc:
                    unread.append({"date": week.name, "series": kind, "error": exc.message})
                    continue
                if counts.sha256 in runs:
                    runs[counts.sha256]["copies"] += 1
                    continue
                runs[counts.sha256] = _run(week, kind, path, counts)
    ordered = sorted(runs.values(), key=lambda r: (r["series"], r["run_at"]))
    changes = []
    for before, after in zip(ordered, ordered[1:], strict=False):
        if before["series"] == after["series"]:
            changes.append(_change(before, after))
    for run in ordered:
        del run["_profile"]
    return {"runs": ordered, "waiting": waiting, "unread": unread, "changes": changes}


def _kinds(trials: bool) -> tuple[str, ...]:
    suffixes = (*WEEKLY, TRIAL) if trials else WEEKLY
    return tuple(c + s for s in suffixes for c in CHAINS)


def _counts_files(week: Path, kind: str) -> list[Path]:
    names = (f"{kind}.counts.json", f"{kind}.counts.json.gz")
    return [week / n for n in names if (week / n).is_file()]


def _run(week: Path, kind: str, path: Path, counts: MeasuredCounts) -> dict[str, Any]:
    profile, origin, error = _profile_for(week, kind)
    when = counts.run_at.astimezone(UTC)
    run: dict[str, Any] = {
        "series": kind,
        "date": week.name,
        "week": (when.date() - timedelta(days=when.weekday())).isoformat(),
        "run_at": iso_z(counts.run_at),
        "counts_sha256": counts.sha256,
        "copies": 1,
        "chain": _chain(week, kind, counts),
        "profile": origin,
        "calibration": None if profile is None else profile.calibration_fingerprint,
        "profile_binds_counts": None
        if profile is None
        else profile.calibration_fingerprint == counts.profile.fingerprint,
        "_profile": profile,
    }
    if profile is None:
        run["fit"] = {"state": "error", "error": error}
        return run
    try:
        fitted = compare(profile, counts).to_dict()
    except NoiseVaultError as exc:
        run["fit"] = {"state": "error", "error": _named(exc.message, path)}
        return run
    run["fit"] = {"state": "fitted", **{key: fitted[key] for key in FIT_KEYS}}
    return run


def _profile_for(week: Path, kind: str) -> tuple[Profile | None, str, str | None]:
    """The execution profile beside the counts, else the planning calibration of the week."""
    beside = week / f"{kind}.profile.json"
    try:
        return _load(beside), "execution", None
    except NoiseVaultError as exc:
        if beside.exists():
            return None, "damaged", exc.message
    try:
        return _load(week / CALIBRATION), "planning", None
    except NoiseVaultError as exc:
        return (
            None,
            "missing",
            f"no profile file {beside.name} beside the counts file ({exc.message})",
        )


def _chain(week: Path, kind: str, counts: MeasuredCounts) -> list[int] | None:
    """The chain of a run: the qubits of its readout circuit, else the chain in ``chains.json``."""
    for circuit in counts.circuits:
        if circuit.name in ("readout", "readout_1"):
            return list(circuit.qubits)
    try:
        saved = json.loads((week / CHAINS_FILE).read_text(encoding="utf-8"))
        return list(saved[kind.split("-")[0]]["qubits"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _change(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    old, new = before["chain"], after["chain"]
    shared = None if old is None or new is None else len(set(old) & set(new))
    first, last = date.fromisoformat(before["week"]), date.fromisoformat(after["week"])
    found: dict[str, Any] = {
        "series": before["series"],
        "from": before["week"],
        "to": after["week"],
        "from_date": before["date"],
        "to_date": after["date"],
        "from_counts": before["counts_sha256"],
        "to_counts": after["counts_sha256"],
        "missing_weeks": [
            (first + n * WEEK).isoformat() for n in range(1, (last - first).days // 7)
        ],
        "profiles": [before["profile"], after["profile"]],
        "chain_before": old,
        "chain_after": new,
        "qubits_changed": old != new,
        "shared_qubits": shared,
    }
    a, b = before["_profile"], after["_profile"]
    if a is None or b is None:
        return {
            **found,
            "execution_profile_drift": False,
            "error": "a run of the two has no profile",
        }
    if found["profiles"] != ["execution", "execution"]:
        return {**found, "execution_profile_drift": False, "excluded_reason": "planning_fallback"}
    compared = diff(a, b, top=TOP)
    return {
        **found,
        "execution_profile_drift": True,
        **compared.to_dict(),
        "summary": compared.summary(),
    }


def _read_counts(path: Path) -> MeasuredCounts:
    try:
        return load_counts(path)
    except NoiseVaultError as exc:
        raise NoiseVaultError(_named(exc.message, path)) from None
    except (OSError, ValueError) as exc:
        raise NoiseVaultError(f"could not read {path.name} ({type(exc).__name__})") from None


def _load(path: Path) -> Profile:
    """The profile in ``path``. A missing, unreadable or damaged file raises NoiseVaultError."""
    if not path.exists():
        raise NoiseVaultError(f"no file {path.name}")
    try:
        return nv.load(path)
    except NoiseVaultError as exc:
        raise NoiseVaultError(f"{path.name}: {_named(exc.message, path)}") from None
    except (OSError, ValueError) as exc:
        raise NoiseVaultError(f"could not read {path.name} ({type(exc).__name__})") from None


def _named(message: str, path: Path) -> str:
    """``message`` with the folder of ``path`` taken out, so the report holds no path."""
    for folder in (str(path.resolve().parent), str(path.parent)):
        message = message.replace(folder + os.sep, "").replace(folder, "")
    return message


def _folders(root: Path) -> list[Path]:
    return [p for p in root.iterdir() if p.is_dir() and not p.name.startswith("._")]


def _weeks(folder: Path) -> list[Path]:
    weeks = []
    for path in _folders(folder):
        try:
            if date.fromisoformat(path.name).isoformat() == path.name:
                weeks.append(path)
        except ValueError:
            continue
    return sorted(weeks)


def markdown(data: dict[str, Any]) -> str:
    lines = [
        "# Drift report",
        "",
        f"Generated {data['generated_at']} with noisevault {data.get('noisevault', '-')}.",
    ]
    for device, found in data["devices"].items():
        lines += ["", f"## {device}", "", "### Error factors", ""]
        lines += [
            "| Week | Series | Chain | Profile | Gate factor | Readout factor | Fit p |",
            "|---|---|---|---|---|---|---|",
        ]
        for run in found["runs"]:
            lines.append(_fit_row(run))
        for entry in found["waiting"]:
            lines.append(f"| {entry['date']} | {entry['series']} | | | submitted | | |")
        for entry in found["unread"]:
            error = _cell(entry["error"])
            lines.append(f"| {entry['date']} | {entry['series']} | | | {error} | | |")
        if not found["runs"]:
            lines += ["", "No runs yet."]
        lines += _changes_md(found["changes"], bool(found["runs"]))
    return "\n".join(lines) + "\n"


def _changes_md(changes: Sequence[dict[str, Any]], any_run: bool) -> list[str]:
    lines = ["", "### Changes between consecutive runs of a series"]
    if not changes:
        return [*lines, "", "No series has two runs yet." if any_run else "Nothing to compare."]
    lines += [
        "",
        "| Series | From | To | Missing weeks | Profiles | Chain | Calibration |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in changes:
        missing = ", ".join(c["missing_weeks"]) or "none"
        calibration = _same(c) if c["execution_profile_drift"] else "not compared"
        lines.append(
            f"| {c['series']} | {c['from']} | {c['to']} | {missing} | {' / '.join(c['profiles'])} |"
            f" {_chain_change(c)} | {calibration} |"
        )
    for c in changes:
        title = f"#### {c['series']}: {c['from']} to {c['to']}"
        if "error" in c:
            lines += ["", title, "", f"Not compared: {c['error']}."]
            continue
        if not c["execution_profile_drift"]:
            lines += [
                "",
                title,
                "",
                "Not compared: a run of the two has only the planning calibration, so the change"
                " is not drift of the execution profile.",
            ]
            continue
        lines += ["", title, "", "```text", c["summary"], "```"]
    return lines


def _same(change: dict[str, Any]) -> str:
    return "the same" if change.get("identical") else "changed"


def _chain_change(change: dict[str, Any]) -> str:
    old, new = change["chain_before"], change["chain_after"]
    if old is None or new is None:
        return "unknown"
    if not change["qubits_changed"]:
        return "the same"
    return f"{_qubits(old)} to {_qubits(new)}, {change['shared_qubits']} of {len(new)} shared"


def _fit_row(run: dict[str, Any]) -> str:
    fit = run["fit"]
    chain = "" if run["chain"] is None else _qubits(run["chain"])
    profile = "planning only" if run["profile"] == "planning" else run["profile"]
    start = f"| {run['week']} | {run['series']} | {chain} | {profile} |"
    if fit["state"] != "fitted":
        return f"{start} {_cell(fit['error'])} | | |"
    p = "" if fit["p_value"] is None else f"{fit['p_value']:.2g}"
    return f"{start} {_factor(fit['gates'])} | {_factor(fit['readout'])} | {p} |"


def _qubits(qubits: Sequence[int]) -> str:
    return "-".join(map(str, qubits))


def _factor(found: dict[str, Any]) -> str:
    if "not_identified" in found:
        return _cell(f"not identified: {found['not_identified']}")
    return ErrorFactor.model_validate(found).describe()


def _cell(text: str) -> str:
    for old, new in (("\\", "\\\\"), ("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ("|", "\\|")):
        text = text.replace(old, new)
    return text.replace("\n", " ")


def write(data: dict[str, Any], folder: Path) -> tuple[Path, Path]:
    paths = folder / "drift.json", folder / "drift.md"
    texts = json.dumps(data, indent=1) + "\n", markdown(data)
    for path, text in zip(paths, texts, strict=True):
        part = path.with_name(f"{path.name}.part")
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.root.is_dir():
        print(f"error: no campaign folder {args.root}", file=sys.stderr)
        print("hint: run scripts/ibm_campaign.py first, or give --root", file=sys.stderr)
        return 1
    missing = [d for d in args.devices if not (args.root / d).is_dir()]
    if missing:
        print(f"error: no folder for {', '.join(missing)} in {args.root}", file=sys.stderr)
        return 1
    data = report(args.root, args.devices or None, trials=args.trials)
    if args.json:
        print(json.dumps(data, indent=1))
        return 0
    output = args.output or args.root
    output.mkdir(parents=True, exist_ok=True)
    for path in write(data, output):
        print(f"wrote {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drift_report.py",
        description="Write a drift report from the folders of the weekly IBM campaign.",
    )
    parser.add_argument(
        "devices", metavar="DEVICE", nargs="*", help="devices to report (default: every device)"
    )
    parser.add_argument(
        "--root",
        metavar="FOLDER",
        type=Path,
        default=Path("campaign"),
        help="the campaign folder (default campaign)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FOLDER",
        type=Path,
        help="the folder for drift.json and drift.md (default: the campaign folder)",
    )
    parser.add_argument(
        "--trials", action="store_true", help="also report the best-trial and median-trial runs"
    )
    parser.add_argument(
        "--json", action="store_true", help="write the JSON report to standard output, no file"
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
