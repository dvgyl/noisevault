"""Build the project website from site/index.html into _site/index.html.

The page takes its numbers from the bundled profiles, CITATION.cff, the outputs that README.md
documents and the real output of nv show and nv cite. The hardware status comes from the realism
table in docs/realism/table.json. The build stops if a number in the page text does not match
those sources.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noisevault as nv  # noqa: E402
from noisevault.profile import gate_stats, qubit_medians  # noqa: E402
from noisevault.qualification import validate_saved_row_fields  # noqa: E402

INDEX = json.loads((Path(nv.__file__).parent / "data" / "profiles" / "index.json").read_text())
NAMES = {"qiskit": "Qiskit", "cirq": "Cirq", "pennylane": "PennyLane", "stim": "Stim"}
TABLE = ROOT / "docs" / "realism" / "table.json"
TABLE_PAGE = "https://github.com/dvgyl/noisevault/blob/main/docs/realism/table.md"
VENDORS = {"ibm": "IBM", "iqm": "IQM", "aqt": "AQT", "ionq": "IonQ", "rigetti": "Rigetti"}
# The order in which the status names the cohorts of the weekly rows.
COHORTS = ("scheduled", "spare", "trial", "early", "unknown")
# A fit p-value below this level means that two factors do not explain every circuit.
POOR_FIT = 0.01


def two_qubit_error(profile: nv.Profile) -> float | None:
    errors = [
        gate_stats(profile, name).median_error
        for name in profile.gates
        if profile.table.arity(name) == 2
    ]
    errors = [e for e in errors if e is not None]
    return min(errors) if errors else None


def chip() -> dict:
    """Readout error and layout of every ibm_fez qubit, for the chip map."""
    profile = nv.load("ibm_fez")
    edges = [list(e) for e in profile.connectivity.edges]
    # Heron r2: rows of 16 qubits, each followed by 4 bridge qubits to the next row.
    pos: dict[int, list[int]] = {}
    for i in range(profile.device.num_qubits):
        row, k = divmod(i, 20)
        if k < 16:
            pos[i] = [k, 2 * row]
    for i in range(profile.device.num_qubits):
        row, k = divmod(i, 20)
        if k >= 16:
            above = next(
                b if a == i else a
                for a, b in edges
                if i in (a, b) and (b if a == i else a) // 20 == row
            )
            pos[i] = [pos[above][0], 2 * row + 1]
    return {
        "readout": [
            round((q.readout.p1_given_0 + q.readout.p0_given_1) / 2 * 100, 4)
            for q in profile.qubits
        ],
        "edges": edges,
        "pos": [pos[i] for i in sorted(pos)],
        "fingerprint": profile.short_fingerprint,
        "medianReadout": round(qubit_medians(profile).readout_error * 100, 3),
    }


def fingerprint_change() -> dict:
    """The fingerprint of ibm_fez before and after one cz error grows by 1%."""
    profile = nv.load("ibm_fez")
    data = profile.to_dict()
    record = next(c for c in data["calibrations"] if c["gate"] == "cz" and c.get("avg_infidelity"))
    before = record["avg_infidelity"]
    record["avg_infidelity"] = before * 1.01
    changed = nv.Profile.from_dict(data)
    return {
        "qubits": record["qubits"],
        "before": before,
        "after": record["avg_infidelity"],
        "fingerprint": changed.short_fingerprint,
        "fullBefore": profile.fingerprint.split(":")[-1],
        "fullAfter": changed.fingerprint.split(":")[-1],
    }


def fleet() -> list[dict]:
    rows = []
    for entry in sorted(INDEX["profiles"], key=lambda r: r["id"]):
        profile = nv.load(entry["id"])
        rows.append(
            {
                "id": entry["id"],
                "vendor": entry["id"].split("_")[0],
                "qubits": profile.device.num_qubits,
                "date": entry["date"],
                "twoQ": two_qubit_error(profile),
                "readout": qubit_medians(profile).readout_error,
            }
        )
    return rows


def cli(*args: str) -> list[str]:
    env = {**os.environ, "NO_COLOR": "1", "COLUMNS": "100", "TERM": "dumb"}
    run = subprocess.run(
        [sys.executable, "-c", "from noisevault.cli import app; app()", *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return run.stdout.rstrip("\n").split("\n")


def citation() -> dict:
    text = (ROOT / "CITATION.cff").read_text()
    field = lambda key: re.search(rf"^{key}: \"?([^\"\n]+)\"?$", text, re.M).group(1)  # noqa: E731
    family = re.search(r'family-names: "([^"]+)"', text).group(1)
    given = re.search(r'given-names: "([^"]+)"', text).group(1)
    released = date.fromisoformat(field("date-released"))
    bibtex = "\n".join(
        [
            f"@software{{{family}_NoiseVault_{released.year},",
            f"  author  = {{{family}, {given}}},",
            "  title   = {{NoiseVault}},",
            f"  version = {{{field('version')}}},",
            f"  year    = {{{released.year}}},",
            f"  url     = {{{field('repository-code')}}},",
            f"  license = {{{field('license')}}}",
            "}",
        ]
    )
    return {
        "version": field("version"),
        "released": f"{released.day} {released:%B %Y}",
        "bibtex": bibtex,
    }


def readme_results() -> dict:
    """The quickstart counts, nv check table and nv compare fit that README.md documents."""
    readme = (ROOT / "README.md").read_text()
    counts_text = re.search(r"^# (\{'111'.*\})$", readme, re.M).group(1)
    counts = {k: int(v) for k, v in re.findall(r"'([01]{3})': (\d+)", counts_text)}
    check = []
    for name, dev, tol, method in re.findall(
        r"^(qiskit|cirq|pennylane|stim)\s+pass\s+(\S+)\s+(\S+)\s+5 of 5\s+(.+)$", readme, re.M
    ):
        method = re.sub(r"(\d{2})(\d{3})", r"\1,\2", method.strip())
        check.append({"name": NAMES[name], "dev": float(dev), "tol": float(tol), "method": method})
    circuits = [
        {"name": n, "profile": float(a), "fitted": float(b), "noise": float(c)}
        for n, a, b, c in re.findall(
            r"^(\w+)\s+4000\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", readme, re.M
        )
    ]
    truth = re.search(
        r"gate\s+errors\s+x([\d.]+)\s+and\s+readout\s+errors\s+x([\d.]+)\s+made\s+these\s+counts",
        readme,
    )
    factors = []
    for label, key, true in (
        ("Gate errors", "gate errors", truth.group(1)),
        ("Readout errors", "readout errors", truth.group(2)),
    ):
        est, lo, hi = re.search(
            rf"^{key}\s+x([\d.]+) \(95% interval ([\d.]+) to ([\d.]+)\)$", readme, re.M
        ).groups()
        factors.append(
            {
                "name": label,
                "est": float(est),
                "lo": float(lo),
                "hi": float(hi),
                "truth": float(true),
            }
        )
    if len(counts) != 8 or len(check) != 4 or len(circuits) != 4:
        raise SystemExit(
            "README.md no longer has the quickstart counts, nv check table or nv compare table"
        )
    return {
        "quickstartCounts": counts_text,
        "ghz": counts,
        "check": check,
        "compare": {"circuits": circuits, "factors": factors},
    }


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _day(iso: str) -> str:
    day = date.fromisoformat(iso.strip())
    return f"{day.day} {day:%B %Y}"


def _plural(count: int, word: str) -> str:
    return f"{count} {word if count == 1 else word + 's'}"


def _vendors(names: Sequence[str]) -> str:
    shown = [escape(VENDORS.get(name, name.capitalize())) for name in names]
    return f" ({', '.join(shown)})" if shown else ""


_TABLE_MOD: Any = None


def _table_mod() -> Any:
    """Load sibling ``scripts/build_realism_table.py`` so direct-report reconciliation is shared."""
    global _TABLE_MOD
    if _TABLE_MOD is None:
        existing = sys.modules.get("scripts.build_realism_table") or sys.modules.get(
            "build_realism_table"
        )
        if existing is not None:
            _TABLE_MOD = existing
        else:
            spec = importlib.util.spec_from_file_location(
                "build_realism_table",
                Path(__file__).resolve().with_name("build_realism_table.py"),
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _TABLE_MOD = mod
    return _TABLE_MOD


def _site_role(raw: Any) -> str:
    return (
        raw
        if isinstance(raw, str) and raw in ("scheduled", "spare", "early", "trial")
        else "unknown"
    )


def _is_hardware_row(r: Mapping[str, Any]) -> bool:
    source = r.get("source")
    if source == "hardware":
        return True
    if source == "simulated":
        return False
    return r.get("device_type") != "simulator"


def _mismatch(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The row with the gate factor nearest 1 among rows with a resampled fit p-value below
    POOR_FIT. A resampled p-value is never 0, so a row with a p-value of exactly 0 is not
    chosen. Hardware Class C rows and rows without valid device, ISO date, or finite numeric
    fit fields are excluded."""
    candidates: list[tuple[tuple[float, date], Mapping[str, Any]]] = []
    for r in rows:
        if r.get("evidence_class") == "C" and _is_hardware_row(r):
            continue
        device = r.get("device")
        parsed_date = _iso_date(r.get("date"))
        gates = r.get("gates")
        p_val = r.get("p_value")
        if (
            not isinstance(device, str)
            or not device.strip()
            or parsed_date is None
            or not isinstance(gates, Mapping)
            or not _is_finite_number(p_val)
            or not (0 < p_val < POOR_FIT)
        ):
            continue
        factor = gates.get("factor")
        if not _is_finite_number(factor):
            continue
        candidates.append(((abs(factor - 1), parsed_date), r))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def hardware_status(table: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of the hardware status block, all derived from the shared realism-table
    direct-report reconciliation so JSON, Markdown, and the website always agree."""
    given = list(table.get("rows") or ())
    given_early = list(table.get("early_rows") or ())
    mod = _table_mod()
    rows, early = mod.site_hardware_rows(given, given_early)
    all_hw = [*rows, *early]
    qualified_rows = [r for r in rows if mod.is_qualified_row(r)]
    count1 = sorted(
        {
            r["vendor"].strip()
            for r in all_hw
            if mod.is_hardware_scored_row(r)
            and mod.is_permitted_row(r)
            and isinstance(r.get("vendor"), str)
            and r["vendor"].strip()
        }
    )
    count2 = sorted(
        {
            r["vendor"].strip()
            for r in qualified_rows
            if isinstance(r.get("vendor"), str) and r["vendor"].strip()
        }
    )
    count2_devices = len(
        {
            str(r["device"]).strip()
            for r in qualified_rows
            if isinstance(r.get("device"), str) and r["device"].strip()
        }
    )
    cohorts = Counter(_site_role(r.get("scheduled_role")) for r in rows)
    named_runs = [r for r in all_hw if isinstance(r.get("device"), str) and r["device"].strip()]
    parsed_dates = sorted(d for r in named_runs if (d := _iso_date(r.get("date"))) is not None)
    mismatch = _mismatch(all_hw)
    mismatch_date = None if mismatch is None else _iso_date(mismatch.get("date"))
    return {
        "weekly": len(rows),
        "qualified": len(qualified_rows),
        "cohorts": {c: cohorts[c] for c in sorted(cohorts, key=_cohort_order)},
        "early": len(early),
        "devices": len({r["device"].strip() for r in named_runs}),
        "latest": parsed_dates[-1].isoformat() if parsed_dates else None,
        "count1": count1,
        "count2": count2,
        "count2Devices": count2_devices,
        "mismatch": None
        if mismatch is None or mismatch_date is None
        else {
            "device": mismatch["device"].strip(),
            "date": mismatch_date.isoformat(),
            "gate": mismatch["gates"]["factor"],
            "p": mismatch["p_value"],
        },
    }


def _cohort_order(cohort: str) -> int:
    return COHORTS.index(cohort) if cohort in COHORTS else len(COHORTS)


def status_html(status: Mapping[str, Any]) -> str:
    """The hardware status as sentences of HTML, with a link to the realism table."""
    weekly, early = status["weekly"], status["early"]
    if weekly:
        cohorts = ", ".join(f"{n} {escape(c)}" for c, n in status["cohorts"].items())
        parts = [
            f"The weekly series of the realism table holds {_plural(weekly, 'hardware run')}"
            f" ({cohorts}), and {status['qualified']} of them qualify for an interval."
        ]
    else:
        parts = ["The weekly series of the realism table holds no hardware run yet."]
    if early:
        parts.append(
            f"The table also lists {_plural(early, 'early hardware run')} as descriptive rows"
            " outside the weekly series."
        )
    if status["latest"]:
        parts.append(
            f"The runs cover {_plural(status['devices'], 'device')}, and the latest ran on"
            f" {_day(status['latest'])}."
        )
    count1, count2 = status["count1"], status["count2"]
    parts.append(
        f"Count 1, the vendors with a hardware score, is {len(count1)}{_vendors(count1)}."
        f" Count 2, the vendors with an interval-qualified weekly row, is"
        f" {len(count2)}{_vendors(count2)}."
    )
    mismatch = status["mismatch"]
    if mismatch:
        parts.append(
            f"On {_day(mismatch['date'])}, <code>{escape(mismatch['device'])}</code> gave a gate"
            f" factor of x{mismatch['gate']:.3g} with a fit p-value of {mismatch['p']:.2g},"
            " so a factor near 1 does not prove that a calibration is accurate."
        )
    parts.append(f'The <a href="{TABLE_PAGE}">realism table</a> gives every row.')
    return " ".join(parts)


def verify(page: str, data: dict) -> None:
    """Stop if a number in the page text does not come from the data."""
    readout = data["fez"]["readout"]
    change = data["mismatch"]
    flips = bin(int(change["fullBefore"], 16) ^ int(change["fullAfter"], 16)).count("1")
    vendors = {
        v: sum(r["vendor"] == v for r in data["fleet"]) for v in ("ibm", "quantinuum", "google")
    }
    wrong = sum(n for k, n in data["ghz"].items() if k not in ("000", "111"))
    expected = [
        f"{min(readout):.2f}%",
        f"{max(readout):.1f}%",
        f"{len(readout)} qubits",
        f"{wrong} of {sum(data['ghz'].values()):,}",
        f"{len(data['fleet'])} devices",
        f"{flips} of the 256 bits",
        f"{vendors['ibm']} from IBM, {vendors['quantinuum']} from Quantinuum"
        f" and {vendors['google']} from Google",
    ]
    missing = [e for e in expected if e not in page]
    if page.count("__HARDWARE__") != 1:
        missing.append("one __HARDWARE__ placeholder for the hardware status")
    if missing:
        raise SystemExit(f"site/index.html does not match the data: {missing}")


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} occurs twice in one object")
        found[key] = value
    return found


def _read_table_json(path: Path) -> Any:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: could not read table JSON from {path} ({exc})") from None
    if not isinstance(data, Mapping):
        raise SystemExit(f"error: could not read table JSON from {path} (expected a JSON object)")
    for bucket in ("rows", "early_rows"):
        if bucket not in data:
            continue
        items = data[bucket]
        if not isinstance(items, list):
            raise SystemExit(
                f"error: could not read table JSON from {path} ({bucket!r} must be a list)"
            )
        for item in items:
            if (
                err := validate_saved_row_fields(
                    item, strict_primary=False, reject_contradictory_source=False
                )
            ) is not None:
                raise SystemExit(f"error: could not read table JSON from {path} ({err})")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "_site", help="output directory (default: _site)"
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=TABLE,
        help="realism table JSON (default: docs/realism/table.json)",
    )
    args = parser.parse_args()
    status = hardware_status(_read_table_json(args.table))
    cite = citation()
    with tempfile.TemporaryDirectory() as empty:
        # The page shows the bundled profiles. A profile in the vault of the builder must not
        # replace a bundled profile, also not in the nv commands that the build runs.
        os.environ["NOISEVAULT_HOME"] = empty
        data = {
            "version": cite["version"],
            "bibtex": cite["bibtex"],
            "fez": chip(),
            "mismatch": fingerprint_change(),
            "fleet": fleet(),
            "cli": {"show": cli("show", "ibm_fez"), "cite": cli("cite", "ibm_fez", "--bibtex")},
            "hardware": status,
            **readme_results(),
        }
    template = (ROOT / "site" / "index.html").read_text()
    verify(template, data)
    page = (
        template.replace("__DATA__", json.dumps(data, separators=(",", ":")))
        .replace("__HARDWARE__", status_html(status))
        .replace("__VERSION__", cite["version"])
        .replace("__RELEASED__", cite["released"])
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page)
    print(f"wrote {args.out / 'index.html'} (NoiseVault {cite['version']}, {len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
