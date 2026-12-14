"""Build the project website from site/index.html into _site/index.html.

The page takes its numbers from the bundled profiles, CITATION.cff, the outputs that README.md
documents and the real output of nv show and nv cite. The hardware status comes from the realism
table in docs/realism/table.json. The build stops if a number in the page text does not match
those sources.
"""

from __future__ import annotations

import argparse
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
from noisevault.qualification import (  # noqa: E402
    _unnamed_substitute_id,
    is_missing_device,
    is_unique_attempt_id,
    parse_utc_timestamp,
    publication_permitted,
    reconcile_publication_rows,
    validate_saved_row_fields,
)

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


_ROLE_ORDER = ("scheduled", "spare", "early", "trial", "unknown")
_CREDIT_ROLES = ("scheduled", "spare")
_COMPLETION_ORDER = ("complete", "partial", "failed")
_EVIDENCE_ORDER = ("A", "B", "C")


def _site_role(raw: Any) -> str:
    return (
        raw
        if isinstance(raw, str) and raw in ("scheduled", "spare", "early", "trial")
        else "unknown"
    )


def _site_completion(raw: Any) -> tuple[str | None, bool]:
    if raw is None:
        return None, False
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned in _COMPLETION_ORDER:
            return cleaned, False
        return cleaned or raw, True
    return str(raw), True


_HELD_OUT_SCORE_KEYS = (
    "mean_tvd_profile",
    "mean_tvd_fitted",
    "log_gain",
    "quadratic_gain",
    "mean_brier_profile",
    "mean_brier_fitted",
    "mean_log_loss_profile",
    "mean_log_loss_fitted",
    "worst_ideal_error",
)


def _has_contradictory_source_type(r: Mapping[str, Any]) -> bool:
    source = r.get("source")
    device_type = r.get("device_type")
    return (source == "hardware" and device_type == "simulator") or (
        source == "simulated" and device_type == "qpu"
    )


def _is_hardware_row(r: Mapping[str, Any]) -> bool:
    source = r.get("source")
    if source == "hardware":
        return True
    if source == "simulated":
        return False
    return r.get("device_type") != "simulator"


_HISTORICAL_TRAIN_PAIRS = frozenset(
    {
        (
            "sha256:f66051bfe2e9b5c5af007b3617bcb2c454c47a227929810ba759a97d70d85200",
            "sha256:869c04e132d26da2c85a434beacedf42e7011906a8f3e586f3b7895e1f4aa4cc",
        ),
        (
            "sha256:739f8aeb99e8c4bb4c11c971e58af0940bd47bd372aa5012212316fc0210866d",
            "sha256:cf7ab08d00f958a03f9ee46f2f88c8c2029267bfb6ee9d6bd5b2e75f418a97e4",
        ),
    }
)


def _site_digest(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().removeprefix("sha256:")
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        return None
    return f"sha256:{cleaned}"


def _explicit_site_reasons(row: Mapping[str, Any]) -> set[str]:
    """Every non-empty string reason recorded in ``ineligible_reasons`` or ``ineligible_reason``."""
    found: set[str] = set()
    raw = row.get("ineligible_reasons")
    if isinstance(raw, list | tuple):
        for item in raw:
            if isinstance(item, str) and item:
                found.add(item)
    single = row.get("ineligible_reason")
    if isinstance(single, str) and single:
        found.add(single)
    return found


def _site_device_norm(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _is_site_no_counts(row: Mapping[str, Any]) -> bool:
    return "no_counts" in _explicit_site_reasons(row)


def _site_row_validation_error(row: Mapping[str, Any]) -> str | None:
    """Return an error description when ``row`` carries malformed digests, numerics, or markers."""
    return validate_saved_row_fields(row, strict_primary=False, reject_contradictory_source=False)


def _site_direct_digest_keys(row: Mapping[str, Any]) -> set[str]:
    """Direct counts digest keys (without ``sha256:``) claimed by ``row`` (excluding
    restriction-only ``linked_counts_sha256``)."""
    found: set[str] = set()
    for field in ("run_counts", "counts", "counts_sha256"):
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            found.add(val.strip().lower().removeprefix("sha256:"))
    raw_extra = row.get("extra_counts_sha256")
    if isinstance(raw_extra, list | tuple):
        for item in raw_extra:
            if (d := _site_digest(item)) is not None:
                found.add(d.removeprefix("sha256:"))
    return found


def _has_site_explicit_hardware(row: Mapping[str, Any]) -> bool:
    """True when ``row`` carries explicit hardware evidence (ignoring ``source_unspecified`` only
    on a valid default hardware ``no_counts`` stub, never on an acquisition or malformed stub)."""
    if (
        row.get("source_unspecified") is True
        and _is_site_no_counts(row)
        and row.get("source") == "hardware"
        and row.get("device_type") == "qpu"
    ):
        return False
    return row.get("source") == "hardware" or row.get("device_type") == "qpu"


def _has_conflicting_secondary_digest(copies: Sequence[Mapping[str, Any]]) -> bool:
    """True when any acquisition copy carries a secondary digest outside its own primary digest
    (and the two historical ``fit_on == 'train'`` pairs)."""
    for c in copies:
        run_d = _site_digest(c.get("run_counts"))
        cnt_d = _site_digest(c.get("counts"))
        primary = run_d or cnt_d
        if primary is None:
            continue
        allowed = {primary}
        if (
            c.get("fit_on") == "train"
            and run_d is not None
            and cnt_d is not None
            and (run_d, cnt_d) in _HISTORICAL_TRAIN_PAIRS
        ):
            allowed.add(cnt_d)
        if cnt_d is not None and cnt_d not in allowed:
            return True
        cs = _site_digest(c.get("counts_sha256"))
        if cs is not None and cs not in allowed:
            return True
        for list_field in ("extra_counts_sha256", "linked_counts_sha256"):
            linked = c.get(list_field)
            if isinstance(linked, list | tuple):
                for item in linked:
                    ld = _site_digest(item)
                    if ld is not None and ld not in allowed:
                        return True
    return False


def _merge_site_copies(
    copies: Sequence[Mapping[str, Any]], *, external_hw: bool = False
) -> dict[str, Any]:
    """Merge duplicate copies of one hardware acquisition conservatively before site rendering."""
    chosen = dict(
        min(copies, key=lambda c: json.dumps(c, sort_keys=True, separators=(",", ":"), default=str))
    )
    perms = [
        c.get("publication_permitted") for c in copies if c.get("publication_permitted") is not None
    ]
    if perms:
        non_true = [p for p in perms if p is not True]
        chosen["publication_permitted"] = (
            min(
                non_true,
                key=lambda v: (v is not False, json.dumps(v, sort_keys=True, default=str)),
            )
            if non_true
            else True
        )
    else:
        chosen.pop("publication_permitted", None)
    reasons: set[str] = set()
    for c in copies:
        reasons.update(_explicit_site_reasons(c))
    if any(
        c.get("has_invalid_counts_claim") is True or _site_row_validation_error(c) is not None
        for c in copies
    ):
        reasons.add("contradictory_attempt")
    non_missing_devs = [c.get("device") for c in copies if not is_missing_device(c.get("device"))]
    if any(_site_device_norm(v) is None for v in non_missing_devs):
        reasons.add("contradictory_attempt")
    merged_devices = {norm for v in non_missing_devs if (norm := _site_device_norm(v)) is not None}
    if len(merged_devices) > 1:
        reasons.add("contradictory_attempt")
    str_devs = [v.strip() for v in non_missing_devs if isinstance(v, str)]
    if str_devs:
        chosen["device"] = min(str_devs, key=lambda d: (_site_device_norm(d) or "", d))
    run_at_raws = [c.get("run_at") for c in copies if c.get("run_at") is not None]
    if run_at_raws:
        parsed_times = [parse_utc_timestamp(v) for v in run_at_raws]
        if any(ts is None for ts in parsed_times) or len(set(parsed_times)) > 1:
            reasons.add("contradictory_attempt")
        elif chosen.get("run_at") is None:
            chosen["run_at"] = run_at_raws[0]
    intra_bad = [c for c in copies if _has_contradictory_source_type(c)]
    has_hw = external_hw or any(_has_site_explicit_hardware(c) for c in copies)
    has_sim = any(
        c.get("source") == "simulated" or c.get("device_type") == "simulator" for c in copies
    )
    if intra_bad:
        chosen["source"] = intra_bad[0].get("source")
        chosen["device_type"] = intra_bad[0].get("device_type")
        reasons.add("contradictory_attempt")
    elif has_hw:
        chosen["source"] = "hardware"
        chosen["device_type"] = "qpu"
        if has_sim:
            reasons.add("contradictory_attempt")
    if _has_conflicting_secondary_digest(copies):
        reasons.add("contradictory_attempt")
    valid_comps: list[str] = []
    invalid_comps: list[str] = []
    for c in copies:
        comp, invalid = _site_completion(c.get("completion"))
        if comp is None:
            continue
        if invalid:
            invalid_comps.append(comp)
        else:
            valid_comps.append(comp)
    if "failed" in valid_comps:
        chosen["completion"] = "failed"
    elif invalid_comps:
        chosen["completion"] = min(invalid_comps)
    elif valid_comps:
        chosen["completion"] = max(valid_comps, key=_COMPLETION_ORDER.index)
    if invalid_comps:
        reasons.update({"unreconciled_attempt", "incomplete_run"})
    roles_raw = [c.get("scheduled_role") for c in copies if c.get("scheduled_role") is not None]
    if roles_raw:
        worst_role = max((_site_role(v) for v in roles_raw), key=_ROLE_ORDER.index)
        chosen["scheduled_role"] = worst_role
        if len({json.dumps(v, sort_keys=True, default=str) for v in roles_raw}) > 1:
            reasons.add("contradictory_attempt")
    ev_valid: list[str] = []
    ev_invalid = False
    for c in copies:
        ev = c.get("evidence_class")
        if ev is None:
            continue
        if isinstance(ev, str) and ev in _EVIDENCE_ORDER:
            ev_valid.append(ev)
        else:
            ev_invalid = True
    if ev_invalid:
        chosen["evidence_class"] = "C"
        reasons.add("unreconciled_attempt")
    elif ev_valid:
        chosen["evidence_class"] = max(ev_valid, key=_EVIDENCE_ORDER.index)
    if _is_hardware_row(chosen) and chosen.get("evidence_class") == "C":
        chosen["p_value"] = None
        chosen["interval_eligible"] = False
        for axis in ("gates", "readout"):
            factor = chosen.get(axis)
            if isinstance(factor, Mapping) and "not_identified" not in factor:
                chosen[axis] = {**factor, "low": None, "high": None, "bound": None}
    if chosen.get("completion") not in (None, "complete"):
        reasons.add("incomplete_run")
    chosen["ineligible_reasons"] = sorted(reasons)
    if (
        any(c.get("interval_eligible") is not True for c in copies)
        or chosen.get("completion") != "complete"
        or bool(reasons)
        or _site_role(chosen.get("scheduled_role")) not in _CREDIT_ROLES
    ):
        chosen["interval_eligible"] = False
    return chosen


def _has_valid_held_out_score(held: Any) -> bool:
    if not isinstance(held, Mapping):
        return False
    return any(_is_finite_number(held.get(k)) for k in _HELD_OUT_SCORE_KEYS)


def _is_site_hardware_scored(r: Mapping[str, Any]) -> bool:
    if _has_contradictory_source_type(r):
        return False
    scored = (
        _is_finite_number(r.get("tvd_profile"))
        or _has_valid_held_out_score(r.get("held_out"))
        or (_is_finite_number(r.get("deviance")) and _is_finite_number(r.get("dof")))
    )
    return (
        _is_hardware_row(r)
        and scored
        and _site_role(r.get("scheduled_role")) not in ("trial", "unknown")
    )


def _is_site_qualified(r: Mapping[str, Any]) -> bool:
    return (
        _is_site_hardware_scored(r)
        and publication_permitted(r)
        and r.get("interval_eligible") is True
        and _site_role(r.get("scheduled_role")) in _CREDIT_ROLES
    )


def _hardware(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The permitted hardware acquisitions: rows with counts that did not fail, one per run.

    A failed attempt without counts adds no hardware run and no run date. A row without
    publication permission adds nothing, so the page never shows its device, date or values.
    Copies of one row with the same counts digest merge conservatively and count once.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        if _is_site_no_counts(r):
            continue
        digest = r["run_counts"] if r.get("run_counts") is not None else r.get("counts")
        if _is_hardware_row(r) and isinstance(digest, str) and digest.strip():
            key = digest.strip().lower().removeprefix("sha256:")
            grouped.setdefault(key, []).append(r)
    kept: list[Mapping[str, Any]] = []
    for copies in grouped.values():
        merged = _merge_site_copies(copies)
        if (
            _is_hardware_row(merged)
            and not _has_contradictory_source_type(merged)
            and not any(_has_contradictory_source_type(c) for c in copies)
            and publication_permitted(merged)
            and _site_completion(merged.get("completion"))[0] != "failed"
        ):
            kept.append(merged)
    return kept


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


def _apply_site_stub_restrictions(acq: dict[str, Any], stub: Mapping[str, Any]) -> None:
    """Apply completion, cohort/role, device/time, and explicit reasons from a matched saved
    ``no_counts`` stub onto a merged site acquisition."""
    reasons = _explicit_site_reasons(acq)
    status_unspec = stub.get("status_unspecified") is True
    role_unspec = stub.get("scheduled_role_unspecified") is True
    if not status_unspec:
        stub_comp_raw = stub.get("completion")
        if stub_comp_raw is None and "incomplete_run" in _explicit_site_reasons(stub):
            stub_comp_raw = "failed"
        if stub_comp_raw is not None:
            s_comp, s_bad = _site_completion(stub_comp_raw)
            a_comp, a_bad = _site_completion(acq.get("completion"))
            if s_bad or a_bad:
                acq["completion"] = "failed"
                reasons.update({"unreconciled_attempt", "incomplete_run"})
            elif s_comp is not None:
                if a_comp is None or _COMPLETION_ORDER.index(s_comp) > _COMPLETION_ORDER.index(
                    a_comp
                ):
                    acq["completion"] = s_comp
                if acq.get("completion") != "complete":
                    reasons.add("incomplete_run")
    if not role_unspec:
        stub_role_raw = stub.get("scheduled_role")
        if stub_role_raw is None and "unknown_cohort" in _explicit_site_reasons(stub):
            stub_role_raw = "unknown"
        if stub_role_raw is not None:
            acq_role_raw = acq.get("scheduled_role")
            if acq_role_raw is not None:
                worst_role = max(
                    (_site_role(acq_role_raw), _site_role(stub_role_raw)), key=_ROLE_ORDER.index
                )
                acq["scheduled_role"] = worst_role
                if json.dumps(acq_role_raw, sort_keys=True, default=str) != json.dumps(
                    stub_role_raw, sort_keys=True, default=str
                ):
                    reasons.add("contradictory_attempt")
            else:
                acq["scheduled_role"] = _site_role(stub_role_raw)
    for reason in _explicit_site_reasons(stub):
        if reason in ("no_counts", "fit_not_run"):
            continue
        if reason == "incomplete_run" and status_unspec:
            continue
        if reason == "unknown_cohort" and role_unspec:
            continue
        reasons.add(reason)
    if stub.get("has_invalid_counts_claim") is True or _site_row_validation_error(stub) is not None:
        reasons.add("contradictory_attempt")
    stub_dev = stub.get("device")
    if not is_missing_device(stub_dev):
        acq_dev = acq.get("device")
        s_norm = _site_device_norm(stub_dev)
        a_norm = None if is_missing_device(acq_dev) else _site_device_norm(acq_dev)
        if s_norm is None or (a_norm is not None and s_norm != a_norm):
            reasons.add("contradictory_attempt")
    stub_run_at = stub.get("run_at")
    if stub_run_at is not None:
        s_ts = parse_utc_timestamp(stub_run_at)
        a_raw = acq.get("run_at")
        a_ts = None if a_raw is None else parse_utc_timestamp(a_raw)
        if s_ts is None or (a_raw is not None and (a_ts is None or s_ts != a_ts)):
            reasons.add("contradictory_attempt")
    acq["ineligible_reasons"] = sorted(reasons)
    if (
        reasons
        or _site_completion(acq.get("completion"))[0] != "complete"
        or _site_role(acq.get("scheduled_role")) not in ("scheduled", "spare")
    ):
        if "interval_eligible" in acq:
            acq["interval_eligible"] = False


def hardware_status(table: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of the hardware status block, all derived from reconciled table rows.

    A restriction of one copy of a run blocks every copy, in the main and the early rows.
    Duplicate copies of a digest across both lists merge conservatively, with ``early_rows``
    taking precedence over ``rows`` as in the realism table builder.
    """
    given = list(table.get("rows") or ())
    given_early = list(table.get("early_rows") or ())
    joined = reconcile_publication_rows([*given, *given_early])
    rec_rows = joined[: len(given)]
    rec_early = joined[len(given) :]

    # Fixed-point hardware evidence expansion across both lists and valid unique physical IDs
    # (never via restriction-only linked_attempt_ids or linked_counts_sha256).
    explicit_hw_keys: set[str] = set()
    explicit_hw_uids: set[str] = set()
    all_joined = [*rec_rows, *rec_early]
    hw_changed = True
    while hw_changed:
        hw_changed = False
        for r in all_joined:
            raw_aid = r.get("attempt_id")
            r_uid = raw_aid if is_unique_attempt_id(raw_aid) else None
            r_keys = _site_direct_digest_keys(r)
            if (
                _has_site_explicit_hardware(r)
                or bool(r_keys & explicit_hw_keys)
                or (r_uid is not None and r_uid in explicit_hw_uids)
            ):
                before_k = len(explicit_hw_keys)
                before_u = len(explicit_hw_uids)
                explicit_hw_keys.update(r_keys)
                if r_uid is not None:
                    explicit_hw_uids.add(r_uid)
                if len(explicit_hw_keys) != before_k or len(explicit_hw_uids) != before_u:
                    hw_changed = True

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    in_early: set[str] = set()
    stubs: list[Mapping[str, Any]] = []
    for is_early, bucket in ((False, rec_rows), (True, rec_early)):
        for r in bucket:
            if _is_site_no_counts(r):
                stubs.append(r)
                continue
            digest = r["run_counts"] if r.get("run_counts") is not None else r.get("counts")
            if isinstance(digest, str) and digest.strip():
                key = digest.strip().lower().removeprefix("sha256:")
                grouped.setdefault(key, []).append(r)
                if is_early:
                    in_early.add(key)

    merged_by_key: dict[str, dict[str, Any]] = {}
    had_intra_bad: dict[str, bool] = {}
    for key, copies in grouped.items():
        ext_hw = key in explicit_hw_keys
        merged_by_key[key] = _merge_site_copies(copies, external_hw=ext_hw)
        had_intra_bad[key] = any(_has_contradictory_source_type(c) for c in copies)

    # Apply matched no_counts stub restrictions BEFORE same-physical-ID acquisition checks,
    # preserving ambiguous claimant rules on anonymous acquisitions.
    physical_uid_keys: dict[str, set[str]] = {}
    rec_uid_targets: dict[str, set[str]] = {}
    for key, acq in merged_by_key.items():
        raw_aid = acq.get("attempt_id")
        if is_unique_attempt_id(raw_aid):
            physical_uid_keys.setdefault(raw_aid, set()).add(key)
        else:
            rec_ids = acq.get("reconciled_attempt_ids")
            linked_ids = acq.get("linked_attempt_ids")
            linked_set = (
                {u for u in linked_ids if is_unique_attempt_id(u)}
                if isinstance(linked_ids, list)
                else set()
            )
            if isinstance(rec_ids, list):
                for u in rec_ids:
                    if is_unique_attempt_id(u) and u in linked_set:
                        rec_uid_targets.setdefault(u, set()).add(key)
    allowed_rec: dict[str, str] = {}
    for u, keys_set in rec_uid_targets.items():
        if u not in physical_uid_keys and len(keys_set) == 1:
            (only_k,) = keys_set
            allowed_rec[u] = only_k

    def _site_claimant_key(st: Mapping[str, Any]) -> tuple[str, ...]:
        st_aid = st.get("attempt_id")
        if is_unique_attempt_id(st_aid):
            return ("uid", st_aid)
        if st.get("status_unspecified") is True:
            ex_comp = ""
        else:
            raw_c = st.get("completion")
            if raw_c is None and "incomplete_run" in _explicit_site_reasons(st):
                ex_comp = "failed"
            else:
                norm_c, bad_c = _site_completion(raw_c)
                ex_comp = "failed" if bad_c else (norm_c or "")
        return ("unnamed", _unnamed_substitute_id(st, is_raw=False), ex_comp)

    def _collapse_site_claimants(keys: set[tuple[str, ...]]) -> set[tuple[str, ...]]:
        explicit_subs = {k[1] for k in keys if k[0] == "unnamed" and k[2]}
        return {k for k in keys if not (k[0] == "unnamed" and not k[2] and k[1] in explicit_subs)}

    stub_claimants_by_key: dict[str, set[tuple[str, ...]]] = {}
    for st in stubs:
        ckey = _site_claimant_key(st)
        for dk in _site_direct_digest_keys(st):
            stub_claimants_by_key.setdefault(dk, set()).add(ckey)

    for key, acq in merged_by_key.items():
        raw_aid = acq.get("attempt_id")
        acq_uid = raw_aid if is_unique_attempt_id(raw_aid) else None
        if acq_uid is not None:
            own_stubs = [
                st
                for st in stubs
                if is_unique_attempt_id(st.get("attempt_id")) and st.get("attempt_id") == acq_uid
            ]
            foreign_stubs = [
                st
                for st in stubs
                if is_unique_attempt_id(st.get("attempt_id"))
                and st.get("attempt_id") != acq_uid
                and key in _site_direct_digest_keys(st)
            ]
            unnamed_stubs = [
                st
                for st in stubs
                if not is_unique_attempt_id(st.get("attempt_id"))
                and key in _site_direct_digest_keys(st)
            ]
            for st in own_stubs:
                _apply_site_stub_restrictions(acq, st)
            if foreign_stubs:
                reasons = _explicit_site_reasons(acq)
                reasons.add("contradictory_attempt")
                acq["ineligible_reasons"] = sorted(reasons)
                if "interval_eligible" in acq:
                    acq["interval_eligible"] = False
            if unnamed_stubs:
                u_keys = _collapse_site_claimants({_site_claimant_key(st) for st in unnamed_stubs})
                if own_stubs or len(u_keys) > 1:
                    reasons = _explicit_site_reasons(acq)
                    reasons.add("contradictory_attempt")
                    acq["ineligible_reasons"] = sorted(reasons)
                    if "interval_eligible" in acq:
                        acq["interval_eligible"] = False
                for st in unnamed_stubs:
                    _apply_site_stub_restrictions(acq, st)
        else:
            matched_stubs: list[Mapping[str, Any]] = []
            for st in stubs:
                st_aid = st.get("attempt_id")
                st_uid = st_aid if is_unique_attempt_id(st_aid) else None
                st_keys = _site_direct_digest_keys(st)
                if key in st_keys or (
                    st_uid is not None and not st_keys and allowed_rec.get(st_uid) == key
                ):
                    matched_stubs.append(st)
            if matched_stubs:
                distinct_c = set(stub_claimants_by_key.get(key, ()))
                for st in matched_stubs:
                    distinct_c.add(_site_claimant_key(st))
                if len(_collapse_site_claimants(distinct_c)) > 1:
                    reasons = _explicit_site_reasons(acq)
                    reasons.add("contradictory_attempt")
                    acq["ineligible_reasons"] = sorted(reasons)
                    if "interval_eligible" in acq:
                        acq["interval_eligible"] = False
                else:
                    for st in matched_stubs:
                        _apply_site_stub_restrictions(acq, st)

    # Same-physical-ID acquisition conflict check across combined rows + early_rows (never via
    # restriction-only linked_attempt_ids).
    acqs_by_uid: dict[str, list[dict[str, Any]]] = {}
    for merged in merged_by_key.values():
        auid = merged.get("attempt_id")
        if is_unique_attempt_id(auid):
            acqs_by_uid.setdefault(auid, []).append(merged)
    for same_uid_acqs in acqs_by_uid.values():
        if len(same_uid_acqs) <= 1:
            continue
        valid_cs: list[str] = []
        bad_c = False
        for a in same_uid_acqs:
            comp, invalid = _site_completion(a.get("completion"))
            if invalid:
                bad_c = True
            elif comp is not None:
                valid_cs.append(comp)
        worst_c = (
            "failed"
            if ("failed" in valid_cs or bad_c)
            else (max(valid_cs, key=_COMPLETION_ORDER.index) if valid_cs else None)
        )
        for a in same_uid_acqs:
            a_reasons = _explicit_site_reasons(a)
            a_reasons.add("contradictory_attempt")
            if worst_c is not None:
                a["completion"] = worst_c
            if bad_c:
                a_reasons.update({"unreconciled_attempt", "incomplete_run"})
            if a.get("completion") not in (None, "complete"):
                a_reasons.add("incomplete_run")
            a["ineligible_reasons"] = sorted(a_reasons)
            if "interval_eligible" in a:
                a["interval_eligible"] = False

    rows: list[Mapping[str, Any]] = []
    early: list[Mapping[str, Any]] = []
    for key, merged in merged_by_key.items():
        if not (
            _is_hardware_row(merged)
            and not _has_contradictory_source_type(merged)
            and not had_intra_bad[key]
            and publication_permitted(merged)
            and _site_completion(merged.get("completion"))[0] != "failed"
        ):
            continue
        if key in in_early:
            early.append(merged)
        else:
            rows.append(merged)

    all_hw = [*rows, *early]
    qualified_rows = [r for r in rows if _is_site_qualified(r)]
    count1 = sorted(
        {
            r["vendor"].strip()
            for r in all_hw
            if _is_site_hardware_scored(r)
            and publication_permitted(r)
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
            if (err := _site_row_validation_error(item)) is not None:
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
