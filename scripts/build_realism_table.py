"""Build the realism table from a folder of counts files and attempt records.

The table holds one row per scheduled run. Each row records the device, vendor,
technology, date, evidence class, split, fitted factors, TVD shift, held-out score,
and fit result. The script writes JSON and Markdown output:

    python scripts/build_realism_table.py COUNTS_FOLDER -o docs/realism/table
    python scripts/build_realism_table.py --early-rows docs/realism/table.json -o docs/realism/table
    python scripts/build_realism_table.py --demo          # rebuild docs/realism/demo.*
    python scripts/build_realism_table.py --demo --check  # exit 1 if the demo is out of date
    python scripts/build_realism_table.py COUNTS_FOLDER --include-unpermitted -o private/table

``-o docs/realism/table`` writes ``docs/realism/table.json`` and ``docs/realism/table.md``.
The public table holds only rows with publication permission. A new hardware row needs
``publication_permitted`` true in its attempt record or counts. ``--include-unpermitted``
writes the private inventory, and its Markdown still leaves out every row without permission.
The script loads ``<stem>.profile.json`` beside each counts file, or falls back to
the matching catalog calibration fingerprint.

The table stores no file name, job id, or raw task id. Each scored row uses the
original counts SHA-256 as its key, and failed attempts use structured reason codes.
Copies of one counts file give one row. Counts that ``select`` or ``split`` made from a
counts file in the folder give no row of their own.

The demo simulates counts from bundled profiles with known factors. Every demo row is
"simulated", and the status column gives the factors that the simulation used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noisevault as nv  # noqa: E402
from noisevault.compare import NOTE, Comparison, FactorResult, NoEstimate  # noqa: E402
from noisevault.counts import (  # noqa: E402
    _LINEAGE_DIGEST_KEYS,
    MeasuredCounts,
    SplitParams,
    _flipped_partition_sha256,
    counts_lineage,
    has_lineage_record,
    is_analytical_subset,
    lineage_digests,
    lineage_root,
    load_counts,
    plan,
    program_hash,
    simulate,
    split_params,
)
from noisevault.design import permute_circuits  # noqa: E402
from noisevault.errors import NoiseVaultError  # noqa: E402
from noisevault.profile import POOR_FIT_P_VALUE, ErrorFactor, Profile, iso_z  # noqa: E402
from noisevault.qualification import (  # noqa: E402
    Qualification,
    attempt_contradicts,
    is_missing_device,
    is_unique_attempt_id,
    more_restrictive,
    parse_attempt_status,
    parse_legacy_circuits,
    parse_planned_circuits,
    parse_utc_timestamp,
    publication_permitted,
    qualify_attempt,
    qualify_run,
    reconcile_publication_rows,
    row_restriction_groups,
    series_conflict,
    validate_saved_row_fields,
)
from noisevault.suite import TEST_SEED  # noqa: E402
from noisevault.suite import role as circuit_role  # noqa: E402

ScheduledRole = Literal["scheduled", "spare", "early", "trial", "unknown"]
_ROLES = ("scheduled", "spare", "early", "trial")
# Only scheduled and spare roles can enter Count 2. Trial rows enter neither count.
_CREDIT_ROLES = ("scheduled", "spare")
# Roles from the least to the most restrictive. A conflict keeps the most restrictive role.
_ROLE_ORDER: tuple[ScheduledRole, ...] = ("scheduled", "spare", "early", "trial", "unknown")
_COMPLETION_ORDER = ("complete", "partial", "failed")
_EVIDENCE_ORDER = ("A", "B", "C")
_BINDING_ORDER = ("bound", "transition", "inconclusive", "missing")
_ANCESTOR_LINEAGE_KEYS = (
    "root_counts_sha256",
    "parent_counts_sha256",
    "split_parent_sha256",
    "split_counts_sha256",
)
_SPLIT_META_KEYS = (
    "split_id",
    "partition",
    "split_parent_sha256",
    "split_fraction",
    "split_seed",
    "split_algorithm",
    "split_counts_sha256",
    "split_other_partition_sha256",
)
# Exact committed (run_counts, counts) pairs for the two historical November 2026 IBM runs whose
# fit_on == "train" row records the train-split digest in ``counts`` and full run in ``run_counts``.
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
# Fields that must agree between copies of one attempt record.
_IDENTITY_FIELDS = (
    "scheduled_role",
    "manifest_sha256",
    "slot_id",
    "device",
    "replaces_date",
    "device_arn",
    "profile_id",
    "profile_fingerprint",
    "raw_device_sha256",
    "pre_capture_sha256",
    "stable_device_sha256",
    "route",
    "total_requested_shots",
)
_DIGEST_IDENTITY_FIELDS = frozenset(
    {"manifest_sha256", "raw_device_sha256", "pre_capture_sha256", "stable_device_sha256"}
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# Calibration flags that must agree between copies of one attempt record. A missing flag is false.
_FLAG_FIELDS = ("calibration_fallback", "marked", "calibration_transition")
# The rule of the locked paired-test design of a paid series run. See scripts/run_on_braket.py.
SERIES_RULE = "nv_paid_series_1"
_HELD_OUT = ("test_near", "test_far")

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
_SAFE_DIGEST = re.compile(r"^(?:sha256:)?([0-9a-f]{64})$")


def counts_files(folder: Path) -> list[Path]:
    """The counts files in ``folder``, by name. AppleDouble files (``._*``) are not counts."""
    found = [*folder.glob("*.counts.json"), *folder.glob("*.counts.json.gz")]
    return sorted(p for p in found if not p.name.startswith("._"))


def attempt_files(folder: Path) -> list[Path]:
    """The attempt record files in ``folder``, by name. Skips AppleDouble files."""
    return sorted(p for p in folder.glob("*.attempt.json") if not p.name.startswith("._"))


def _read_json(path: Path, what: str) -> Any:
    """The JSON of ``path``. A file that is not JSON, or that names one key twice in one object,
    is an error, so a second value of a key never hides the first one."""
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise NoiseVaultError(f"could not read {what} from {path} ({exc})") from None


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """One JSON object, or ValueError when the object names one key twice."""
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} occurs twice in one object")
        found[key] = value
    return found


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
    scheduled_role: ScheduledRole = "unknown",
    replaces_date: str | None = None,
    attempt: Mapping[str, Any] | None = None,
    contradictory: bool = False,
    unreconciled: bool = False,
) -> dict[str, Any]:
    """Build one JSON table row keyed by original counts SHA-256 (``run_counts``).

    Hardware Class C rows strip confidence intervals and set ``p_value`` to None with no
    override. The row keeps every restriction of the counts and ``attempt``, of the
    comparison, and of a supplied ``qualification``. A supplied qualification can only add
    restrictions. A row with role "unknown" never qualifies. ``unreconciled`` marks a
    hardware run that no attempt record supports.

    The role of the counts and ``scheduled_role`` reconcile: the most restrictive role wins, and
    a difference marks the row contradictory. A scheduled or spare hardware run is unreconciled
    on every hardware route unless ``attempt`` names the physical run (see
    ``_has_physical_link``). A status or a manifest hash names no physical run. A Braket main
    run also needs the locked series record of its slot, in the counts and in ``attempt``.
    """
    profile = result.profile
    device = profile.device
    options = counts.execution.options
    factors_identified = isinstance(result.gates, ErrorFactor) and isinstance(
        result.readout, ErrorFactor
    )
    derived = qualify_run(
        counts,
        factors_identified=factors_identified,
        attempt=attempt,
    )
    qual = more_restrictive(more_restrictive(derived, result.qualification), qualification)

    recorded_role = options.get("scheduled_role")
    attempt_role = None if attempt is None else attempt.get("scheduled_role")
    for other_role in (recorded_role, attempt_role):
        if other_role is not None:
            resolved, _ = _resolve_role(other_role, scheduled_role)
            if scheduled_role != "unknown" and _canonical(other_role) != _canonical(scheduled_role):
                contradictory = True
            scheduled_role = resolved
    if (
        recorded_role is not None
        and attempt_role is not None
        and _canonical(recorded_role) != _canonical(attempt_role)
    ):
        contradictory = True
    row_source = counts.source
    row_device_type = qual.device_type
    if attempt is not None:
        att_src = attempt.get("source")
        att_dt = attempt.get("device_type")
        if _contradictory_source_type(attempt):
            contradictory = True
        if counts.source == "simulated" and (att_src == "hardware" or att_dt == "qpu"):
            row_source = "hardware"
            row_device_type = "qpu"
            contradictory = True
        elif counts.source == "hardware" and (att_src == "simulated" or att_dt == "simulator"):
            contradictory = True
    hardware_credit = row_source != "simulated" and scheduled_role in _CREDIT_ROLES
    if hardware_credit and (attempt is None or not _has_physical_link(counts, attempt)):
        unreconciled = True
    if (
        hardware_credit
        and row_device_type == "qpu"
        and qual.route.startswith("braket_")
        and not _series_locked(counts, attempt)
    ):
        unreconciled = True

    if attempt is not None and attempt.get("run_at") is not None:
        parsed_ra = _parse_utc(attempt["run_at"])
        if parsed_ra is None or parsed_ra != counts.run_at.astimezone(UTC):
            contradictory = True
    suppress = qual.suppress_inference or (row_device_type == "qpu" and qual.evidence_class == "C")
    ineligible = list(qual.ineligible_reasons)
    if scheduled_role == "unknown" and "unknown_cohort" not in ineligible:
        ineligible.append("unknown_cohort")
    if contradictory and "contradictory_attempt" not in ineligible:
        ineligible.append("contradictory_attempt")
    if unreconciled and "unreconciled_attempt" not in ineligible:
        ineligible.append("unreconciled_attempt")
    interval_eligible = (
        qual.interval_eligible
        and not suppress
        and scheduled_role in _CREDIT_ROLES
        and not contradictory
        and not unreconciled
    )

    gates = _factor(result.gates, strip_interval=suppress)
    readout = _factor(result.readout, strip_interval=suppress)
    p_value = None if suppress else _rounded(result.p_value)

    simulated_with = None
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
            "baseline": (
                "supplied_without_factors" if h.supplied_corrected else "unchanged_calibration"
            ),
            "circuits_scored": h.circuits_scored,
            "log_gain": _rounded(h.log_gain),
            "quadratic_gain": _rounded(h.quadratic_gain),
            "worst_ideal_error": _rounded(h.worst_ideal_error),
            "worst_ideal_circuit": h.worst_ideal_circuit,
        }

    has_link = attempt is not None and _has_physical_link(counts, attempt)
    att_valid_d, _ = _all_counts_claims(attempt) if attempt is not None else (set(), False)
    att_linked_d = set(_linked_counts_digests(attempt)) if attempt is not None else set()
    att_extra_d = (att_valid_d | att_linked_d) - {counts.sha256}
    att_has_inv = _has_invalid_claim_evidence(attempt)
    if att_extra_d or att_has_inv:
        if "contradictory_attempt" not in ineligible:
            ineligible.append("contradictory_attempt")
        ineligible.sort()
        interval_eligible = False
    att_perm = None if attempt is None else attempt.get("publication_permitted")
    if att_perm is True and (
        not has_link
        or (
            attempt is not None
            and not att_valid_d
            and (
                bool(att_extra_d)
                or att_has_inv
                or _attempt_identity_conflicts_with_counts(counts, attempt)
            )
        )
    ):
        att_perm = None
    permission = _resolve_permission(options.get("publication_permitted"), att_perm)
    cnt_uid = _unique_attempt_id(options)
    if has_link and attempt is not None and not att_has_inv:
        att_uid = _unique_attempt_id(attempt)
        resolved_aid: str | None = att_uid or cnt_uid or _safe_attempt_id(attempt)
    else:
        resolved_aid = cnt_uid
    built = {
        "device": profile.id,
        "vendor": device.vendor,
        "technology": device.technology,
        "date": f"{counts.run_at:%Y-%m-%d}",
        "run_at": iso_z(counts.run_at),
        "source": row_source,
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
        "attempt_id": resolved_aid,
        "count_origin": qual.count_origin,
        "evidence_class": qual.evidence_class,
        "route": qual.route,
        "device_type": row_device_type,
        "calibration_binding": qual.calibration_binding,
        "completion": qual.completion,
        "split_valid": qual.split_valid,
        "interval_eligible": interval_eligible,
        "ineligible_reasons": ineligible,
    }
    if att_extra_d:
        built["linked_counts_sha256"] = sorted(att_extra_d)
    if att_has_inv:
        built["has_invalid_counts_claim"] = True
    if attempt is not None:
        own_row_uid = _unique_attempt_id(built)
        att_uids = set(_saved_unique_ids(attempt))
        if att_uids - ({own_row_uid} if own_row_uid is not None else set()):
            built["linked_attempt_ids"] = sorted(
                att_uids | ({own_row_uid} if own_row_uid is not None else set())
            )
    if permission is not None:
        built["publication_permitted"] = permission
    return built


def _explicit_reasons(record: Mapping[str, Any]) -> set[str]:
    """Every non-empty string reason recorded in ``ineligible_reasons`` or ``ineligible_reason``."""
    found: set[str] = set()
    raw = record.get("ineligible_reasons")
    if isinstance(raw, list | tuple):
        for item in raw:
            if isinstance(item, str) and item:
                found.add(item)
    single = record.get("ineligible_reason")
    if isinstance(single, str) and single:
        found.add(single)
    return found


def _primary_digest(rec: Mapping[str, Any]) -> str | None:
    return _digest(rec.get("run_counts")) or _digest(rec.get("counts"))


def _own_acquisition_digests(rec: Mapping[str, Any]) -> set[str]:
    """The digests that belong to acquisition ``rec`` itself: primary ``run_counts`` (or ``counts``
    fallback) plus the exact historical train-split ``counts`` digest for the two committed
    ``fit_on == 'train'`` IBM rows."""
    run_d = _digest(rec.get("run_counts"))
    cnt_d = _digest(rec.get("counts"))
    primary = run_d or cnt_d
    if primary is None:
        return set()
    own = {primary}
    if (
        rec.get("fit_on") == "train"
        and run_d is not None
        and cnt_d is not None
        and (run_d, cnt_d) in _HISTORICAL_TRAIN_PAIRS
    ):
        own.add(cnt_d)
    return own


def _unnamed_sub_id(
    rec: Mapping[str, Any],
    origin: Mapping[str, Any] | None = None,
    *,
    is_raw: bool = False,
) -> str:
    """Canonical substitute ID string for an unnamed submission across raw attempts and stubs.

    Raw attempts (``origin is not None`` or ``is_raw=True``) always hash via ``_safe_attempt_id``
    even if carrying a legacy ``sha256:...`` attempt_id or an explicit ``no_counts`` reason so raw
    and saved forms always match. Saved stubs (``no_counts``) normalize valid 64-hex SHA-256
    substitute IDs before comparing. Legacy stubs lacking ``attempt_id`` use a deterministic
    metadata tag so keys remain homogeneously typed strings.
    """
    if origin is not None:
        return _safe_attempt_id(origin)
    if is_raw:
        return _safe_attempt_id(rec)
    if "no_counts" in _explicit_reasons(rec):
        raw_aid = rec.get("attempt_id")
        if raw_aid:
            if (canon := _digest(raw_aid)) is not None:
                return canon
            if isinstance(raw_aid, str):
                stripped = raw_aid.strip()
                if stripped.lower().startswith("sha256:"):
                    return "sha256:" + stripped[7:].lower()
                return stripped
            return str(_safe_key_part(raw_aid))
        return "meta:" + _canonical((rec.get("device"), rec.get("date"), rec.get("run_at")))
    return _safe_attempt_id(rec)


def _nonblank_str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _reconciled_attempt_ids(record: Mapping[str, Any]) -> list[str]:
    """Valid unique submission IDs recorded in ``reconciled_attempt_ids`` that also appear in
    ``linked_attempt_ids`` (used only to recognize already-counted ID-only claims on anonymous
    acquisitions, never for physical identity or positive permission)."""
    raw = record.get("reconciled_attempt_ids")
    if not isinstance(raw, list | tuple):
        return []
    linked = set(_saved_unique_ids(record))
    found: list[str] = []
    for item in raw:
        if is_unique_attempt_id(item) and item in linked and item not in found:
            found.append(item)
    return found


def _linked_attempt_ids_invalid(record: Mapping[str, Any]) -> bool:
    """True when ``linked_attempt_ids`` is present and is not a list/tuple of valid ``att_...``
    submission IDs."""
    raw = record.get("linked_attempt_ids")
    if raw is None:
        return False
    if not isinstance(raw, list | tuple):
        return True
    return any(not is_unique_attempt_id(item) for item in raw)


def _explicit_record_role(rec: Mapping[str, Any]) -> Any:
    """The explicit ``scheduled_role`` of ``rec``, or None when omitted or unspecified."""
    if rec.get("scheduled_role_unspecified") is True:
        return None
    raw = rec.get("scheduled_role")
    if raw is not None:
        return raw
    if "unknown_cohort" in _explicit_reasons(rec):
        return "unknown"
    return None


def _has_invalid_claim_evidence(record: Mapping[str, Any] | None) -> bool:
    """True when ``record`` carries any malformed direct digest, malformed ``linked_counts_sha256``
    or ``linked_attempt_ids`` field or element, or a truthy/non-boolean ``has_invalid_counts_claim``
    marker."""
    if record is None:
        return False
    raw_flag = record.get("has_invalid_counts_claim")
    flag_bad = raw_flag is not None and raw_flag is not False
    return (
        _all_counts_claims(record)[1]
        or _linked_counts_evidence(record)[1]
        or _linked_attempt_ids_invalid(record)
        or flag_bad
    )


def _explicit_record_completion(
    rec: Mapping[str, Any], origin: Mapping[str, Any] | None = None
) -> str | None:
    """Normalized explicit completion across ``rec`` and optional raw ``origin``, using the exact
    same status parser as ``qualify_attempt()``.

    Returns ``None`` when status/completion is omitted without an explicit ``incomplete_run``
    reason (or marked ``status_unspecified`` on a stub with no raw origin). Invalid non-null
    statuses normalize to ``"failed"`` so raw and saved copies agree on claimant identity.
    """
    src = origin if origin is not None else rec
    if origin is None and src.get("status_unspecified") is True:
        return None
    parsed_status, invalid_status = parse_attempt_status(src)
    if parsed_status is not None:
        return parsed_status
    if invalid_status:
        return "failed"
    if "incomplete_run" in _explicit_reasons(src):
        return "failed"
    return None


def _partition_unnamed_components(
    items: Sequence[Any],
    direct_fn: Any,
) -> list[tuple[tuple[str, ...], list[Any]]]:
    """Partition records sharing one unnamed substitute ID into connected components by overlapping
    non-empty direct digest sets. Disjoint direct digest sets stay separate; records with no direct
    digests form their own empty-digest component."""
    empty_items: list[Any] = []
    non_empty: list[tuple[Any, set[str]]] = []
    for item in items:
        ds = set(direct_fn(item))
        if not ds:
            empty_items.append(item)
        else:
            non_empty.append((item, ds))
    components: list[tuple[tuple[str, ...], list[Any]]] = []
    if empty_items:
        components.append(((), empty_items))
    if not non_empty:
        return components
    parent = list(range(len(non_empty)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for idx, (_, ds) in enumerate(non_empty):
        for d in ds:
            other = owner.setdefault(d, idx)
            parent[find(idx)] = find(other)
    by_root: dict[int, tuple[set[str], list[Any]]] = {}
    for idx, (item, ds) in enumerate(non_empty):
        root = find(idx)
        entry = by_root.setdefault(root, (set(), []))
        entry[0].update(ds)
        entry[1].append(item)
    for ds_union, grp_items in by_root.values():
        components.append((tuple(sorted(ds_union)), grp_items))
    components.sort(key=lambda pair: pair[0])
    return components


def _propagate_unspecified_restrictions(
    target: dict[str, Any],
    u_rec: Mapping[str, Any],
    *,
    u_origin: Mapping[str, Any] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> None:
    """Propagate every non-placeholder restriction (permission denial, linked IDs, restriction-link
    digests, invalid-claim state, explicit role, explicit hardware/source evidence, and explicit
    reasons) from an unspecified unnamed copy onto a surviving explicit target stub without copying
    positive permission or altering completion."""
    for src in (u_rec, u_origin):
        if src is None:
            continue
        p = src.get("publication_permitted")
        if p is not None and p is not True:
            target["publication_permitted"] = _resolve_permission(
                target.get("publication_permitted"), p
            )
    own_uid = _unique_attempt_id(target)
    extra_uids = set(_saved_unique_ids(u_rec))
    if u_origin is not None:
        extra_uids.update(_saved_unique_ids(u_origin))
    combined_uids = set(_saved_unique_ids(target)) | extra_uids
    if combined_uids - ({own_uid} if own_uid is not None else set()):
        target["linked_attempt_ids"] = sorted(
            combined_uids | ({own_uid} if own_uid is not None else set())
        )
    target_direct = _all_counts_claims(target)[0]
    u_direct = _submission_digests(u_rec, u_origin, extra_digests)
    u_links = set(_linked_counts_digests(u_rec))
    if u_origin is not None:
        u_links.update(_linked_counts_digests(u_origin))
    new_links = (set(_linked_counts_digests(target)) | u_links | u_direct) - target_direct
    if new_links:
        target["linked_counts_sha256"] = sorted(new_links)
    reasons = _explicit_reasons(target)
    if len(u_direct) > 1:
        reasons.add("contradictory_attempt")
    if _has_invalid_claim_evidence(u_rec) or _has_invalid_claim_evidence(u_origin):
        target["has_invalid_counts_claim"] = True
        reasons.add("contradictory_attempt")
    if _reconcile_source_and_type(target, u_rec, u_origin):
        reasons.add("contradictory_attempt")
    u_src = u_origin if u_origin is not None else u_rec
    u_src_reasons = _explicit_reasons(u_src)
    u_is_role_unspec = (u_origin is None and u_rec.get("scheduled_role_unspecified") is True) or (
        u_origin is not None
        and u_origin.get("scheduled_role") is None
        and "unknown_cohort" not in u_src_reasons
    )
    if not u_is_role_unspec:
        raw_u_role = (
            "unknown"
            if u_src.get("scheduled_role") is None and "unknown_cohort" in u_src_reasons
            else u_src.get("scheduled_role")
        )
        if raw_u_role is not None:
            if target.get("scheduled_role_unspecified") is True:
                new_role = _role(raw_u_role)
                target["scheduled_role"] = new_role
                target.pop("scheduled_role_unspecified", None)
                if new_role != "unknown":
                    reasons.discard("unknown_cohort")
                if raw_u_role not in _ROLES:
                    reasons.update({"contradictory_attempt", "unknown_cohort"})
            else:
                worst_role, role_conflict = _resolve_role(target.get("scheduled_role"), raw_u_role)
                target["scheduled_role"] = worst_role
                if role_conflict:
                    reasons.add("contradictory_attempt")
    bound = target.get("calibration_binding") == "bound"
    for src, is_orig in ((u_rec, False), (u_origin, True)):
        if src is None:
            continue
        is_stat_unspec = (not is_orig and src.get("status_unspecified") is True) or (
            is_orig
            and src.get("status") is None
            and src.get("completion") is None
            and "incomplete_run" not in _explicit_reasons(src)
        )
        is_rl_unspec = (not is_orig and src.get("scheduled_role_unspecified") is True) or (
            is_orig
            and src.get("scheduled_role") is None
            and "unknown_cohort" not in _explicit_reasons(src)
        )
        for reason in _explicit_reasons(src):
            if reason in _PRE_COUNTS_REASONS:
                continue
            if reason == "incomplete_run" and is_stat_unspec:
                continue
            if reason == "unknown_cohort" and is_rl_unspec:
                continue
            if reason == "calibration_missing" and bound:
                continue
            reasons.add(reason)
    if reasons or "ineligible_reasons" in target:
        target["ineligible_reasons"] = sorted(reasons)
    if "interval_eligible" in target and reasons:
        target["interval_eligible"] = False


def _claimant_key(
    rec: Mapping[str, Any],
    origin: Mapping[str, Any] | None = None,
    *,
    is_raw: bool = False,
) -> tuple[str, ...]:
    """Distinct submission key for counting claimants on an anonymous counts digest.

    Named submissions key by unique ``att_...`` ID. Unnamed submissions key by their canonical
    substitute ID plus explicit normalized completion (``""`` when unspecified).
    """
    uid = _unique_attempt_id(rec) or (_unique_attempt_id(origin) if origin is not None else None)
    if uid is not None:
        return ("uid", uid)
    return (
        "unnamed",
        _unnamed_sub_id(rec, origin, is_raw=is_raw),
        _explicit_record_completion(rec, origin) or "",
    )


def _collapse_claimant_keys(keys: set[tuple[str, ...]]) -> set[tuple[str, ...]]:
    """Collapse unspecified unnamed claimant keys (``("unnamed", sub_id, "")``) when one or more
    explicit completions exist for that ``sub_id``, so an unspecified copy neither joins distinct
    explicit completions nor creates an extra claimant."""
    explicit_by_sub: dict[str, set[str]] = {}
    for key in keys:
        if key[0] == "unnamed" and key[2]:
            explicit_by_sub.setdefault(key[1], set()).add(key[2])
    out: set[tuple[str, ...]] = set()
    for key in keys:
        if key[0] == "unnamed" and not key[2] and key[1] in explicit_by_sub:
            continue
        out.add(key)
    return out


def _set_stub_digests(
    target: dict[str, Any],
    direct_digests: set[str],
    linked_digests: set[str],
) -> None:
    """Store direct claims on a ``no_counts`` stub in ``counts_sha256`` (plus sorted
    ``extra_counts_sha256`` whenever >1 distinct direct claim exists) and keep restriction-only
    links strictly in ``linked_counts_sha256``."""
    direct_sorted = sorted(direct_digests)
    if direct_sorted:
        target["counts_sha256"] = direct_sorted[0]
        if len(direct_sorted) > 1:
            target["extra_counts_sha256"] = direct_sorted[1:]
        else:
            target.pop("extra_counts_sha256", None)
    else:
        target.pop("counts_sha256", None)
        target.pop("extra_counts_sha256", None)
    link_out = sorted(set(linked_digests) - set(direct_sorted))
    if link_out:
        target["linked_counts_sha256"] = link_out
    else:
        target.pop("linked_counts_sha256", None)


def attempt_row(
    attempt: Mapping[str, Any],
    *,
    extra_digests: Sequence[str] | set[str] | None = None,
    linked_digests: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Build a descriptive row for a scheduled date that produced no counts file.

    Stores structured ``ineligible_reasons`` only. Never stores raw task IDs or file paths.
    Direct counts claims stay in ``counts_sha256`` (plus ``extra_counts_sha256`` when more than
    one direct digest is claimed, with ``counts`` and ``run_counts`` left ``None`` so the row
    remains a ``no_counts`` stub), and restriction-only digests stay in ``linked_counts_sha256``.
    """
    qual = qualify_attempt(attempt)
    raw_date = attempt.get("date")
    raw_run_at = attempt.get("run_at")
    raw_planned_at = attempt.get("planned_at")
    if isinstance(raw_date, str) and len(raw_date) >= 10:
        day = raw_date[:10]
    else:
        day = "unknown"
        for ts_candidate in (raw_planned_at, raw_run_at):
            if (parsed_day := _parse_utc(ts_candidate)) is not None:
                day = parsed_day.date().isoformat()
                break
            if isinstance(ts_candidate, str) and len(ts_candidate) >= 10:
                day = ts_candidate[:10]
                break
    raw_role = attempt.get("scheduled_role")
    scheduled_role = _role(raw_role)
    replaces = attempt.get("replaces_date")
    replaces_date = replaces if isinstance(replaces, str) and len(replaces) >= 10 else None
    source = "simulated" if qual.device_type == "simulator" else "hardware"
    fields = qual.to_dict()
    if raw_role is not None and raw_role not in _ROLES:
        if "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    if scheduled_role == "unknown" and "unknown_cohort" not in fields["ineligible_reasons"]:
        fields["ineligible_reasons"].append("unknown_cohort")
    run_at_valid: str | None = None
    if raw_run_at is not None:
        if isinstance(raw_run_at, str) and _parse_utc(raw_run_at) is not None:
            run_at_valid = raw_run_at
        elif "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    planned_at_valid: str | None = None
    if raw_planned_at is not None:
        if isinstance(raw_planned_at, str) and _parse_utc(raw_planned_at) is not None:
            planned_at_valid = raw_planned_at
        elif "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    raw_profile_id = attempt.get("profile_id")
    profile_id_valid: str | None = None
    if raw_profile_id is not None:
        if isinstance(raw_profile_id, str) and _device_norm(raw_profile_id) is not None:
            profile_id_valid = raw_profile_id.strip()
        elif "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    raw_profile_fp = attempt.get("profile_fingerprint")
    profile_fp_valid: str | None = None
    if raw_profile_fp is not None:
        if (norm_fp := _fingerprint_digest(raw_profile_fp)) is not None:
            profile_fp_valid = norm_fp
        elif "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    raw_device = attempt.get("device")
    if is_missing_device(raw_device):
        device_str = "unknown"
    elif isinstance(raw_device, str):
        device_str = raw_device.strip()
    else:
        device_str = str(raw_device)
        if "contradictory_attempt" not in fields["ineligible_reasons"]:
            fields["ineligible_reasons"].append("contradictory_attempt")
    fields["ineligible_reasons"] = sorted(set(fields["ineligible_reasons"]))
    explicit_reasons = _explicit_reasons(attempt)
    status_omitted = (
        attempt.get("status") is None
        and attempt.get("completion") is None
        and "incomplete_run" not in explicit_reasons
    )
    role_omitted = raw_role is None and "unknown_cohort" not in explicit_reasons
    source_omitted = attempt.get("source") is None and attempt.get("device_type") is None
    permission = _resolve_permission(attempt.get("publication_permitted"))
    built: dict[str, Any] = {
        "device": device_str,
        "vendor": attempt.get("vendor"),
        "technology": str(attempt.get("technology") or "other"),
        "date": day,
        "run_at": run_at_valid,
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
        **fields,
    }
    if planned_at_valid is not None:
        built["planned_at"] = planned_at_valid
    if profile_id_valid is not None:
        built["profile_id"] = profile_id_valid
    if profile_fp_valid is not None:
        built["profile_fingerprint"] = profile_fp_valid
    direct_digests, has_invalid = _all_counts_claims(attempt)
    if extra_digests:
        for item in extra_digests:
            if (d := _digest(item)) is not None:
                direct_digests.add(d)
    link_pool = set(_linked_counts_digests(attempt))
    if linked_digests:
        for item in linked_digests:
            if (d := _digest(item)) is not None:
                link_pool.add(d)
    _set_stub_digests(built, direct_digests, link_pool)
    own_uid = _unique_attempt_id(built)
    linked_uids = set(_saved_unique_ids(attempt))
    if linked_uids - ({own_uid} if own_uid is not None else set()):
        built["linked_attempt_ids"] = sorted(
            linked_uids | ({own_uid} if own_uid is not None else set())
        )
    if has_invalid or _has_invalid_claim_evidence(attempt):
        built["has_invalid_counts_claim"] = True
    if status_omitted and built.get("completion") == "failed":
        built["status_unspecified"] = True
    if role_omitted and scheduled_role == "unknown":
        built["scheduled_role_unspecified"] = True
    if source_omitted and source == "hardware" and built.get("device_type") == "qpu":
        built["source_unspecified"] = True
    if permission is not None:
        built["publication_permitted"] = permission
    return built


def _resolve_missing_stub_devices(rows: Sequence[dict[str, Any]]) -> None:
    """Fill missing/``unknown`` device metadata on stubs directly claiming a single unambiguous
    acquisition digest whose acquisition has a known device. Preserves explicit device conflicts
    and never assigns a device from restriction-only ``linked_counts_sha256``."""
    acq_by_digest: dict[str, dict[str, Any]] = {}
    ambig_device: set[str] = set()
    for r in rows:
        if not _is_saved_acquisition(r):
            continue
        dev = r.get("device")
        if not isinstance(dev, str) or not dev.strip() or dev.strip().lower() == "unknown":
            continue
        if (d := _primary_digest(r)) is None:
            continue
        prev = acq_by_digest.get(d)
        if prev is not None and _device_norm(prev.get("device")) != _device_norm(dev):
            ambig_device.add(d)
        else:
            acq_by_digest[d] = r
    for r in rows:
        if _is_saved_acquisition(r):
            continue
        dev_s = _nonblank_str(r.get("device"))
        if dev_s is not None and dev_s.lower() != "unknown":
            continue
        direct_ds = _all_counts_claims(r)[0]
        rc = _digest(r.get("run_counts"))
        if rc is not None:
            d = rc
        elif len(direct_ds) == 1:
            (d,) = direct_ds
        else:
            continue
        if d in ambig_device or d not in acq_by_digest:
            continue
        acq = acq_by_digest[d]
        r["device"] = acq["device"]
        if _nonblank_str(r.get("vendor")) is None and acq.get("vendor") is not None:
            r["vendor"] = acq["vendor"]
        if _nonblank_str(r.get("technology")) in (None, "other") and acq.get("technology"):
            r["technology"] = acq["technology"]


def _merge_cross_list_acquisitions(
    rows: Sequence[Mapping[str, Any]],
    early_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconcile permissions, hardware evidence, matched stub restrictions, and same-physical-ID
    conflicts across ``rows`` and ``early_rows``, merging acquisitions that appear in both lists
    with ``early_rows`` precedence before filtering."""
    main, early = _reconciled(rows, early_rows)
    if _apply_direct_hardware_closure([*main, *early]):
        main, early = _reconciled(main, early)
    # Capture ID-only submission evidence BEFORE ``_unique_rows`` merges stub copies so direct
    # reports distinguish genuine un-reconcilable ID-only conflicts from pure exact-digest
    # conflicts (policy U1).
    pre_merge_id_only_uids = {
        uid
        for r in (*main, *early)
        if not _is_saved_acquisition(r)
        and (uid := _unique_attempt_id(r)) is not None
        and (not _all_counts_claims(r)[0] or r.get("has_unresolved_id_only") is True)
    }
    main_dedup = _unique_rows(main)
    early_dedup = _unique_rows(early)

    def _is_unnamed_stub(r: Mapping[str, Any]) -> bool:
        return (
            not (
                ("no_counts" not in _explicit_reasons(r))
                and (r.get("run_counts") is not None or r.get("counts") is not None)
            )
            and _unique_attempt_id(r) is None
        )

    early_keys: dict[tuple[Any, ...], list[int]] = {}
    for idx, r in enumerate(early_dedup):
        early_keys.setdefault(_row_key(r), []).append(idx)
    overlapping_keys: set[tuple[Any, ...]] = set()
    main_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in main_dedup:
        k = _row_key(r)
        if k in early_keys:
            overlapping_keys.add(k)
            main_by_key.setdefault(k, []).append(r)
    if overlapping_keys:
        for k in overlapping_keys:
            indices = early_keys[k]
            combined = [*(early_dedup[i] for i in indices), *main_by_key[k]]
            merged = _unique_rows(combined)[0]
            early_dedup[indices[0]] = merged
            for extra_i in indices[1:]:
                early_dedup[extra_i] = merged
        early_dedup = _unique_rows(early_dedup)
        main_dedup = [r for r in main_dedup if _row_key(r) not in overlapping_keys]
    early_unnamed_subs = {_unnamed_sub_id(r) for r in early_dedup if _is_unnamed_stub(r)}
    shared_unnamed_subs = {
        _unnamed_sub_id(r) for r in main_dedup if _is_unnamed_stub(r)
    } & early_unnamed_subs
    if shared_unnamed_subs:
        kept_main = [
            r
            for r in main_dedup
            if not (_is_unnamed_stub(r) and _unnamed_sub_id(r) in shared_unnamed_subs)
        ]
        kept_early = [
            r
            for r in early_dedup
            if not (_is_unnamed_stub(r) and _unnamed_sub_id(r) in shared_unnamed_subs)
        ]
        for sub_id in sorted(shared_unnamed_subs):
            tagged = [
                *(
                    ("early", r)
                    for r in early_dedup
                    if _is_unnamed_stub(r) and _unnamed_sub_id(r) == sub_id
                ),
                *(
                    ("main", r)
                    for r in main_dedup
                    if _is_unnamed_stub(r) and _unnamed_sub_id(r) == sub_id
                ),
            ]
            for _, comp in _partition_unnamed_components(
                tagged, lambda pair: _all_counts_claims(pair[1])[0]
            ):
                merged_comp = _unique_rows([r for _, r in comp])
                if any(src == "early" for src, _ in comp):
                    kept_early.extend(merged_comp)
                else:
                    kept_main.extend(merged_comp)
        main_dedup, early_dedup = kept_main, kept_early
    _apply_direct_report_stub_restrictions(
        main_dedup, early_dedup, pre_merge_id_only_uids=pre_merge_id_only_uids
    )
    _reconcile_same_id_acquisitions(
        [r for r in (*main_dedup, *early_dedup) if _is_saved_acquisition(r)]
    )
    if _apply_direct_hardware_closure([*main_dedup, *early_dedup]):
        main_dedup, early_dedup = _reconciled(main_dedup, early_dedup)
    return main_dedup, early_dedup


def reconcile_direct_report_rows(
    rows: Sequence[Mapping[str, Any]],
    early_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared direct-report reconciliation used by ``summary_counts``, ``markdown``, and
    ``scripts/build_site.py`` so every report derives its rows, hardware closure, stub
    restrictions, and same-physical-ID checks from one implementation."""
    return _merge_cross_list_acquisitions(rows, early_rows)


def site_hardware_rows(
    rows: Sequence[Mapping[str, Any]],
    early_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Permitted non-failed hardware acquisitions for ``scripts/build_site.py``, reconciled with
    the exact same rules as ``summary_counts`` and ``markdown``."""
    main_dedup, early_dedup = reconcile_direct_report_rows(rows, early_rows)

    def _keep_hw(r: Mapping[str, Any]) -> bool:
        if not _is_acquired(r):
            return False
        digest = r["run_counts"] if r.get("run_counts") is not None else r.get("counts")
        if not (isinstance(digest, str) and digest.strip()):
            return False
        return (
            _device_type(r) == "qpu"
            and r.get("source") != "simulated"
            and not _contradictory_source_type(r)
            and _is_permitted(r)
        )

    return [r for r in main_dedup if _keep_hw(r)], [r for r in early_dedup if _keep_hw(r)]


def summary_counts(
    rows: Sequence[Mapping[str, Any]],
    early_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compute deduplicated Count 1, Count 2, and per-device tallies.

    ``attempted`` counts every attempt, also a failed attempt without counts. The dates and runs
    count acquisitions only, so a failed attempt adds no run and no run date.
    """
    main_only, early_dedup = reconcile_direct_report_rows(rows, early_rows)
    main_display, early_display = _without_superseded_stubs(main_only, early_dedup)
    all_rows = _unique_rows([*main_display, *early_display])
    _resolve_missing_stub_devices(all_rows)

    count_1_vendors = sorted(
        {
            v
            for r in all_rows
            if _is_hardware_scored(r)
            and _is_permitted(r)
            and (v := _nonblank_str(r.get("vendor"))) is not None
        }
    )
    qualified_main = [r for r in main_display if _is_qualified(r)]
    count_2_vendors = sorted(
        {v for r in qualified_main if (v := _nonblank_str(r.get("vendor"))) is not None}
    )
    count_2_devices = sorted(
        {d for r in qualified_main if (d := _nonblank_str(r.get("device"))) is not None}
    )
    count_2_technologies = sorted(
        {t for r in qualified_main if (t := _nonblank_str(r.get("technology"))) is not None}
    )

    by_device: dict[str, list[Mapping[str, Any]]] = {}
    for r in all_rows:
        by_device.setdefault(_nonblank_str(r.get("device")) or "unknown", []).append(r)
    qualified_main_by_device: dict[str, list[Mapping[str, Any]]] = {}
    for r in qualified_main:
        qualified_main_by_device.setdefault(_nonblank_str(r.get("device")) or "unknown", []).append(
            r
        )

    per_device: dict[str, dict[str, int]] = {}
    for device in sorted(by_device):
        group = by_device[device]
        direct_stubs_by_d: dict[str, int] = {}
        persisted_ambig_digests: set[str] = set()
        for r in group:
            if _is_saved_acquisition(r):
                continue
            direct_ds = _all_counts_claims(r)[0]
            rc = _digest(r.get("run_counts"))
            if rc is not None:
                persisted_ambig_digests.add(rc)
                direct_stubs_by_d[rc] = direct_stubs_by_d.get(rc, 0) + 1
            elif len(direct_ds) == 1:
                (only_d,) = direct_ds
                direct_stubs_by_d[only_d] = direct_stubs_by_d.get(only_d, 0) + 1
        overlapped_anons = [
            r
            for r in group
            if _is_saved_acquisition(r)
            and _unique_attempt_id(r) is None
            and (d := _primary_digest(r)) is not None
            and direct_stubs_by_d.get(d, 0) >= 1
            and (
                r.get("ambiguous_claimants") is True
                or d in persisted_ambig_digests
                or direct_stubs_by_d.get(d, 0) >= 2
            )
        ]
        anon_overlap = len(overlapped_anons)
        anon_spare_overlap = sum(1 for r in overlapped_anons if r.get("scheduled_role") == "spare")
        acquired = sum(1 for r in group if _is_acquired(r))
        qualified = qualified_main_by_device.get(device, [])
        per_device[device] = {
            "attempted": max(acquired, len(group) - anon_overlap),
            "acquired": acquired,
            "scored": sum(1 for r in group if _is_hardware_scored(r)),
            "permitted": sum(1 for r in group if _is_hardware_scored(r) and _is_permitted(r)),
            "qualified": len(qualified),
            "two_sided": sum(1 for r in qualified if _interval_sides(r) == "two_sided"),
            "one_sided": sum(1 for r in qualified if _interval_sides(r) == "one_sided"),
            "spare": max(
                0,
                sum(1 for r in group if r.get("scheduled_role") == "spare") - anon_spare_overlap,
            ),
            "distinct_dates": len(_run_dates(group)),
            "distinct_runs": acquired,
        }

    return {
        "count_1_vendors": len(count_1_vendors),
        "count_1_vendor_names": count_1_vendors,
        "count_2_vendors": len(count_2_vendors),
        "count_2_vendor_names": count_2_vendors,
        "count_2_devices": len(count_2_devices),
        "count_2_technologies": len(count_2_technologies),
        "distinct_dates": len(_run_dates(all_rows)),
        "distinct_runs": sum(1 for r in all_rows if _is_acquired(r)),
        "distinct_devices": len(by_device),
        "distinct_vendors": len(
            {v for r in all_rows if (v := _nonblank_str(r.get("vendor"))) is not None}
        ),
        "per_device": per_device,
    }


def build(
    folder: Path | None,
    *,
    attempts: Sequence[Mapping[str, Any]] | None = None,
    early_rows: Sequence[Mapping[str, Any]] = (),
    include_unpermitted: bool = False,
) -> dict[str, Any]:
    """Fit ``nv compare`` on counts files and merge attempt records in ``folder``.

    Exact copies of a counts file, ``.gz`` or renamed, give one row. Counts that ``select`` or
    ``split`` made give no row when their original is in ``folder``. Without the original,
    only the attempt record of the original gives a row, and that row holds no counts.

    The public output builds ``rows``, ``early_rows`` and ``summary`` from the permitted set
    alone. Pass ``include_unpermitted=True`` to keep the full private inventory in the JSON
    output and its summary.
    """
    present = folder is not None and folder.is_dir()
    paths = counts_files(folder) if present else []
    disk_attempts = (
        [_read_json(p, "an attempt record") for p in attempt_files(folder)] if present else []
    )
    # Every original copy of every attempt record stays a source of permissions and links. A
    # merge keeps only one counts digest of copies that disagree, so it is for display only.
    raw_attempts = [
        dict(item) for item in [*disk_attempts, *(attempts or ())] if isinstance(item, Mapping)
    ]
    if not paths and not raw_attempts and not early_rows:
        raise NoiseVaultError(
            f"no counts files in {folder}", hint="give a folder with .counts.json files"
        )
    saved = [_with_digests(r) for r in early_rows]
    # Collect explicit hardware evidence from all validated direct claims BEFORE _unique_rows
    # moves or merges records.
    pre_explicit_hw_digests: set[str] = set()
    for rec in (*saved, *raw_attempts):
        if _has_explicit_hardware_evidence(rec):
            pre_explicit_hw_digests.update(_all_counts_claims(rec)[0])

    copies: dict[str, list[Path]] = {}
    loaded: dict[str, MeasuredCounts] = {}
    for path in paths:
        counts = load_counts(path)
        loaded.setdefault(counts.sha256, counts)
        copies.setdefault(counts.sha256, []).append(path)
    originals = {sha: c for sha, c in loaded.items() if not is_analytical_subset(c)}
    roots: dict[str, str] = {sha: sha for sha in originals}
    for sha, counts in loaded.items():
        lineage = counts_lineage(counts)
        if lineage is not None:
            roots[sha] = lineage["root_counts_sha256"]
        elif is_analytical_subset(counts):
            roots[sha] = lineage_root(counts) or sha
    saved_stubs_pre = [s for s in saved if not _is_saved_acquisition(s)]
    saved_acqs_pre = [s for s in saved if _is_saved_acquisition(s)]
    (
        all_attempts,
        attempt_digests,
        sources_by_merged,
        retired_raw_placeholders,
        retired_saved_placeholders,
    ) = _distinct_attempts_with_digests(
        raw_attempts,
        saved_stubs=saved_stubs_pre,
        saved_acqs=saved_acqs_pre,
    )
    retired_saved_indices = {
        idx for idx, s_row in enumerate(saved) if id(s_row) in retired_saved_placeholders
    }
    # Build one common ID-to-root collision inventory across ALL loaded counts (including
    # analytical subsets, chasing ancestor chains with cycle detection, verifying loaded split
    # halves safely, and checking resolved originals), ALL saved acquisitions (including
    # linked_attempt_ids), and ALL raw attempts (running the same subset checks when a raw claim
    # targets a loaded subset and flagging any malformed claim or cycle), so an ID-only positive
    # permission never publishes or qualifies a colliding submission ID.
    digests_by_aid: dict[str, set[str]] = {}
    ambiguous_ids: set[str] = set()
    for sha, c_obj in loaded.items():
        if (uid := _unique_attempt_id(c_obj.execution.options)) is None:
            continue
        if not is_analytical_subset(c_obj):
            digests_by_aid.setdefault(uid, set()).add(sha)
        else:
            _record_subset_identity(
                uid, c_obj, roots, loaded, originals, digests_by_aid, ambiguous_ids
            )
    invalid_claim_uids: set[str] = set()
    own_uid_linked_ids: dict[str, set[str]] = {}
    own_uid_digests: dict[str, set[str]] = {}
    own_uid_invalid: set[str] = set()
    unnamed_link_records: list[tuple[set[str], set[str], bool]] = []
    unnamed_non_acq_by_sub: dict[str, list[Mapping[str, Any]]] = {}
    for is_raw_rec, rec in (
        *((False, r) for r in saved),
        *((True, r) for r in raw_attempts),
    ):
        valid_c, _ = _all_counts_claims(rec)
        all_rec_digests = valid_c | set(_linked_counts_digests(rec))
        rec_inv = _has_invalid_claim_evidence(rec)
        own_uid = _unique_attempt_id(rec)
        uids = set(_saved_unique_ids(rec))
        if own_uid is not None:
            own_uid_linked_ids.setdefault(own_uid, set()).update(uids | {own_uid})
            own_uid_digests.setdefault(own_uid, set()).update(all_rec_digests)
            if rec_inv:
                own_uid_invalid.add(own_uid)
        elif not is_raw_rec and _is_saved_acquisition(rec):
            if uids:
                unnamed_link_records.append((uids, all_rec_digests, rec_inv))
        else:
            unnamed_non_acq_by_sub.setdefault(_unnamed_sub_id(rec, is_raw=is_raw_rec), []).append(
                rec
            )
    # Aggregate restriction evidence across copies of each unnamed submission component before
    # evaluating ID-only collisions, keeping disjoint direct-claim components separate.
    for sub_id in sorted(unnamed_non_acq_by_sub):
        for _, comp_items in _partition_unnamed_components(
            unnamed_non_acq_by_sub[sub_id], lambda r: _all_counts_claims(r)[0]
        ):
            comp_uids: set[str] = set()
            comp_digests: set[str] = set()
            comp_inv = False
            for item in comp_items:
                comp_uids.update(_saved_unique_ids(item))
                comp_digests.update(_all_counts_claims(item)[0])
                comp_digests.update(_linked_counts_digests(item))
                if _has_invalid_claim_evidence(item):
                    comp_inv = True
            if comp_uids:
                unnamed_link_records.append((comp_uids, comp_digests, comp_inv))
    for own_uid, target_uids in own_uid_linked_ids.items():
        for d in own_uid_digests.get(own_uid, ()):
            sub_obj = loaded.get(d)
            if sub_obj is not None and is_analytical_subset(sub_obj):
                for uid in target_uids:
                    _record_subset_identity(
                        uid, sub_obj, roots, loaded, originals, digests_by_aid, ambiguous_ids
                    )
            else:
                resolved, cycled = _resolve_root(d, roots)
                for uid in target_uids:
                    if cycled or resolved is None:
                        ambiguous_ids.add(uid)
                    else:
                        digests_by_aid.setdefault(uid, set()).add(resolved)
        if own_uid in own_uid_invalid:
            ambiguous_ids.update(target_uids)
            invalid_claim_uids.add(own_uid)
    for target_uids, rec_digests, rec_inv in unnamed_link_records:
        for d in rec_digests:
            sub_obj = loaded.get(d)
            if sub_obj is not None and is_analytical_subset(sub_obj):
                for uid in target_uids:
                    _record_subset_identity(
                        uid, sub_obj, roots, loaded, originals, digests_by_aid, ambiguous_ids
                    )
            else:
                resolved, cycled = _resolve_root(d, roots)
                for uid in target_uids:
                    if cycled or resolved is None:
                        ambiguous_ids.add(uid)
                    else:
                        digests_by_aid.setdefault(uid, set()).add(resolved)
        if rec_inv:
            ambiguous_ids.update(target_uids)
    # Propagate loaded original/subset collision evidence across linked unique IDs to a fixed point
    # (collision check only; never confers positive permission).
    prop_changed = True
    while prop_changed:
        prop_changed = False
        for own_uid, target_uids in own_uid_linked_ids.items():
            src_digests = digests_by_aid.get(own_uid, set())
            src_ambig = own_uid in ambiguous_ids
            for uid in target_uids:
                if src_digests:
                    dest = digests_by_aid.setdefault(uid, set())
                    before = len(dest)
                    dest.update(src_digests)
                    if len(dest) != before:
                        prop_changed = True
                if src_ambig and uid not in ambiguous_ids:
                    ambiguous_ids.add(uid)
                    prop_changed = True
    ambiguous_ids |= {uid for uid, ds in digests_by_aid.items() if len(ds) > 1}

    # Resolve verified physical submission IDs from loaded originals and pre-compute actual saved
    # claimant keys (named AND unnamed) and complete physical-ID / direct-claim indices BEFORE
    # selecting live attempts, so anonymous originals never receive a physical ID already owned by
    # another acquisition (live or saved) and use the exact same ambiguity rule across raw and
    # saved claimants.
    verified_orig_uid: dict[str, str] = {}
    pre_physical_digests_by_uid: dict[str, set[str]] = {}
    for sha, orig_obj in originals.items():
        if (ouid := _unique_attempt_id(orig_obj.execution.options)) is not None:
            verified_orig_uid[sha] = ouid
            pre_physical_digests_by_uid.setdefault(ouid, set()).add(sha)
    saved_pre_stub_claimant_keys: dict[str, set[tuple[Any, ...]]] = {}
    saved_pre_all_stub_uids: set[str] = set()
    saved_pre_acq_own_keys: dict[str, set[tuple[Any, ...]]] = {}
    saved_pre_persisted_unnamed: set[str] = set()
    for s_idx, s_row in enumerate(saved):
        if _is_saved_acquisition(s_row):
            s_uid = _unique_attempt_id(s_row)
            if s_uid is not None and (sd := _primary_digest(s_row)) is not None:
                saved_pre_acq_own_keys.setdefault(sd, set()).add(("uid", s_uid))
                pre_physical_digests_by_uid.setdefault(s_uid, set()).add(sd)
        else:
            direct_s = _all_counts_claims(s_row)[0]
            if s_idx not in retired_saved_indices:
                ckey = _claimant_key(s_row)
                s_uid = _unique_attempt_id(s_row)
                if s_uid is not None:
                    saved_pre_all_stub_uids.add(s_uid)
                if direct_s:
                    for sd in direct_s:
                        saved_pre_stub_claimant_keys.setdefault(sd, set()).add(ckey)
            if (
                _unique_attempt_id(s_row) is None
                and (rc := _digest(s_row.get("run_counts"))) is not None
            ):
                saved_pre_persisted_unnamed.add(rc)
    (
        direct_claims_by_uid,
        pre_sub_invalid_uids,
        pre_sub_copies_by_uid,
        pre_sub_devices_by_uid,
    ) = _summarize_named_submissions(
        (*raw_attempts, *saved_stubs_pre), invalid_seed=invalid_claim_uids
    )

    linked, contradictory, unlinked, design_only = _link_attempts(
        all_attempts, originals, roots, extra_digests=attempt_digests
    )
    rows: list[dict[str, Any]] = []
    # The attempt record of each row: the attempt of an attempt row, the selected claim of a
    # counts row, or None.
    origins: list[Mapping[str, Any] | None] = []
    live_ambiguous_anon_digests: set[str] = set()
    ambiguous_role_live: set[int] = set()
    live_has_own_named_claim: set[int] = set()
    live_n3a_active: set[int] = set()
    for sha in sorted(originals):
        counts = originals[sha]
        found = linked.get(sha, [])
        active_found = [item for item in found if id(item) not in retired_raw_placeholders]
        retired_found = [item for item in found if id(item) in retired_raw_placeholders]
        options = counts.execution.options
        cnt_uid = verified_orig_uid.get(sha)
        unnamed_claims: list[dict[str, Any]] = []
        is_ambig_anon = False
        n3a_conflict = False
        own_claims: list[dict[str, Any]] = []
        if cnt_uid is not None:
            own_claims = [item for item in active_found if _unique_attempt_id(item) == cnt_uid]
            unnamed_claims = [item for item in active_found if _unique_attempt_id(item) is None]
            foreign_claims = [
                item
                for item in active_found
                if (u := _unique_attempt_id(item)) is not None and u != cnt_uid
            ]
            saved_stub_keys_for_sha = saved_pre_stub_claimant_keys.get(sha, set())
            saved_keys_for_sha = saved_stub_keys_for_sha | saved_pre_acq_own_keys.get(sha, set())
            saved_foreign_uids = {
                key[1] for key in saved_keys_for_sha if key[0] == "uid" and key[1] != cnt_uid
            }
            # Count actual saved submission stubs (direct on any digest or ID-only, strictly
            # valid physical stub IDs) as own named claims for N3-A, never a duplicate saved copy
            # of the same original acquisition.
            saved_has_own = (
                "uid",
                cnt_uid,
            ) in saved_stub_keys_for_sha or cnt_uid in saved_pre_all_stub_uids
            saved_unnamed_keys = {key for key in saved_stub_keys_for_sha if key[0] == "unnamed"}
            all_unnamed_keys = _collapse_claimant_keys(
                {_claimant_key(u, is_raw=True) for u in unnamed_claims} | saved_unnamed_keys
            )
            has_own_claim = bool(own_claims) or saved_has_own
            n3a_conflict = bool(all_unnamed_keys) and (
                has_own_claim or len(all_unnamed_keys) > 1 or sha in saved_pre_persisted_unnamed
            )
            if len(own_claims) == 1:
                attempt = own_claims[0]
            elif not own_claims and not n3a_conflict and len(unnamed_claims) == 1:
                attempt = unnamed_claims[0]
            else:
                attempt = None
            extra_claims = [
                item
                for item in active_found
                if item is not attempt and _unique_attempt_id(item) != cnt_uid
            ]
        else:
            foreign_claims = []
            saved_foreign_uids = set()
            raw_claim_keys = {_claimant_key(item, is_raw=True) for item in active_found}
            saved_claim_keys = saved_pre_stub_claimant_keys.get(
                sha, set()
            ) | saved_pre_acq_own_keys.get(sha, set())
            resolved_keys = _collapse_claimant_keys(raw_claim_keys | saved_claim_keys)
            is_ambig_anon = len(resolved_keys) > 1
            if is_ambig_anon:
                live_ambiguous_anon_digests.add(sha)
                attempt = None
                extra_claims = list(active_found)
            else:
                attempt = active_found[0] if len(active_found) == 1 else None
                extra_claims = []
        raw_sources = [src for item in found for src in sources_by_merged.get(id(item), (item,))]
        # Each other attempt that claims these counts stays in the inventory as an attempt.
        for extra in extra_claims:
            _flag(extra, "contradictory_attempt")
            extra_row = attempt_row(extra, extra_digests=attempt_digests.get(id(extra)))
            if cnt_uid is not None and _unique_attempt_id(extra) is None and n3a_conflict:
                extra_row["run_counts"] = sha
            rows.append(extra_row)
            origins.append(extra)
        role, role_conflict = _resolve_role(
            options.get("scheduled_role"),
            None if attempt is None else attempt.get("scheduled_role"),
        )
        raw_replaces = (
            attempt.get("replaces_date")
            if attempt is not None and attempt.get("replaces_date") is not None
            else options.get("replaces_date")
        )
        id_collision = any(
            not _all_counts_claims(src)[0] and _unique_attempt_id(src) in ambiguous_ids
            for src in raw_sources
        )
        selected_uids = {
            u
            for u in (cnt_uid, None if attempt is None else _unique_attempt_id(attempt))
            if u is not None
        }
        claim_conflict = any(u in invalid_claim_uids for u in selected_uids)
        conflict = (
            sha in contradictory
            or len(active_found) > 1
            or is_ambig_anon
            or n3a_conflict
            or bool(foreign_claims)
            or bool(saved_foreign_uids)
            or role_conflict
            or id_collision
            or claim_conflict
            or (attempt is not None and _conflicts(counts, roots[sha], attempt))
        )
        result = _profile_for_copies(copies[sha], counts).compare(counts)
        role_unknown_from_ambiguity = (
            (len(found) > 1 or is_ambig_anon) and attempt is None
        ) and options.get("scheduled_role") is not None
        effective_role: ScheduledRole = (
            "unknown"
            if (len(found) > 1 and attempt is None and not is_ambig_anon)
            or (conflict and options.get("scheduled_role") is None)
            else role
        )
        if is_ambig_anon and options.get("scheduled_role") is None:
            role_unknown_from_ambiguity = True
        built = row(
            counts,
            result,
            scheduled_role=effective_role,
            replaces_date=(
                raw_replaces if isinstance(raw_replaces, str) and len(raw_replaces) >= 10 else None
            ),
            attempt=attempt,
            contradictory=conflict,
            unreconciled=(attempt is None or sha in design_only) and counts.source != "simulated",
        )
        # Reconcile source/device_type against every raw source claiming this original so a
        # hardware claim never stays default-permitted under a simulated counts label.
        if counts.source == "simulated" and any(
            src.get("source") == "hardware" or src.get("device_type") == "qpu"
            for src in raw_sources
        ):
            built["source"] = "hardware"
            built["device_type"] = "qpu"
            reasons_b = list(built.get("ineligible_reasons") or ())
            if "contradictory_attempt" not in reasons_b:
                reasons_b.append("contradictory_attempt")
            built["ineligible_reasons"] = sorted(reasons_b)
            built["interval_eligible"] = False
            if _is_class_c_hardware(built):
                built["p_value"] = None
                for axis in ("gates", "readout"):
                    factor = built.get(axis)
                    if isinstance(factor, Mapping) and "not_identified" not in factor:
                        built[axis] = {**factor, "low": None, "high": None, "bound": None}
        # For a named original, an unnamed claim on its exact digest could belong to the same
        # submission, so apply its conservative restrictions onto the counts row without duplicating
        # the named submission.
        if cnt_uid is not None:
            for extra_unnamed in unnamed_claims:
                if extra_unnamed is attempt:
                    continue
                _apply_stub_restrictions(
                    built,
                    attempt_row(
                        extra_unnamed, extra_digests=attempt_digests.get(id(extra_unnamed))
                    ),
                    origin=extra_unnamed,
                    extra_digests=attempt_digests,
                )
        elif not is_ambig_anon and attempt is None and len(active_found) > 1:
            for extra_single in active_found:
                _apply_stub_restrictions(
                    built,
                    attempt_row(extra_single, extra_digests=attempt_digests.get(id(extra_single))),
                    origin=extra_single,
                    extra_digests=attempt_digests,
                )
        for ret_item in retired_found:
            for ret_src in sources_by_merged.get(id(ret_item), (ret_item,)):
                _propagate_unspecified_restrictions(
                    built, ret_src, u_origin=ret_src, extra_digests=attempt_digests
                )
        # Preserve secondary direct claims separately from restriction-only links so direct
        # hardware evidence survives private saves before public scrubbing (policy R2 / R22-17).
        live_direct_extra: set[str] = set()
        live_extra_digests: set[str] = set()
        live_extra_uids: set[str] = set()
        live_has_invalid_claim = False
        for src in raw_sources:
            valid_sd, _ = _all_counts_claims(src)
            if id(src) not in retired_raw_placeholders:
                live_direct_extra.update(valid_sd)
            live_extra_digests.update(valid_sd)
            live_extra_digests.update(_linked_counts_digests(src))
            live_extra_uids.update(_saved_unique_ids(src))
            if _has_invalid_claim_evidence(src):
                live_has_invalid_claim = True
        live_direct_extra.discard(counts.sha256)
        live_extra_digests.discard(counts.sha256)
        if live_direct_extra:
            sorted_direct = sorted(live_direct_extra)
            built["counts_sha256"] = sorted_direct[0]
            if len(sorted_direct) > 1:
                built["extra_counts_sha256"] = sorted_direct[1:]
        if live_extra_digests:
            built["linked_counts_sha256"] = sorted(
                set(_linked_counts_digests(built)) | live_extra_digests
            )
        if live_has_invalid_claim:
            built["has_invalid_counts_claim"] = True
        # Resolve permission and submission ID once across all raw source copies of every linked
        # attempt, never combining one copy's digest with another copy's positive permission,
        # never letting a retired multi-completion placeholder authorize publication,
        # never assigning a physical ID already owned by or directly claiming another acquisition
        # or belonging to a conflicted submission, and never transferring an ambiguous ID-only
        # permission across colliding originals.
        linked_sources = [
            src
            for src in raw_sources
            if id(src) not in retired_raw_placeholders and _has_physical_link(counts, src)
        ]
        linked_id_sources = [src for src in linked_sources if not _has_invalid_claim_evidence(src)]
        orig_explicit_role = options.get("scheduled_role")
        linked_uids = list(
            dict.fromkeys(
                uid
                for src in linked_id_sources
                if (uid := _unique_attempt_id(src)) is not None
                and uid not in pre_sub_invalid_uids
                and len(pre_sub_devices_by_uid.get(uid, set())) <= 1
                and not (pre_physical_digests_by_uid.get(uid, set()) - {sha})
                and not (direct_claims_by_uid.get(uid, set()) - {sha})
                and not any(
                    _attempt_conflicts_with_saved(copy, built)
                    or (
                        orig_explicit_role is not None
                        and (copy_role := _explicit_record_role(copy)) is not None
                        and _resolve_role(orig_explicit_role, copy_role)[1]
                    )
                    for copy in pre_sub_copies_by_uid.get(uid, ())
                )
            )
        )
        if cnt_uid is not None:
            built["attempt_id"] = cnt_uid
        elif is_ambig_anon:
            built["attempt_id"] = None
        elif len(linked_uids) == 1:
            built["attempt_id"] = linked_uids[0]
            pre_physical_digests_by_uid.setdefault(linked_uids[0], set()).add(sha)
        elif (
            not linked_uids
            and linked_id_sources
            and not any(_unique_attempt_id(src) is not None for src in linked_id_sources)
        ):
            built["attempt_id"] = _safe_attempt_id(linked_id_sources[0])
        else:
            built["attempt_id"] = None
        own_live_uid = _unique_attempt_id(built)
        if live_extra_uids - ({own_live_uid} if own_live_uid is not None else set()):
            built["linked_attempt_ids"] = sorted(
                live_extra_uids | ({own_live_uid} if own_live_uid is not None else set())
            )
        perm_sources: list[Any] = [options.get("publication_permitted")]
        for src in raw_sources:
            p = src.get("publication_permitted")
            if p is None:
                continue
            if p is not True:
                perm_sources.append(p)
            elif id(src) not in retired_raw_placeholders and _source_permits_publication(
                counts, src, ambiguous_ids=ambiguous_ids
            ):
                perm_sources.append(True)
        permission = _resolve_permission(*perm_sources)
        if permission is None:
            built.pop("publication_permitted", None)
        else:
            built["publication_permitted"] = permission
        if role_unknown_from_ambiguity and built.get("scheduled_role") == "unknown":
            ambiguous_role_live.add(len(rows))
        if own_claims:
            live_has_own_named_claim.add(len(rows))
        if n3a_conflict:
            live_n3a_active.add(len(rows))
        rows.append(built)
        origins.append(attempt)
    attempt_only = [
        *(
            item
            for root, claims in sorted(linked.items())
            if root not in originals
            for item in claims
        ),
        *unlinked,
    ]
    rows.extend(
        attempt_row(item, extra_digests=attempt_digests.get(id(item))) for item in attempt_only
    )
    origins.extend(attempt_only)

    # Every record of one run keeps the most restrictive permission of every copy and attempt,
    # so a saved early row never outlives a later restriction of the same run. Lineage records
    # link every subset to its root and parent digests, with the permission and unique attempt id.
    lineage = [
        link for sha in sorted(loaded) for link in _counts_links(sha, roots[sha], loaded[sha])
    ]
    sources = [*raw_attempts, *lineage]
    raw_source_count = len(raw_attempts)
    links = [_run_record(r, origin) for r, origin in zip(rows, origins, strict=True)]
    _check_unresolved_restrictions(
        loaded, originals, rows, links, saved, sources, raw_source_count=raw_source_count
    )
    reconciled = reconcile_publication_rows([*links, *saved], sources, raw_sources=True)
    all_restriction_records = [*links, *saved, *sources]
    raw_source_indices = frozenset(
        range(len(links) + len(saved), len(links) + len(saved) + raw_source_count)
    )
    restriction_groups = row_restriction_groups(
        all_restriction_records, raw_indices=raw_source_indices
    )
    group_uids: dict[int, set[str]] = {}
    for grp, rec in zip(restriction_groups, all_restriction_records, strict=True):
        if uids := _saved_unique_ids(rec):
            group_uids.setdefault(grp, set()).update(uids)
    saved_groups = restriction_groups[len(rows) : len(rows) + len(saved)]
    for r, found_row in zip(rows, reconciled, strict=False):
        if found_row.get("publication_permitted") is not None:
            r["publication_permitted"] = found_row["publication_permitted"]
    saved_reconciled = reconciled[len(rows) :]
    saved_acqs: list[dict[str, Any]] = []
    saved_acq_groups: list[int] = []
    saved_stubs: list[dict[str, Any]] = []
    retired_saved_stub_pos: set[int] = set()
    for orig_idx, (item, grp) in enumerate(zip(saved_reconciled, saved_groups, strict=True)):
        if _is_saved_acquisition(item):
            saved_acqs.append(item)
            saved_acq_groups.append(grp)
        else:
            if orig_idx in retired_saved_indices:
                retired_saved_stub_pos.add(len(saved_stubs))
            saved_stubs.append(item)
    # Preserve verified physical submission IDs onto retained saved acquisitions strictly separate
    # from restriction-only ``linked_attempt_ids``. Verified original IDs (``verified_orig_uid``)
    # take precedence: an anonymous saved copy restores its original's verified ID (never treated
    # as ambiguous beside a foreign claim), while a saved acquisition carrying a different unique
    # ID than its loaded original converts into a separate conflicting stub so the original keeps
    # its own identity, completion, and permission. Anonymous acquisitions with no verified ID use
    # the exact same multi-claimant rule (counting BOTH named and distinct unnamed direct claims)
    # as live originals (policy M3-A).
    saved_own_uids_by_digest: dict[str, set[str]] = {}
    saved_linked_uids_by_digest: dict[str, set[str]] = {}
    for s_row in saved:
        if not _is_saved_acquisition(s_row):
            continue
        if (d := _primary_digest(s_row)) is None:
            continue
        if (own_uid := _unique_attempt_id(s_row)) is not None:
            saved_own_uids_by_digest.setdefault(d, set()).add(own_uid)
        for uid in _saved_unique_ids(s_row):
            saved_linked_uids_by_digest.setdefault(d, set()).add(uid)
    stub_claimant_keys_by_digest: dict[str, set[tuple[Any, ...]]] = {}
    stub_claimant_uids_by_digest: dict[str, set[str]] = {}
    for s_pos, stub in enumerate(saved_stubs):
        if s_pos in retired_saved_stub_pos:
            continue
        ckey = _claimant_key(stub)
        stub_uid = _unique_attempt_id(stub)
        for d in _all_counts_claims(stub)[0]:
            stub_claimant_keys_by_digest.setdefault(d, set()).add(ckey)
            if stub_uid is not None:
                stub_claimant_uids_by_digest.setdefault(d, set()).add(stub_uid)
    raw_claimant_keys_by_digest: dict[str, set[tuple[Any, ...]]] = {}
    raw_uids_by_digest: dict[str, set[str]] = {}
    for merged_att in all_attempts:
        if id(merged_att) in retired_raw_placeholders:
            continue
        ckey = _claimant_key(merged_att, is_raw=True)
        uid = _unique_attempt_id(merged_att)
        direct_ds = _all_counts_claims(merged_att)[0] | set(attempt_digests.get(id(merged_att), ()))
        for d in direct_ds:
            raw_claimant_keys_by_digest.setdefault(d, set()).add(ckey)
            if uid is not None:
                raw_uids_by_digest.setdefault(d, set()).add(uid)
    for raw_att in raw_attempts:
        if (uid := _unique_attempt_id(raw_att)) is None:
            continue
        for d in _all_counts_claims(raw_att)[0]:
            raw_uids_by_digest.setdefault(d, set()).add(uid)
    live_uids_by_digest: dict[str, set[str]] = {}
    live_by_digest: dict[str, list[dict[str, Any]]] = {}
    for r_live in rows:
        if _is_saved_acquisition(r_live) and (ld := _primary_digest(r_live)) is not None:
            live_by_digest.setdefault(ld, []).append(r_live)
            if (luid := _unique_attempt_id(r_live)) is not None:
                live_uids_by_digest.setdefault(ld, set()).add(luid)
    subset_validations: dict[str, tuple[set[str], bool]] = {}
    for s_sha, c_obj in loaded.items():
        if is_analytical_subset(c_obj):
            subset_validations[s_sha] = _validate_subset_chain(c_obj, roots, loaded, originals)
    (
        sub_direct_by_uid,
        sub_invalid_uids,
        sub_copies_by_uid,
        sub_devices_by_uid,
    ) = _summarize_named_submissions(
        (*raw_attempts, *saved_stubs),
        invalid_seed=invalid_claim_uids,
    )
    physical_digests_by_uid: dict[str, set[str]] = {
        uid: set(ds) for uid, ds in pre_physical_digests_by_uid.items()
    }
    for s_acq_p in saved_acqs:
        if (suid := _unique_attempt_id(s_acq_p)) is not None and (
            sd := _primary_digest(s_acq_p)
        ) is not None:
            physical_digests_by_uid.setdefault(suid, set()).add(sd)
    for l_d, l_uids in live_uids_by_digest.items():
        for l_u in l_uids:
            physical_digests_by_uid.setdefault(l_u, set()).add(l_d)
    ambiguous_anon_digests: set[str] = set(live_ambiguous_anon_digests)
    kept_saved_acqs: list[dict[str, Any]] = []
    conflicting_saved_stubs: list[dict[str, Any]] = []
    for item, grp in zip(saved_acqs, saved_acq_groups, strict=True):
        d = _primary_digest(item)
        if d is None:
            kept_saved_acqs.append(item)
            continue
        orig_uid = verified_orig_uid.get(d)
        item_uid = _unique_attempt_id(item)
        if orig_uid is not None and item_uid is not None and item_uid != orig_uid:
            # A saved acquisition whose ID contradicts the loaded original's verified ID becomes
            # a separate conflicting submission stub (inheriting physical hardware evidence from
            # the original so unpermitted hardware never leaks under a simulator label) while the
            # original keeps its own identity, completion, and permission.
            for l_row in live_by_digest.get(d, ()):
                _merge_measurement_evidence(item, l_row)
                _merge_measurement_evidence(l_row, item)
            conflict_stub = attempt_row(
                {
                    "attempt_id": item_uid,
                    "device": item.get("device"),
                    "vendor": item.get("vendor"),
                    "technology": item.get("technology"),
                    "date": item.get("date"),
                    "run_at": item.get("run_at"),
                    "route": item.get("route"),
                    "source": item.get("source"),
                    "device_type": item.get("device_type"),
                    "scheduled_role": item.get("scheduled_role"),
                    "completion": item.get("completion"),
                    "counts_sha256": d,
                    "publication_permitted": item.get("publication_permitted"),
                    "ineligible_reasons": sorted(
                        _explicit_reasons(item) | {"contradictory_attempt"}
                    ),
                    **(
                        {"linked_attempt_ids": sorted(_saved_unique_ids(item))}
                        if _saved_unique_ids(item)
                        else {}
                    ),
                },
                linked_digests=sorted(
                    (_all_counts_claims(item)[0] | set(_linked_counts_digests(item))) - {d}
                ),
            )
            if item.get("has_invalid_counts_claim") is True:
                conflict_stub["has_invalid_counts_claim"] = True
            conflicting_saved_stubs.append(conflict_stub)
            continue
        if orig_uid is not None and item_uid is None:
            item["attempt_id"] = orig_uid
            item_uid = orig_uid
        verified_uids: set[str] = set(saved_own_uids_by_digest.get(d, ()))
        if orig_uid is not None:
            verified_uids.add(orig_uid)
        for s_sha, c_obj in loaded.items():
            if not is_analytical_subset(c_obj):
                continue
            uid = _unique_attempt_id(c_obj.execution.options)
            if uid is None:
                continue
            resolved_roots, chain_valid = subset_validations[s_sha]
            if (
                chain_valid
                and resolved_roots == {d}
                and not (physical_digests_by_uid.get(uid, set()) - {d})
                and not _subset_conflicts_with_run(c_obj, item, originals=originals)
            ):
                verified_uids.add(uid)
        item_already_conflicted = (
            "contradictory_attempt" in _explicit_reasons(item)
            or item.get("has_invalid_counts_claim") is True
        )
        item_prior_uids = set(_saved_unique_ids(item))
        for raw_att in raw_attempts:
            if (uid := _unique_attempt_id(raw_att)) is None:
                continue
            valid_c, _ = _all_counts_claims(raw_att)
            if (
                not _has_invalid_claim_evidence(raw_att)
                and valid_c == {d}
                and uid not in sub_invalid_uids
                and not (item_already_conflicted and uid in item_prior_uids)
                and sub_direct_by_uid.get(uid, set()) == {d}
                and not (physical_digests_by_uid.get(uid, set()) - {d})
                and len(sub_devices_by_uid.get(uid, set())) <= 1
                and not _attempt_conflicts_with_saved(raw_att, item)
                and not any(
                    _attempt_conflicts_with_saved(copy, item)
                    for copy in sub_copies_by_uid.get(uid, ())
                )
            ):
                verified_uids.add(uid)
        claiming_uids = (
            set(verified_uids)
            | set(stub_claimant_uids_by_digest.get(d, ()))
            | set(raw_uids_by_digest.get(d, ()))
            | set(live_uids_by_digest.get(d, ()))
        )
        claiming_keys = _collapse_claimant_keys(
            {("uid", uid) for uid in claiming_uids}
            | set(stub_claimant_keys_by_digest.get(d, ()))
            | set(raw_claimant_keys_by_digest.get(d, ()))
        )
        if (
            orig_uid is None
            and item_uid is None
            and (len(claiming_keys) > 1 or item.get("ambiguous_claimants") is True)
        ):
            ambiguous_anon_digests.add(d)
            item["attempt_id"] = None
            item["ambiguous_claimants"] = True
            reasons = list(item.get("ineligible_reasons") or ())
            if "contradictory_attempt" not in reasons:
                reasons.append("contradictory_attempt")
            item["ineligible_reasons"] = sorted(reasons)
            if "interval_eligible" in item:
                item["interval_eligible"] = False
        elif orig_uid is None and len(saved_own_uids_by_digest.get(d, ())) > 1:
            item["attempt_id"] = None
        elif item_uid is None and len(verified_uids) == 1 and len(claiming_keys) <= 1:
            assigned_uid = next(iter(verified_uids))
            item["attempt_id"] = assigned_uid
            item.pop("ambiguous_claimants", None)
            physical_digests_by_uid.setdefault(assigned_uid, set()).add(d)
        restriction_uids = (
            set(claiming_uids)
            | set(saved_linked_uids_by_digest.get(d, ()))
            | set(group_uids.get(grp, ()))
        )
        own_uid = _unique_attempt_id(item)
        extra_links = restriction_uids - ({own_uid} if own_uid is not None else set())
        if extra_links:
            item["linked_attempt_ids"] = sorted(
                restriction_uids | ({own_uid} if own_uid is not None else set())
            )
        else:
            item.pop("linked_attempt_ids", None)
        # Retire all reconciled_attempt_ids once a row has any physical attempt_id; otherwise
        # keep only IDs still in linked_attempt_ids, before _unique_rows validates saved fields.
        linked_now = set(item.get("linked_attempt_ids") or ())
        kept_reconciled = (
            []
            if own_uid is not None
            else sorted(uid for uid in _reconciled_attempt_ids(item) if uid in linked_now)
        )
        if kept_reconciled:
            item["reconciled_attempt_ids"] = kept_reconciled
        else:
            item.pop("reconciled_attempt_ids", None)
        kept_saved_acqs.append(item)
    saved_acqs = _unique_rows(kept_saved_acqs)
    saved_stubs = [*saved_stubs, *conflicting_saved_stubs]
    remaining_stubs, absorbed_raw, absorbed_live = _reconcile_superseded_stubs(
        rows,
        origins,
        saved_acqs,
        saved_stubs,
        extra_digests=attempt_digests,
        ambiguous_anon_digests=ambiguous_anon_digests,
        ambiguous_role_live=ambiguous_role_live,
        live_has_own_named_claim=live_has_own_named_claim,
        live_n3a_active=live_n3a_active,
        raw_attempts=raw_attempts,
        pre_explicit_hw_digests=pre_explicit_hw_digests,
        invalid_claim_uids=invalid_claim_uids,
    )
    early_list = [*saved_acqs, *remaining_stubs]
    kept_rows, early_list = _without_saved(
        rows,
        origins,
        links,
        early_list,
        sources,
        absorbed_raw=absorbed_raw,
        absorbed_live=absorbed_live,
        extra_digests=attempt_digests,
        raw_source_count=raw_source_count,
    )
    early_list = _unique_rows(early_list)
    rows = sorted(_unique_rows(kept_rows), key=_sort_key)
    # Record per-acquisition ``ambiguous_claimants`` on every surviving anonymous acquisition that
    # had competing claimants (and clear it on named or non-ambiguous rows) so standalone readers
    # preserve ambiguity per digest without leaking private records or hidden inputs (policy T1).
    anon_acq_digests: set[str] = set()
    for r_row in (*rows, *early_list):
        if _is_saved_acquisition(r_row):
            pd = _primary_digest(r_row)
            if _unique_attempt_id(r_row) is None and pd is not None:
                anon_acq_digests.add(pd)
                if pd in ambiguous_anon_digests or r_row.get("ambiguous_claimants") is True:
                    r_row["ambiguous_claimants"] = True
                    ambiguous_anon_digests.add(pd)
                else:
                    r_row.pop("ambiguous_claimants", None)
            else:
                r_row.pop("ambiguous_claimants", None)
        else:
            r_row.pop("ambiguous_claimants", None)
    # Recompute deterministic pending ``run_counts`` targets AFTER the final merge for stubs
    # overlapping actually anonymous ambiguous acquisitions (or carrying an existing target) so
    # merged raw+saved pending stubs select the exact same smallest target across reloads (R22-20).
    pending_target_digests = set(ambiguous_anon_digests) & anon_acq_digests
    for r_row in (*rows, *early_list):
        if _is_saved_acquisition(r_row):
            continue
        if (rc_d := _digest(r_row.get("run_counts"))) is not None:
            pending_target_digests.add(rc_d)
    if pending_target_digests:
        for r_row in (*rows, *early_list):
            if _is_saved_acquisition(r_row):
                continue
            direct_r = _all_counts_claims(r_row)[0]
            existing_rc = _digest(r_row.get("run_counts"))
            if existing_rc is not None:
                direct_r = direct_r | {existing_rc}
            hit_targets = direct_r & pending_target_digests
            if hit_targets and (existing_rc is not None or bool(hit_targets & anon_acq_digests)):
                r_row["run_counts"] = min(hit_targets)
    _resolve_missing_stub_devices([*rows, *early_list])
    # Run fixed-point direct hardware closure across the final merged rows and stubs, then re-run
    # complete transitive restriction closure across both lists and original sources BEFORE public
    # filtering so no merged hardware claim or link ever leaks a simulation or denied run.
    _apply_direct_hardware_closure([*rows, *early_list], seed_digests=pre_explicit_hw_digests)
    rows, early_list = _reconciled(rows, early_list, sources=sources, raw_sources=True)
    rows.sort(key=_sort_key)
    early_list.sort(key=_sort_key)
    if not include_unpermitted:
        private_acq_digests: set[str] = set()
        for r in (*rows, *early_list):
            if _is_saved_acquisition(r) and not _is_permitted(r):
                for key in ("run_counts", "counts"):
                    if (pd := _digest(r.get(key))) is not None:
                        private_acq_digests.add(pd)
        rows = [_scrub_private_digests(r, private_acq_digests) for r in rows if _is_permitted(r)]
        early_list = [
            _scrub_private_digests(r, private_acq_digests) for r in early_list if _is_permitted(r)
        ]
        public_ambig_anon_digests = {
            pd
            for r_row in (*rows, *early_list)
            if _is_saved_acquisition(r_row)
            and _unique_attempt_id(r_row) is None
            and r_row.get("ambiguous_claimants") is True
            and (pd := _primary_digest(r_row)) is not None
        }
        if public_ambig_anon_digests:
            for r_row in (*rows, *early_list):
                if _is_saved_acquisition(r_row):
                    continue
                cur_rc = _digest(r_row.get("run_counts"))
                if cur_rc is None:
                    hit_pub = _all_counts_claims(r_row)[0] & public_ambig_anon_digests
                    if hit_pub:
                        r_row["run_counts"] = min(hit_pub)
    summary = summary_counts(rows, early_list)
    table: dict[str, Any] = {
        "realism_table": TABLE_FORMAT,
        "note": " ".join(NOTE),
        "summary": summary,
        "rows": rows,
    }
    if early_list:
        table["early_rows"] = early_list
    return table


def _subset_ancestor_links(counts: MeasuredCounts) -> list[str]:
    """Every valid ancestor counts digest recorded on ``counts`` (excluding the synthetic
    ``split_other_partition_sha256`` verification digest)."""
    digests: list[str] = []
    raw_lineage = counts.execution.options.get("lineage")
    if isinstance(raw_lineage, Mapping):
        for key in _ANCESTOR_LINEAGE_KEYS:
            normalized = _digest(raw_lineage.get(key))
            if normalized is not None and normalized not in digests:
                digests.append(normalized)
    root = lineage_root(counts)
    if root is not None and root not in digests:
        digests.append(root)
    return digests


def _program_map_matches(raw_map: Any, expected: Mapping[str, str]) -> bool:
    """True when ``raw_map`` is a mapping whose keys match ``expected`` and each value normalizes
    to the exact expected SHA-256 digest (accepting bare or uppercase hex equivalents)."""
    if not isinstance(raw_map, Mapping) or set(raw_map) != set(expected):
        return False
    for name, want in expected.items():
        if _digest(raw_map[name]) != want:
            return False
    return True


def _selection_conflicts_with_parent(child: MeasuredCounts, parent: MeasuredCounts) -> bool:
    """True when ``child`` (a selection of ``parent``) disagrees with ``parent`` on source,
    device, calibration fingerprint, UTC run time, or exact circuit program hash, shots, and
    counts."""
    if child.source != parent.source:
        return True
    parent_devices = {_device_norm(parent.profile.id), _device_norm(parent.backend)} - {None}
    child_devices = {_device_norm(child.profile.id), _device_norm(child.backend)} - {None}
    if not parent_devices or not child_devices or parent_devices.isdisjoint(child_devices):
        return True
    if _fingerprint_digest(parent.profile.fingerprint) != _fingerprint_digest(
        child.profile.fingerprint
    ):
        return True
    if child.run_at.astimezone(UTC) != parent.run_at.astimezone(UTC):
        return True
    parent_by_name = {c.name: c for c in parent.circuits}
    for sub_c in child.circuits:
        par_c = parent_by_name.get(sub_c.name)
        if (
            par_c is None
            or program_hash(sub_c) != program_hash(par_c)
            or sub_c.shots != par_c.shots
            or sub_c.counts != par_c.counts
        ):
            return True
    return False


def _split_conflicts_with_parent(
    child: MeasuredCounts,
    parent: MeasuredCounts,
    params: SplitParams,
    partition: str,
) -> bool:
    """True when split half ``child`` disagrees with its immediate loaded ``parent`` on source,
    device, calibration fingerprint, UTC run time, full circuit set, program hashes, split shot
    totals, or per-outcome upper bounds."""
    if child.source != parent.source:
        return True
    parent_devices = {_device_norm(parent.profile.id), _device_norm(parent.backend)} - {None}
    child_devices = {_device_norm(child.profile.id), _device_norm(child.backend)} - {None}
    if not parent_devices or not child_devices or parent_devices.isdisjoint(child_devices):
        return True
    if _fingerprint_digest(parent.profile.fingerprint) != _fingerprint_digest(
        child.profile.fingerprint
    ):
        return True
    if child.run_at.astimezone(UTC) != parent.run_at.astimezone(UTC):
        return True
    parent_by_name = {c.name: c for c in parent.circuits}
    child_by_name = {c.name: c for c in child.circuits}
    if set(child_by_name) != set(parent_by_name):
        return True
    for name, sub_c in child_by_name.items():
        par_c = parent_by_name[name]
        if program_hash(sub_c) != program_hash(par_c):
            return True
        taken = round(params.fraction * par_c.shots)
        if not 0 < taken < par_c.shots:
            return True
        expected_shots = taken if partition == "first" else par_c.shots - taken
        if sub_c.shots != expected_shots:
            return True
        if any(v > par_c.counts.get(k, 0) for k, v in sub_c.counts.items()):
            return True
    return False


def _validate_subset_chain(
    c_obj: MeasuredCounts,
    roots: Mapping[str, str],
    loaded: Mapping[str, MeasuredCounts],
    originals: Mapping[str, MeasuredCounts],
) -> tuple[set[str], bool]:
    """Walk all loaded ancestors of analytical subset ``c_obj``, returning
    ``(resolved_roots, is_valid)``.

    Checks lineage integrity, declared root non-subset status, optional declared
    ``selected_circuits`` and normalized ``program_hashes``, immediate parent consistency for both
    ``select`` and ``split`` (including inherited split metadata), loaded split-half identity,
    cycle detection distinct from shared ancestors, source consistency, and loaded original
    circuit evidence.
    """
    visited: set[str] = set()
    path: set[str] = set()
    resolved_roots: set[str] = set()
    chain_nodes: list[MeasuredCounts] = []
    valid = True

    def visit(node: MeasuredCounts) -> None:
        nonlocal valid
        sha = node.sha256
        if sha in path:
            valid = False
            return
        if sha in visited:
            return
        path.add(sha)
        chain_nodes.append(node)
        try:
            lin = counts_lineage(node)
            if lin is None:
                valid = False
            else:
                declared_root = _digest(lin.get("root_counts_sha256"))
                if declared_root is not None and (
                    (dr_obj := loaded.get(declared_root)) is not None
                    and is_analytical_subset(dr_obj)
                ):
                    valid = False
                if "selected_circuits" in lin:
                    sel_names = lin["selected_circuits"]
                    if not isinstance(sel_names, list) or sel_names != [
                        c.name for c in node.circuits
                    ]:
                        valid = False
                if "program_hashes" in lin:
                    expected_ph = {c.name: program_hash(c) for c in node.circuits}
                    if not _program_map_matches(lin["program_hashes"], expected_ph):
                        valid = False
                if "root_programs" in lin:
                    rp = lin["root_programs"]
                    if (
                        not isinstance(rp, Mapping)
                        or any(
                            not isinstance(k, str) or not k or _digest(v) is None
                            for k, v in rp.items()
                        )
                        or any(
                            c.name not in rp or _digest(rp.get(c.name)) != program_hash(c)
                            for c in node.circuits
                        )
                    ):
                        valid = False
                if lin.get("op") == "select":
                    if any(k in lin for k in ("fraction", "seed", "algorithm")):
                        valid = False
                    parent_sha = _digest(lin.get("parent_counts_sha256"))
                    split_parent_sha = _digest(lin.get("split_parent_sha256"))
                    has_any_split_meta = any(k in lin for k in _SPLIT_META_KEYS)
                    c_params = split_params(lin)
                    part_label = lin.get("partition")
                    half_sha = _digest(lin.get("split_counts_sha256"))
                    other_sha = _digest(lin.get("split_other_partition_sha256"))
                    if has_any_split_meta and (
                        c_params is None
                        or part_label not in ("first", "second")
                        or half_sha is None
                        or other_sha is None
                        or half_sha == other_sha
                        or half_sha in (declared_root, split_parent_sha, sha)
                        or other_sha in (declared_root, split_parent_sha, parent_sha, sha)
                        or parent_sha in (declared_root, split_parent_sha, sha)
                        or split_parent_sha == sha
                    ):
                        valid = False
                    if (
                        parent_sha is not None
                        and (parent_obj := loaded.get(parent_sha)) is not None
                    ):
                        if _selection_conflicts_with_parent(node, parent_obj):
                            valid = False
                        parent_lin = counts_lineage(parent_obj)
                        if parent_lin is not None and parent_lin.get("op") == "split":
                            p_params = split_params(parent_lin)
                            if p_params is not None:
                                if (
                                    c_params != p_params
                                    or part_label != parent_lin.get("partition")
                                    or half_sha != parent_obj.sha256
                                    or other_sha != _flipped_partition_sha256(parent_obj)
                                ):
                                    valid = False
                        elif (
                            parent_lin is not None
                            and parent_lin.get("op") == "select"
                            and (p_params := split_params(parent_lin)) is not None
                        ):
                            if (
                                c_params != p_params
                                or part_label != parent_lin.get("partition")
                                or half_sha != _digest(parent_lin.get("split_counts_sha256"))
                                or other_sha
                                != _digest(parent_lin.get("split_other_partition_sha256"))
                            ):
                                valid = False
                        elif has_any_split_meta:
                            valid = False
                elif lin.get("op") == "split":
                    s_params = split_params(lin)
                    part_label = lin.get("partition")
                    if (
                        s_params is None
                        or part_label not in ("first", "second")
                        or any(
                            k in lin
                            for k in (
                                "split_fraction",
                                "split_seed",
                                "split_counts_sha256",
                                "split_other_partition_sha256",
                                "split_parent_sha256",
                                "split_algorithm",
                                "selected_circuits",
                            )
                        )
                    ):
                        valid = False
                    else:
                        parent_sha = _digest(lin.get("parent_counts_sha256"))
                        if (
                            parent_sha is not None
                            and (parent_obj := loaded.get(parent_sha)) is not None
                        ):
                            if _split_conflicts_with_parent(node, parent_obj, s_params, part_label):
                                valid = False
                if "split_counts_sha256" in lin or "split_other_partition_sha256" in lin:
                    c_params = split_params(lin)
                    part_label = lin.get("partition")
                    half_sha = _digest(lin.get("split_counts_sha256"))
                    other_sha = _digest(lin.get("split_other_partition_sha256"))
                    if (
                        c_params is None
                        or part_label not in ("first", "second")
                        or half_sha is None
                        or other_sha is None
                        or half_sha == other_sha
                    ):
                        valid = False
                    elif (half := loaded.get(half_sha)) is not None:
                        half_lin = counts_lineage(half)
                        if (
                            half_lin is None
                            or half_lin.get("op") != "split"
                            or split_params(half_lin) != c_params
                            or half_lin.get("partition") != part_label
                            or _flipped_partition_sha256(half) != other_sha
                            or (
                                lin.get("op") == "select"
                                and _selection_conflicts_with_parent(node, half)
                            )
                        ):
                            valid = False
            ancestors = _subset_ancestor_links(node)
            if not ancestors:
                valid = False
            for anc in ancestors:
                if anc in path:
                    valid = False
                    continue
                anc_obj = loaded.get(anc)
                if anc_obj is not None and is_analytical_subset(anc_obj):
                    visit(anc_obj)
                    continue
                if anc in originals:
                    resolved_roots.add(anc)
                    orig_obj = originals[anc]
                    if _subset_conflicts_with_original(node, orig_obj) or (
                        node is not c_obj and _subset_conflicts_with_original(c_obj, orig_obj)
                    ):
                        valid = False
                    continue
                resolved, cycled = _resolve_root(anc, roots)
                if cycled or resolved is None:
                    valid = False
                else:
                    resolved_roots.add(resolved)
                    if (orig_obj := originals.get(resolved)) is not None and (
                        _subset_conflicts_with_original(node, orig_obj)
                        or (node is not c_obj and _subset_conflicts_with_original(c_obj, orig_obj))
                    ):
                        valid = False
            visited.add(sha)
        finally:
            path.discard(sha)

    visit(c_obj)
    ancestor_circuits: dict[str, str] = {}
    for node in chain_nodes:
        for circuit in node.circuits:
            ch = program_hash(circuit)
            prev = ancestor_circuits.get(circuit.name)
            if prev is not None and prev != ch:
                valid = False
            else:
                ancestor_circuits[circuit.name] = ch
    for node in chain_nodes:
        lin = counts_lineage(node)
        if lin is not None and "root_programs" in lin:
            rp = lin["root_programs"]
            if not isinstance(rp, Mapping) or any(
                cname not in rp or _digest(rp.get(cname)) != ch
                for cname, ch in ancestor_circuits.items()
            ):
                valid = False
    return resolved_roots, valid


def _record_subset_identity(
    uid: str,
    c_obj: MeasuredCounts,
    roots: Mapping[str, str],
    loaded: Mapping[str, MeasuredCounts],
    originals: Mapping[str, MeasuredCounts],
    digests_by_aid: dict[str, set[str]],
    ambiguous_ids: set[str],
) -> None:
    """Record resolved roots of analytical subset ``c_obj`` for ``uid`` and mark ``uid``
    ambiguous whenever ``_validate_subset_chain`` finds any inconsistency."""
    resolved_roots, valid = _validate_subset_chain(c_obj, roots, loaded, originals)
    if resolved_roots:
        digests_by_aid.setdefault(uid, set()).update(resolved_roots)
    if not valid:
        ambiguous_ids.add(uid)


def _subset_valid_links(counts: MeasuredCounts) -> tuple[list[str], str | None]:
    """Every valid lineage digest and any unique attempt_id recorded on ``counts``."""
    options = counts.execution.options
    unique = _unique_attempt_id(options)
    digests = list(lineage_digests(counts))
    raw_lineage = options.get("lineage")
    if isinstance(raw_lineage, Mapping):
        for key in _LINEAGE_DIGEST_KEYS:
            normalized = _digest(raw_lineage.get(key))
            if normalized is not None and normalized not in digests:
                digests.append(normalized)
    return digests, unique


def _counts_links(sha: str, root: str, counts: MeasuredCounts) -> list[dict[str, Any]]:
    """Every lineage link record of one loaded counts file, for reconciling restrictions.

    Each record carries the publication permission and unique attempt id of ``counts`` and links
    ``sha`` to ``root`` and to every valid digest recorded in the lineage (such as
    ``parent_counts_sha256``), so a restriction still reaches its run across subset chains or
    when ``root_counts_sha256`` is missing, truncated or altered. Raises NoiseVaultError when a
    restricted file with a damaged lineage carries no valid link to any run.
    """
    options = counts.execution.options
    perm = options.get("publication_permitted")
    digests, unique = _subset_valid_links(counts)
    damaged = has_lineage_record(counts) and counts_lineage(counts) is None
    if damaged and perm is not None and perm is not True and not digests and unique is None:
        raise NoiseVaultError(
            f"restricted counts {sha} hold a damaged lineage with no valid run link",
            hint="restore root_counts_sha256, parent_counts_sha256 or attempt_id before publishing",
        )
    targets = list(dict.fromkeys([root, *digests]))
    links: list[dict[str, Any]] = []
    for target in targets:
        link: dict[str, Any] = {"counts": sha, "run_counts": target}
        if perm is not None:
            link["publication_permitted"] = perm
        if unique is not None:
            link["attempt_id"] = unique
        links.append(link)
    return links


def _device_norm(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _resolve_root(digest: str, roots: Mapping[str, str]) -> tuple[str | None, bool]:
    """Chase ``roots`` from ``digest`` to a fixed point, returning ``(root, cycled)``."""
    cur = digest
    seen: set[str] = {cur}
    while True:
        nxt = roots.get(cur, cur)
        if nxt == cur:
            return cur, False
        if nxt in seen:
            return None, True
        seen.add(nxt)
        cur = nxt


def _iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except (ValueError, OverflowError):
        return None


_parse_utc = parse_utc_timestamp


def _saved_unique_ids(record: Mapping[str, Any]) -> list[str]:
    """Every valid unique ``att_...`` ID recorded in ``attempt_id`` or ``linked_attempt_ids``."""
    found: list[str] = []
    if (uid := _unique_attempt_id(record)) is not None:
        found.append(uid)
    raw = record.get("linked_attempt_ids")
    if isinstance(raw, list | tuple):
        for item in raw:
            if is_unique_attempt_id(item) and item not in found:
                found.append(item)
    return found


def _attempt_conflicts_with_saved(attempt: Mapping[str, Any], saved_row: Mapping[str, Any]) -> bool:
    """True when ``attempt`` disagrees with ``saved_row`` on device, profile, fingerprint,
    or execution time.

    Attempt ``date`` is the planning date written from ``planned_at`` and may legitimately fall
    on the day before ``saved_row["date"]`` across UTC midnight, so it is checked only against
    ``attempt["planned_at"]`` when both are present.
    """
    is_stub = "no_counts" in _explicit_reasons(attempt)
    target_device = _device_norm(saved_row.get("device"))
    for key in ("device", "profile_id"):
        raw = attempt.get(key)
        if raw is not None:
            if key == "device" and is_missing_device(raw):
                continue
            norm = _device_norm(raw)
            if norm is None or (target_device is not None and norm != target_device):
                return True
    cal = saved_row.get("calibration")
    target_fp = cal.get("fingerprint") if isinstance(cal, Mapping) else None
    raw_fp = attempt.get("profile_fingerprint")
    if raw_fp is not None:
        att_fp = _fingerprint_digest(raw_fp)
        if att_fp is None or (target_fp is not None and att_fp != _fingerprint_digest(target_fp)):
            return True
    raw_run_at = attempt.get("run_at")
    if raw_run_at is not None:
        att_ts = _parse_utc(raw_run_at)
        if att_ts is None:
            return True
        if saved_row.get("run_at") is not None:
            target_ts = _parse_utc(saved_row.get("run_at"))
            if target_ts is None or att_ts != target_ts:
                return True
    raw_date = attempt.get("date")
    if raw_date is not None and not (is_stub and raw_date == "unknown"):
        att_date = _iso_date(raw_date)
        if att_date is None:
            return True
        raw_planned = attempt.get("planned_at")
        if raw_planned is not None:
            planned_ts = _parse_utc(raw_planned)
            if planned_ts is None or att_date != planned_ts.date():
                return True
    if not _is_valid_source_unspecified_stub(attempt):
        att_source = attempt.get("source")
        att_dev_type = attempt.get("device_type")
        if (att_source == "hardware" and att_dev_type == "simulator") or (
            att_source == "simulated" and att_dev_type == "qpu"
        ):
            return True
        saved_source = saved_row.get("source")
        if att_source is not None and saved_source is not None and att_source != saved_source:
            return True
        saved_dev_type = _device_type(saved_row)
        if att_dev_type is not None and att_dev_type != saved_dev_type:
            return True
    att_role = _explicit_record_role(attempt)
    saved_role = _explicit_record_role(saved_row)
    if att_role is not None and saved_role is not None and _resolve_role(att_role, saved_role)[1]:
        return True
    return False


def _subset_conflicts_with_original(counts: MeasuredCounts, orig: MeasuredCounts) -> bool:
    """True when ``counts`` disagree with loaded original ``orig`` on source, device, calibration,
    UTC run time, or circuit evidence (exact histograms unless ``split_params`` verifies a
    split)."""
    if counts.source != orig.source:
        return True
    orig_devices = {_device_norm(orig.profile.id), _device_norm(orig.backend)} - {None}
    sub_devices = {_device_norm(counts.profile.id), _device_norm(counts.backend)} - {None}
    if not orig_devices or not sub_devices or orig_devices.isdisjoint(sub_devices):
        return True
    if _fingerprint_digest(orig.profile.fingerprint) != _fingerprint_digest(
        counts.profile.fingerprint
    ):
        return True
    if counts.run_at.astimezone(UTC) != orig.run_at.astimezone(UTC):
        return True
    orig_by_name = {c.name: c for c in orig.circuits}
    raw_lin = counts.execution.options.get("lineage")
    if isinstance(raw_lin, Mapping) and "root_programs" in raw_lin:
        expected_rp = {c.name: program_hash(c) for c in orig.circuits}
        if not _program_map_matches(raw_lin["root_programs"], expected_rp):
            return True
    is_verified_split = isinstance(raw_lin, Mapping) and split_params(raw_lin) is not None
    for sub_c in counts.circuits:
        orig_c = orig_by_name.get(sub_c.name)
        if orig_c is None or program_hash(sub_c) != program_hash(orig_c):
            return True
        if is_verified_split:
            if any(v > orig_c.counts.get(k, 0) for k, v in sub_c.counts.items()):
                return True
        elif sub_c.counts != orig_c.counts:
            return True
    return False


def _subset_conflicts_with_run(
    counts: MeasuredCounts,
    target: Mapping[str, Any],
    *,
    originals: Mapping[str, MeasuredCounts] | None = None,
) -> bool:
    """True when ``counts`` disagree with a matched acquired/saved row on source, device,
    calibration, UTC run time, or available original circuit evidence, or when the row lacks a
    valid device or parseable UTC ``run_at``."""
    target_source = target.get("source")
    if target_source is None:
        dev_t = target.get("device_type")
        if dev_t == "qpu":
            target_source = "hardware"
        elif dev_t == "simulator":
            target_source = "simulated"
    if target_source is not None and target_source != counts.source:
        return True
    target_device = _device_norm(target.get("device"))
    if target_device is None or target_device not in {
        _device_norm(counts.profile.id),
        _device_norm(counts.backend),
    }:
        return True
    cal = target.get("calibration")
    target_fp = cal.get("fingerprint") if isinstance(cal, Mapping) else None
    if target_fp is not None:
        if _fingerprint_digest(target_fp) != _fingerprint_digest(counts.profile.fingerprint):
            return True
    parsed = _parse_utc(target.get("run_at"))
    if parsed is None or parsed != counts.run_at.astimezone(UTC):
        return True
    if originals is not None:
        target_sha = _digest(target.get("run_counts")) or _digest(target.get("counts"))
        orig_obj = originals.get(target_sha) if target_sha is not None else None
        if orig_obj is not None and _subset_conflicts_with_original(counts, orig_obj):
            return True
    return False


def _is_saved_acquisition(record: Mapping[str, Any]) -> bool:
    """True when ``record`` holds a valid acquisition digest and is not a no-counts attempt."""
    if "no_counts" in _explicit_reasons(record):
        return False
    return (
        _digest(record.get("run_counts")) is not None or _digest(record.get("counts")) is not None
    )


def _check_unresolved_restrictions(
    loaded: Mapping[str, MeasuredCounts],
    originals: Mapping[str, MeasuredCounts],
    rows: Sequence[Mapping[str, Any]],
    links: Sequence[Mapping[str, Any]],
    saved: Sequence[Mapping[str, Any]],
    sources: Sequence[Mapping[str, Any]],
    *,
    raw_source_count: int = 0,
) -> None:
    """Refuse to build a table when a restricted analytical subset fails to match an acquired
    or saved run consistently.

    Restrictions are collected from all matching sources, including separate attempts targeting
    a subset digest. Damaged subsets with no valid link are refused even when the inventory has
    no acquisitions. Ambiguity across multiple acquisition groups is refused whenever the
    lineage is damaged or an intermediate file in a multi-step chain is missing.
    """
    records = [*links, *saved]
    all_rows = [*rows, *saved]
    everything = [*records, *sources]
    raw_indices = (
        frozenset(range(len(records), len(records) + raw_source_count))
        if raw_source_count > 0
        else frozenset()
    )
    groups = row_restriction_groups(everything, raw_indices=raw_indices)
    known_groups = set(groups[: len(records)])
    source_groups = groups[len(records) :]
    restricted_groups = {
        group
        for group, item in zip(groups, everything, strict=True)
        if item.get("publication_permitted") is not None
        and item.get("publication_permitted") is not True
    }
    acquisitions: dict[int, list[Mapping[str, Any]]] = {}
    for index, record in enumerate(all_rows):
        if _is_saved_acquisition(record):
            acquisitions.setdefault(groups[index], []).append(record)
    for sha in sorted(loaded):
        counts = loaded[sha]
        if not is_analytical_subset(counts):
            continue
        perm = counts.execution.options.get("publication_permitted")
        my_groups = {
            group
            for group, src in zip(source_groups, sources, strict=True)
            if src.get("counts") == sha
        }
        own_restricted = perm is not None and perm is not True
        restricted = own_restricted or not my_groups.isdisjoint(restricted_groups)
        if not restricted:
            continue
        lin = counts_lineage(counts)
        damaged = has_lineage_record(counts) and lin is None
        digests, unique = _subset_valid_links(counts)
        if damaged and not digests and unique is None:
            raise NoiseVaultError(
                f"restricted counts {sha} hold a damaged lineage with no valid run link",
                hint="restore root_counts_sha256, parent_counts_sha256 or attempt_id before"
                " publishing",
            )
        if not records:
            continue
        if acquisitions:
            matched_acqs = [acq for g in my_groups for acq in acquisitions.get(g, ())]
            if not matched_acqs:
                raise NoiseVaultError(
                    f"restricted analytical subset {sha} holds a lineage that could not be"
                    " reconciled with any acquired or saved run",
                    hint="include its original counts, intermediate subset, or matching attempt_id"
                    " before publishing",
                )
            for target in matched_acqs:
                if _subset_conflicts_with_run(counts, target, originals=originals):
                    target_id = target.get("run_counts") or target.get("counts")
                    raise NoiseVaultError(
                        f"restricted analytical subset {sha} conflicts with matched run"
                        f" {target.get('device')} ({target_id})",
                        hint="check root_counts_sha256, parent_counts_sha256, and attempt_id"
                        " before publishing",
                    )
            missing_intermediate = damaged or (
                lin is not None
                and lin["parent_counts_sha256"] != lin["root_counts_sha256"]
                and lin["parent_counts_sha256"] not in loaded
            )
            if missing_intermediate:
                other_matching = [
                    acq
                    for g, group_acqs in acquisitions.items()
                    if g not in my_groups
                    for acq in group_acqs
                    if not _subset_conflicts_with_run(counts, acq, originals=originals)
                ]
                if other_matching:
                    raise NoiseVaultError(
                        f"restricted analytical subset {sha} matches multiple runs ambiguously",
                        hint="include the intermediate subset or restore root_counts_sha256"
                        " before publishing",
                    )
        elif my_groups.isdisjoint(known_groups):
            raise NoiseVaultError(
                f"restricted analytical subset {sha} holds a lineage that could not be"
                " reconciled with any run",
                hint="include its original counts, intermediate subset, or matching attempt_id"
                " before publishing",
            )


def _check_finite_number(val: Any, label: str, *, allow_none: bool = True) -> None:
    """Validate that ``val`` is a finite real number (or None when allowed)."""
    if val is None and allow_none:
        return
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise NoiseVaultError(
            f"saved row field {label!r} must be a finite number, not {type(val).__name__}"
        )
    try:
        finite = math.isfinite(val)
    except OverflowError:
        finite = False
    if not finite:
        raise NoiseVaultError(f"saved row field {label!r} must be a finite number")


def _linked_counts_evidence(record: Mapping[str, Any]) -> tuple[list[str], bool]:
    """Every valid canonical SHA-256 digest stored in ``linked_counts_sha256``, plus whether the
    field or any element is malformed."""
    raw = record.get("linked_counts_sha256")
    if raw is None:
        return [], False
    if not isinstance(raw, list | tuple):
        return [], True
    found: list[str] = []
    invalid = False
    for item in raw:
        digest = _digest(item)
        if digest is None:
            invalid = True
        elif digest not in found:
            found.append(digest)
    return found, invalid


def _linked_counts_digests(record: Mapping[str, Any]) -> list[str]:
    """Every valid canonical SHA-256 digest stored in ``linked_counts_sha256``."""
    return _linked_counts_evidence(record)[0]


def _contradictory_source_type(rec: Mapping[str, Any]) -> bool:
    source = rec.get("source")
    device_type = rec.get("device_type")
    return (source == "hardware" and device_type == "simulator") or (
        source == "simulated" and device_type == "qpu"
    )


def _is_valid_source_unspecified_stub(rec: Mapping[str, Any]) -> bool:
    """True only for a valid default-hardware ``no_counts`` stub whose source was unspecified."""
    return (
        rec.get("source_unspecified") is True
        and not _is_saved_acquisition(rec)
        and "no_counts" in _explicit_reasons(rec)
        and rec.get("source") == "hardware"
        and rec.get("device_type") == "qpu"
    )


def _source_evidence_records(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Records that carry explicit source or device_type evidence (ignoring placeholder
    ``source_unspecified`` only on valid default-hardware ``no_counts`` stubs, never on
    acquisitions or malformed stubs, and ignoring raw records supplying neither ``source`` nor
    ``device_type``)."""
    out: list[Mapping[str, Any]] = []
    for item in records:
        if _is_valid_source_unspecified_stub(item):
            continue
        if item.get("source") is None and item.get("device_type") is None:
            continue
        out.append(item)
    return out


def _reconcile_source_and_type(target: dict[str, Any], *others: Mapping[str, Any] | None) -> bool:
    """Reconcile ``source`` and ``device_type`` across ``target`` and ``others``.

    Ignores placeholder ``source_unspecified`` defaults (and raw attempts supplying neither
    ``source`` nor ``device_type``) as hardware evidence. When explicit simulation evidence
    replaces an unspecified target, overwrites both default hardware fields and clears
    ``source_unspecified``. Preserves intra-record contradictions, upgrades cross-copy
    hardware/simulator disagreements to ``hardware`` / ``qpu``, and returns True whenever a
    contradiction exists.
    """
    records = [target, *(item for item in others if item is not None)]
    explicit = _source_evidence_records(records)
    if not explicit:
        return False
    intra_bad = [item for item in explicit if _contradictory_source_type(item)]
    has_hw = any(
        item.get("source") == "hardware" or item.get("device_type") == "qpu" for item in explicit
    )
    has_sim = any(
        item.get("source") == "simulated" or item.get("device_type") == "simulator"
        for item in explicit
    )
    if intra_bad:
        target["source"] = intra_bad[0].get("source")
        target["device_type"] = intra_bad[0].get("device_type")
        target.pop("source_unspecified", None)
        return True
    if has_hw:
        target["source"] = "hardware"
        target["device_type"] = "qpu"
        target.pop("source_unspecified", None)
        return has_sim
    if has_sim:
        if target.get("source_unspecified") is True:
            target["source"] = "simulated"
            target["device_type"] = "simulator"
            target.pop("source_unspecified", None)
        else:
            if target.get("source") is None:
                target["source"] = "simulated"
            if target.get("device_type") is None:
                target["device_type"] = "simulator"
    return False


def _scrub_private_digests(row_dict: dict[str, Any], private_digests: set[str]) -> dict[str, Any]:
    """Before public serialization, strip known private acquisition digests from every secondary
    digest field (including conflicting secondary ``counts`` on acquisitions and all digest fields
    on ``no_counts`` stubs) so unpermitted runs never leak their digest. On a stub carrying
    ``extra_counts_sha256``, promote a remaining non-private direct digest if ``counts_sha256``
    is removed."""
    if not private_digests:
        return row_dict
    is_acq = _is_saved_acquisition(row_dict)
    primary = _primary_digest(row_dict) if is_acq else None
    changed = False
    out = dict(row_dict)
    if not is_acq:
        for key in ("run_counts", "counts"):
            if (d := _digest(out.get(key))) is not None and d in private_digests:
                out[key] = None
                changed = True
        raw_extra = out.get("extra_counts_sha256")
        extra_kept: list[str] = []
        if isinstance(raw_extra, list | tuple):
            for item in raw_extra:
                if (ed := _digest(item)) is not None:
                    if ed in private_digests:
                        changed = True
                    elif ed not in extra_kept:
                        extra_kept.append(ed)
        primary_removed = False
        if (d := _digest(out.get("counts_sha256"))) is not None and d in private_digests:
            out.pop("counts_sha256", None)
            primary_removed = True
            changed = True
        if primary_removed and extra_kept:
            out["counts_sha256"] = extra_kept[0]
            extra_kept = extra_kept[1:]
        if isinstance(raw_extra, list | tuple):
            if extra_kept:
                out["extra_counts_sha256"] = extra_kept
            else:
                out.pop("extra_counts_sha256", None)
    else:
        if (
            (cd := _digest(out.get("counts"))) is not None
            and cd != primary
            and cd in private_digests
        ):
            out["counts"] = None
            changed = True
        if (
            (d := _digest(out.get("counts_sha256"))) is not None
            and d != primary
            and d in private_digests
        ):
            out.pop("counts_sha256", None)
            changed = True
        raw_extra = out.get("extra_counts_sha256")
        if isinstance(raw_extra, list | tuple):
            kept_ex = [
                ed
                for item in raw_extra
                if (ed := _digest(item)) is not None
                and (ed == primary or ed not in private_digests)
            ]
            if len(kept_ex) != len(raw_extra):
                changed = True
                if kept_ex:
                    out["extra_counts_sha256"] = kept_ex
                else:
                    out.pop("extra_counts_sha256", None)
    linked = _linked_counts_digests(out)
    if linked:
        kept = [d for d in linked if d not in private_digests]
        if len(kept) != len(linked):
            changed = True
            if kept:
                out["linked_counts_sha256"] = kept
            else:
                out.pop("linked_counts_sha256", None)
    return out if changed else row_dict


def _with_digests(r: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a saved row in which each counts digest has the form ``sha256:`` and 64
    lowercase hex digits. Raises NoiseVaultError if any field fails shared saved-row validation."""
    if (
        err := validate_saved_row_fields(r, strict_primary=True, reject_contradictory_source=True)
    ) is not None:
        raise NoiseVaultError(err)
    copy = dict(r)
    for key in ("counts", "run_counts", "counts_sha256"):
        val = copy.get(key)
        if val is not None:
            digest = _digest(val)
            assert digest is not None
            copy[key] = digest
    for list_field in ("extra_counts_sha256", "linked_counts_sha256"):
        raw_list = copy.get(list_field)
        if isinstance(raw_list, list):
            norm_items: list[str] = []
            for item in raw_list:
                digest = _digest(item)
                assert digest is not None
                if digest not in norm_items:
                    norm_items.append(digest)
            copy[list_field] = sorted(norm_items)
    raw_rec = copy.get("reconciled_attempt_ids")
    if isinstance(raw_rec, list):
        copy["reconciled_attempt_ids"] = sorted(set(raw_rec))
    return copy


_PRE_COUNTS_REASONS = frozenset({"no_counts", "fit_not_run"})


def _normalize_completion(raw: Any) -> tuple[str | None, bool]:
    """Normalize a completion value by stripping whitespace.

    Returns ``(normalized, invalid)``. Valid values are members of ``_COMPLETION_ORDER``; any
    other non-null value returns ``(text, True)``.
    """
    if raw is None:
        return None, False
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned in _COMPLETION_ORDER:
            return cleaned, False
        return cleaned or raw, True
    return str(raw), True


def _merge_completion(values: Sequence[Any]) -> tuple[str | None, bool]:
    """Worst completion across ``values``: ``failed`` > invalid non-null > ``partial`` >
    ``complete``."""
    valid: list[str] = []
    invalid: list[str] = []
    for raw in values:
        norm, is_bad = _normalize_completion(raw)
        if norm is None:
            continue
        if is_bad:
            invalid.append(norm)
        else:
            valid.append(norm)
    if "failed" in valid:
        return "failed", bool(invalid)
    if invalid:
        return min(invalid), True
    if valid:
        return max(valid, key=_COMPLETION_ORDER.index), False
    return None, False


def _submission_digests(
    rec: Mapping[str, Any],
    origin: Mapping[str, Any] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> set[str]:
    digests = set(_all_counts_claims(rec)[0])
    if origin is not None:
        digests |= _all_counts_claims(origin)[0]
        if extra_digests is not None:
            digests |= extra_digests.get(id(origin), set())
    return digests


def _same_submission(
    acq: Mapping[str, Any],
    sub: Mapping[str, Any],
    sub_origin: Mapping[str, Any] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
    uid_digests: Mapping[str, set[str]] | None = None,
    comp_digests: set[str] | None = None,
    allowed_reconciled: Mapping[str, str] | None = None,
    invalid_claim_uids: set[str] | None = None,
) -> bool:
    """True when ``sub`` describes the same physical submission as counts-bearing ``acq``.

    Records carrying different unique ``att_...`` IDs are never the same submission, even when
    they reference the same counts digest. Copies of one named submission (or one single-completion
    unnamed component) unite their direct claims before matching, and ``reconciled_attempt_ids``
    matches strictly valid ID-only repeats of an unambiguous single-target submission on an
    anonymous acquisition without matching malformed claims or conflicting direct claims.
    """
    acq_uid = _unique_attempt_id(acq)
    sub_uid = _unique_attempt_id(sub) or (
        _unique_attempt_id(sub_origin) if sub_origin is not None else None
    )
    acq_d = _digest(acq.get("run_counts")) or _digest(acq.get("counts"))
    own_sub_ds = _submission_digests(sub, sub_origin, extra_digests)
    if sub_uid is not None and uid_digests is not None:
        sub_ds = own_sub_ds | set(uid_digests.get(sub_uid, ()))
    elif sub_uid is None and comp_digests is not None:
        sub_ds = own_sub_ds | set(comp_digests)
    else:
        sub_ds = own_sub_ds
    if acq_uid is not None and sub_uid is not None:
        return acq_uid == sub_uid and (not sub_ds or acq_d is None or acq_d in sub_ds)
    if (
        acq_uid is None
        and sub_uid is not None
        and not sub_ds
        and not _has_invalid_claim_evidence(sub)
        and not _has_invalid_claim_evidence(sub_origin)
        and (invalid_claim_uids is None or sub_uid not in invalid_claim_uids)
    ):
        if allowed_reconciled is not None:
            return acq_d is not None and allowed_reconciled.get(sub_uid) == acq_d
        return sub_uid in _reconciled_attempt_ids(acq)
    return acq_d is not None and acq_d in sub_ds


def _apply_stub_restrictions(
    acq: dict[str, Any],
    stub: Mapping[str, Any],
    *,
    origin: Mapping[str, Any] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> None:
    """Apply worst completion, role restrictions, source/device_type reconciliation, disqualifying
    reasons, direct vs restriction-link digests, malformed-claim markers, linked IDs, and
    permission restrictions from a same-submission stub or raw attempt onto ``acq`` (policy G3-A).

    Unspecified status, role, or source markers on stubs (or omitted fields on raw ``origin``)
    never turn an existing acquisition into a failure, downgrade a known cohort, or convert a
    simulation into hardware, and merge cleanly when the other side supplies explicit evidence.
    Explicit invalid fields, explicit reasons, and failures stay restrictive.
    """
    target_is_acq = _is_saved_acquisition(acq)
    target_status_unspec = (not target_is_acq) and acq.get("status_unspecified") is True
    target_role_unspec = (not target_is_acq) and acq.get("scheduled_role_unspecified") is True
    explicit_origin_reasons = _explicit_reasons(origin) if origin is not None else set()
    if origin is not None:
        has_status_evidence = (
            origin.get("status") is not None
            or origin.get("completion") is not None
            or "incomplete_run" in explicit_origin_reasons
        )
    else:
        has_status_evidence = stub.get("status_unspecified") is not True

    reasons: set[str] = _explicit_reasons(acq)
    stub_reasons = _explicit_reasons(stub)
    bound = acq.get("calibration_binding") == "bound"

    invalid_comp = False
    if has_status_evidence:
        stub_comp = stub.get("completion")
        if origin is None and stub_comp is None and "incomplete_run" in stub_reasons:
            stub_comp = "failed"
        if target_status_unspec:
            merged_comp, invalid_comp = _merge_completion((stub_comp,))
            if merged_comp is not None:
                acq["completion"] = merged_comp
            acq.pop("status_unspecified", None)
            if merged_comp == "complete" and not invalid_comp:
                reasons.discard("incomplete_run")
        else:
            merged_comp, invalid_comp = _merge_completion((acq.get("completion"), stub_comp))
            if merged_comp is not None:
                acq["completion"] = merged_comp

    if origin is not None:
        omit_unknown_cohort = (
            origin.get("scheduled_role") is None and "unknown_cohort" not in explicit_origin_reasons
        )
        explicit_unknown_cohort = (
            origin.get("scheduled_role") is None and "unknown_cohort" in explicit_origin_reasons
        )
        raw_role = "unknown" if explicit_unknown_cohort else origin.get("scheduled_role")
    elif stub.get("scheduled_role_unspecified") is True:
        omit_unknown_cohort = True
        raw_role = None
        explicit_unknown_cohort = False
    else:
        raw_stub_role = stub.get("scheduled_role")
        omit_unknown_cohort = False
        explicit_unknown_cohort = raw_stub_role == "unknown" or "unknown_cohort" in stub_reasons
        raw_role = (
            "unknown"
            if raw_stub_role is None and "unknown_cohort" in stub_reasons
            else raw_stub_role
        )

    for reason in stub_reasons:
        if reason in _PRE_COUNTS_REASONS:
            continue
        if reason == "calibration_missing" and bound:
            continue
        if reason == "unknown_cohort" and omit_unknown_cohort:
            continue
        if (
            not has_status_evidence
            and reason == "incomplete_run"
            and "incomplete_run" not in explicit_origin_reasons
        ):
            continue
        reasons.add(reason)
    for reason in explicit_origin_reasons:
        if reason in _PRE_COUNTS_REASONS:
            continue
        if reason == "calibration_missing" and bound:
            continue
        reasons.add(reason)

    if raw_role is not None:
        if target_role_unspec:
            new_role = _role(raw_role)
            acq["scheduled_role"] = new_role
            acq.pop("scheduled_role_unspecified", None)
            if new_role != "unknown":
                reasons.discard("unknown_cohort")
            if raw_role not in _ROLES:
                reasons.update({"contradictory_attempt", "unknown_cohort"})
        else:
            worst_role, role_conflict = _resolve_role(acq.get("scheduled_role"), raw_role)
            acq["scheduled_role"] = worst_role
            if role_conflict:
                reasons.add("contradictory_attempt")
    elif explicit_unknown_cohort:
        reasons.add("unknown_cohort")
        if target_role_unspec:
            acq.pop("scheduled_role_unspecified", None)

    if _reconcile_source_and_type(acq, stub, origin):
        reasons.add("contradictory_attempt")
    if target_is_acq:
        if _attempt_conflicts_with_saved(stub, acq) or (
            origin is not None and _attempt_conflicts_with_saved(origin, acq)
        ):
            reasons.add("contradictory_attempt")
    else:
        # When merging two copies of a no_counts stub, detect device, execution-time, and
        # explicit permission conflicts and choose a deterministic non-missing device so all
        # storage forms (RR/RS/SR/SS) agree.
        stub_srcs = [s for s in (acq, stub, origin) if s is not None]
        raw_devs = [s.get("device") for s in stub_srcs if s.get("device") is not None]
        non_missing_devs = [v for v in raw_devs if not is_missing_device(v)]
        if any(_device_norm(v) is None for v in non_missing_devs):
            reasons.add("contradictory_attempt")
        norm_devs = {_device_norm(v) for v in non_missing_devs if _device_norm(v) is not None}
        if len(norm_devs) > 1:
            reasons.add("contradictory_attempt")
        str_devs = [v.strip() for v in non_missing_devs if isinstance(v, str)]
        if str_devs:
            acq["device"] = min(str_devs, key=lambda d: (_device_norm(d) or "", d))
        run_at_vals = [s.get("run_at") for s in stub_srcs if s.get("run_at") is not None]
        if run_at_vals:
            parsed_ts = [_parse_utc(v) for v in run_at_vals]
            if any(ts is None for ts in parsed_ts) or len(set(parsed_ts)) > 1:
                reasons.add("contradictory_attempt")
            if acq.get("run_at") is None:
                valid_str_ts = [
                    v for v in run_at_vals if isinstance(v, str) and _parse_utc(v) is not None
                ]
                if valid_str_ts:
                    acq["run_at"] = min(valid_str_ts)
        pid_vals = [s.get("profile_id") for s in stub_srcs if s.get("profile_id") is not None]
        if pid_vals:
            if any(_device_norm(v) is None for v in pid_vals):
                reasons.add("contradictory_attempt")
            norm_pids = {_device_norm(v) for v in pid_vals if _device_norm(v) is not None}
            if len(norm_pids) > 1:
                reasons.add("contradictory_attempt")
            if acq.get("profile_id") is None:
                valid_pids = [
                    v.strip()
                    for v in pid_vals
                    if isinstance(v, str) and _device_norm(v) is not None
                ]
                if valid_pids:
                    acq["profile_id"] = min(valid_pids, key=lambda p: (_device_norm(p) or "", p))
        pfp_vals = [
            s.get("profile_fingerprint")
            for s in stub_srcs
            if s.get("profile_fingerprint") is not None
        ]
        if pfp_vals:
            if any(_fingerprint_digest(v) is None for v in pfp_vals):
                reasons.add("contradictory_attempt")
            norm_pfps = {
                _fingerprint_digest(v) for v in pfp_vals if _fingerprint_digest(v) is not None
            }
            if len(norm_pfps) > 1:
                reasons.add("contradictory_attempt")
            if acq.get("profile_fingerprint") is None and norm_pfps:
                acq["profile_fingerprint"] = min(norm_pfps)
    if target_is_acq and _is_class_c_hardware(acq):
        acq["p_value"] = None
        if "interval_eligible" in acq:
            acq["interval_eligible"] = False
        for axis in ("gates", "readout"):
            factor = acq.get(axis)
            if isinstance(factor, Mapping) and "not_identified" not in factor:
                acq[axis] = {**factor, "low": None, "high": None, "bound": None}

    # Separate direct counts claims from restriction-only linked digests. On a no_counts stub,
    # preserve a unique direct claim in ``counts_sha256`` while never promoting restriction-only
    # links into direct claims.
    incoming_direct = _submission_digests(stub, origin, extra_digests)
    incoming_links = set(_linked_counts_digests(stub))
    if origin is not None:
        incoming_links.update(_linked_counts_digests(origin))
    if _has_invalid_claim_evidence(stub) or _has_invalid_claim_evidence(origin):
        acq["has_invalid_counts_claim"] = True
        reasons.add("contradictory_attempt")
    if target_is_acq:
        own_digests = _own_acquisition_digests(acq)
        all_incoming = incoming_direct | incoming_links
        if own_digests and any(d not in own_digests for d in all_incoming):
            reasons.add("contradictory_attempt")
        combined_links = (set(_linked_counts_digests(acq)) | all_incoming) - own_digests
        if combined_links:
            acq["linked_counts_sha256"] = sorted(combined_links)
    else:
        all_direct = _all_counts_claims(acq)[0] | incoming_direct
        if len(all_direct) > 1:
            reasons.add("contradictory_attempt")
        _set_stub_digests(acq, all_direct, set(_linked_counts_digests(acq)) | incoming_links)

    if invalid_comp:
        reasons.update({"unreconciled_attempt", "incomplete_run"})
    if has_status_evidence and acq.get("completion") not in (None, "complete"):
        reasons.add("incomplete_run")
    acq["ineligible_reasons"] = sorted(reasons)
    if (
        acq.get("completion") != "complete"
        or reasons
        or _role(acq.get("scheduled_role")) not in _CREDIT_ROLES
    ):
        if "interval_eligible" in acq:
            acq["interval_eligible"] = False
    stub_perm = stub.get("publication_permitted")
    if stub_perm is not None and stub_perm is not True:
        acq["publication_permitted"] = _resolve_permission(
            acq.get("publication_permitted"), stub_perm
        )
    # Preserve restriction links from the merged source onto ``acq``.
    extra_uids = set(_saved_unique_ids(stub))
    if origin is not None:
        extra_uids.update(_saved_unique_ids(origin))
    own_uid = _unique_attempt_id(acq)
    combined_uids = set(_saved_unique_ids(acq)) | extra_uids
    if combined_uids - ({own_uid} if own_uid is not None else set()):
        acq["linked_attempt_ids"] = sorted(
            combined_uids | ({own_uid} if own_uid is not None else set())
        )
    if target_is_acq or own_uid is None:
        acq.pop("has_unresolved_id_only", None)
    elif stub.get("has_unresolved_id_only") is True:
        acq["has_unresolved_id_only"] = True


def _merge_measurement_evidence(
    target_acq: dict[str, Any],
    other_acq: Mapping[str, Any],
    *,
    prefer_other_identity: bool = False,
) -> None:
    """Reconcile physical measurement evidence (``source``/``device_type``, ``device``, UTC
    ``run_at``, ``evidence_class`` and Class C stripping, secondary direct claims, restriction-link
    digests, ``linked_attempt_ids``, malformed-claim markers, and non-True permission restrictions)
    between two acquisitions sharing a primary counts digest, keeping submission-specific
    completion, role, and positive permission separate."""
    reasons: set[str] = set()
    raw_t = target_acq.get("ineligible_reasons")
    if isinstance(raw_t, list | tuple):
        reasons.update(r for r in raw_t if isinstance(r, str))
    if _reconcile_source_and_type(target_acq, other_acq):
        reasons.add("contradictory_attempt")
    t_dev, o_dev = target_acq.get("device"), other_acq.get("device")
    non_missing_devs = [v for v in (t_dev, o_dev) if not is_missing_device(v)]
    if any(_device_norm(v) is None for v in non_missing_devs):
        reasons.add("contradictory_attempt")
    norm_devs = {_device_norm(v) for v in non_missing_devs if _device_norm(v) is not None}
    if len(norm_devs) > 1:
        reasons.add("contradictory_attempt")
    if prefer_other_identity and not is_missing_device(o_dev) and isinstance(o_dev, str):
        target_acq["device"] = o_dev.strip()
    elif is_missing_device(t_dev) and not is_missing_device(o_dev) and isinstance(o_dev, str):
        target_acq["device"] = o_dev.strip()
    t_ts_raw, o_ts_raw = target_acq.get("run_at"), other_acq.get("run_at")
    present_ts = [v for v in (t_ts_raw, o_ts_raw) if v is not None]
    if present_ts:
        parsed_ts = [_parse_utc(v) for v in present_ts]
        if any(ts is None for ts in parsed_ts) or len(set(parsed_ts)) > 1:
            reasons.add("contradictory_attempt")
        if prefer_other_identity and o_ts_raw is not None and _parse_utc(o_ts_raw) is not None:
            target_acq["run_at"] = o_ts_raw
        elif t_ts_raw is None and o_ts_raw is not None and _parse_utc(o_ts_raw) is not None:
            target_acq["run_at"] = o_ts_raw
    target_own = _own_acquisition_digests(target_acq)
    other_direct = _all_counts_claims(other_acq)[0]
    other_digests = other_direct | set(_linked_counts_digests(other_acq))
    if target_own and any(d not in target_own for d in other_digests):
        reasons.add("contradictory_attempt")
    secondary_direct = (_all_counts_claims(target_acq)[0] | other_direct) - target_own
    if secondary_direct:
        already_in_counts = (
            {cd}
            if (cd := _digest(target_acq.get("counts"))) is not None and cd in secondary_direct
            else set()
        )
        extra_direct_fields = sorted(secondary_direct - already_in_counts)
        if extra_direct_fields:
            target_acq["counts_sha256"] = extra_direct_fields[0]
            if len(extra_direct_fields) > 1:
                target_acq["extra_counts_sha256"] = extra_direct_fields[1:]
            else:
                target_acq.pop("extra_counts_sha256", None)
    combined_digests = (set(_linked_counts_digests(target_acq)) | other_digests) - target_own
    if combined_digests:
        target_acq["linked_counts_sha256"] = sorted(combined_digests)
    if other_acq.get("has_invalid_counts_claim") is True:
        target_acq["has_invalid_counts_claim"] = True
        reasons.add("contradictory_attempt")
    ev_valid: list[str] = []
    ev_invalid = False
    for src in (target_acq, other_acq):
        ev = src.get("evidence_class")
        if ev is None:
            continue
        if isinstance(ev, str) and ev in _EVIDENCE_ORDER:
            ev_valid.append(ev)
        else:
            ev_invalid = True
    if ev_invalid:
        target_acq["evidence_class"] = "C"
        reasons.add("unreconciled_attempt")
    elif ev_valid:
        target_acq["evidence_class"] = max(ev_valid, key=_EVIDENCE_ORDER.index)
    if _is_class_c_hardware(target_acq):
        target_acq["p_value"] = None
        if "interval_eligible" in target_acq:
            target_acq["interval_eligible"] = False
        for axis in ("gates", "readout"):
            factor = target_acq.get(axis)
            if isinstance(factor, Mapping) and "not_identified" not in factor:
                target_acq[axis] = {**factor, "low": None, "high": None, "bound": None}
    if reasons or "ineligible_reasons" in target_acq:
        target_acq["ineligible_reasons"] = sorted(reasons)
    if reasons and "interval_eligible" in target_acq:
        target_acq["interval_eligible"] = False
    other_perm = other_acq.get("publication_permitted")
    if other_perm is not None and other_perm is not True:
        target_acq["publication_permitted"] = _resolve_permission(
            target_acq.get("publication_permitted"), other_perm
        )
    extra_uids = set(_saved_unique_ids(other_acq))
    own_uid = _unique_attempt_id(target_acq)
    combined_uids = set(_saved_unique_ids(target_acq)) | extra_uids
    if combined_uids - ({own_uid} if own_uid is not None else set()):
        target_acq["linked_attempt_ids"] = sorted(
            combined_uids | ({own_uid} if own_uid is not None else set())
        )


def _merge_live_restrictions(
    saved_acq: dict[str, Any],
    live_row: Mapping[str, Any],
    *,
    preserve_role: bool = False,
) -> None:
    """Merge worst completion, role, and physical measurement evidence from a same-submission
    live row into the surviving ``saved_acq`` before the live row is dropped. Never transfers
    positive permission to ``saved_acq``."""
    _merge_measurement_evidence(saved_acq, live_row, prefer_other_identity=True)
    merged_comp, invalid_comp = _merge_completion(
        (saved_acq.get("completion"), live_row.get("completion"))
    )
    if merged_comp is not None:
        saved_acq["completion"] = merged_comp
    reasons: set[str] = set()
    for src in (saved_acq, live_row):
        raw_r = src.get("ineligible_reasons")
        if isinstance(raw_r, list | tuple):
            reasons.update(r for r in raw_r if isinstance(r, str))
    if preserve_role and live_row.get("scheduled_role") == "unknown":
        if _role(saved_acq.get("scheduled_role")) != "unknown":
            reasons.discard("unknown_cohort")
    if invalid_comp:
        reasons.update({"unreconciled_attempt", "incomplete_run"})
    live_role = live_row.get("scheduled_role")
    if live_role is not None and not (preserve_role and live_role == "unknown"):
        worst_role, role_conflict = _resolve_role(saved_acq.get("scheduled_role"), live_role)
        saved_acq["scheduled_role"] = worst_role
        if role_conflict:
            reasons.add("contradictory_attempt")
    if saved_acq.get("completion") not in (None, "complete"):
        reasons.add("incomplete_run")
    saved_acq["ineligible_reasons"] = sorted(reasons)
    if (
        live_row.get("interval_eligible") is False
        or saved_acq.get("completion") != "complete"
        or bool(reasons)
        or _role(saved_acq.get("scheduled_role")) not in _CREDIT_ROLES
    ):
        if "interval_eligible" in saved_acq:
            saved_acq["interval_eligible"] = False
    if _unique_attempt_id(saved_acq) is not None:
        saved_acq.pop("ambiguous_claimants", None)
    elif live_row.get("ambiguous_claimants") is True:
        saved_acq["ambiguous_claimants"] = True


def _persist_ambiguous_stub(
    acq: Mapping[str, Any],
    acq_d: str,
    src_row: Mapping[str, Any],
    origin: Mapping[str, Any] | None,
    *,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> dict[str, Any]:
    """Build a persisted ``no_counts`` stub for one conflicting named submission claiming
    ambiguous anonymous acquisition ``acq``, preserving its own status, role, digest, and
    permission restrictions across reloads without inheriting positive permission."""
    if _is_saved_acquisition(src_row):
        if origin is not None:
            stub = attempt_row(
                origin,
                extra_digests=None if extra_digests is None else extra_digests.get(id(origin)),
            )
        else:
            stub = attempt_row(
                {
                    "attempt_id": src_row.get("attempt_id"),
                    "device": src_row.get("device"),
                    "vendor": src_row.get("vendor"),
                    "technology": src_row.get("technology"),
                    "date": src_row.get("date"),
                    "run_at": src_row.get("run_at"),
                    "route": src_row.get("route"),
                    "scheduled_role": src_row.get("scheduled_role"),
                    "completion": src_row.get("completion"),
                    "ineligible_reasons": list(src_row.get("ineligible_reasons") or ()),
                }
            )
        src_perm = src_row.get("publication_permitted")
        if src_perm is not None and src_perm is not True:
            stub["publication_permitted"] = _resolve_permission(
                stub.get("publication_permitted"), src_perm
            )
    else:
        stub = dict(src_row)
    stub["run_counts"] = acq_d
    return stub


def _has_explicit_hardware_evidence(rec: Mapping[str, Any]) -> bool:
    """True when ``rec`` explicitly asserts hardware/QPU evidence (ignoring placeholder
    ``source_unspecified`` only on valid default-hardware ``no_counts`` stubs, never on
    acquisitions or malformed stubs)."""
    if _is_valid_source_unspecified_stub(rec):
        return False
    return rec.get("source") == "hardware" or rec.get("device_type") == "qpu"


def _upgrade_simulated_to_hardware(acq: dict[str, Any]) -> None:
    """Conservatively relabel a simulated acquisition as contradictory hardware/QPU when explicit
    hardware evidence claims its primary counts digest, stripping Class C inference immediately.
    Preserves existing intra-record source/device_type contradictions intact."""
    if _contradictory_source_type(acq):
        return
    if acq.get("source") != "simulated" and acq.get("device_type") != "simulator":
        return
    acq["source"] = "hardware"
    acq["device_type"] = "qpu"
    reasons = _explicit_reasons(acq)
    reasons.add("contradictory_attempt")
    acq["ineligible_reasons"] = sorted(reasons)
    if "interval_eligible" in acq:
        acq["interval_eligible"] = False
    if _is_class_c_hardware(acq):
        acq["p_value"] = None
        for axis in ("gates", "readout"):
            factor = acq.get(axis)
            if isinstance(factor, Mapping) and "not_identified" not in factor:
                acq[axis] = {**factor, "low": None, "high": None, "bound": None}


def _summarize_named_submissions(
    records: Sequence[Mapping[str, Any]],
    *,
    invalid_seed: set[str] | frozenset[str] = frozenset(),
) -> tuple[
    dict[str, set[str]],
    set[str],
    dict[str, list[Mapping[str, Any]]],
    dict[str, set[str]],
]:
    """Summarize direct claims, conflict/invalidity status, copies, and non-missing normalized
    devices for every named ``att_...`` submission across raw and saved records."""
    direct_by_uid: dict[str, set[str]] = {}
    invalid_uids: set[str] = set(invalid_seed)
    copies_by_uid: dict[str, list[Mapping[str, Any]]] = {}
    devices_by_uid: dict[str, set[str]] = {}
    run_ats_by_uid: dict[str, list[Any]] = {}
    pids_by_uid: dict[str, set[str]] = {}
    pfps_by_uid: dict[str, set[str]] = {}
    roles_by_uid: dict[str, list[Any]] = {}
    for rec in records:
        if (uid := _unique_attempt_id(rec)) is None:
            continue
        copies_by_uid.setdefault(uid, []).append(rec)
        direct_by_uid.setdefault(uid, set()).update(_all_counts_claims(rec)[0])
        if _has_invalid_claim_evidence(rec) or "contradictory_attempt" in _explicit_reasons(rec):
            invalid_uids.add(uid)
        raw_dev = rec.get("device")
        if not is_missing_device(raw_dev):
            norm_dev = _device_norm(raw_dev)
            if norm_dev is None:
                invalid_uids.add(uid)
            else:
                devices_by_uid.setdefault(uid, set()).add(norm_dev)
        if rec.get("run_at") is not None:
            run_ats_by_uid.setdefault(uid, []).append(rec["run_at"])
        if rec.get("profile_id") is not None:
            norm_pid = _device_norm(rec["profile_id"])
            if norm_pid is None:
                invalid_uids.add(uid)
            else:
                pids_by_uid.setdefault(uid, set()).add(norm_pid)
        if rec.get("profile_fingerprint") is not None:
            norm_pfp = _fingerprint_digest(rec["profile_fingerprint"])
            if norm_pfp is None:
                invalid_uids.add(uid)
            else:
                pfps_by_uid.setdefault(uid, set()).add(norm_pfp)
        if (rec_role := _explicit_record_role(rec)) is not None:
            roles_by_uid.setdefault(uid, []).append(rec_role)
    for uid, ts_list in run_ats_by_uid.items():
        parsed_ts = [_parse_utc(v) for v in ts_list]
        if any(ts is None for ts in parsed_ts) or len(set(parsed_ts)) > 1:
            invalid_uids.add(uid)
    for uid, pid_set in pids_by_uid.items():
        if len(pid_set) > 1:
            invalid_uids.add(uid)
    for uid, pfp_set in pfps_by_uid.items():
        if len(pfp_set) > 1:
            invalid_uids.add(uid)
    for uid, role_list in roles_by_uid.items():
        if len(role_list) > 1 and _resolve_role(*role_list)[1]:
            invalid_uids.add(uid)
    return direct_by_uid, invalid_uids, copies_by_uid, devices_by_uid


def _reconcile_same_id_acquisitions(acqs: Sequence[dict[str, Any]]) -> None:
    """Reconcile distinct physical acquisitions sharing one valid unique ``att_...`` ID across
    live and/or saved lists (policy Q3-A / R21-20 / R22-8). Foreign submissions that merely
    reference the ID in ``linked_attempt_ids`` stay separate."""
    surviving_acqs_by_uid: dict[str, list[dict[str, Any]]] = {}
    for acq_it in acqs:
        if (auid := _unique_attempt_id(acq_it)) is not None:
            surviving_acqs_by_uid.setdefault(auid, []).append(acq_it)
    for _, same_uid_acqs in sorted(surviving_acqs_by_uid.items()):
        primaries = {pd for a in same_uid_acqs if (pd := _primary_digest(a)) is not None}
        if len(primaries) <= 1:
            continue
        worst_comp, bad_comp = _merge_completion([a.get("completion") for a in same_uid_acqs])
        non_true_perms = [
            p
            for a in same_uid_acqs
            if (p := a.get("publication_permitted")) is not None and p is not True
        ]
        for a in same_uid_acqs:
            a_reasons = _explicit_reasons(a)
            a_reasons.add("contradictory_attempt")
            if worst_comp is not None:
                a["completion"] = worst_comp
            if bad_comp:
                a_reasons.update({"unreconciled_attempt", "incomplete_run"})
            if a.get("completion") not in (None, "complete"):
                a_reasons.add("incomplete_run")
            a["ineligible_reasons"] = sorted(a_reasons)
            if "interval_eligible" in a:
                a["interval_eligible"] = False
            other_primaries = primaries - _own_acquisition_digests(a)
            if other_primaries:
                a["linked_counts_sha256"] = sorted(set(_linked_counts_digests(a)) | other_primaries)
            if non_true_perms:
                a["publication_permitted"] = _resolve_permission(
                    a.get("publication_permitted"), *non_true_perms
                )
            a.pop("reconciled_attempt_ids", None)


def _apply_direct_report_stub_restrictions(
    main: Sequence[dict[str, Any]],
    early: Sequence[dict[str, Any]],
    *,
    pre_merge_id_only_uids: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Apply matched saved ``no_counts`` stub restrictions onto acquisitions across ``main`` and
    ``early`` before same-physical-ID conflict propagation and superseded-stub hiding (R22-19).
    Preserves ambiguous anonymous claimant rules and marks surviving un-reconcilable ID-only
    named stubs captured before ``_unique_rows`` (policy U1)."""
    acqs = [r for r in (*main, *early) if _is_saved_acquisition(r)]
    stubs = [r for r in (*main, *early) if not _is_saved_acquisition(r)]
    if not acqs or not stubs:
        return
    uid_digests: dict[str, set[str]] = {}
    invalid_uids: set[str] = set()
    uid_copies: dict[str, list[Mapping[str, Any]]] = {}
    uid_devices: dict[str, set[str]] = {}
    for acq_r in acqs:
        if (uid := _unique_attempt_id(acq_r)) is not None and (
            ad := _primary_digest(acq_r)
        ) is not None:
            uid_digests.setdefault(uid, set()).add(ad)
    for st in stubs:
        if (uid := _unique_attempt_id(st)) is not None:
            uid_digests.setdefault(uid, set()).update(_all_counts_claims(st)[0])
            uid_copies.setdefault(uid, []).append(st)
            if _has_invalid_claim_evidence(st):
                invalid_uids.add(uid)
            raw_dev = st.get("device")
            if not is_missing_device(raw_dev):
                norm_dev = _device_norm(raw_dev)
                if norm_dev is not None:
                    uid_devices.setdefault(uid, set()).add(norm_dev)
    _, conflicted_uids, _, _ = _summarize_named_submissions(stubs, invalid_seed=invalid_uids)
    physical_uid_acqs: dict[str, set[str]] = {}
    reconciled_uid_targets: dict[str, set[str]] = {}
    acq_by_primary: dict[str, list[dict[str, Any]]] = {}
    for acq_r in acqs:
        ad = _primary_digest(acq_r)
        if ad is not None:
            acq_by_primary.setdefault(ad, []).append(acq_r)
        if (auid := _unique_attempt_id(acq_r)) is not None:
            physical_uid_acqs.setdefault(auid, set()).add(ad or "")
        else:
            for ruid in _reconciled_attempt_ids(acq_r):
                reconciled_uid_targets.setdefault(ruid, set()).add(ad or "")
    allowed_reconciled: dict[str, str] = {}
    for ruid, targets in reconciled_uid_targets.items():
        if (
            ruid in physical_uid_acqs
            or ruid in invalid_uids
            or ruid in conflicted_uids
            or len(uid_devices.get(ruid, set())) > 1
            or len(targets) != 1
        ):
            continue
        (target_d,) = targets
        if not target_d:
            continue
        ds = uid_digests.get(ruid, set())
        if ds and ds != {target_d}:
            continue
        target_acqs = acq_by_primary.get(target_d, ())
        if (
            target_acqs
            and not any(
                (
                    "contradictory_attempt" in _explicit_reasons(t_acq)
                    or t_acq.get("has_invalid_counts_claim") is True
                )
                and ruid in _saved_unique_ids(t_acq)
                for t_acq in target_acqs
            )
            and not any(
                _attempt_conflicts_with_saved(copy, t_acq)
                for t_acq in target_acqs
                for copy in uid_copies.get(ruid, ())
            )
        ):
            allowed_reconciled[ruid] = target_d
    for acq in acqs:
        acq_uid = _unique_attempt_id(acq)
        acq_d = _primary_digest(acq)
        matched = [
            st
            for st in stubs
            if _same_submission(
                acq,
                st,
                uid_digests=uid_digests,
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_uids,
            )
        ]
        if acq_uid is not None:
            own_named = [st for st in matched if _unique_attempt_id(st) == acq_uid]
            unnamed_m = [st for st in matched if _unique_attempt_id(st) is None]
            foreign_m = [
                st
                for st in stubs
                if (suid := _unique_attempt_id(st)) is not None
                and suid != acq_uid
                and acq_d is not None
                and acq_d in _all_counts_claims(st)[0]
            ]
            for st in own_named:
                _apply_stub_restrictions(acq, st)
            if foreign_m:
                _flag(acq, "contradictory_attempt")
                if "interval_eligible" in acq:
                    acq["interval_eligible"] = False
            if unnamed_m:
                if (
                    own_named
                    or len(_collapse_claimant_keys({_claimant_key(st) for st in unnamed_m})) > 1
                    or (
                        acq_d is not None
                        and any(_digest(st.get("run_counts")) == acq_d for st in unnamed_m)
                    )
                ):
                    _flag(acq, "contradictory_attempt")
                    if "interval_eligible" in acq:
                        acq["interval_eligible"] = False
                for st in unnamed_m:
                    _apply_stub_restrictions(acq, st)
        elif matched:
            claimants = _collapse_claimant_keys({_claimant_key(st) for st in matched})
            is_ambig_target = (
                acq.get("ambiguous_claimants") is True
                or len(claimants) > 1
                or (
                    acq_d is not None
                    and any(_digest(st.get("run_counts")) == acq_d for st in matched)
                )
            )
            if is_ambig_target:
                _flag(acq, "contradictory_attempt")
                if "interval_eligible" in acq:
                    acq["interval_eligible"] = False
            else:
                for st in matched:
                    _apply_stub_restrictions(acq, st)
                acq_conflicted = (
                    "contradictory_attempt" in _explicit_reasons(acq)
                    or acq.get("has_invalid_counts_claim") is True
                )
                acq_linked = set(_saved_unique_ids(acq))
                for st in matched:
                    suid = _unique_attempt_id(st)
                    if suid is None or suid not in pre_merge_id_only_uids:
                        continue
                    if suid in physical_uid_acqs:
                        continue
                    if acq_d is not None and (uid_digests.get(suid, set()) - {acq_d}):
                        continue
                    can_rec = (
                        acq_d is not None
                        and suid not in invalid_uids
                        and suid not in conflicted_uids
                        and not (acq_conflicted and suid in acq_linked)
                        and uid_digests.get(suid, set()) == {acq_d}
                        and len(uid_devices.get(suid, set())) <= 1
                        and not any(
                            _attempt_conflicts_with_saved(copy, acq)
                            for copy in uid_copies.get(suid, ())
                        )
                    )
                    is_allowed_rec = acq_d is not None and allowed_reconciled.get(suid) == acq_d
                    if not can_rec and not is_allowed_rec:
                        st["has_unresolved_id_only"] = True


def _apply_direct_hardware_closure(
    records: Sequence[dict[str, Any]],
    seed_digests: set[str] | frozenset[str] = frozenset(),
    seed_uids: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Upgrade simulated acquisitions backed by explicit hardware evidence via direct counts
    digests or valid unique physical ``attempt_id``s (excluding restriction-only
    ``linked_attempt_ids`` and ``linked_counts_sha256``), iterating to a fixed point. Returns True
    if any acquisition was upgraded."""
    hw_digests: set[str] = set(seed_digests)
    hw_uids: set[str] = {u for u in seed_uids if is_unique_attempt_id(u)}
    any_upgraded = False
    hw_changed = True
    while hw_changed:
        hw_changed = False
        for r in records:
            r_uid = _unique_attempt_id(r)
            r_direct = _all_counts_claims(r)[0]
            is_hw = (
                _has_explicit_hardware_evidence(r)
                or bool(r_direct & hw_digests)
                or (r_uid is not None and r_uid in hw_uids)
            )
            if not is_hw:
                continue
            if (
                _is_saved_acquisition(r)
                and not _contradictory_source_type(r)
                and (r.get("source") == "simulated" or r.get("device_type") == "simulator")
            ):
                _upgrade_simulated_to_hardware(r)
                any_upgraded = True
                hw_changed = True
            before_d = len(hw_digests)
            before_u = len(hw_uids)
            hw_digests.update(r_direct)
            if r_uid is not None:
                hw_uids.add(r_uid)
            if len(hw_digests) != before_d or len(hw_uids) != before_u:
                hw_changed = True
    return any_upgraded


def _apply_n3a_unnamed_claims(
    acq: dict[str, Any],
    acq_d: str,
    unnamed_saved: Sequence[tuple[int, dict[str, Any]]],
    unnamed_raw: Sequence[tuple[int, dict[str, Any], Mapping[str, Any] | None]],
    *,
    ambig_saved_targets: dict[int, set[str]],
    ambig_raw_targets: dict[
        int, list[tuple[str, Mapping[str, Any], dict[str, Any], Mapping[str, Any] | None]]
    ],
    absorbed_raw: set[int],
    extra_digests: Mapping[int, set[str]] | None = None,
) -> None:
    """Apply policy N3-A for unnamed direct claims beside a named acquisition: flag
    ``contradictory_attempt``, apply conservative restrictions onto ``acq``, and record ``acq_d``
    for deterministic ``run_counts`` persistence so reloads stay identical."""
    acq_reasons = _explicit_reasons(acq)
    acq_reasons.add("contradictory_attempt")
    acq["ineligible_reasons"] = sorted(acq_reasons)
    if "interval_eligible" in acq:
        acq["interval_eligible"] = False
    for s_idx, u_stub in unnamed_saved:
        _apply_stub_restrictions(acq, u_stub)
        ambig_saved_targets.setdefault(s_idx, set()).add(acq_d)
    for r_idx, r_row, r_origin in unnamed_raw:
        _apply_stub_restrictions(acq, r_row, origin=r_origin, extra_digests=extra_digests)
        ambig_raw_targets.setdefault(r_idx, []).append((acq_d, acq, r_row, r_origin))
        absorbed_raw.add(r_idx)


def _reconcile_superseded_stubs(
    rows: Sequence[dict[str, Any]],
    origins: Sequence[Mapping[str, Any] | None],
    saved_acqs: Sequence[dict[str, Any]],
    saved_stubs: Sequence[dict[str, Any]],
    *,
    extra_digests: Mapping[int, set[str]] | None = None,
    ambiguous_anon_digests: set[str] | None = None,
    ambiguous_role_live: set[int] | None = None,
    live_has_own_named_claim: set[int] | None = None,
    live_n3a_active: set[int] | None = None,
    raw_attempts: Sequence[Mapping[str, Any]] = (),
    pre_explicit_hw_digests: set[str] | None = None,
    invalid_claim_uids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[int], set[int]]:
    """Reconcile all saved no_counts stubs and raw non-acquisition attempt rows against saved
    and live acquisitions using strict same-submission matching.

    Explicit hardware evidence on any direct claim for a primary counts digest reconciles onto
    every matching acquisition (live or saved) to a fixed point before submission matching.
    Unnamed placeholders connected to multiple explicit completions resolve and retire BEFORE any
    acquisition absorbs an explicit record so reloads never promote an absorbed digest onto a
    conflicting stub (policy R3-A). Conflicting multi-digest or un-reconcilable submissions apply
    conservative restrictions while retaining one deterministic pending record across all storage
    forms and reloads (policies Q4-A1 and R3-A), and acquisitions sharing one physical submission
    ID across different primary counts digests reconcile their conflict and worst completion
    (policy Q3-A).
    """
    saved_acqs_ordered = sorted(saved_acqs, key=_sort_key)
    live_acqs = sorted(
        [(idx, r) for idx, r in enumerate(rows) if _is_saved_acquisition(r)],
        key=lambda pair: _sort_key(pair[1]),
    )
    raw_stubs = [
        (idx, r, origins[idx]) for idx, r in enumerate(rows) if not _is_saved_acquisition(r)
    ]
    explicit_hw_digests: set[str] = set(pre_explicit_hw_digests or ())
    for _, r_row, r_origin in raw_stubs:
        if _has_explicit_hardware_evidence(r_row) or (
            r_origin is not None and _has_explicit_hardware_evidence(r_origin)
        ):
            explicit_hw_digests.update(_submission_digests(r_row, r_origin, extra_digests))
    for raw_att in raw_attempts:
        if _has_explicit_hardware_evidence(raw_att):
            explicit_hw_digests.update(_all_counts_claims(raw_att)[0])
    _apply_direct_hardware_closure(
        [
            *saved_acqs_ordered,
            *(r for _, r in live_acqs),
            *saved_stubs,
            *(r for _, r, _ in raw_stubs),
        ],
        seed_digests=explicit_hw_digests,
    )

    uid_digests: dict[str, set[str]] = {}
    invalid_evidence_uids: set[str] = set(invalid_claim_uids or ())
    conflicted_submission_uids: set[str] = set(invalid_claim_uids or ())
    uid_copies: dict[str, list[Mapping[str, Any]]] = {}
    uid_devices: dict[str, set[str]] = {}
    uid_run_ats: dict[str, list[Any]] = {}
    uid_pids: dict[str, set[str]] = {}
    uid_pfps: dict[str, set[str]] = {}
    uid_roles: dict[str, list[Any]] = {}
    orig_id_only_uids: set[str] = set()

    def _index_uid_copy(uid: str, rec: Mapping[str, Any], ds: set[str]) -> None:
        uid_digests.setdefault(uid, set()).update(ds)
        uid_copies.setdefault(uid, []).append(rec)
        if _has_invalid_claim_evidence(rec):
            invalid_evidence_uids.add(uid)
            conflicted_submission_uids.add(uid)
        if "contradictory_attempt" in _explicit_reasons(rec):
            conflicted_submission_uids.add(uid)
        raw_dev = rec.get("device")
        if not is_missing_device(raw_dev):
            norm_dev = _device_norm(raw_dev)
            if norm_dev is None:
                conflicted_submission_uids.add(uid)
            else:
                uid_devices.setdefault(uid, set()).add(norm_dev)
        if rec.get("run_at") is not None:
            uid_run_ats.setdefault(uid, []).append(rec["run_at"])
        if rec.get("profile_id") is not None:
            norm_pid = _device_norm(rec["profile_id"])
            if norm_pid is None:
                conflicted_submission_uids.add(uid)
            else:
                uid_pids.setdefault(uid, set()).add(norm_pid)
        if rec.get("profile_fingerprint") is not None:
            norm_pfp = _fingerprint_digest(rec["profile_fingerprint"])
            if norm_pfp is None:
                conflicted_submission_uids.add(uid)
            else:
                uid_pfps.setdefault(uid, set()).add(norm_pfp)
        if (rec_role := _explicit_record_role(rec)) is not None:
            uid_roles.setdefault(uid, []).append(rec_role)

    for stub in saved_stubs:
        if (uid := _unique_attempt_id(stub)) is not None:
            ds = _all_counts_claims(stub)[0]
            _index_uid_copy(uid, stub, ds)
            if not ds or stub.get("has_unresolved_id_only") is True:
                orig_id_only_uids.add(uid)
    for _, r_row, r_origin in raw_stubs:
        uid = _unique_attempt_id(r_row) or (
            _unique_attempt_id(r_origin) if r_origin is not None else None
        )
        if uid is not None:
            ds = _submission_digests(r_row, r_origin, extra_digests)
            _index_uid_copy(uid, r_row, ds)
            if r_origin is not None:
                _index_uid_copy(uid, r_origin, ds)
    for raw_att in raw_attempts:
        if (uid := _unique_attempt_id(raw_att)) is not None:
            ds = _all_counts_claims(raw_att)[0]
            _index_uid_copy(uid, raw_att, ds)
            if not ds:
                orig_id_only_uids.add(uid)
    for uid, ts_list in uid_run_ats.items():
        parsed_ts = [_parse_utc(v) for v in ts_list]
        if any(ts is None for ts in parsed_ts) or len(set(parsed_ts)) > 1:
            conflicted_submission_uids.add(uid)
    for uid, pid_set in uid_pids.items():
        if len(pid_set) > 1:
            conflicted_submission_uids.add(uid)
    for uid, pfp_set in uid_pfps.items():
        if len(pfp_set) > 1:
            conflicted_submission_uids.add(uid)
    for uid, role_list in uid_roles.items():
        if len(role_list) > 1 and _resolve_role(*role_list)[1]:
            conflicted_submission_uids.add(uid)
    for l_idx, l_row in live_acqs:
        if (luid := _unique_attempt_id(l_row)) is not None:
            if (ld := _primary_digest(l_row)) is not None:
                uid_digests.setdefault(luid, set()).add(ld)
            l_orig = origins[l_idx]
            if l_orig is not None and _unique_attempt_id(l_orig) == luid:
                uid_digests.setdefault(luid, set()).update(
                    _submission_digests(l_row, l_orig, extra_digests)
                )
    for s_acq in saved_acqs_ordered:
        if (suid := _unique_attempt_id(s_acq)) is not None:
            if (sd := _primary_digest(s_acq)) is not None:
                uid_digests.setdefault(suid, set()).add(sd)

    # Build unambiguous reconciliation target map across all live and saved acquisitions:
    # physical attempt_id takes precedence, and >1 anonymous target withholds the fallback.
    physical_uid_acqs: dict[str, set[str]] = {}
    reconciled_uid_targets: dict[str, set[str]] = {}
    acq_by_primary: dict[str, list[dict[str, Any]]] = {}
    all_acqs_ordered = [*saved_acqs_ordered, *(r for _, r in live_acqs)]
    prior_acq_conflict_uids: dict[int, set[str]] = {}
    for acq_item in all_acqs_ordered:
        ad = _primary_digest(acq_item)
        if ad is not None:
            acq_by_primary.setdefault(ad, []).append(acq_item)
        if (
            "contradictory_attempt" in _explicit_reasons(acq_item)
            or acq_item.get("has_invalid_counts_claim") is True
        ):
            prior_acq_conflict_uids[id(acq_item)] = set(_saved_unique_ids(acq_item))
        auid = _unique_attempt_id(acq_item)
        if auid is not None:
            physical_uid_acqs.setdefault(auid, set()).add(ad or "")
        else:
            for ruid in _reconciled_attempt_ids(acq_item):
                reconciled_uid_targets.setdefault(ruid, set()).add(ad or "")

    def _uid_reconcilable_for(
        uid: str,
        acq_item: Mapping[str, Any],
        acq_d: str | None,
        *,
        require_direct_digest: bool,
    ) -> bool:
        if acq_d is None:
            return False
        if uid in physical_uid_acqs:
            return False
        if uid in invalid_evidence_uids or uid in conflicted_submission_uids:
            return False
        if uid in prior_acq_conflict_uids.get(id(acq_item), ()):
            return False
        ds = uid_digests.get(uid, set())
        if require_direct_digest:
            if ds != {acq_d}:
                return False
        elif ds and ds != {acq_d}:
            return False
        if len(uid_devices.get(uid, set())) > 1:
            return False
        if any(_attempt_conflicts_with_saved(copy, acq_item) for copy in uid_copies.get(uid, ())):
            return False
        return True

    allowed_reconciled: dict[str, str] = {}
    for ruid, targets in reconciled_uid_targets.items():
        if len(targets) != 1:
            continue
        (target_d,) = targets
        if not target_d:
            continue
        target_acqs = acq_by_primary.get(target_d, ())
        if target_acqs and all(
            _uid_reconcilable_for(ruid, t_acq, target_d, require_direct_digest=False)
            for t_acq in target_acqs
        ):
            allowed_reconciled[ruid] = target_d

    # Build connected unnamed submission components across saved and raw stubs together BEFORE
    # matching acquisitions. When a component bridges multiple explicit completions (including an
    # already-absorbed explicit partner evidenced by mutual restriction links on reload), propagate
    # placeholder restrictions onto all explicit partners and retire placeholders BEFORE any
    # absorption so reloads never promote an absorbed digest onto a conflicting stub.
    unnamed_entries_by_sub: dict[str, list[tuple[Any, ...]]] = {}
    for s_idx, stub in enumerate(saved_stubs):
        if _unique_attempt_id(stub) is None:
            unnamed_entries_by_sub.setdefault(_unnamed_sub_id(stub), []).append(
                ("saved", s_idx, stub)
            )
    for r_idx, r_row, r_origin in raw_stubs:
        if _unique_attempt_id(r_row) is None and (
            r_origin is None or _unique_attempt_id(r_origin) is None
        ):
            unnamed_entries_by_sub.setdefault(
                _unnamed_sub_id(r_row, r_origin, is_raw=(r_origin is None)), []
            ).append(("raw", r_idx, r_row, r_origin))
    for l_idx, l_row in live_acqs:
        l_orig = origins[l_idx]
        if l_orig is not None and _unique_attempt_id(l_orig) is None:
            unnamed_entries_by_sub.setdefault(_unnamed_sub_id(l_orig, is_raw=True), []).append(
                ("live_origin", l_idx, l_row, l_orig)
            )

    def _unnamed_entry_ds(entry: tuple[Any, ...]) -> set[str]:
        if entry[0] == "saved":
            return _all_counts_claims(entry[2])[0]
        if entry[0] == "live_origin":
            l_orig = entry[3]
            ds = set(_all_counts_claims(l_orig)[0])
            if extra_digests is not None:
                ds.update(extra_digests.get(id(l_orig), ()))
            return ds
        return _submission_digests(entry[2], entry[3], extra_digests)

    def _unnamed_entry_links(entry: tuple[Any, ...]) -> set[str]:
        links_set = set(_linked_counts_digests(entry[2]))
        if entry[0] in ("raw", "live_origin") and entry[3] is not None:
            links_set.update(_linked_counts_digests(entry[3]))
        return links_set

    def _unnamed_entry_comp(entry: tuple[Any, ...]) -> str | None:
        if entry[0] == "saved":
            return _explicit_record_completion(entry[2])
        if entry[0] == "live_origin":
            return _explicit_record_completion(entry[3])
        return _explicit_record_completion(entry[2], entry[3])

    dropped_stubs: set[int] = set()
    absorbed_raw: set[int] = set()
    absorbed_live: set[int] = set()
    pre_retired_saved: set[int] = set()
    pre_retired_raw: set[int] = set()
    persisted_stubs: list[dict[str, Any]] = []
    all_acquired_digests = set(acq_by_primary)
    unnamed_comp_digests: dict[tuple[str, int], set[str]] = {}
    for sub_id in sorted(unnamed_entries_by_sub):
        for ds_tuple, comp_items in _partition_unnamed_components(
            unnamed_entries_by_sub[sub_id], _unnamed_entry_ds
        ):
            if not ds_tuple:
                continue
            ds_set = set(ds_tuple)
            ex_items = [item for item in comp_items if _unnamed_entry_comp(item) is not None]
            unspec_items = [item for item in comp_items if _unnamed_entry_comp(item) is None]
            ex_comps = {_unnamed_entry_comp(item) for item in ex_items}
            is_multi_comp = len(ex_comps) >= 2
            bridged_acqs: list[dict[str, Any]] = []
            if not is_multi_comp and len(ex_comps) == 1 and unspec_items:
                (only_ex_comp,) = ex_comps
                ex_ds = set().union(*(_unnamed_entry_ds(item) for item in ex_items))
                bridge_ds = ds_set - ex_ds
                if bridge_ds:
                    bridged_acqs = [
                        acq_it
                        for acq_it in saved_acqs_ordered
                        if (ad := _primary_digest(acq_it)) is not None
                        and ad in bridge_ds
                        and _explicit_record_completion(acq_it) not in (None, only_ex_comp)
                        and bool(ex_ds & set(_linked_counts_digests(acq_it)))
                    ]
                    if bridged_acqs:
                        is_multi_comp = True
            if is_multi_comp:
                # Within a multi-completion component, keep different completions' direct digests
                # disjoint, while uniting overlapping direct digests across copies of the SAME
                # explicit completion (which _held_rows / _unique_rows merge together).
                ex_by_comp: dict[str, list[tuple[Any, ...]]] = {}
                for it in ex_items:
                    c_name = _unnamed_entry_comp(it)
                    if c_name is not None:
                        ex_by_comp.setdefault(c_name, []).append(it)
                for same_items in ex_by_comp.values():
                    for sub_ds_t, sub_grp in _partition_unnamed_components(
                        same_items, _unnamed_entry_ds
                    ):
                        if sub_ds_t:
                            sub_ds = set(sub_ds_t)
                            for it in sub_grp:
                                unnamed_comp_digests[(it[0], it[1])] = sub_ds
                # Only pre-retire placeholders here when an acquisition actually overlaps this
                # component (and could otherwise absorb an explicit copy before _held_rows runs).
                # When no acquisition overlaps, _held_rows / _unique_rows resolve pending stubs
                # directly so spawned explicit stubs stay in early_rows.
                if unspec_items and bool(ds_set & all_acquired_digests):
                    ordered_unspec = sorted(unspec_items, key=lambda entry: _canonical(entry[2]))
                    has_saved_unspec = any(u_entry[0] == "saved" for u_entry in ordered_unspec)
                    for target_entry in ex_items:
                        if target_entry[0] == "live_origin":
                            continue
                        target_dict = target_entry[2]
                        for u_entry in ordered_unspec:
                            u_orig = u_entry[3] if u_entry[0] in ("raw", "live_origin") else None
                            u_rec = u_entry[3] if u_entry[0] == "live_origin" else u_entry[2]
                            _propagate_unspecified_restrictions(
                                target_dict,
                                u_rec,
                                u_origin=u_orig,
                                extra_digests=extra_digests,
                            )
                        if has_saved_unspec and target_entry[0] == "raw":
                            # Persist raw explicit targets that absorbed restrictions/links from a
                            # retired saved placeholder into early_rows so reloads never lose them.
                            persisted_stubs.append(dict(target_dict))
                            absorbed_raw.add(target_entry[1])
                    for target_acq in bridged_acqs:
                        for u_entry in ordered_unspec:
                            u_orig = u_entry[3] if u_entry[0] in ("raw", "live_origin") else None
                            u_rec = u_entry[3] if u_entry[0] == "live_origin" else u_entry[2]
                            _propagate_unspecified_restrictions(
                                target_acq,
                                u_rec,
                                u_origin=u_orig,
                                extra_digests=extra_digests,
                            )
                    for u_entry in unspec_items:
                        if u_entry[0] == "saved":
                            pre_retired_saved.add(u_entry[1])
                            dropped_stubs.add(u_entry[1])
                        elif u_entry[0] == "raw":
                            pre_retired_raw.add(u_entry[1])
                            absorbed_raw.add(u_entry[1])
            else:
                comp_ds = set(ds_tuple)
                for item in comp_items:
                    unnamed_comp_digests[(item[0], item[1])] = comp_ds

    ambig_saved_targets: dict[int, set[str]] = {}
    ambig_raw_targets: dict[
        int, list[tuple[str, Mapping[str, Any], dict[str, Any], Mapping[str, Any] | None]]
    ] = {}
    ambig_live_targets: dict[
        int, list[tuple[str, Mapping[str, Any], dict[str, Any], Mapping[str, Any] | None]]
    ] = {}
    ambig_digests = ambiguous_anon_digests or set()
    ambig_roles = ambiguous_role_live or set()
    own_named_live = live_has_own_named_claim or set()
    n3a_live = live_n3a_active or set()

    def _sync_acq_conflict_state(acq: Mapping[str, Any], acq_d: str | None) -> None:
        """Record any newly introduced conflict on ``acq`` into ``prior_acq_conflict_uids`` and
        invalidate stale ``allowed_reconciled`` entries before reconciliation decisions (T2)."""
        if (
            "contradictory_attempt" in _explicit_reasons(acq)
            or acq.get("has_invalid_counts_claim") is True
        ):
            linked_u = set(_saved_unique_ids(acq))
            prior_acq_conflict_uids.setdefault(id(acq), set()).update(linked_u)
            if acq_d is not None:
                for cu in linked_u:
                    if allowed_reconciled.get(cu) == acq_d:
                        allowed_reconciled.pop(cu, None)

    def _reconcile_single_anon_matches(
        acq: dict[str, Any],
        acq_d: str | None,
        matched_saved: Sequence[tuple[int, dict[str, Any]]],
        matched_raw: Sequence[tuple[int, dict[str, Any], Mapping[str, Any] | None]],
        *,
        allow_absorption: bool = True,
    ) -> None:
        # Decide absorption once per named submission (Q4-A1 / R3-A) and per unnamed component so
        # all storage forms (RR, RS, SR, SS) and reloads produce the same pending inventory.
        saved_by_uid: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        raw_by_uid: dict[str, list[tuple[int, dict[str, Any], Mapping[str, Any] | None]]] = {}
        unnamed_s: list[tuple[int, dict[str, Any]]] = []
        unnamed_r: list[tuple[int, dict[str, Any], Mapping[str, Any] | None]] = []
        for s_idx, stub in matched_saved:
            if (suid := _unique_attempt_id(stub)) is not None:
                saved_by_uid.setdefault(suid, []).append((s_idx, stub))
            else:
                unnamed_s.append((s_idx, stub))
        for r_idx, r_row, r_origin in matched_raw:
            ruid = _unique_attempt_id(r_row) or (
                _unique_attempt_id(r_origin) if r_origin is not None else None
            )
            if ruid is not None:
                raw_by_uid.setdefault(ruid, []).append((r_idx, r_row, r_origin))
            else:
                unnamed_r.append((r_idx, r_row, r_origin))
        # Pass 1: apply every matched restriction onto ``acq`` first, then update final conflict
        # state before deciding reconciliation, unresolved-ID-only retention, or absorption (T2).
        all_matched_uids = sorted(set(saved_by_uid) | set(raw_by_uid))
        for uid in all_matched_uids:
            for _, stub in saved_by_uid.get(uid, ()):
                _apply_stub_restrictions(acq, stub)
            for _, r_row, r_origin in raw_by_uid.get(uid, ()):
                _apply_stub_restrictions(acq, r_row, origin=r_origin, extra_digests=extra_digests)
        for _, stub in unnamed_s:
            _apply_stub_restrictions(acq, stub)
        for _, r_row, r_origin in unnamed_r:
            _apply_stub_restrictions(acq, r_row, origin=r_origin, extra_digests=extra_digests)
        _sync_acq_conflict_state(acq, acq_d)
        # Pass 2: decide per-submission reconciliation, unresolved-ID-only retention, or absorption.
        for uid in all_matched_uids:
            s_copies = saved_by_uid.get(uid, ())
            r_copies = raw_by_uid.get(uid, ())
            can_reconcile = _uid_reconcilable_for(uid, acq, acq_d, require_direct_digest=True)
            uid_all_ds = uid_digests.get(uid, set())
            phys_all_acquired = (
                uid in physical_uid_acqs
                and uid_all_ds <= all_acquired_digests
                and not (uid_all_ds & ambig_digests)
            )
            has_other_digest = (
                acq_d is not None and bool(uid_all_ds - {acq_d}) and not phys_all_acquired
            )
            is_allowed_reconciled = acq_d is not None and allowed_reconciled.get(uid) == acq_d
            has_unresolved_id_only = (
                (not has_other_digest)
                and (not can_reconcile)
                and (not is_allowed_reconciled)
                and (uid not in physical_uid_acqs)
                and (uid in orig_id_only_uids)
            )
            if has_other_digest:
                # Retain every copy of this conflicting multi-digest submission; _held_rows and
                # _unique_rows merge them into one pending stub with joined permission.
                continue
            if has_unresolved_id_only:
                # Retain every copy of this un-reconcilable ID-only submission with its direct
                # claims intact and mark it explicitly so pure exact-digest conflicts can still be
                # suppressed while genuine unresolved ID-only conflicts stay visible (T4 / U1).
                for _, stub in s_copies:
                    stub["has_unresolved_id_only"] = True
                for _, r_row, _ in r_copies:
                    r_row["has_unresolved_id_only"] = True
                continue
            if not allow_absorption:
                continue
            for s_idx, stub in s_copies:
                own_ds = _all_counts_claims(stub)[0]
                if acq_d is not None and own_ds == {acq_d}:
                    if can_reconcile:
                        acq["reconciled_attempt_ids"] = sorted(
                            set(_reconciled_attempt_ids(acq)) | {uid}
                        )
                    dropped_stubs.add(s_idx)
                elif not own_ds and (can_reconcile or is_allowed_reconciled):
                    dropped_stubs.add(s_idx)
            for r_idx, r_row, r_origin in r_copies:
                own_ds = _submission_digests(r_row, r_origin, extra_digests)
                if acq_d is not None and own_ds == {acq_d}:
                    if can_reconcile and _unique_attempt_id(acq) is None:
                        acq["reconciled_attempt_ids"] = sorted(
                            set(_reconciled_attempt_ids(acq)) | {uid}
                        )
                    absorbed_raw.add(r_idx)
                elif not own_ds and (can_reconcile or is_allowed_reconciled):
                    absorbed_raw.add(r_idx)
        if allow_absorption:
            for s_idx, stub in unnamed_s:
                own_ds = _all_counts_claims(stub)[0]
                comp_ds = unnamed_comp_digests.get(("saved", s_idx), own_ds)
                if acq_d is None or not (comp_ds - {acq_d}):
                    dropped_stubs.add(s_idx)
            for r_idx, r_row, r_origin in unnamed_r:
                own_ds = _submission_digests(r_row, r_origin, extra_digests)
                comp_ds = unnamed_comp_digests.get(("raw", r_idx), own_ds)
                if acq_d is None or not (comp_ds - {acq_d}):
                    absorbed_raw.add(r_idx)

    for acq in saved_acqs_ordered:
        acq_uid = _unique_attempt_id(acq)
        acq_d = _primary_digest(acq)
        # Reconcile physical measurement evidence across EVERY live acquisition sharing the same
        # primary counts digest BEFORE submission matching or digest-based dropping, so hardware
        # evidence never disappears when submission IDs differ or simulator stubs are present.
        if acq_d is not None:
            for _, l_row in live_acqs:
                if _primary_digest(l_row) == acq_d:
                    _merge_measurement_evidence(acq, l_row, prefer_other_identity=True)
        matched_saved = [
            (s_idx, stub)
            for s_idx, stub in enumerate(saved_stubs)
            if s_idx not in pre_retired_saved
            and _same_submission(
                acq,
                stub,
                uid_digests=uid_digests,
                comp_digests=unnamed_comp_digests.get(("saved", s_idx)),
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_evidence_uids,
            )
        ]
        matched_raw = [
            (r_idx, r_row, r_origin)
            for r_idx, r_row, r_origin in raw_stubs
            if r_idx not in pre_retired_raw
            and _same_submission(
                acq,
                r_row,
                r_origin,
                extra_digests,
                uid_digests=uid_digests,
                comp_digests=unnamed_comp_digests.get(("raw", r_idx)),
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_evidence_uids,
            )
        ]
        matched_live = [
            (l_idx, l_row)
            for l_idx, l_row in live_acqs
            if acq_d is not None
            and _primary_digest(l_row) == acq_d
            and _same_submission(acq, l_row, origins[l_idx], extra_digests)
        ]
        if acq_uid is not None:
            named_saved = [
                (s_idx, stub)
                for s_idx, stub in matched_saved
                if _unique_attempt_id(stub) == acq_uid
            ]
            unnamed_saved = [
                (s_idx, stub) for s_idx, stub in matched_saved if _unique_attempt_id(stub) is None
            ]
            named_raw = [
                (r_idx, r_row, r_origin)
                for r_idx, r_row, r_origin in matched_raw
                if (
                    _unique_attempt_id(r_row) == acq_uid
                    or (r_origin is not None and _unique_attempt_id(r_origin) == acq_uid)
                )
            ]
            unnamed_raw = [
                (r_idx, r_row, r_origin)
                for r_idx, r_row, r_origin in matched_raw
                if _unique_attempt_id(r_row) is None
                and (r_origin is None or _unique_attempt_id(r_origin) is None)
            ]
            named_live = [
                (l_idx, l_row)
                for l_idx, l_row in matched_live
                if _unique_attempt_id(l_row) == acq_uid
            ]
            # A duplicate live copy of the same named original is not an independent named
            # claimant for N3-A unless it actually carries an own named claim or active N3-A.
            named_live_claims = [
                l_idx for l_idx, _ in named_live if l_idx in own_named_live or l_idx in n3a_live
            ]
            for l_idx, l_row in named_live:
                _merge_live_restrictions(acq, l_row, preserve_role=(l_idx in ambig_roles))
                absorbed_live.add(l_idx)
                l_orig = origins[l_idx]
                if l_orig is not None and acq_d is not None:
                    l_uid = _unique_attempt_id(l_orig)
                    if l_uid is not None:
                        l_all_ds = uid_digests.get(l_uid, set())
                        l_phys_all = (
                            l_uid in physical_uid_acqs
                            and l_all_ds <= all_acquired_digests
                            and not (l_all_ds & ambig_digests)
                        )
                        if bool(l_all_ds - {acq_d}) and not l_phys_all:
                            persisted_stubs.append(
                                attempt_row(
                                    l_orig,
                                    extra_digests=extra_digests.get(id(l_orig))
                                    if extra_digests is not None
                                    else None,
                                )
                            )
            if named_saved or named_raw or named_live_claims:
                acq_uid_ds = uid_digests.get(acq_uid, set())
                has_other_digest = (
                    acq_d is not None
                    and bool(acq_uid_ds - {acq_d})
                    and not (
                        acq_uid in physical_uid_acqs
                        and acq_uid_ds <= all_acquired_digests
                        and not (acq_uid_ds & ambig_digests)
                    )
                )
                own_acq_set = {acq_d} if acq_d is not None else set()
                for s_idx, stub in named_saved:
                    _apply_stub_restrictions(acq, stub)
                    if not has_other_digest and not (
                        (_all_counts_claims(stub)[0] - own_acq_set) & ambig_digests
                    ):
                        dropped_stubs.add(s_idx)
                for r_idx, r_row, r_origin in named_raw:
                    _apply_stub_restrictions(
                        acq, r_row, origin=r_origin, extra_digests=extra_digests
                    )
                    if not has_other_digest and not (
                        (_submission_digests(r_row, r_origin, extra_digests) - own_acq_set)
                        & ambig_digests
                    ):
                        absorbed_raw.add(r_idx)
                # N3-A: when a named acquisition also has unnamed direct claims beside its own
                # named claim, apply their conservative restrictions immediately on the first build
                # and persist them as digest-bearing stubs so reloads stay identical.
                if (unnamed_saved or unnamed_raw) and acq_d is not None:
                    _apply_n3a_unnamed_claims(
                        acq,
                        acq_d,
                        unnamed_saved,
                        unnamed_raw,
                        ambig_saved_targets=ambig_saved_targets,
                        ambig_raw_targets=ambig_raw_targets,
                        absorbed_raw=absorbed_raw,
                        extra_digests=extra_digests,
                    )
            elif acq_d is not None and (
                len(
                    _collapse_claimant_keys(
                        {_claimant_key(s) for _, s in unnamed_saved}
                        | {_claimant_key(r, o, is_raw=(o is None)) for _, r, o in unnamed_raw}
                    )
                )
                > 1
                or any(_digest(stub.get("run_counts")) == acq_d for _, stub in unnamed_saved)
            ):
                _apply_n3a_unnamed_claims(
                    acq,
                    acq_d,
                    unnamed_saved,
                    unnamed_raw,
                    ambig_saved_targets=ambig_saved_targets,
                    ambig_raw_targets=ambig_raw_targets,
                    absorbed_raw=absorbed_raw,
                    extra_digests=extra_digests,
                )
            else:
                # Single unnamed claimant (including compatible unspecified + explicit copies on
                # the same substitute ID): apply all matching copies and absorb clean matches
                # while retaining conflicting non-subset copies so reloads stay identical.
                for s_idx, stub in matched_saved:
                    own_ds = _all_counts_claims(stub)[0]
                    comp_ds = unnamed_comp_digests.get(("saved", s_idx), own_ds)
                    _apply_stub_restrictions(acq, stub)
                    if acq_d is None or not (comp_ds - {acq_d}):
                        dropped_stubs.add(s_idx)
                for r_idx, r_row, r_origin in matched_raw:
                    own_ds = _submission_digests(r_row, r_origin, extra_digests)
                    comp_ds = unnamed_comp_digests.get(("raw", r_idx), own_ds)
                    _apply_stub_restrictions(
                        acq, r_row, origin=r_origin, extra_digests=extra_digests
                    )
                    if acq_d is None or not (comp_ds - {acq_d}):
                        absorbed_raw.add(r_idx)
                for l_idx, l_row in matched_live:
                    if l_idx not in absorbed_live:
                        _merge_live_restrictions(acq, l_row, preserve_role=(l_idx in ambig_roles))
                        absorbed_live.add(l_idx)
        elif acq_d is not None and acq_d in ambig_digests:
            # M3-A / J5-A: ambiguous anonymous acquisition (>1 distinct actual claimant, named or
            # unnamed). Preserve measured completion, reconcile live restrictions/source, flag
            # contradictory_attempt, and record every conflicting submission (named and unnamed)
            # for deterministic ``run_counts`` persistence across reloads.
            reasons = list(acq.get("ineligible_reasons") or ())
            if "contradictory_attempt" not in reasons:
                reasons.append("contradictory_attempt")
            acq["ineligible_reasons"] = sorted(reasons)
            if "interval_eligible" in acq:
                acq["interval_eligible"] = False
            for s_idx, _ in matched_saved:
                ambig_saved_targets.setdefault(s_idx, set()).add(acq_d)
            for r_idx, r_row, r_origin in matched_raw:
                ambig_raw_targets.setdefault(r_idx, []).append((acq_d, acq, r_row, r_origin))
                absorbed_raw.add(r_idx)
            for l_idx, l_row in matched_live:
                _merge_live_restrictions(acq, l_row, preserve_role=(l_idx in ambig_roles))
                if origins[l_idx] is not None:
                    ambig_live_targets.setdefault(l_idx, []).append(
                        (acq_d, acq, l_row, origins[l_idx])
                    )
                absorbed_live.add(l_idx)
        else:
            _reconcile_single_anon_matches(acq, acq_d, matched_saved, matched_raw)
            for l_idx, l_row in matched_live:
                _merge_live_restrictions(acq, l_row, preserve_role=(l_idx in ambig_roles))
                absorbed_live.add(l_idx)
        # Update final conflict state after all stub and live merges on ``acq``, then retire all
        # reconciled_attempt_ids whenever the acquisition has a physical attempt_id or conflicts;
        # otherwise keep only still-eligible IDs present in linked_attempt_ids (policy T2).
        _sync_acq_conflict_state(acq, acq_d)
        if _unique_attempt_id(acq) is not None:
            acq.pop("reconciled_attempt_ids", None)
        elif acq.get("reconciled_attempt_ids"):
            linked_now = set(acq.get("linked_attempt_ids") or ())
            kept_rec = [
                ruid
                for ruid in _reconciled_attempt_ids(acq)
                if ruid in linked_now
                and (
                    (acq_d is not None and allowed_reconciled.get(ruid) == acq_d)
                    or _uid_reconcilable_for(ruid, acq, acq_d, require_direct_digest=True)
                )
            ]
            if kept_rec:
                acq["reconciled_attempt_ids"] = sorted(set(kept_rec))
            else:
                acq.pop("reconciled_attempt_ids", None)

    for l_idx, live in live_acqs:
        if l_idx in absorbed_live:
            continue
        live_uid = _unique_attempt_id(live)
        live_d = _digest(live.get("run_counts")) or _digest(live.get("counts"))
        matched_saved = [
            (s_idx, stub)
            for s_idx, stub in enumerate(saved_stubs)
            if s_idx not in pre_retired_saved
            and _same_submission(
                live,
                stub,
                uid_digests=uid_digests,
                comp_digests=unnamed_comp_digests.get(("saved", s_idx)),
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_evidence_uids,
            )
        ]
        matched_raw = [
            (r_idx, r_row, r_origin)
            for r_idx, r_row, r_origin in raw_stubs
            if r_idx not in pre_retired_raw
            and _same_submission(
                live,
                r_row,
                r_origin,
                extra_digests,
                uid_digests=uid_digests,
                comp_digests=unnamed_comp_digests.get(("raw", r_idx)),
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_evidence_uids,
            )
        ]
        l_orig = origins[l_idx]
        if matched_saved or matched_raw:
            if live_uid is not None:
                named_saved = [
                    (s_idx, s) for s_idx, s in matched_saved if _unique_attempt_id(s) == live_uid
                ]
                unnamed_saved = [
                    (s_idx, s) for s_idx, s in matched_saved if _unique_attempt_id(s) is None
                ]
                named_raw = [
                    (r_idx, r_row, r_origin)
                    for r_idx, r_row, r_origin in matched_raw
                    if (
                        _unique_attempt_id(r_row) == live_uid
                        or (r_origin is not None and _unique_attempt_id(r_origin) == live_uid)
                    )
                ]
                unnamed_raw = [
                    (r_idx, r_row, r_origin)
                    for r_idx, r_row, r_origin in matched_raw
                    if _unique_attempt_id(r_row) is None
                    and (r_origin is None or _unique_attempt_id(r_origin) is None)
                ]
                if named_saved or named_raw or l_idx in own_named_live or l_idx in n3a_live:
                    for _, stub in named_saved:
                        _apply_stub_restrictions(live, stub)
                    for _, r_row, r_origin in named_raw:
                        _apply_stub_restrictions(
                            live, r_row, origin=r_origin, extra_digests=extra_digests
                        )
                    if unnamed_saved and live_d is not None:
                        _apply_n3a_unnamed_claims(
                            live,
                            live_d,
                            unnamed_saved,
                            (),
                            ambig_saved_targets=ambig_saved_targets,
                            ambig_raw_targets=ambig_raw_targets,
                            absorbed_raw=absorbed_raw,
                            extra_digests=extra_digests,
                        )
                elif live_d is not None and (
                    len(
                        _collapse_claimant_keys(
                            {_claimant_key(s) for _, s in unnamed_saved}
                            | {_claimant_key(r, o, is_raw=(o is None)) for _, r, o in unnamed_raw}
                        )
                    )
                    > 1
                    or any(_digest(stub.get("run_counts")) == live_d for _, stub in unnamed_saved)
                ):
                    _apply_n3a_unnamed_claims(
                        live,
                        live_d,
                        unnamed_saved,
                        (),
                        ambig_saved_targets=ambig_saved_targets,
                        ambig_raw_targets=ambig_raw_targets,
                        absorbed_raw=absorbed_raw,
                        extra_digests=extra_digests,
                    )
                else:
                    for _, stub in matched_saved:
                        _apply_stub_restrictions(live, stub)
                    for _, r_row, r_origin in matched_raw:
                        _apply_stub_restrictions(
                            live, r_row, origin=r_origin, extra_digests=extra_digests
                        )
            elif live_d is not None and live_d in ambig_digests:
                reasons_live = list(live.get("ineligible_reasons") or ())
                if "contradictory_attempt" not in reasons_live:
                    reasons_live.append("contradictory_attempt")
                live["ineligible_reasons"] = sorted(reasons_live)
                if "interval_eligible" in live:
                    live["interval_eligible"] = False
                for s_idx, _ in matched_saved:
                    ambig_saved_targets.setdefault(s_idx, set()).add(live_d)
            else:
                _reconcile_single_anon_matches(
                    live, live_d, matched_saved, matched_raw, allow_absorption=False
                )
        # Preserve pending/conflicting direct claims of a selected live origin AFTER matched stub
        # restrictions update ``live`` so ``o_unresolved_id_only`` sees the final conflict state
        # (R22-7 / R22-17 / R21-11 / R23-6 / T4 / U1).
        if l_orig is not None and live_d is not None:
            orig_uid = _unique_attempt_id(l_orig)
            if orig_uid is not None:
                o_all_ds = uid_digests.get(orig_uid, set())
                o_phys_all = (
                    orig_uid in physical_uid_acqs
                    and o_all_ds <= all_acquired_digests
                    and not (o_all_ds & ambig_digests)
                )
                o_has_other = bool(o_all_ds - {live_d}) and not o_phys_all
                o_unresolved_id_only = (
                    not o_has_other
                    and live_uid != orig_uid
                    and orig_uid not in physical_uid_acqs
                    and orig_uid in orig_id_only_uids
                    and not _uid_reconcilable_for(
                        orig_uid, live, live_d, require_direct_digest=True
                    )
                    and allowed_reconciled.get(orig_uid) != live_d
                )
                if o_has_other or o_unresolved_id_only:
                    p_orig = attempt_row(
                        l_orig,
                        extra_digests=extra_digests.get(id(l_orig))
                        if extra_digests is not None
                        else None,
                    )
                    if o_unresolved_id_only:
                        p_orig["has_unresolved_id_only"] = True
                    persisted_stubs.append(p_orig)
            else:
                o_comp_ds = unnamed_comp_digests.get(
                    ("live_origin", l_idx),
                    _submission_digests(live, l_orig, extra_digests),
                )
                if bool(o_comp_ds - {live_d}):
                    p_unnamed = attempt_row(
                        l_orig,
                        extra_digests=extra_digests.get(id(l_orig))
                        if extra_digests is not None
                        else None,
                    )
                    live_has_named_match = live_uid is not None and (
                        l_idx in own_named_live
                        or l_idx in n3a_live
                        or any(_unique_attempt_id(s) == live_uid for _, s in matched_saved)
                        or any(
                            _unique_attempt_id(r) == live_uid
                            or (o is not None and _unique_attempt_id(o) == live_uid)
                            for _, r, o in matched_raw
                        )
                    )
                    if live_has_named_match:
                        p_unnamed["run_counts"] = live_d
                    persisted_stubs.append(p_unnamed)
        if _unique_attempt_id(live) is not None:
            live.pop("reconciled_attempt_ids", None)

    # Resolve deterministic ``run_counts`` targets for ambiguous/N3-A stubs after visiting every
    # acquisition so input order never selects which digest a shared pending stub stores.
    for s_idx, targets in sorted(ambig_saved_targets.items()):
        if s_idx in dropped_stubs:
            continue
        existing_rc = _digest(saved_stubs[s_idx].get("run_counts"))
        all_t = set(targets) | ({existing_rc} if existing_rc is not None else set())
        saved_stubs[s_idx]["run_counts"] = min(all_t)
    for _r_idx, entries in sorted(ambig_raw_targets.items()):
        acq_d, acq_obj, r_row, r_origin = min(entries, key=lambda item: item[0])
        persisted_stubs.append(
            _persist_ambiguous_stub(acq_obj, acq_d, r_row, r_origin, extra_digests=extra_digests)
        )
    for _l_idx, entries in sorted(ambig_live_targets.items()):
        acq_d, acq_obj, l_row, l_origin = min(entries, key=lambda item: item[0])
        persisted_stubs.append(
            _persist_ambiguous_stub(acq_obj, acq_d, l_row, l_origin, extra_digests=extra_digests)
        )

    _reconcile_same_id_acquisitions(
        [
            *saved_acqs_ordered,
            *(r for l_idx, r in live_acqs if l_idx not in absorbed_live),
        ]
    )

    remaining = [stub for idx, stub in enumerate(saved_stubs) if idx not in dropped_stubs]
    remaining.extend(persisted_stubs)
    return remaining, absorbed_raw, absorbed_live


def _without_superseded_stubs(
    main: Sequence[Mapping[str, Any]],
    early: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Exclude stubs in ``main`` and ``early`` that are superseded by a same-submission
    counts-bearing row in ``main`` or ``early`` so totals and Markdown never double-count retained
    stubs, preserving each surviving acquisition's original list. Conflicting claimants (named or
    unnamed, across both lists) for an ambiguous anonymous acquisition, conflicting multi-digest or
    explicitly marked un-reconciled ID-only pending stubs, and persisted conflicting unnamed stubs
    beside a named acquisition are never hidden."""
    acqs = [r for r in (*main, *early) if _is_saved_acquisition(r)]
    if not acqs:
        return list(main), list(early)
    superseded: set[tuple[str, int]] = set()
    all_stubs: list[tuple[tuple[str, int], Mapping[str, Any]]] = [
        *((("main", idx), r) for idx, r in enumerate(main) if not _is_saved_acquisition(r)),
        *((("early", idx), r) for idx, r in enumerate(early) if not _is_saved_acquisition(r)),
    ]
    uid_digests: dict[str, set[str]] = {}
    invalid_evidence_uids: set[str] = set()
    conflicted_submission_uids: set[str] = set()
    uid_copies: dict[str, list[Mapping[str, Any]]] = {}
    uid_devices: dict[str, set[str]] = {}
    for acq_r in acqs:
        if (uid := _unique_attempt_id(acq_r)) is not None:
            if (ad := _primary_digest(acq_r)) is not None:
                uid_digests.setdefault(uid, set()).add(ad)
    for _, stub in all_stubs:
        if (uid := _unique_attempt_id(stub)) is not None:
            uid_digests.setdefault(uid, set()).update(_all_counts_claims(stub)[0])
            uid_copies.setdefault(uid, []).append(stub)
            if _has_invalid_claim_evidence(stub):
                invalid_evidence_uids.add(uid)
                conflicted_submission_uids.add(uid)
            if "contradictory_attempt" in _explicit_reasons(stub):
                conflicted_submission_uids.add(uid)
            raw_dev = stub.get("device")
            if not is_missing_device(raw_dev):
                norm_dev = _device_norm(raw_dev)
                if norm_dev is None:
                    conflicted_submission_uids.add(uid)
                else:
                    uid_devices.setdefault(uid, set()).add(norm_dev)
    physical_uid_acqs: dict[str, set[str]] = {}
    reconciled_uid_targets: dict[str, set[str]] = {}
    acq_by_primary: dict[str, list[Mapping[str, Any]]] = {}
    for acq_r in acqs:
        ad = _primary_digest(acq_r)
        if ad is not None:
            acq_by_primary.setdefault(ad, []).append(acq_r)
        if (auid := _unique_attempt_id(acq_r)) is not None:
            physical_uid_acqs.setdefault(auid, set()).add(ad or "")
        else:
            for ruid in _reconciled_attempt_ids(acq_r):
                reconciled_uid_targets.setdefault(ruid, set()).add(ad or "")
    allowed_reconciled: dict[str, str] = {}
    for ruid, targets in reconciled_uid_targets.items():
        if (
            ruid in physical_uid_acqs
            or ruid in invalid_evidence_uids
            or ruid in conflicted_submission_uids
            or len(uid_devices.get(ruid, set())) > 1
            or len(targets) != 1
        ):
            continue
        (target_d,) = targets
        if not target_d:
            continue
        ds = uid_digests.get(ruid, set())
        if ds and ds != {target_d}:
            continue
        target_acqs = acq_by_primary.get(target_d, ())
        if (
            target_acqs
            and not any(
                (
                    "contradictory_attempt" in _explicit_reasons(t_acq)
                    or t_acq.get("has_invalid_counts_claim") is True
                )
                and ruid in _saved_unique_ids(t_acq)
                for t_acq in target_acqs
            )
            and not any(
                _attempt_conflicts_with_saved(copy, t_acq)
                for t_acq in target_acqs
                for copy in uid_copies.get(ruid, ())
            )
        ):
            allowed_reconciled[ruid] = target_d
    all_acquired_digests = set(acq_by_primary)
    for acq in acqs:
        acq_uid = _unique_attempt_id(acq)
        acq_d = _primary_digest(acq)
        matched = [
            (key, stub)
            for key, stub in all_stubs
            if _same_submission(
                acq,
                stub,
                uid_digests=uid_digests,
                allowed_reconciled=allowed_reconciled,
                invalid_claim_uids=invalid_evidence_uids,
            )
        ]
        if not matched:
            continue
        if acq_uid is not None:
            has_named = any(_unique_attempt_id(stub) == acq_uid for _, stub in matched)
            if has_named:
                acq_uid_ds = uid_digests.get(acq_uid, set())
                phys_all_acquired = (
                    acq_uid in physical_uid_acqs and acq_uid_ds <= all_acquired_digests
                )
                if acq_d is None or phys_all_acquired or not (acq_uid_ds - {acq_d}):
                    superseded.update(
                        key
                        for key, stub in matched
                        if _unique_attempt_id(stub) == acq_uid
                        and (
                            acq_d is None
                            or phys_all_acquired
                            or not (_all_counts_claims(stub)[0] - {acq_d})
                        )
                    )
            else:
                unpersisted = [
                    (key, stub)
                    for key, stub in matched
                    if (acq_d is None or _digest(stub.get("run_counts")) != acq_d)
                    and (acq_d is None or not (_all_counts_claims(stub)[0] - {acq_d}))
                ]
                if (
                    unpersisted
                    and len(_collapse_claimant_keys({_claimant_key(s) for _, s in matched})) <= 1
                ):
                    superseded.update(key for key, _ in unpersisted)
        else:
            all_match_claimants = {_claimant_key(stub) for _, stub in matched}
            if (
                acq.get("ambiguous_claimants") is True
                or len(_collapse_claimant_keys(all_match_claimants)) > 1
                or (
                    acq_d is not None
                    and any(_digest(stub.get("run_counts")) == acq_d for _, stub in matched)
                )
            ):
                continue
            for key, stub in matched:
                own_ds = _all_counts_claims(stub)[0]
                stub_uid = _unique_attempt_id(stub)
                stub_phys_all_acq = (
                    stub_uid is not None
                    and stub_uid in physical_uid_acqs
                    and uid_digests.get(stub_uid, set()) <= all_acquired_digests
                )
                if (
                    stub_uid is not None
                    and acq_d is not None
                    and not stub_phys_all_acq
                    and (uid_digests.get(stub_uid, set()) - {acq_d})
                ):
                    continue
                if acq_d is not None and (own_ds - {acq_d}) and not stub_phys_all_acq:
                    continue
                if (
                    stub_uid is not None
                    and not stub_phys_all_acq
                    and stub.get("has_unresolved_id_only") is True
                ):
                    continue
                if (
                    stub_uid is not None
                    and not own_ds
                    and not stub_phys_all_acq
                    and (acq_d is None or allowed_reconciled.get(stub_uid) != acq_d)
                ):
                    continue
                superseded.add(key)
    return (
        [r for idx, r in enumerate(main) if ("main", idx) not in superseded],
        [r for idx, r in enumerate(early) if ("early", idx) not in superseded],
    )


def _run_record(row: Mapping[str, Any], origin: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """``row`` with the run keys of its attempt record, to find the records of its run.

    An attempt row keeps direct claims in ``counts_sha256`` (with ``run_counts`` None) and a
    hashed id in place of an id that is not unique. Copy only a verified unique ``att_...`` ID
    from ``origin`` so unnamed legacy IDs keep the row's canonical hashed substitute ID.
    """
    if origin is None or row.get("run_counts") is not None:
        return row
    origin_uid = _unique_attempt_id(origin)
    return {
        **row,
        "counts_sha256": _attempt_counts(origin),
        "attempt_id": origin_uid if origin_uid is not None else row.get("attempt_id"),
    }


def _without_saved(
    rows: Sequence[dict[str, Any]],
    origins: Sequence[Mapping[str, Any] | None],
    links: Sequence[Mapping[str, Any]],
    saved: Sequence[dict[str, Any]],
    sources: Sequence[Mapping[str, Any]],
    *,
    absorbed_raw: set[int] | None = None,
    absorbed_live: set[int] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
    raw_source_count: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The rows that no saved early row already holds, plus the updated saved list.

    Live acquisitions and raw non-acquisition attempts absorbed by a saved acquisition are
    dropped via ``absorbed_live`` and ``absorbed_raw``. Raw non-acquisition attempts matching a
    retained saved pending stub merge their restrictions onto that stub before being held.
    Unabsorbed live counts-bearing rows matching a saved acquisition's digest convert to an
    attempt row for their own submission ID.
    """
    raw_indices = (
        frozenset(range(len(links) + len(saved), len(links) + len(saved) + raw_source_count))
        if raw_source_count > 0
        else frozenset()
    )
    groups = row_restriction_groups([*links, *saved, *sources], raw_indices=raw_indices)
    by_group: dict[int, list[dict[str, Any]]] = {}
    for group, early in zip(groups[len(rows) :], saved, strict=False):
        by_group.setdefault(group, []).append(early)
    held, replaced_saved, spawned_saved = _held_rows(
        rows,
        origins,
        groups,
        by_group,
        saved=saved,
        absorbed_raw=absorbed_raw,
        extra_digests=extra_digests,
    )
    updated_saved = [
        *[item for idx, item in enumerate(saved) if idx not in replaced_saved],
        *spawned_saved,
    ]
    if absorbed_raw:
        held |= absorbed_raw
    if absorbed_live:
        held |= absorbed_live
    saved_keys = {_row_key(r) for r in updated_saved}
    kept: list[dict[str, Any]] = []
    for index, (r, origin, group) in enumerate(zip(rows, origins, groups, strict=False)):
        if index in held:
            continue
        holders = by_group.get(group, [])
        digest = _primary_digest(r)
        if digest is not None and any(
            _is_saved_acquisition(e) and _primary_digest(e) == digest for e in holders
        ):
            if origin is not None:
                direct_extra = (
                    set() if extra_digests is None else set(extra_digests.get(id(origin), ()))
                )
                replaced = attempt_row(
                    origin,
                    extra_digests=direct_extra,
                    linked_digests=_linked_counts_digests(r),
                )
                r_perm = r.get("publication_permitted")
                if r_perm is not None and r_perm is not True:
                    replaced["publication_permitted"] = _resolve_permission(
                        replaced.get("publication_permitted"), r_perm
                    )
                if _has_invalid_claim_evidence(r):
                    replaced["has_invalid_counts_claim"] = True
                rep_uid = _unique_attempt_id(replaced)
                rep_uids = set(_saved_unique_ids(replaced)) | set(_saved_unique_ids(r))
                if rep_uids - ({rep_uid} if rep_uid is not None else set()):
                    replaced["linked_attempt_ids"] = sorted(
                        rep_uids | ({rep_uid} if rep_uid is not None else set())
                    )
                kept.append(replaced)
            continue
        if _row_key(r) not in saved_keys:
            kept.append(r)
    return kept, updated_saved


def _saved_row_field_error(r: Mapping[str, Any]) -> bool:
    """True when ``r`` fails shared saved-row digest, numeric, reason, list, or marker checks."""
    return (
        validate_saved_row_fields(r, strict_primary=False, reject_contradictory_source=False)
        is not None
    )


def _held_rows(
    rows: Sequence[dict[str, Any]],
    origins: Sequence[Mapping[str, Any] | None],
    groups: Sequence[int],
    by_group: Mapping[int, Sequence[dict[str, Any]]],
    *,
    saved: Sequence[dict[str, Any]] = (),
    absorbed_raw: set[int] | None = None,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> tuple[set[int], set[int], list[dict[str, Any]]]:
    """Reconcile raw non-acquisition attempt rows against retained saved stubs.

    Returns ``(held_raw_indices, replaced_saved_indices, spawned_saved_stubs)``. Resolves named
    stubs by unique submission ID and unnamed stubs by canonical substitute ID and connected
    components of overlapping direct digests across raw and saved copies together, propagating
    all restrictions from unspecified copies onto surviving explicit stubs before discarding
    unspecified placeholders (policies P1 and P2).
    """
    del groups, by_group
    skip = absorbed_raw or set()
    held: set[int] = set()
    replaced_saved: set[int] = set()
    spawned_saved: list[dict[str, Any]] = []
    stubs_by_uid: dict[str, list[dict[str, Any]]] = {}
    unnamed_by_sub: dict[str, list[tuple[Any, ...]]] = {}
    has_saved_sub: set[str] = set()
    for s_idx, stub in enumerate(saved):
        if _is_saved_acquisition(stub):
            continue
        if (uid := _unique_attempt_id(stub)) is not None:
            stubs_by_uid.setdefault(uid, []).append(stub)
        else:
            sub_id = _unnamed_sub_id(stub)
            has_saved_sub.add(sub_id)
            unnamed_by_sub.setdefault(sub_id, []).append(("saved", s_idx, stub))
    for index, r in enumerate(rows):
        if index in skip or _is_saved_acquisition(r):
            continue
        origin = origins[index]
        r_uid = _unique_attempt_id(r) or (
            _unique_attempt_id(origin) if origin is not None else None
        )
        if r_uid is not None:
            matched_stubs = stubs_by_uid.get(r_uid)
            if matched_stubs:
                for stub in matched_stubs:
                    _apply_stub_restrictions(stub, r, origin=origin, extra_digests=extra_digests)
                    resolved_p = _resolve_permission(
                        stub.get("publication_permitted"), r.get("publication_permitted")
                    )
                    if resolved_p is None:
                        stub.pop("publication_permitted", None)
                    else:
                        stub["publication_permitted"] = resolved_p
                held.add(index)
        else:
            sub_id = _unnamed_sub_id(r, origin)
            if sub_id in has_saved_sub:
                unnamed_by_sub.setdefault(sub_id, []).append(("raw", index, r, origin))

    def _entry_digests(entry: tuple[Any, ...]) -> set[str]:
        if entry[0] == "saved":
            return _all_counts_claims(entry[2])[0]
        return _submission_digests(entry[2], entry[3], extra_digests)

    for sub_id in sorted(has_saved_sub):
        entries = unnamed_by_sub.get(sub_id, ())
        for _, comp_items in _partition_unnamed_components(entries, _entry_digests):
            saved_items = [e for e in comp_items if e[0] == "saved"]
            raw_items = [e for e in comp_items if e[0] == "raw"]
            if not saved_items or not raw_items:
                continue
            saved_by_comp: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            saved_unspec: list[tuple[int, dict[str, Any]]] = []
            for _, s_idx, stub in saved_items:
                comp = _explicit_record_completion(stub)
                if comp is None:
                    saved_unspec.append((s_idx, stub))
                else:
                    saved_by_comp.setdefault(comp, []).append((s_idx, stub))
            raw_by_comp: dict[str, list[tuple[int, dict[str, Any], Mapping[str, Any] | None]]] = {}
            raw_unspec: list[tuple[int, dict[str, Any], Mapping[str, Any] | None]] = []
            for _, r_idx, r_row, r_orig in raw_items:
                comp = _explicit_record_completion(r_row, r_orig)
                if comp is None:
                    raw_unspec.append((r_idx, r_row, r_orig))
                else:
                    raw_by_comp.setdefault(comp, []).append((r_idx, r_row, r_orig))
            all_explicit = sorted(set(saved_by_comp) | set(raw_by_comp))

            def _merge_raw_group(
                items: Sequence[tuple[int, dict[str, Any], Mapping[str, Any] | None]],
            ) -> dict[str, Any]:
                ordered = sorted(items, key=lambda entry: _canonical(entry[1]))
                base_stub = dict(ordered[0][1])
                for _, r_row, r_orig in ordered[1:]:
                    _apply_stub_restrictions(
                        base_stub, r_row, origin=r_orig, extra_digests=extra_digests
                    )
                resolved_p = _resolve_permission(
                    *(r_row.get("publication_permitted") for _, r_row, _ in ordered)
                )
                if resolved_p is None:
                    base_stub.pop("publication_permitted", None)
                else:
                    base_stub["publication_permitted"] = resolved_p
                return base_stub

            def _apply_resolved_perm(
                target_stub: dict[str, Any],
                perm_records: Sequence[Mapping[str, Any]],
            ) -> None:
                resolved_p = _resolve_permission(
                    target_stub.get("publication_permitted"),
                    *(rec.get("publication_permitted") for rec in perm_records),
                )
                if resolved_p is None:
                    target_stub.pop("publication_permitted", None)
                else:
                    target_stub["publication_permitted"] = resolved_p

            if not all_explicit:
                raw_perm_recs = [r_row for _, r_row, _ in raw_unspec]
                for r_idx, r_row, r_orig in raw_unspec:
                    for _, stub in saved_unspec:
                        _apply_stub_restrictions(
                            stub, r_row, origin=r_orig, extra_digests=extra_digests
                        )
                    held.add(r_idx)
                for _, stub in saved_unspec:
                    _apply_resolved_perm(stub, raw_perm_recs)
            elif len(all_explicit) == 1:
                only_comp = all_explicit[0]
                if saved_by_comp.get(only_comp):
                    targets = [stub for _, stub in saved_by_comp[only_comp]]
                    raw_for_comp = raw_by_comp.get(only_comp, ())
                    for r_idx, r_row, r_orig in (*raw_for_comp, *raw_unspec):
                        for stub in targets:
                            _apply_stub_restrictions(
                                stub, r_row, origin=r_orig, extra_digests=extra_digests
                            )
                        held.add(r_idx)
                    for s_idx, u_stub in saved_unspec:
                        for target_stub in targets:
                            _apply_stub_restrictions(target_stub, u_stub)
                        replaced_saved.add(s_idx)
                    perm_sources_all = [
                        *(r_row for _, r_row, _ in raw_for_comp),
                        *(r_row for _, r_row, _ in raw_unspec),
                        *(u_stub for _, u_stub in saved_unspec),
                    ]
                    for target_stub in targets:
                        _apply_resolved_perm(target_stub, perm_sources_all)
                else:
                    # Only saved_unspec exists alongside a single explicit raw completion: build
                    # the surviving stub from the explicit raw group (never saved_unspec[0]) so
                    # explicit permissions and direct claims stay deterministic across orders.
                    raw_for_comp = raw_by_comp.get(only_comp, ())
                    new_stub = _merge_raw_group(raw_for_comp)
                    for r_idx, _, _ in raw_for_comp:
                        held.add(r_idx)
                    for r_idx, r_row, r_orig in sorted(
                        raw_unspec, key=lambda entry: _canonical(entry[1])
                    ):
                        _apply_stub_restrictions(
                            new_stub, r_row, origin=r_orig, extra_digests=extra_digests
                        )
                        held.add(r_idx)
                    for s_idx, u_stub in sorted(
                        saved_unspec, key=lambda entry: _canonical(entry[1])
                    ):
                        _apply_stub_restrictions(new_stub, u_stub)
                        replaced_saved.add(s_idx)
                    _apply_resolved_perm(
                        new_stub,
                        [
                            *(r_row for _, r_row, _ in raw_unspec),
                            *(u_stub for _, u_stub in saved_unspec),
                        ],
                    )
                    spawned_saved.append(new_stub)
            else:
                surviving_targets: list[dict[str, Any]] = []
                for comp in all_explicit:
                    if comp in saved_by_comp:
                        raw_for_comp = raw_by_comp.get(comp, ())
                        raw_perm_recs = [r_row for _, r_row, _ in raw_for_comp]
                        for _, stub in saved_by_comp[comp]:
                            for r_idx, r_row, r_orig in raw_for_comp:
                                _apply_stub_restrictions(
                                    stub, r_row, origin=r_orig, extra_digests=extra_digests
                                )
                                held.add(r_idx)
                            _apply_resolved_perm(stub, raw_perm_recs)
                            surviving_targets.append(stub)
                    elif saved_unspec:
                        # Start each surviving explicit completion from its own explicit raw
                        # record(s) — NEVER from saved_unspec[0] — so placeholder permissions and
                        # extra direct digests never leak onto surviving explicit stubs.
                        raw_for_comp = raw_by_comp.get(comp, ())
                        new_stub = _merge_raw_group(raw_for_comp)
                        for r_idx, _, _ in raw_for_comp:
                            held.add(r_idx)
                        spawned_saved.append(new_stub)
                        surviving_targets.append(new_stub)
                    else:
                        for _, r_row, _ in raw_by_comp.get(comp, ()):
                            surviving_targets.append(r_row)
                ordered_saved_unspec = sorted(saved_unspec, key=lambda entry: _canonical(entry[1]))
                ordered_raw_unspec = sorted(raw_unspec, key=lambda entry: _canonical(entry[1]))
                for target_stub in surviving_targets:
                    for _, u_stub in ordered_saved_unspec:
                        _propagate_unspecified_restrictions(target_stub, u_stub)
                    for _, r_row, r_orig in ordered_raw_unspec:
                        _propagate_unspecified_restrictions(
                            target_stub, r_row, u_origin=r_orig, extra_digests=extra_digests
                        )
                for r_idx, _, _ in raw_unspec:
                    held.add(r_idx)
                for s_idx, _ in saved_unspec:
                    replaced_saved.add(s_idx)
    return held, replaced_saved, spawned_saved


def _unique_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row for each row key, at the place of its first copy.

    Validates each copy before grouping so a valid duplicate never conceals an invalid marker or
    digest, groups unnamed stubs by canonical substitute ID and connected components of
    overlapping direct digests, resolves unspecified completion against explicit completions
    (propagating every restriction onto surviving explicit stubs when multiple explicit
    completions exist), and merges publication permissions, source/device_type, completion, role,
    evidence class, direct and linked digests, and disqualifying reasons conservatively.
    """
    reconciled_rows = _reconciled(rows)[0]
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    unnamed_by_sub: dict[str, list[dict[str, Any]]] = {}
    unnamed_order: list[str] = []
    for r in reconciled_rows:
        is_acq_like_r = ("no_counts" not in _explicit_reasons(r)) and (
            r.get("run_counts") is not None or r.get("counts") is not None
        )
        if not is_acq_like_r and _unique_attempt_id(r) is None:
            sub_id = _unnamed_sub_id(r)
            if sub_id not in unnamed_by_sub:
                unnamed_order.append(sub_id)
            unnamed_by_sub.setdefault(sub_id, []).append(r)
        else:
            grouped.setdefault(_row_key(r), []).append(r)

    group_specs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = [
        (copies, []) for copies in grouped.values()
    ]
    for sub_id in unnamed_order:
        items = unnamed_by_sub[sub_id]
        for _, comp_items in _partition_unnamed_components(
            items, lambda rec: _all_counts_claims(rec)[0]
        ):
            by_comp: dict[str, list[dict[str, Any]]] = {}
            unspec: list[dict[str, Any]] = []
            for item in comp_items:
                comp = _explicit_record_completion(item)
                if comp is None:
                    unspec.append(item)
                else:
                    by_comp.setdefault(comp, []).append(item)
            if not by_comp:
                group_specs.append((unspec, []))
            elif len(by_comp) == 1:
                only_items = next(iter(by_comp.values()))
                group_specs.append(([*only_items, *unspec], []))
            else:
                for comp_name in sorted(by_comp):
                    group_specs.append((by_comp[comp_name], unspec))

    out: list[dict[str, Any]] = []
    for copies, unspec_propagations in group_specs:
        chosen = dict(min(copies, key=_canonical))
        single_explicit = _explicit_reasons(chosen)
        is_no_counts_stub = "no_counts" in single_explicit
        is_acq = _is_saved_acquisition(chosen)
        is_acq_like = (not is_no_counts_stub) and (
            chosen.get("run_counts") is not None or chosen.get("counts") is not None
        )
        norm_single, bad_single = _normalize_completion(chosen.get("completion"))
        single_ev = chosen.get("evidence_class")
        bad_single_ev = is_acq_like and (
            single_ev is not None
            and not (isinstance(single_ev, str) and single_ev in _EVIDENCE_ORDER)
        )
        needs_class_c_strip = is_acq_like and _is_class_c_hardware(chosen)
        single_intra_conflict = _contradictory_source_type(chosen)
        single_has_inv = chosen.get("has_invalid_counts_claim") is True
        any_field_err = any(_saved_row_field_error(c) for c in copies)
        single_own_digests = _own_acquisition_digests(chosen) if is_acq else set()
        single_extra_digests = (
            (
                (_all_counts_claims(chosen)[0] | set(_linked_counts_digests(chosen)))
                - single_own_digests
            )
            if is_acq and single_own_digests
            else set()
        )
        has_single_reasons = bool(single_explicit)
        stale_single_elig = is_acq_like and (
            chosen.get("interval_eligible") is True
            and (
                norm_single != "complete"
                or bad_single
                or bad_single_ev
                or has_single_reasons
                or needs_class_c_strip
                or single_intra_conflict
                or single_has_inv
                or any_field_err
                or bool(single_extra_digests)
                or _role(chosen.get("scheduled_role")) not in _CREDIT_ROLES
            )
        )
        if (
            len(copies) > 1
            or bad_single
            or bad_single_ev
            or norm_single != chosen.get("completion")
            or needs_class_c_strip
            or single_intra_conflict
            or single_has_inv
            or any_field_err
            or bool(single_extra_digests)
            or stale_single_elig
            or (
                isinstance(chosen.get("ineligible_reason"), str)
                and bool(chosen.get("ineligible_reason"))
            )
        ):
            source_conflict = _reconcile_source_and_type(chosen, *copies)
            resolved_perm = _resolve_permission(*(c.get("publication_permitted") for c in copies))
            if resolved_perm is None:
                chosen.pop("publication_permitted", None)
            else:
                chosen["publication_permitted"] = resolved_perm
            status_copies = [c for c in copies if c.get("status_unspecified") is not True]
            if status_copies:
                comp_vals = [
                    "failed"
                    if c.get("completion") is None and "incomplete_run" in _explicit_reasons(c)
                    else c.get("completion")
                    for c in status_copies
                ]
                merged_comp, invalid_comp = _merge_completion(comp_vals)
                if merged_comp is not None:
                    chosen["completion"] = merged_comp
                chosen.pop("status_unspecified", None)
            else:
                merged_comp, invalid_comp = _merge_completion([c.get("completion") for c in copies])
                if merged_comp is not None:
                    chosen["completion"] = merged_comp
            role_copies = [
                c
                for c in copies
                if c.get("scheduled_role_unspecified") is not True
                and (
                    c.get("scheduled_role") is not None or "unknown_cohort" in _explicit_reasons(c)
                )
            ]
            reasons: set[str] = set()
            for c in copies:
                c_status_unspec = c.get("status_unspecified") is True and bool(status_copies)
                c_role_unspec = c.get("scheduled_role_unspecified") is True and bool(role_copies)
                for reason in _explicit_reasons(c):
                    if reason == "incomplete_run" and c_status_unspec:
                        continue
                    if reason == "unknown_cohort" and c_role_unspec:
                        continue
                    reasons.add(reason)
            if source_conflict or any_field_err:
                reasons.add("contradictory_attempt")
            raw_devs_u = [c.get("device") for c in copies if not is_missing_device(c.get("device"))]
            if any(_device_norm(v) is None for v in raw_devs_u):
                reasons.add("contradictory_attempt")
            non_missing_devs = [v.strip() for v in raw_devs_u if isinstance(v, str)]
            merged_devices = {_device_norm(dev) for dev in non_missing_devs}
            if len(merged_devices) > 1:
                reasons.add("contradictory_attempt")
            if non_missing_devs:
                chosen["device"] = min(non_missing_devs, key=lambda d: (_device_norm(d) or "", d))
            run_at_raws = [c.get("run_at") for c in copies if c.get("run_at") is not None]
            if run_at_raws:
                parsed_times = [_parse_utc(v) for v in run_at_raws]
                if any(ts is None for ts in parsed_times) or len(set(parsed_times)) > 1:
                    reasons.add("contradictory_attempt")
                elif chosen.get("run_at") is None:
                    valid_ts = [v for v in run_at_raws if isinstance(v, str)]
                    if valid_ts:
                        chosen["run_at"] = min(valid_ts)
            planned_at_raws = [
                c.get("planned_at") for c in copies if c.get("planned_at") is not None
            ]
            if planned_at_raws:
                parsed_planned = [_parse_utc(v) for v in planned_at_raws]
                if any(ts is None for ts in parsed_planned) or len(set(parsed_planned)) > 1:
                    reasons.add("contradictory_attempt")
                elif chosen.get("planned_at") is None:
                    valid_pts = [v for v in planned_at_raws if isinstance(v, str)]
                    if valid_pts:
                        chosen["planned_at"] = min(valid_pts)
            pid_raws = [c.get("profile_id") for c in copies if c.get("profile_id") is not None]
            if pid_raws:
                if any(_device_norm(v) is None for v in pid_raws):
                    reasons.add("contradictory_attempt")
                norm_pids_u = {_device_norm(v) for v in pid_raws if _device_norm(v) is not None}
                if len(norm_pids_u) > 1:
                    reasons.add("contradictory_attempt")
                elif chosen.get("profile_id") is None:
                    valid_pids_u = [
                        v.strip()
                        for v in pid_raws
                        if isinstance(v, str) and _device_norm(v) is not None
                    ]
                    if valid_pids_u:
                        chosen["profile_id"] = min(
                            valid_pids_u, key=lambda p: (_device_norm(p) or "", p)
                        )
            pfp_raws = [
                c.get("profile_fingerprint")
                for c in copies
                if c.get("profile_fingerprint") is not None
            ]
            if pfp_raws:
                if any(_fingerprint_digest(v) is None for v in pfp_raws):
                    reasons.add("contradictory_attempt")
                norm_pfps_u = {
                    _fingerprint_digest(v) for v in pfp_raws if _fingerprint_digest(v) is not None
                }
                if len(norm_pfps_u) > 1:
                    reasons.add("contradictory_attempt")
                elif chosen.get("profile_fingerprint") is None and norm_pfps_u:
                    chosen["profile_fingerprint"] = min(norm_pfps_u)
            if invalid_comp:
                reasons.update({"unreconciled_attempt", "incomplete_run"})
            if any(c.get("has_invalid_counts_claim") is True for c in copies):
                chosen["has_invalid_counts_claim"] = True
                reasons.add("contradictory_attempt")
            if role_copies:
                worst_role, role_conflict = _resolve_role(
                    *(
                        "unknown"
                        if c.get("scheduled_role") is None
                        and "unknown_cohort" in _explicit_reasons(c)
                        else c.get("scheduled_role")
                        for c in role_copies
                    )
                )
                chosen["scheduled_role"] = worst_role
                chosen.pop("scheduled_role_unspecified", None)
                if role_conflict:
                    reasons.add("contradictory_attempt")
            else:
                roles_present = [
                    c.get("scheduled_role") for c in copies if c.get("scheduled_role") is not None
                ]
                if roles_present:
                    worst_role, role_conflict = _resolve_role(*roles_present)
                    chosen["scheduled_role"] = worst_role
                    if role_conflict:
                        reasons.add("contradictory_attempt")
            direct_digests_all: set[str] = set()
            linked_digests_all: set[str] = set()
            for c in copies:
                direct_digests_all.update(_all_counts_claims(c)[0])
                linked_digests_all.update(_linked_counts_digests(c))
            if is_acq:
                own_digests_out = _own_acquisition_digests(chosen)
                secondary_direct = direct_digests_all - own_digests_out
                extra_digests_out = (direct_digests_all | linked_digests_all) - own_digests_out
                if extra_digests_out:
                    reasons.add("contradictory_attempt")
                    chosen["linked_counts_sha256"] = sorted(extra_digests_out)
                # Preserve secondary direct counts claims separately from restriction-only links
                # (scrubbed before public serialization) so direct hardware evidence survives
                # private saves across reloads (policy R2).
                already_in_counts = (
                    {cd}
                    if (cd := _digest(chosen.get("counts"))) is not None and cd in secondary_direct
                    else set()
                )
                extra_direct_fields = sorted(secondary_direct - already_in_counts)
                if extra_direct_fields:
                    chosen["counts_sha256"] = extra_direct_fields[0]
                    if len(extra_direct_fields) > 1:
                        chosen["extra_counts_sha256"] = extra_direct_fields[1:]
                    else:
                        chosen.pop("extra_counts_sha256", None)
                else:
                    if (
                        cd2 := _digest(chosen.get("counts_sha256"))
                    ) is not None and cd2 not in own_digests_out:
                        chosen.pop("counts_sha256", None)
                    chosen.pop("extra_counts_sha256", None)
            else:
                if len(direct_digests_all) > 1:
                    reasons.add("contradictory_attempt")
                _set_stub_digests(chosen, direct_digests_all, linked_digests_all)
            if is_acq_like:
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
                if _is_class_c_hardware(chosen):
                    chosen["p_value"] = None
                    if "interval_eligible" in chosen:
                        chosen["interval_eligible"] = False
                    for axis in ("gates", "readout"):
                        factor = chosen.get(axis)
                        if isinstance(factor, Mapping) and "not_identified" not in factor:
                            chosen[axis] = {**factor, "low": None, "high": None, "bound": None}
            if chosen.get("completion") not in (None, "complete"):
                reasons.add("incomplete_run")
            if reasons or "ineligible_reasons" in chosen:
                chosen["ineligible_reasons"] = sorted(reasons)
            if is_acq_like and (
                any(c.get("interval_eligible") is not True for c in copies)
                or chosen.get("completion") != "complete"
                or bool(reasons)
                or _role(chosen.get("scheduled_role")) not in _CREDIT_ROLES
            ):
                if "interval_eligible" in chosen or len(copies) > 1:
                    chosen["interval_eligible"] = False
            elif is_no_counts_stub and "interval_eligible" in chosen:
                chosen["interval_eligible"] = False
            all_linked: set[str] = set()
            all_reconciled: set[str] = set()
            for c in copies:
                all_linked.update(_saved_unique_ids(c))
                all_reconciled.update(_reconciled_attempt_ids(c))
            own_uid = _unique_attempt_id(chosen)
            if all_linked - ({own_uid} if own_uid is not None else set()):
                chosen["linked_attempt_ids"] = sorted(
                    all_linked | ({own_uid} if own_uid is not None else set())
                )
            linked_now = set(chosen.get("linked_attempt_ids") or ())
            kept_reconciled = (
                []
                if own_uid is not None
                else sorted(uid for uid in all_reconciled if uid in linked_now)
            )
            if kept_reconciled:
                chosen["reconciled_attempt_ids"] = kept_reconciled
            else:
                chosen.pop("reconciled_attempt_ids", None)
            if own_uid is not None or not is_acq:
                chosen.pop("ambiguous_claimants", None)
            elif any(c.get("ambiguous_claimants") is True for c in copies):
                chosen["ambiguous_claimants"] = True
            if is_acq or own_uid is None:
                chosen.pop("has_unresolved_id_only", None)
            elif any(c.get("has_unresolved_id_only") is True for c in copies):
                chosen["has_unresolved_id_only"] = True
            else:
                chosen.pop("has_unresolved_id_only", None)
        for u_item in unspec_propagations:
            _propagate_unspecified_restrictions(chosen, u_item)
        out.append(chosen)
    return out


def _profile_for_copies(paths: Sequence[Path], counts: MeasuredCounts) -> Profile:
    """The profile of the first copy, by name, that has one."""
    error: NoiseVaultError | None = None
    for path in sorted(paths, key=lambda p: p.name):
        try:
            return profile_for(path, counts)
        except NoiseVaultError as exc:
            error = error or exc
    assert error is not None
    raise error


def _role(raw: Any) -> ScheduledRole:
    return raw if raw in _ROLES else "unknown"


def _perm_rank(value: Any) -> tuple[int, str]:
    """Canonical restriction rank: False, then non-True by canonical JSON, then True/None."""
    if value is None or value is True:
        return (2, "")
    return (0 if value is False else 1, _canonical(value))


def _resolve_permission(*raws: Any) -> Any:
    """The most restrictive recorded publication permission, or None when none is recorded.

    Any recorded value other than True blocks publication credit; multiple non-True restrictions
    resolve deterministically (False first, then canonical JSON).
    """
    present = [raw for raw in raws if raw is not None]
    if not present:
        return None
    non_true = [raw for raw in present if raw is not True]
    if non_true:
        return min(non_true, key=_perm_rank)
    return True


def _resolve_role(*raws: Any) -> tuple[ScheduledRole, bool]:
    """The most restrictive recorded role, and whether the recorded roles disagree.

    A trial or early record can never become scheduled because another record says so.
    """
    present = [raw for raw in raws if raw is not None]
    if not present:
        return "unknown", False
    worst = max((_role(raw) for raw in present), key=_ROLE_ORDER.index)
    return worst, len({_canonical(raw) for raw in present}) > 1


def _attempt_identity_conflicts_with_counts(
    counts: MeasuredCounts, attempt: Mapping[str, Any]
) -> bool:
    """True when ``attempt`` contradicts ``counts`` on physical identity fields (device, profile,
    device ARN, calibration fingerprint, pre-run capture digest, stable device digest, or UTC
    execution ``run_at``). Planning ``date`` and ``planned_at`` stay separate."""
    options = counts.execution.options
    raw_device = attempt.get("device")
    if raw_device is not None and not (
        isinstance(raw_device, str)
        and (not raw_device.strip() or raw_device.strip().lower() == "unknown")
    ):
        dev = _device_norm(raw_device)
        if dev is None or dev not in {
            _device_norm(counts.profile.id),
            _device_norm(counts.backend),
        }:
            return True
    raw_pid = attempt.get("profile_id")
    if raw_pid is not None and (
        not isinstance(raw_pid, str) or _device_norm(raw_pid) != _device_norm(counts.profile.id)
    ):
        return True
    arn, recorded_arn = attempt.get("device_arn"), options.get("device")
    if arn is not None and recorded_arn is not None and arn != recorded_arn:
        return True
    fp = attempt.get("profile_fingerprint")
    if fp is not None:
        claimed_fp = _fingerprint_digest(fp)
        actual_fp = _fingerprint_digest(counts.profile.fingerprint)
        if claimed_fp is None or actual_fp is None or claimed_fp != actual_fp:
            return True
    rec_captures: set[str] = set()
    for key in ("pre_capture_sha256", "raw_device_sha256"):
        if (d := _digest(options.get(key))) is not None:
            rec_captures.add(d)
    capture = options.get("device_capture")
    pre = capture.get("pre") if isinstance(capture, Mapping) else None
    if isinstance(pre, Mapping) and (d := _digest(pre.get("sha256"))) is not None:
        rec_captures.add(d)
    claimed_captures: set[str] = set()
    for key in ("raw_device_sha256", "pre_capture_sha256"):
        raw_d = attempt.get(key)
        if raw_d is None:
            continue
        parsed_d = _digest(raw_d)
        if parsed_d is None:
            return True
        claimed_captures.add(parsed_d)
    if len(claimed_captures) > 1 or (
        claimed_captures and rec_captures and rec_captures != claimed_captures
    ):
        return True
    raw_stable = attempt.get("stable_device_sha256")
    if raw_stable is not None:
        claimed_stable = _digest(raw_stable)
        if claimed_stable is None:
            return True
        rec_stable: set[str] = set()
        if (d := _digest(options.get("stable_device_sha256"))) is not None:
            rec_stable.add(d)
        if isinstance(pre, Mapping) and (d := _digest(pre.get("device_sha256"))) is not None:
            rec_stable.add(d)
        if rec_stable and rec_stable != {claimed_stable}:
            return True
    raw_run_at = attempt.get("run_at")
    if raw_run_at is not None:
        parsed_run_at = _parse_utc(raw_run_at)
        if parsed_run_at is None or parsed_run_at != counts.run_at.astimezone(UTC):
            return True
    expected_source = counts.source
    expected_device_type = "simulator" if counts.source == "simulated" else "qpu"
    raw_source = attempt.get("source")
    if raw_source is not None and raw_source != expected_source:
        return True
    raw_device_type = attempt.get("device_type")
    if raw_device_type is not None and raw_device_type != expected_device_type:
        return True
    return False


def _conflicts(counts: MeasuredCounts, root: str, attempt: Mapping[str, Any]) -> bool:
    """True when the counts and their linked attempt record disagree on any identity field."""
    options = counts.execution.options
    raw = attempt.get("ineligible_reasons")
    if isinstance(raw, list) and "contradictory_attempt" in raw:
        return True
    for field in ("counts_sha256", "run_counts", "counts"):
        if field in attempt and attempt[field] is not None:
            claimed = _digest(attempt[field])
            if claimed is None or claimed not in {counts.sha256, root}:
                return True
    recorded_id = options.get("attempt_id")
    attempt_id = attempt.get("attempt_id")
    if recorded_id is not None and attempt_id is not None and recorded_id != attempt_id:
        return True
    mine_m, theirs_m = options.get("manifest_sha256"), attempt.get("manifest_sha256")
    if theirs_m is not None:
        ht = _digest(theirs_m)
        if ht is None:
            return True
        if mine_m is not None:
            hm = _digest(mine_m)
            if hm is None or hm != ht:
                return True
    for key in ("slot_id", "replaces_date"):
        mine, theirs = options.get(key), attempt.get(key)
        if mine is not None and theirs is not None and mine != theirs:
            return True
    raw_run_at = attempt.get("run_at")
    if raw_run_at is not None:
        parsed_run_at = _parse_utc(raw_run_at)
        if parsed_run_at is None or parsed_run_at != counts.run_at.astimezone(UTC):
            return True
    return attempt_contradicts(counts, attempt)


def _all_counts_claims(attempt: Mapping[str, Any]) -> tuple[set[str], bool]:
    """All valid counts SHA-256 digests recorded across ``counts_sha256``, ``extra_counts_sha256``,
    ``run_counts``, and ``counts`` on ``attempt``, plus whether any supplied value is malformed."""
    valid: set[str] = set()
    invalid = False
    for key in ("counts_sha256", "run_counts", "counts"):
        raw = attempt.get(key)
        if raw is None:
            continue
        digest = _digest(raw)
        if digest is None:
            invalid = True
        else:
            valid.add(digest)
    raw_extra = attempt.get("extra_counts_sha256")
    if raw_extra is not None:
        if not isinstance(raw_extra, list | tuple):
            invalid = True
        else:
            for item in raw_extra:
                digest = _digest(item)
                if digest is None:
                    invalid = True
                else:
                    valid.add(digest)
    return valid, invalid


def _has_physical_link(counts: MeasuredCounts, attempt: Mapping[str, Any]) -> bool:
    """True when ``attempt`` consistently names the physical run of ``counts``, not only its design.

    The attempt names the run by a consistent counts digest (``counts_sha256``, ``run_counts``,
    or ``counts``) matching the counts or their root counts, or by the unique submission id
    (``att_`` and 16 hex digits) that the counts record, with no conflicting id or digest.
    A status, a permission, a blank id or a manifest hash names no physical run.
    """
    valid_digests, has_invalid = _all_counts_claims(attempt)
    if has_invalid or len(valid_digests) > 1:
        return False
    cnt_uid = _unique_attempt_id(counts.execution.options)
    att_uid = _unique_attempt_id(attempt)
    if cnt_uid is not None and att_uid is not None and cnt_uid != att_uid:
        return False
    if valid_digests:
        (claimed,) = valid_digests
        lineage = counts_lineage(counts)
        root = lineage["root_counts_sha256"] if lineage else lineage_root(counts)
        known = {_digest(sha) for sha in ({counts.sha256} | ({root} if root else set()))}
        return claimed in known
    return att_uid is not None and cnt_uid == att_uid


def _source_permits_publication(
    counts: MeasuredCounts,
    src: Mapping[str, Any],
    *,
    ambiguous_ids: set[str],
) -> bool:
    """True when a single raw attempt copy carries a valid positive permission for ``counts``.

    Never combines a digest from one copy with permission from another copy, and refuses an
    ID-only positive permission when its submission ID collides across multiple originals.
    """
    if src.get("publication_permitted") is not True:
        return False
    if not _has_physical_link(counts, src):
        return False
    valid_digests, _ = _all_counts_claims(src)
    if not valid_digests:
        att_uid = _unique_attempt_id(src)
        if (
            att_uid is None
            or att_uid in ambiguous_ids
            or _has_invalid_claim_evidence(src)
            or _attempt_identity_conflicts_with_counts(counts, src)
        ):
            return False
    return True


def series_seeds(arn: str, slot_id: str) -> tuple[int, int]:
    """The fresh-stream seed and the order seed of one slot of a paid series on ``arn``.

    This is the rule of ``series_seeds`` in scripts/run_on_braket.py: each seed is the first 4
    bytes of the SHA-256 of its own domain record.
    """

    def derive(domain: str) -> int:
        key = {"rule": SERIES_RULE, "domain": domain, "device_arn": arn, "slot_id": slot_id}
        text = json.dumps(key, sort_keys=True) + "\n"
        return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")

    return derive("fresh"), derive("order")


def _is_index_list(value: Any, count: int) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) == count
        and all(type(x) is int for x in value)
    )


def _series_locked(counts: MeasuredCounts, attempt: Mapping[str, Any] | None = None) -> bool:
    """True when the counts record the slot and the locked paired-test design of a series run.

    The design follows ``prepare`` in scripts/run_on_braket.py. The record names the rule and
    the fixed seed ``TEST_SEED``. The fresh seed and the order seed are the seeds of the device
    and the slot. The two tests are a fixed-stream and a fresh-stream test of the counts, and
    the run holds no other held-out circuit. The counts hold the logical circuits in order,
    and the permutation and its inverse are the ones that the order seed gives. The recorded
    ``planned_circuits`` hold exactly the logical circuits, in the order of submission that the
    permutation gives. Counts of only some planned circuits stay a partial run. An ``attempt``
    must record the same series, and any ``planned_circuits`` that it records must be in the
    same order.
    """
    options = counts.execution.options
    series = options.get("series")
    slot = options.get("slot_id")
    arn = options.get("device")
    if not isinstance(slot, str) or not slot or not isinstance(series, Mapping):
        return False
    if not isinstance(arn, str) or not arn.startswith("arn:aws:braket:"):
        return False
    if series.get("rule") != SERIES_RULE or type(series.get("fixed_seed")) is not int:
        return False
    if series["fixed_seed"] != TEST_SEED:
        return False
    fresh_seed, order_seed = series.get("fresh_seed"), series.get("order_seed")
    if type(fresh_seed) is not int or type(order_seed) is not int:
        return False
    if (fresh_seed, order_seed) != series_seeds(arn, slot):
        return False

    names = [c.name for c in counts.circuits]
    logical = series.get("logical_circuits")
    if not isinstance(logical, list | tuple) or not logical:
        return False
    if not all(isinstance(n, str) and n for n in logical) or len(set(logical)) != len(logical):
        return False
    position = iter(logical)
    if not all(name in position for name in names):
        # The counts must hold the logical circuits in their order.
        return False

    fixed, fresh = series.get("fixed_test"), series.get("fresh_test")
    if not isinstance(fixed, str) or not isinstance(fresh, str) or fixed == fresh:
        return False
    if fixed not in names or fresh not in names:
        return False
    if circuit_role(fixed) != "test_near" or not fixed.endswith(f"_s{TEST_SEED}"):
        return False
    if circuit_role(fresh) != "test_near" or not fresh.endswith(f"_f{fresh_seed}"):
        return False
    if any(circuit_role(n) in _HELD_OUT and n not in (fixed, fresh) for n in (*logical, *names)):
        return False

    count = len(logical)
    permutation, inverse = series.get("permutation"), series.get("inverse_permutation")
    if not _is_index_list(permutation, count) or not _is_index_list(inverse, count):
        return False
    _, expected, expected_inverse = permute_circuits(list(logical), order_seed)
    if list(permutation) != list(expected) or list(inverse) != list(expected_inverse):
        return False
    # The submitted plan holds exactly the logical circuits, in the order of the permutation.
    expected_plan = [logical[i] for i in permutation]
    if _planned_names(options.get("planned_circuits")) != expected_plan:
        return False

    if attempt is not None:
        recorded = attempt.get("series")
        if not isinstance(recorded, Mapping) or series_conflict(series, recorded):
            return False
        # The plan that the attempt records must be the same order of submission.
        plan = attempt.get("planned_circuits")
        if plan is not None and _planned_names(plan) != expected_plan:
            return False
    return True


def _planned_names(raw: Any) -> list[str] | None:
    """The circuit names of a ``planned_circuits`` record, in order, or None when it is not one."""
    parsed = parse_planned_circuits(raw)
    return None if parsed is None else [name for name, _ in parsed]


def _digest(value: Any) -> str | None:
    """``sha256:`` and 64 lowercase hex digits, or None when ``value`` is no SHA-256 digest."""
    if not isinstance(value, str):
        return None
    found = _SAFE_DIGEST.fullmatch(value.strip().lower())
    return None if found is None else f"sha256:{found.group(1)}"


def _fingerprint_digest(value: Any) -> str | None:
    """64 lowercase hex digits of a profile fingerprint (bare or ``nv:`` prefixed), or None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().removeprefix("nv:")
    return cleaned if _HEX64.fullmatch(cleaned) is not None else None


def _attempt_counts(attempt: Mapping[str, Any]) -> str | None:
    for key in ("counts_sha256", "run_counts", "counts"):
        found = _digest(attempt.get(key))
        if found is not None:
            return found
    return None


def _unique_attempt_id(attempt: Mapping[str, Any]) -> str | None:
    """The attempt id when it names one submission. Old records reused the manifest hash."""
    raw = attempt.get("attempt_id")
    return raw if is_unique_attempt_id(raw) else None


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def _distinct_attempts(attempts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One record for each submission, in an order that does not depend on the input order.

    Copies of one attempt id merge, and the most restrictive completion wins. Records without
    a unique attempt id stay distinct unless their contents are equal.
    """
    return _distinct_attempts_with_digests(attempts)[0]


def _distinct_attempts_with_digests(
    attempts: Sequence[Mapping[str, Any]],
    *,
    saved_stubs: Sequence[Mapping[str, Any]] = (),
    saved_acqs: Sequence[Mapping[str, Any]] = (),
) -> tuple[
    list[dict[str, Any]],
    dict[int, set[str]],
    dict[int, list[Mapping[str, Any]]],
    set[int],
    set[int],
]:
    """Like ``_distinct_attempts``, also returning all valid counts digests claimed by every
    source copy, the raw source copies of each merged attempt (keyed by ``id(merged)``), and the
    ``id()`` sets of raw and saved unnamed placeholders retired by multi-completion components."""
    groups: dict[str, tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], bool]] = {}
    retired_raw_placeholders: set[int] = set()
    retired_saved_placeholders: set[int] = set()
    combined_unnamed_by_sub: dict[str, list[tuple[bool, Mapping[str, Any]]]] = {}
    for stub in saved_stubs:
        if _unique_attempt_id(stub) is None:
            combined_unnamed_by_sub.setdefault(_unnamed_sub_id(stub, is_raw=False), []).append(
                (False, stub)
            )
    for attempt in attempts:
        if not isinstance(attempt, Mapping):
            continue
        unique = _unique_attempt_id(attempt)
        if unique is not None:
            groups.setdefault("uid:" + unique, ([], [], False))[0].append(attempt)
        else:
            combined_unnamed_by_sub.setdefault(_unnamed_sub_id(attempt, is_raw=True), []).append(
                (True, attempt)
            )
    for sub_id, bucket in sorted(combined_unnamed_by_sub.items()):
        for d_key, comp_entries in _partition_unnamed_components(
            bucket, lambda pair: _all_counts_claims(pair[1])[0]
        ):
            raw_items = [item for is_raw_it, item in comp_entries if is_raw_it]
            saved_items = [item for is_raw_it, item in comp_entries if not is_raw_it]
            by_comp: dict[str, list[Mapping[str, Any]]] = {}
            raw_unspec: list[Mapping[str, Any]] = []
            for item in raw_items:
                comp = _explicit_record_completion(item)
                if comp is None:
                    raw_unspec.append(item)
                else:
                    by_comp.setdefault(comp, []).append(item)
            saved_ex_items = [s for s in saved_items if _explicit_record_completion(s) is not None]
            saved_unspec_items = [s for s in saved_items if _explicit_record_completion(s) is None]
            saved_ex_comps = {_explicit_record_completion(s) for s in saved_ex_items}
            all_ex_comps = set(by_comp) | saved_ex_comps
            is_multi_comp = len(all_ex_comps) >= 2
            has_any_unspec = bool(raw_unspec) or bool(saved_unspec_items)
            if not is_multi_comp and len(all_ex_comps) == 1 and has_any_unspec and d_key:
                (only_ex_comp,) = all_ex_comps
                ex_recs = [*(r for rs in by_comp.values() for r in rs), *saved_ex_items]
                ex_ds = set().union(*(_all_counts_claims(r)[0] for r in ex_recs))
                bridge_ds = set(d_key) - ex_ds
                if bridge_ds and any(
                    (ad := _primary_digest(acq_it)) is not None
                    and ad in bridge_ds
                    and _explicit_record_completion(acq_it) not in (None, only_ex_comp)
                    and bool(ex_ds & set(_linked_counts_digests(acq_it)))
                    for acq_it in saved_acqs
                ):
                    is_multi_comp = True
            if is_multi_comp:
                for u_raw in raw_unspec:
                    retired_raw_placeholders.add(id(u_raw))
                for u_sav in saved_unspec_items:
                    retired_saved_placeholders.add(id(u_sav))
            if not raw_items:
                continue
            d_tag = ",".join(d_key)
            if is_multi_comp:
                if saved_items:
                    # Saved stubs participate in this multi-completion component: keep raw
                    # explicit and unspecified copies separate so pre-absorption placeholder
                    # resolution and _held_rows resolve raw + saved together without transferring
                    # positive permission or promoting absorbed digests.
                    for comp, items in sorted(by_comp.items()):
                        groups[f"unnamed:{sub_id}:{d_tag}:{comp}"] = (items, [], False)
                    if raw_unspec:
                        groups[f"unnamed:{sub_id}:{d_tag}:"] = (list(raw_unspec), [], True)
                elif by_comp:
                    for comp, items in sorted(by_comp.items()):
                        groups[f"unnamed:{sub_id}:{d_tag}:{comp}"] = (
                            items,
                            list(raw_unspec),
                            False,
                        )
                elif raw_unspec:
                    groups[f"unnamed:{sub_id}:{d_tag}:"] = (list(raw_unspec), [], True)
            elif len(by_comp) == 1 and raw_unspec:
                only_comp = next(iter(by_comp))
                groups[f"unnamed:{sub_id}:{d_tag}:{only_comp}"] = (
                    [*by_comp[only_comp], *raw_unspec],
                    [],
                    False,
                )
            elif not by_comp and raw_unspec:
                groups[f"unnamed:{sub_id}:{d_tag}:"] = (list(raw_unspec), [], False)
            else:
                for comp, items in sorted(by_comp.items()):
                    groups[f"unnamed:{sub_id}:{d_tag}:{comp}"] = (items, [], False)
    merged: list[dict[str, Any]] = []
    extra_digests: dict[int, set[str]] = {}
    sources_by_merged: dict[int, list[Mapping[str, Any]]] = {}
    for key in sorted(groups):
        raw_group, unspec_propagations, is_retired_placeholder = groups[key]
        group = sorted(raw_group, key=_canonical)
        base = dict(group[0])
        statuses: list[str] = []
        invalid_status = False
        valid_counts: set[str] = set()
        invalid_counts = False
        for item in group:
            parsed_st, bad_st = parse_attempt_status(item)
            if parsed_st is not None:
                statuses.append(parsed_st)
            if bad_st:
                invalid_status = True
                if parsed_st is None:
                    statuses.append("failed")
            if (
                parsed_st is None
                and not bad_st
                and item.get("status_unspecified") is not True
                and "incomplete_run" in _explicit_reasons(item)
            ):
                statuses.append("failed")
            item_valid, _ = _all_counts_claims(item)
            valid_counts.update(item_valid)
            invalid_counts = invalid_counts or _has_invalid_claim_evidence(item)
        if statuses:
            worst = max(statuses, key=_COMPLETION_ORDER.index)
            base["completion"] = worst
            if worst != "complete":
                base["status"] = worst
        if len(group) > 1:
            _merge_evidence(base, group)
        else:
            if base.get("run_at") is not None and _parse_utc(base["run_at"]) is None:
                _flag(base, "contradictory_attempt")
            src_single = base.get("source")
            dev_single = base.get("device_type")
            if (src_single == "hardware" and dev_single == "simulator") or (
                src_single == "simulated" and dev_single == "qpu"
            ):
                _flag(base, "contradictory_attempt")
                base["source"] = "hardware"
                base["device_type"] = "qpu"
        if invalid_counts or len(valid_counts) > 1:
            _flag(base, "contradictory_attempt")
        if invalid_counts:
            base["has_invalid_counts_claim"] = True
        if invalid_status:
            _flag(base, "unreconciled_attempt")
        for u_item in unspec_propagations:
            _propagate_unspecified_restrictions(base, u_item, u_origin=u_item)
        extra_digests[id(base)] = valid_counts
        sources_by_merged[id(base)] = list(group)
        if is_retired_placeholder:
            retired_raw_placeholders.add(id(base))
        merged.append(base)
    return (
        merged,
        extra_digests,
        sources_by_merged,
        retired_raw_placeholders,
        retired_saved_placeholders,
    )


def _is_pos_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _merge_shot_claims(base: dict[str, Any], group: Sequence[Mapping[str, Any]]) -> None:
    """Compare and preserve ``requested_shots`` and ``shots`` across copies, allowing
    equivalent scalar and per-circuit maps while flagging any conflict or invalid value."""
    scalars: set[int] = set()
    maps: list[dict[str, int]] = []
    invalid = False
    for item in group:
        for key in ("requested_shots", "shots"):
            raw = item.get(key)
            if raw is None:
                continue
            if _is_pos_int(raw):
                scalars.add(raw)
            elif isinstance(raw, Mapping) and raw:
                parsed: dict[str, int] = {}
                item_bad = False
                for k, v in raw.items():
                    if isinstance(k, str) and k and _is_pos_int(v):
                        parsed[k] = v
                    else:
                        item_bad = True
                        invalid = True
                if not item_bad:
                    maps.append(parsed)
            else:
                invalid = True
    if invalid or len(scalars) > 1:
        _flag(base, "contradictory_attempt")
        return
    merged_map: dict[str, int] = {}
    for mapping in maps:
        for k, v in mapping.items():
            if k in merged_map and merged_map[k] != v:
                _flag(base, "contradictory_attempt")
                return
            merged_map[k] = v
    if scalars:
        (want,) = scalars
        if any(val != want for val in merged_map.values()):
            _flag(base, "contradictory_attempt")
        base["requested_shots"] = want
        if merged_map:
            base["shots"] = merged_map
    elif merged_map:
        base["requested_shots"] = merged_map
        base.pop("shots", None)


def _merge_evidence(base: dict[str, Any], group: Sequence[Mapping[str, Any]]) -> None:
    """Merge copies of one attempt into ``base``, keeping every restriction of every copy.

    Copies that disagree on the counts or on an identity field mark ``base`` contradictory.
    Every supplied identity value is preserved so a missing field on one copy never hides a
    conflict on another. The role becomes the most restrictive role of the copies.
    """
    for key in ("mapping_mismatches", "failed_circuits"):
        union: list[Any] = []
        for item in group:
            raw = item.get(key)
            for value in raw if isinstance(raw, list) else ():
                if value not in union:
                    union.append(value)
        if union:
            base[key] = union
    reason_union: list[str] = []
    for item in group:
        for value in sorted(_explicit_reasons(item)):
            if value not in reason_union:
                reason_union.append(value)
    if reason_union:
        base["ineligible_reasons"] = reason_union
    linked_digests_union: list[str] = []
    for item in group:
        for d in _linked_counts_digests(item):
            if d not in linked_digests_union:
                linked_digests_union.append(d)
    if linked_digests_union:
        base["linked_counts_sha256"] = sorted(linked_digests_union)
    own_base_uid = _unique_attempt_id(base)
    linked_uids_union: set[str] = set()
    for item in group:
        linked_uids_union.update(_saved_unique_ids(item))
    if linked_uids_union - ({own_base_uid} if own_base_uid is not None else set()):
        base["linked_attempt_ids"] = sorted(
            linked_uids_union | ({own_base_uid} if own_base_uid is not None else set())
        )
    valid_counts: set[str] = set()
    for item in group:
        item_valid, item_invalid = _all_counts_claims(item)
        valid_counts.update(item_valid)
        if item_invalid:
            _flag(base, "contradictory_attempt")
    if len(valid_counts) > 1:
        _flag(base, "contradictory_attempt")
    for key in _IDENTITY_FIELDS:
        present = [item[key] for item in group if item.get(key) is not None]
        if not present:
            continue
        if key in _DIGEST_IDENTITY_FIELDS:
            if any(_digest(v) is None for v in present):
                _flag(base, "contradictory_attempt")
            values = {_digest(v) or _canonical(v) for v in present}
        elif key == "profile_fingerprint":
            if any(_fingerprint_digest(v) is None for v in present):
                _flag(base, "contradictory_attempt")
            values = {_fingerprint_digest(v) or _canonical(v) for v in present}
        elif key == "device":
            non_missing = [v for v in present if not is_missing_device(v)]
            values = {_device_norm(v) or _canonical(v) for v in non_missing}
            if len(values) > 1:
                _flag(base, "contradictory_attempt")
            str_devs = [v.strip() for v in non_missing if isinstance(v, str)]
            if str_devs:
                base["device"] = min(str_devs, key=lambda d: (_device_norm(d) or "", d))
            elif non_missing and base.get("device") is None:
                base["device"] = non_missing[0]
            continue
        elif key == "profile_id":
            values = {_device_norm(v) or _canonical(v) for v in present}
        elif key == "route":
            values = {
                v.strip() if isinstance(v, str) and v.strip() else _canonical(v) for v in present
            }
        else:
            values = {_canonical(v) for v in present}
        if len(values) > 1:
            _flag(base, "contradictory_attempt")
        if base.get(key) is None:
            base[key] = present[0]
    captures = {
        _digest(item[k])
        for item in group
        for k in ("raw_device_sha256", "pre_capture_sha256")
        if item.get(k) is not None
    }
    if None in captures or len(captures) > 1:
        _flag(base, "contradictory_attempt")
    raw_run_ats = [item["run_at"] for item in group if item.get("run_at") is not None]
    if raw_run_ats:
        parsed_run_ats = [_parse_utc(v) for v in raw_run_ats]
        if any(p is None for p in parsed_run_ats) or len(set(parsed_run_ats)) > 1:
            _flag(base, "contradictory_attempt")
        if base.get("run_at") is None:
            base["run_at"] = raw_run_ats[0]
    sources_present = [item["source"] for item in group if item.get("source") is not None]
    dev_types_present = [
        item["device_type"] for item in group if item.get("device_type") is not None
    ]
    source_conflict = (
        len({_canonical(v) for v in sources_present}) > 1
        or len({_canonical(v) for v in dev_types_present}) > 1
        or any(
            (item.get("source") == "hardware" and item.get("device_type") == "simulator")
            or (item.get("source") == "simulated" and item.get("device_type") == "qpu")
            for item in group
        )
        or ("hardware" in sources_present and "simulator" in dev_types_present)
        or ("simulated" in sources_present and "qpu" in dev_types_present)
    )
    if source_conflict:
        _flag(base, "contradictory_attempt")
        base["source"] = "hardware"
        base["device_type"] = "qpu"
    else:
        if base.get("source") is None and sources_present:
            base["source"] = sources_present[0]
        if base.get("device_type") is None and dev_types_present:
            base["device_type"] = dev_types_present[0]
    _merge_shot_claims(base, group)
    for key in _FLAG_FIELDS:
        if len({item.get(key) is True for item in group}) > 1:
            _flag(base, "contradictory_attempt")
    if _series_differ(group):
        _flag(base, "contradictory_attempt")
    if base.get("series") is None:
        with_series = [item["series"] for item in group if item.get("series") is not None]
        if with_series:
            base["series"] = with_series[0]
    _merge_plans(base, group)
    if base.get("counts_sha256") is None:
        if valid_counts:
            base["counts_sha256"] = sorted(valid_counts)[0]
        else:
            for item in group:
                if item.get("counts_sha256") is not None:
                    base["counts_sha256"] = item["counts_sha256"]
                    break
    role_evidence: list[Any] = []
    for item in group:
        if item.get("scheduled_role") is not None:
            role_evidence.append(item["scheduled_role"])
        elif item.get(
            "scheduled_role_unspecified"
        ) is not True and "unknown_cohort" in _explicit_reasons(item):
            role_evidence.append("unknown")
    if role_evidence:
        role, role_conflict = _resolve_role(*role_evidence)
        base["scheduled_role"] = role
        if role_conflict:
            _flag(base, "contradictory_attempt")
    bindings = [
        item["calibration_binding"]
        if item["calibration_binding"] in _BINDING_ORDER
        else "inconclusive"
        for item in group
        if item.get("calibration_binding") is not None
    ]
    if bindings:
        base["calibration_binding"] = max(bindings, key=_BINDING_ORDER.index)
    for key in (*_FLAG_FIELDS, "mapping_mismatch"):
        if any(item.get(key) is True for item in group):
            base[key] = True
    if any(item.get("executed_mapping_verified") is False for item in group):
        base["executed_mapping_verified"] = False
    perms = [item.get("publication_permitted") for item in group]
    resolved_perm = _resolve_permission(*perms)
    if resolved_perm is not None:
        base["publication_permitted"] = resolved_perm


def _merge_plans(base: dict[str, Any], group: Sequence[Mapping[str, Any]]) -> None:
    """Check and merge ``planned_circuits`` and legacy ``circuits`` plans across copies.

    Two copies whose ordered modern circuit names or program hashes disagree, any copy with a
    malformed plan entry, or any legacy ``circuits`` list that disagrees on the planned circuit
    multiset marks ``base`` contradictory. A copy without any plan never removes another copy's
    plan, and modern hashes are merged per circuit position so no recorded hash is lost.
    """
    with_plan = [
        item["planned_circuits"] for item in group if item.get("planned_circuits") is not None
    ]
    legacy_copies = [item for item in group if item.get("circuits") is not None]
    legacy_parsed = [parse_legacy_circuits(item.get("circuits")) for item in legacy_copies]
    if any(items is None for items in legacy_parsed):
        _flag(base, "contradictory_attempt")
    valid_legacy = [[name for name, _ in items] for items in legacy_parsed if items is not None]

    if not with_plan:
        if not legacy_copies:
            return
        if len({tuple(sorted(names)) for names in valid_legacy}) > 1:
            _flag(base, "contradictory_attempt")
        if base.get("circuits") is None:
            base["circuits"] = legacy_copies[0]["circuits"]
        return

    parsed = [parse_planned_circuits(raw) for raw in with_plan]
    if any(entries is None for entries in parsed):
        _flag(base, "contradictory_attempt")
        bad = next(raw for raw, entries in zip(with_plan, parsed, strict=True) if entries is None)
        base["planned_circuits"] = bad
        return
    valid = [entries for entries in parsed if entries is not None]
    names_set = {tuple(name for name, _ in entries) for entries in valid}
    if len(names_set) > 1:
        _flag(base, "contradictory_attempt")
        base["planned_circuits"] = with_plan[0]
        return
    modern_sorted = tuple(sorted(name for name, _ in valid[0]))
    if any(tuple(sorted(names)) != modern_sorted for names in valid_legacy):
        _flag(base, "contradictory_attempt")
    merged_plan: list[dict[str, Any]] = []
    for pos, (name, _) in enumerate(valid[0]):
        hashes = sorted({entries[pos][1] for entries in valid if entries[pos][1] is not None})
        if len(hashes) > 1:
            _flag(base, "contradictory_attempt")
        entry: dict[str, Any] = {"name": name}
        if hashes:
            entry["program_hash"] = f"sha256:{hashes[0]}"
        merged_plan.append(entry)
    base["planned_circuits"] = merged_plan


def _series_differ(group: Sequence[Mapping[str, Any]]) -> bool:
    """True when copies of one attempt record different paid series records."""
    found = [item["series"] for item in group if item.get("series") is not None]
    if not all(isinstance(s, Mapping) for s in found):
        return True
    return any(series_conflict(found[0], other) for other in found[1:])


def _flag(attempt: dict[str, Any], reason: str) -> None:
    raw = attempt.get("ineligible_reasons")
    reasons = set(raw) if isinstance(raw, list) else set()
    reasons.add(reason)
    attempt["ineligible_reasons"] = sorted(reasons)


def _link_attempts(
    attempts: Sequence[dict[str, Any]],
    originals: Mapping[str, MeasuredCounts],
    roots: Mapping[str, str],
    *,
    extra_digests: Mapping[int, set[str]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], set[str], list[dict[str, Any]], set[str]]:
    """Link each attempt to the original counts that it produced, without consuming either side.

    Only original (non-subset) counts establish acquisition identity, so a subset with a damaged
    or missing root never creates a second submission for an existing attempt ID. An attempt
    links by every valid counts digest (across ``counts_sha256``, ``run_counts``, ``counts``,
    and merged source copies), by the attempt id that the original counts record, or by a
    manifest hash that exactly one attempt and one original share when their unique attempt IDs
    do not conflict. A manifest hash names a design, and several submissions can share one
    design, so a link by the manifest alone proves no physical submission and never links two
    distinct unique submission IDs. Links that disagree mark the attempt and every affected
    original contradictory.
    """
    recorded: dict[str, str] = {}
    manifests: dict[str, set[str]] = {}
    for sha, counts in originals.items():
        options = counts.execution.options
        if isinstance(options.get("attempt_id"), str):
            recorded.setdefault(sha, options["attempt_id"])
        manifest = _digest(options.get("manifest_sha256"))
        if manifest is not None:
            manifests.setdefault(manifest, set()).add(sha)
    known = set(originals)

    linked: dict[str, list[dict[str, Any]]] = {}
    contradictory: set[str] = set()
    unlinked: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for attempt in attempts:
        valid_claims, has_invalid = _all_counts_claims(attempt)
        all_claims = set(valid_claims)
        if extra_digests is not None:
            all_claims.update(extra_digests.get(id(attempt), ()))
        claimed_roots = {roots.get(d, d) for d in all_claims}
        matched_roots = {r for r in claimed_roots if r in known}
        unique = _unique_attempt_id(attempt)
        by_id = {root for root, aid in recorded.items() if unique is not None and aid == unique}
        targets = by_id | matched_roots
        for root in matched_roots:
            other = recorded.get(root)
            if unique is not None and other is not None and other != unique:
                contradictory.add(root)
                _flag(attempt, "contradictory_attempt")
        if (
            has_invalid
            or len(claimed_roots) > 1
            or (claimed_roots and by_id and claimed_roots != by_id)
            or len(by_id) > 1
        ):
            contradictory.update(targets)
            _flag(attempt, "contradictory_attempt")
        if not targets:
            pending.append(attempt)
        for root in sorted(targets):
            linked.setdefault(root, []).append(attempt)

    design_only: set[str] = set()
    per_manifest: dict[str, list[dict[str, Any]]] = {}
    for attempt in pending:
        manifest = _digest(attempt.get("manifest_sha256"))
        valid_claims, _ = _all_counts_claims(attempt)
        if extra_digests is not None:
            valid_claims = valid_claims | extra_digests.get(id(attempt), set())
        if manifest is not None and not valid_claims:
            per_manifest.setdefault(manifest, []).append(attempt)
    for attempt in pending:
        manifest = _digest(attempt.get("manifest_sha256"))
        group = per_manifest.get(manifest or "", [])
        candidates = manifests.get(manifest or "", set())
        if len(group) == 1 and len(candidates) == 1:
            (root,) = candidates
            if root not in linked:
                other = recorded.get(root)
                unique = _unique_attempt_id(attempt)
                if other is not None and unique is not None and other != unique:
                    # Two distinct unique submission IDs sharing a design are separate submissions.
                    unlinked.append(attempt)
                    continue
                linked[root] = [attempt]
                design_only.add(root)
                continue
        unlinked.append(attempt)
    return linked, contradictory, unlinked, design_only


def markdown(table: Mapping[str, Any], title: str) -> str:
    """Render ``table`` as public Markdown with Count 1/Count 2 headers and framing columns.

    The page builds its rows and totals from permitted rows alone, so unpermitted rows never
    appear in the page or its totals. A restriction of one copy of a run blocks every copy.
    """
    given, early_given = reconcile_direct_report_rows(
        table.get("rows", ()), table.get("early_rows", ())
    )
    main_perm = [r for r in given if _is_permitted(r) and not _contradictory_source_type(r)]
    early_perm = [r for r in early_given if _is_permitted(r) and not _contradictory_source_type(r)]
    main_display, early_display = _without_superseded_stubs(main_perm, early_perm)
    rows = [dict(r) for r in main_display]
    early_rows = [dict(r) for r in early_display]
    all_rows = [*rows, *early_rows]
    _resolve_missing_stub_devices(all_rows)
    counts_summary = summary_counts(rows, early_rows)
    only_simulated = bool(all_rows) and all(r.get("source") == "simulated" for r in all_rows)

    lines = [
        f"# {title}",
        "",
        "Each row scores a profile on counts from one run with `nv compare`.",
        "A factor multiplies the error rates of the profile, so x2 means about twice the errors.",
        "A factor of 1 leaves the calibration error rates unchanged. It does not prove that the"
        " calibration is accurate.",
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
            *_markdown_table(early_rows, is_early=True),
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
            "| Device | Attempted | Acquired | Scored | Permitted | Qualified | Two-sided"
            " | One-sided | Spare | Dates | Runs |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for device, stats in sorted(per_device.items()):
            cells = [
                stats.get(key, 0)
                for key in (
                    "attempted",
                    "acquired",
                    "scored",
                    "permitted",
                    "qualified",
                    "two_sided",
                    "one_sided",
                    "spare",
                    "distinct_dates",
                    "distinct_runs",
                )
            ]
            lines.append(f"| `{device}` | " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    return lines


def _markdown_table(rows: Sequence[Mapping[str, Any]], *, is_early: bool = False) -> list[str]:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for r in rows:
        cells = (
            f"`{_nonblank_str(r.get('device')) or 'unknown'}`",
            _nonblank_str(r.get("vendor")) or "unknown",
            str(r.get("technology") or "other").replace("_", " "),
            _date_cell(r),
            _evidence_cell(r),
            _split_cell(r),
            _factor_cell(r, "gates"),
            _factor_cell(r, "readout"),
            _tvd_cell(r),
            _held_out_cell(r),
            _fit_cell(r),
            _status_cell(r, is_early=is_early),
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
    sources = args.folder is not None or args.early_rows is not None
    if args.demo == sources:
        print("error: give a counts folder, --early-rows, or --demo", file=sys.stderr)
        return 2
    if args.check and not args.demo:
        print("error: --check works only with --demo", file=sys.stderr)
        return 2
    if not args.demo and args.folder is None and args.output is None:
        print("error: give -o with --early-rows and no counts folder", file=sys.stderr)
        return 2
    try:
        if args.demo:
            with tempfile.TemporaryDirectory() as tmp:
                demo(Path(tmp))
                table = build(Path(tmp))
            files = write(table, args.output or DEMO, "Realism table demo")
        else:
            early = () if args.early_rows is None else load_early_rows(args.early_rows)
            table = build(
                args.folder, early_rows=early, include_unpermitted=args.include_unpermitted
            )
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


def load_early_rows(path: Path) -> list[dict[str, Any]]:
    """The early rows of ``path``: a list of rows, or a table JSON with an ``early_rows`` key."""
    data = _read_json(path, "early rows")
    rows = data.get("early_rows", []) if isinstance(data, dict) else data
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise NoiseVaultError(
            f"{path} holds no list of early rows",
            hint="give a table JSON file with early_rows, or a JSON list of rows",
        )
    return rows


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
    parser.add_argument(
        "--early-rows",
        metavar="JSON",
        type=Path,
        help="add the early rows of JSON, a table file or a list of rows",
    )
    parser.add_argument(
        "--include-unpermitted",
        action="store_true",
        help="keep rows without publication permission in the JSON (private inventory only)",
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


def _safe_key_part(value: Any) -> Any:
    return value if isinstance(value, str | int | float | bool | type(None)) else _canonical(value)


def _row_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    """The key of the run of a row: submission-specific for stubs (including normalized
    completion for unnamed stubs — both direct-digest and empty-digest — so distinct collected
    and failed claims do not collide), counts digest for acquisitions (including synthetic test
    digests), or device/date/run_at fallback."""
    is_acq_like = ("no_counts" not in _explicit_reasons(r)) and (
        r.get("run_counts") is not None or r.get("counts") is not None
    )
    if not is_acq_like:
        uid = _unique_attempt_id(r)
        if uid is not None:
            return ("stub", uid)
        direct_ds = _all_counts_claims(r)[0]
        comp = _explicit_record_completion(r) or ""
        if direct_ds:
            return (
                "stub_unnamed",
                _unnamed_sub_id(r),
                sorted(direct_ds)[0],
                comp,
            )
        return ("stub_unnamed_empty", _unnamed_sub_id(r), comp)
    digest = r.get("run_counts") or r.get("counts") or r.get("attempt_id")
    if digest:
        return ("id", _digest(digest) or _safe_key_part(digest))
    return (
        "meta",
        _safe_key_part(r.get("device")),
        _safe_key_part(r.get("date")),
        _safe_key_part(r.get("run_at")),
    )


def _dedupe_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """One row for each row key, the last one. Each kept row holds the most restrictive
    permission of every row of its run, so the order of the copies never matters."""
    seen: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for r in _reconciled(rows)[0]:
        seen[_row_key(r)] = r
    return list(seen.values())


def _reconciled(
    *lists: Sequence[Mapping[str, Any]],
    sources: Sequence[Mapping[str, Any]] = (),
    raw_sources: bool = False,
) -> list[list[dict[str, Any]]]:
    """Copies of each list of rows, in which every row of one run holds the most restrictive
    permission of every row of that run, over all the lists and ``sources``.

    Iterates ``noisevault.qualification.reconcile_publication_rows`` and ``_row_key`` equivalence
    using strictly decreasing canonical restriction ranks (strict Boolean identity, never
    ``in (None, True)`` so numeric ``1`` / ``1.0`` always terminate) to a fixed point so denials
    on split copies transitively reach every connected record.
    """
    flat = reconcile_publication_rows(
        [r for rows in lists for r in rows], sources, raw_sources=raw_sources
    )
    changed = True
    while changed:
        changed = False
        restrictions: dict[tuple[Any, ...], Any] = {}
        for r in flat:
            value = r.get("publication_permitted")
            if value is not None and value is not True:
                key = _row_key(r)
                prev = restrictions.get(key)
                restrictions[key] = value if prev is None else _resolve_permission(prev, value)
        for r in flat:
            found = restrictions.get(_row_key(r))
            if found is None:
                continue
            own = r.get("publication_permitted")
            if own is None or own is True or _perm_rank(found) < _perm_rank(own):
                r["publication_permitted"] = found
                changed = True
        if changed:
            next_flat = reconcile_publication_rows(flat, sources, raw_sources=raw_sources)
            for cur, nxt in zip(flat, next_flat, strict=True):
                cur_p = cur.get("publication_permitted")
                nxt_p = nxt.get("publication_permitted")
                if (
                    nxt_p is not None
                    and nxt_p is not True
                    and (cur_p is None or cur_p is True or _perm_rank(nxt_p) < _perm_rank(cur_p))
                ):
                    cur["publication_permitted"] = nxt_p
                    changed = True
    split: list[list[dict[str, Any]]] = []
    start = 0
    for rows in lists:
        split.append(flat[start : start + len(rows)])
        start += len(rows)
    return split


def _sort_key(
    r: Mapping[str, Any],
) -> tuple[str, str, str, str, int, str, str, str, str, str, str]:
    return (
        str(r.get("device") or ""),
        str(r.get("date") or ""),
        str(r.get("run_at") or r.get("planned_at") or ""),
        str(r.get("run_counts") or r.get("counts") or r.get("attempt_id") or ""),
        0 if _is_saved_acquisition(r) else 1,
        str(r.get("attempt_id") or ""),
        str(r.get("completion") or ""),
        str(_digest(r.get("counts_sha256")) or r.get("counts_sha256") or ""),
        ",".join(sorted(_all_counts_claims(r)[0])),
        ",".join(sorted(_linked_counts_digests(r))),
        _canonical(r),
    )


def _safe_attempt_id(attempt: Mapping[str, Any]) -> str:
    """The attempt id, or a digest of the fields that tell submissions apart.

    Absent, null, and blank ``slot_id`` values are omitted from the hashed payload so slotless
    legacy attempts keep their historical substitute ID.
    """
    unique = _unique_attempt_id(attempt)
    if unique is not None:
        return unique
    payload: dict[str, Any] = {
        "device": attempt.get("device"),
        "date": attempt.get("date"),
        "planned_at": attempt.get("planned_at") or attempt.get("run_at"),
        "route": attempt.get("route"),
        "manifest": _digest(attempt.get("manifest_sha256")),
        "attempt": _digest(attempt.get("attempt_id")),
    }
    slot_id = attempt.get("slot_id")
    if slot_id is not None and (not isinstance(slot_id, str) or bool(slot_id.strip())):
        payload["slot_id"] = slot_id
    raw = json.dumps(payload, sort_keys=True)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _device_type(r: Mapping[str, Any]) -> str:
    if r.get("source") == "hardware":
        return "qpu"
    if r.get("source") == "simulated":
        return "simulator"
    explicit = r.get("device_type")
    if explicit in ("qpu", "simulator"):
        return str(explicit)
    return "qpu"


def _is_acquired(r: Mapping[str, Any]) -> bool:
    if "no_counts" in _explicit_reasons(r):
        return False
    return (r.get("run_counts") is not None or r.get("counts") is not None) and (
        _normalize_completion(r.get("completion"))[0] != "failed"
    )


def _identified(factor: Any) -> bool:
    """True for a factor that the fit identified: a mapping with a numeric ``factor``."""
    if not isinstance(factor, Mapping) or "not_identified" in factor:
        return False
    value = factor.get("factor")
    return isinstance(value, int | float) and not isinstance(value, bool)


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


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def _has_valid_held_out_score(held: Any) -> bool:
    if not isinstance(held, Mapping):
        return False
    return any(_is_finite_real(held.get(k)) for k in _HELD_OUT_SCORE_KEYS)


def _is_hardware_scored(r: Mapping[str, Any]) -> bool:
    """True for a hardware acquisition with a computed score.

    A score is a finite numeric TVD, a held-out block with at least one finite numeric score,
    or a finite numeric fit deviance with finite numeric degrees of freedom. A factor alone
    proves no computed score.
    """
    if (r.get("source") == "hardware" and r.get("device_type") == "simulator") or (
        r.get("source") == "simulated" and r.get("device_type") == "qpu"
    ):
        return False
    scored = (
        _is_finite_real(r.get("tvd_profile"))
        or _has_valid_held_out_score(r.get("held_out"))
        or (_is_finite_real(r.get("deviance")) and _is_finite_real(r.get("dof")))
    )
    return (
        _device_type(r) == "qpu"
        and r.get("source") != "simulated"
        and _is_acquired(r)
        and scored
        and _role(r.get("scheduled_role")) not in ("trial", "unknown")
    )


def _is_permitted(r: Mapping[str, Any]) -> bool:
    """True when the row may appear in public output and earn public credit.

    See ``noisevault.qualification.publication_permitted``. A new hardware row needs
    ``publication_permitted`` true. Simulated rows and historical early IBM rows need no
    record, and any recorded value other than true blocks them.
    """
    return publication_permitted(r)


def _run_dates(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The dates of the acquisitions in ``rows``. A failed attempt adds no run date."""
    return {
        str(r["date"]) for r in rows if _is_acquired(r) and r.get("date") and r["date"] != "unknown"
    }


def _is_qualified(r: Mapping[str, Any]) -> bool:
    reasons = r.get("ineligible_reasons")
    has_reasons = isinstance(reasons, list | tuple) and any(
        isinstance(item, str) and item for item in reasons
    )
    return (
        _is_hardware_scored(r)
        and _is_permitted(r)
        and not _is_class_c_hardware(r)
        and _normalize_completion(r.get("completion"))[0] == "complete"
        and not has_reasons
        and r.get("interval_eligible") is True
        and r.get("scheduled_role") in _CREDIT_ROLES
    )


def _interval_sides(r: Mapping[str, Any]) -> str | None:
    """``two_sided`` when every identified factor has both bounds, ``one_sided`` when a factor
    has only one bound, and None when the row has no interval."""
    factors = [f for f in (r.get("gates"), r.get("readout")) if _identified(f)]
    if not factors:
        return None
    sides = [(f.get("low") is not None) + (f.get("high") is not None) for f in factors]
    if min(sides) == 0:
        return None
    return "two_sided" if min(sides) == 2 else "one_sided"


def _is_class_c_hardware(r: Mapping[str, Any]) -> bool:
    return _device_type(r) == "qpu" and r.get("evidence_class") == "C"


is_hardware_scored_row = _is_hardware_scored
is_qualified_row = _is_qualified
is_permitted_row = _is_permitted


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
    if not isinstance(factor, Mapping):
        raise NoiseVaultError(f"row field {axis!r} must be a JSON object")
    if "not_identified" in factor:
        reason = factor["not_identified"]
        if not isinstance(reason, str) or not reason.strip() or set(factor) != {"not_identified"}:
            raise NoiseVaultError(f"row field {axis!r} is not a valid error factor")
        return "not identified"
    try:
        if "factor" in factor:
            _check_finite_number(factor.get("factor"), f"{axis}.factor", allow_none=False)
        for bound_key in ("low", "high"):
            if bound_key in factor:
                _check_finite_number(factor.get(bound_key), f"{axis}.{bound_key}", allow_none=True)
        if _is_class_c_hardware(r):
            stripped = {"factor": factor["factor"], "low": None, "high": None, "bound": None}
            return ErrorFactor.model_validate(stripped).describe()
        shown = ErrorFactor.model_validate(factor).describe()
    except (KeyError, OverflowError, TypeError, ValueError, ValidationError) as exc:
        raise NoiseVaultError(f"row field {axis!r} is not a valid error factor") from exc
    return shown.replace(" (95% interval, ", " (").replace(" (95% interval ", " (")


def _tvd_cell(r: Mapping[str, Any]) -> str:
    prof, fitted = r.get("tvd_profile"), r.get("tvd_fitted")
    if prof is None or fitted is None:
        return "-"
    _check_finite_number(prof, "tvd_profile", allow_none=False)
    _check_finite_number(fitted, "tvd_fitted", allow_none=False)
    return f"{prof:.4f} -> {fitted:.4f}"


_BASELINES = {
    "unchanged_calibration": "unchanged calibration",
    "supplied_without_factors": "supplied profile without factors",
}


def _held_out_cell(r: Mapping[str, Any]) -> str:
    """The held-out log gain, its baseline, the worst ideal-result error and the TVD.

    A value that an older row did not record shows as unavailable. The cell never derives
    a missing value from the TVD.
    """
    if not _is_acquired(r):
        return "-"
    held = r.get("held_out")
    if not held:
        if r.get("fit_on") == "train":
            return "unavailable (not recorded)"
        return "unavailable (no held-out split)"
    if not isinstance(held, Mapping):
        raise NoiseVaultError("row field 'held_out' must be a JSON object")
    if "log_gain" not in held:
        gain = "log gain unavailable (not recorded)"
    elif held["log_gain"] is None:
        gain = "log gain unavailable (a forecast gave a measured result probability 0)"
    else:
        _check_finite_number(held["log_gain"], "held_out.log_gain", allow_none=False)
        gain = f"log gain {held['log_gain']:+.4f} nats/shot"
    baseline = _BASELINES.get(str(held.get("baseline")), "an unrecorded baseline")
    if "worst_ideal_error" not in held:
        worst = "worst ideal-result error unavailable (not recorded)"
    elif held["worst_ideal_error"] is None:
        worst = "worst ideal-result error unavailable (no circuit with one ideal result)"
    else:
        _check_finite_number(
            held["worst_ideal_error"], "held_out.worst_ideal_error", allow_none=False
        )
        worst = (
            f"worst ideal-result error {held['worst_ideal_error']:.4f}"
            f" on `{held.get('worst_ideal_circuit')}`"
        )
    tvd_prof = held.get("mean_tvd_profile")
    tvd_fit = held.get("mean_tvd_fitted")
    _check_finite_number(tvd_prof, "held_out.mean_tvd_profile", allow_none=True)
    _check_finite_number(tvd_fit, "held_out.mean_tvd_fitted", allow_none=True)
    if tvd_prof is None or tvd_fit is None:
        tvd = "TVD unavailable (not recorded)"
    else:
        tvd = f"TVD {tvd_prof:.4f} -> {tvd_fit:.4f}"
    return f"{gain} over {baseline}, {worst}, {tvd}"


def _fit_cell(r: Mapping[str, Any]) -> str:
    if not _is_acquired(r):
        return "-"
    if _is_class_c_hardware(r):
        return "descriptive only (class C)"
    p_value = r.get("p_value")
    if p_value is None:
        return "no test"
    _check_finite_number(p_value, "p_value", allow_none=False)
    if p_value == 0 and r.get("impossible_shots"):
        return "ruled out (p = 0)"
    if p_value >= POOR_FIT_P_VALUE:
        return f"within shot noise (p = {p_value:.2g})"
    return f"two factors do not explain every circuit (p = {p_value:.2g})"


def _status_cell(r: Mapping[str, Any], *, is_early: bool = False) -> str:
    if r.get("source") == "simulated":
        return _source(r)
    if r.get("scheduled_role") == "early":
        return "descriptive (early run)"
    if r.get("scheduled_role") == "trial":
        return "descriptive (trial run)"
    if not is_early and _is_qualified(r):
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
    if not isinstance(used, Mapping):
        raise NoiseVaultError("row field 'simulated_with' must be a JSON object")
    _check_finite_number(used.get("gates"), "simulated_with.gates", allow_none=False)
    _check_finite_number(used.get("readout"), "simulated_with.readout", allow_none=False)
    return f"simulated, x{used['gates']:g} gates, x{used['readout']:g} readout"


if __name__ == "__main__":
    sys.exit(main())
