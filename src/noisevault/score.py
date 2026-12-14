"""Score a profile as a forecast of measured counts, with no fit.

A noise model gives a probability to each outcome of a circuit. A proper scoring rule rewards
the model that gives the measured outcomes the most probability. :func:`score` applies the log
rule and the quadratic rule to one profile. :func:`paired` compares two profiles shot by shot
on the same counts, as a description with no winner. :func:`probe_report` shows the probe
circuits of the deep circuit set, which a score leaves out because no noise model from a
calibration can forecast them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from .compare import _duration, _wrap
from .counts import (
    _counts_digest,
    _flipped_partition_sha256,
    counts_lineage,
    has_lineage_record,
    is_sha256,
    lineage_digests,
    lineage_root,
    outcome_probabilities,
    program_hash,
    refuse_wide,
    split_params,
)
from .errors import CountsError, NoiseVaultError, did_you_mean, joined, plural, qubit_loci
from .profile import iso_z, ref_on_day
from .qualification import (
    ClassBAttestation,
    EvidenceClass,
    Qualification,
    more_restrictive,
    qualify_run,
)
from .reference import MAX_QUBITS
from .suite import ideal_result, role

if TYPE_CHECKING:
    from .counts import MeasuredCircuit, MeasuredCounts
    from .profile import CountsFit, Profile

DRAWS = 200
LEVEL = 0.05
UNSEEN_SHOTS = 3
_WIDTH = 80
_DIGITS = 5
_DROPPABLE = ("fingerprint", "noise 95%", "age")

Rule = Literal["log", "quadratic"]
Choice = Literal["a", "b", "neither"]
Outcome = Literal[
    "tested",
    "identical",
    "ruled_out",
    "both_ruled_out",
    "unbounded",
    "descriptive",
    "training_reuse",
]
Reason = Literal["probe", "too_wide", "no_ideal_result"]
# Why a paired test names no better forecast. In this version no test names one: the normal
# values are approximate diagnostics, and an observed zero rules a forecast out but does not show
# that the other forecast is accurate.
TestReason = Literal[
    "identical_forecasts",
    "insufficient_evidence",
    "support_conflict",
    "pooling_sensitive",
    "numerical_failure",
    "diagnostic_only",
    "training_reuse",
    "class_c_hardware",
    "a_ruled_out",
    "b_ruled_out",
    "both_ruled_out",
]
# How the scored counts relate to the counts that fitted the profile. "reused" means that they
# share shots. "unknown" means that the fit records no lineage, so an overlap cannot be excluded.
TrainingOverlap = Literal["reused", "unknown"]
# The most names that a "left out" line shows. A run of the deep circuit set leaves out 3 of
# each kind.
_SHOWN_NAMES = 4


@dataclass(frozen=True)
class LeftOut:
    """A circuit of the counts that a result does not use, and the reason.

    ``reason`` is "probe" for a ``probe`` circuit of the deep circuit set. It is "too_wide" for a
    circuit above the simulator qubit limit, or "no_ideal_result" for a probe with no certain
    result.
    """

    name: str
    reason: Reason

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "reason": self.reason}


@dataclass(frozen=True)
class CircuitForecast:
    """The scores of one circuit, as means over its shots.

    ``log_score`` is -inf and ``excess`` is inf when ``ruled_out`` shots have probability 0.
    ``probabilities`` holds the model's outcome probabilities, big-endian, as in the reference
    model.
    """

    name: str
    qubits: tuple[int, ...]
    shots: int
    log_score: float
    quadratic_score: float
    ruled_out: int
    excess: float
    probabilities: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class Forecast:
    """The scores of ``profile`` on ``counts``. Each total is a mean over all shots.

    ``p_value`` compares ``excess`` with the excess of counts drawn from the profile itself. It
    is 0 when the profile rules out a shot. ``left_out`` holds each circuit of the counts that
    the default selection of :func:`score` did not score. ``training_overlap`` is "reused" when
    the profile was fitted on shots of these counts, and "unknown" when its fit records no
    lineage and could share shots with them (see :func:`training_overlap`).
    """

    profile: Profile
    counts: MeasuredCounts = field(repr=False)
    circuits: tuple[CircuitForecast, ...]
    shots: int
    log_score: float
    quadratic_score: float
    ruled_out: int
    excess: float
    excess_noise_mean: float | None
    excess_noise_95: float | None
    p_value: float | None
    left_out: tuple[LeftOut, ...] = ()
    qualification: Qualification | None = None
    training_overlap: TrainingOverlap | None = None

    @property
    def evidence_class(self) -> EvidenceClass | None:
        return None if self.qualification is None else self.qualification.evidence_class

    @property
    def _suppressed(self) -> bool:
        return self.qualification is not None and self.qualification.suppress_inference

    @property
    def same_calibration(self) -> bool:
        """True when the counts were planned from the calibration of the profile."""
        return self.profile.calibration_fingerprint == self.counts.profile.fingerprint

    @property
    def same_device(self) -> bool:
        return self.profile.device.name == self.counts.backend

    @property
    def calibration_age(self) -> timedelta | None:
        """The run time minus the calibration time. It is negative for a later calibration."""
        when = self.profile.device.calibrated_at
        return None if when is None else self.counts.run_at - when

    def select(self, names: Iterable[str]) -> Forecast:
        """The forecast of only the named circuits, with no new simulation.

        The result equals ``score(profile, counts, circuits=names)``. Raises CountsError for a
        name that this forecast does not hold.
        """
        wanted = list(dict.fromkeys(names))
        known = [c.name for c in self.circuits]
        unknown = next((name for name in wanted if name not in known), None)
        if unknown is not None:
            raise CountsError(
                f"the forecast has no circuit {unknown!r}",
                hint=f"{did_you_mean(unknown, known)}give circuit names from {joined(known)}",
            )
        if not wanted:
            raise CountsError("select names no circuit", hint="give at least one circuit name")
        kept = [c for c in self.circuits if c.name in wanted]
        scored = [c for c in self.counts.circuits if c.name in wanted]
        return _total(
            self.profile,
            self.counts,
            kept,
            qualification=self.qualification,
            training_overlap=training_overlap(self.profile, self.counts, circuits=scored),
        )

    def summary(self, *, width: int = _WIDTH) -> str:
        """The scores as text, one row for each circuit and one row for the total."""
        profile, counts = self.profile, self.counts
        ref = ref_on_day(profile.id, profile.device.calibrated_at)
        head = [
            f"{ref} {profile.short_fingerprint}, calibration age {age_text(self)}",
            f"counts sha256:{counts.sha256.removeprefix('sha256:')[:12]}, {counts.source},"
            f" run {counts.run_at:%Y-%m-%d %H:%MZ} on {counts.backend}"
            f" {qubit_loci(_measured(self))}",
        ]
        if self.qualification is not None and self.qualification.device_type == "qpu":
            head.append(f"evidence {_evidence_text(self.qualification)}")
        lines = [part for text in head for part in _wrap(text, min(width, _WIDTH), "  ")]
        rows = [
            (c.name, str(c.shots), _number(c.log_score), _number(c.excess), str(c.ruled_out))
            for c in self.circuits
        ]
        rows.append(
            (
                "total",
                str(self.shots),
                _number(self.log_score),
                _number(self.excess),
                str(self.ruled_out),
            )
        )
        titles = ("circuit", "shots", "log score", "excess", "ruled out")
        lines += ["", *_columns(titles, rows)]
        if self._suppressed:
            if self.ruled_out:
                fit = (
                    f"ruled out, {plural(self.ruled_out, 'shot')} have probability 0"
                    " (hardware class C, p-value suppressed)"
                )
            else:
                fit = (
                    f"excess {_number(self.excess)}, descriptive only"
                    " (hardware class C, p-value suppressed)"
                )
        elif self.training_overlap == "reused":
            if self.ruled_out:
                fit = (
                    f"ruled out, {plural(self.ruled_out, 'shot')} have probability 0"
                    " (training reuse, no test)"
                )
            else:
                fit = f"excess {_number(self.excess)}, descriptive only (training reuse, no test)"
        elif self.ruled_out:
            fit = f"ruled out (p = 0), {plural(self.ruled_out, 'shot')} have probability 0"
        else:
            assert self.excess_noise_95 is not None and self.p_value is not None
            fit = (
                f"excess {_number(self.excess)}, shot noise {_number(self.excess_noise_95)}"
                f" at 95% (p = {self.p_value:.2g})"
            )
        lines += ["", f"quadratic score {_number(self.quadratic_score)}", f"fit {fit}"]
        if len(self.circuits) > 1:
            top = max(self.circuits, key=lambda c: (c.ruled_out, c.excess))
            lines.append(f"largest excess {top.name} ({_number(top.excess)})")
        lines += _left_out_lines(self.left_out, min(width, _WIDTH))
        note = overlap_note(self.training_overlap, has_lineage=_fit_has_lineage(self.profile))
        if note is not None:
            lines += ["", *_wrap(f"note: {note}", min(width, _WIDTH), "  ")]
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        age = self.calibration_age
        return {
            "profile_id": self.profile.id,
            "fingerprint": self.profile.fingerprint,
            "calibration": self.profile.calibration_fingerprint,
            "same_calibration": self.same_calibration,
            "same_device": self.same_device,
            "counts": self.counts.sha256,
            "run_at": iso_z(self.counts.run_at),
            "calibration_age_hours": None if age is None else age.total_seconds() / 3600,
            "shots": self.shots,
            "log_score": _finite(self.log_score),
            "quadratic_score": self.quadratic_score,
            "ruled_out": self.ruled_out,
            "excess": _finite(self.excess),
            "excess_noise_mean": self.excess_noise_mean,
            "excess_noise_95": self.excess_noise_95,
            "p_value": self.p_value,
            "draws": DRAWS,
            "evidence_class": self.evidence_class,
            "qualification": None if self.qualification is None else self.qualification.to_dict(),
            "training_overlap": self.training_overlap,
            "circuits": [
                {
                    "name": c.name,
                    "qubits": list(c.qubits),
                    "shots": c.shots,
                    "log_score": _finite(c.log_score),
                    "quadratic_score": c.quadratic_score,
                    "ruled_out": c.ruled_out,
                    "excess": _finite(c.excess),
                }
                for c in self.circuits
            ],
            "left_out": [item.to_dict() for item in self.left_out],
        }


@dataclass(frozen=True)
class RuleTest:
    """The paired comparison of one scoring rule.

    ``difference`` is the mean score of model a minus the mean score of model b, per shot. A
    positive difference favors model a. It is None when it is not defined, for example when a
    model gives probability 0 to a measured shot. A support conflict on an outcome that no shot
    showed keeps the finite mean difference of the observed shots.

    ``standard_error``, ``z`` and ``p_value`` come from a normal approximation. They are
    approximate diagnostics, not a decision. They are None on hardware Class C counts and when
    a profile was fitted on the scored shots.

    ``better`` is "neither" in each result of this version, and ``reason`` says why:
    "identical_forecasts", "insufficient_evidence" (p at or above ``LEVEL``),
    "support_conflict" (one model gives probability 0 to an outcome that the other expects),
    "pooling_sensitive" (the result changes without the grouping of rare outcomes),
    "numerical_failure" (no valid standard error), "diagnostic_only" (only the normal
    approximation separates the models), "training_reuse", "class_c_hardware",
    "a_ruled_out", "b_ruled_out" or "both_ruled_out" (an observed shot has probability 0).

    ``outcome`` is "tested", "identical", "ruled_out", "both_ruled_out", "unbounded" (a support
    conflict), "descriptive" (hardware Class C) or "training_reuse".
    """

    rule: Rule
    outcome: Outcome
    difference: float | None
    standard_error: float | None
    z: float | None
    p_value: float | None
    better: Choice
    reason: TestReason | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "difference": self.difference,
            "standard_error": self.standard_error,
            "z": self.z,
            "p_value": self.p_value,
            "diagnostic": None if self.p_value is None else "approximate_normal",
            "better": self.better,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PairedTest:
    """Two forecasts of the same counts, compared shot by shot with the log rule and with the
    quadratic rule.

    The comparison is descriptive. ``better`` is the ``better`` of the log rule, which is
    "neither" in this version. The quadratic rule stays a separate statistic and never decides
    for the log rule.

    The normal values need independent shots and both models fixed before the counts were
    seen, or fitted on other shots or other circuits. When a profile was fitted on the scored
    shots, the result shows the training improvement only, with no normal values.
    """

    a: Forecast = field(repr=False)
    b: Forecast = field(repr=False)
    log: RuleTest
    quadratic: RuleTest

    @property
    def better(self) -> Choice:
        return self.log.better

    def summary(self, names: tuple[str, str] | None = None, *, width: int = _WIDTH) -> str:
        """The comparison as text. ``names`` names model a and model b."""
        a, b = names or _names(self.a.profile, self.b.profile)
        lines = []
        for test in (self.log, self.quadratic):
            text = f"{test.rule} score: {rule_phrase(test, self, a, b)}"
            lines += _wrap(text, min(width, _WIDTH), "  ")
        lines += _wrap(f"verdict: {verdict_phrase(self, a, b)}", min(width, _WIDTH), "  ")
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": {"profile_id": self.a.profile.id, "fingerprint": self.a.profile.fingerprint},
            "b": {"profile_id": self.b.profile.id, "fingerprint": self.b.profile.fingerprint},
            "counts": self.a.counts.sha256,
            "level": LEVEL,
            "log": self.log.to_dict(),
            "quadratic": self.quadratic.to_dict(),
            "better": self.better,
            "reason": self.log.reason,
        }


def score(
    profile: Profile,
    counts: MeasuredCounts,
    *,
    circuits: Iterable[str] | None = None,
    attestation: ClassBAttestation | None = None,
    qualification: Qualification | None = None,
) -> Forecast:
    """Score ``profile`` as a forecast of ``counts``, or of only the named ``circuits``.

    The profile can be of any date or device, or written by hand, if the reference simulator
    can run the circuits with it. The profile's ``unmodeled_error`` factors apply.

    With no ``circuits``, the score leaves out two kinds of circuits and records them in
    ``Forecast.left_out``. Those are the ``probe`` circuits of the deep circuit set (see
    :func:`probe_report`) and circuits wider than the reference simulator holds.
    Named ``circuits`` are scored as named, a probe circuit too.

    Hardware Class C counts keep descriptive scores only and suppress multinomial p-values.
    Simulated counts run normally. A ``qualification`` can only make the qualification that the
    counts give more restrictive, never less.

    Raises CountsError for an unknown circuit name, for a circuit that the profile cannot
    simulate, and when the default selection leaves no circuit. A named circuit on more qubits
    than the reference simulator holds is one that the profile cannot simulate.
    """
    chosen, left_out = _chosen(counts, circuits)
    refuse_wide(chosen, "score can simulate")
    qual = more_restrictive(qualify_run(counts, attestation=attestation), qualification)
    forecasts = [_circuit(c, _probabilities(profile, c), c.vector()) for c in chosen]
    return _total(
        profile,
        counts,
        forecasts,
        left_out,
        qualification=qual,
        training_overlap=training_overlap(profile, counts, circuits=chosen),
    )


def training_overlap(
    profile: Profile,
    counts: MeasuredCounts,
    *,
    circuits: Sequence[MeasuredCircuit] | None = None,
) -> TrainingOverlap | None:
    """How the scored ``circuits`` of ``counts`` relate to the counts that fitted ``profile``.

    ``circuits`` are the circuits that the score uses. None means all circuits of ``counts``.
    A fit that records its programs shares no shot with scored circuits of other programs, so
    the held-out circuits of the fitted counts give the same result as a selection of them.

    "reused" when the scored circuits can share shots with the fitted counts: the same
    ``sha256``, or the same root run without the other part of the same split, and in both
    cases a fitted program or a fitted circuit name among the scored circuits. Complementary
    parts of one split share no shot, when the lineage verifies that the counts come from the
    other split half. "reused" also when the fit records a circuit or a program that counts
    with every fitted circuit do not hold, because such a record cannot show which shots the
    fit used. Counts with every fitted circuit are the fitted counts, the unsplit root,
    and each part of a split of the root, of the fitted counts or of the fitted split. "unknown"
    when the fit records no lineage and the counts ran on the same calibration or device.
    "unknown" also when the counts have another root but the same run time, calibration and
    device as the fit, and a fitted program among the scored programs, such as a copy of the
    fitted counts with one changed option. None when the profile has no fit, or when the fit
    and the scored circuits share no shot.
    """
    fit = None if profile.unmodeled_error is None else profile.unmodeled_error.fit
    if fit is None:
        return None
    chosen = counts.circuits if circuits is None else circuits
    scored = {program_hash(c) for c in chosen}
    shares_program = fit.fit_programs is None or not scored.isdisjoint(fit.fit_programs)
    fitted_names = set(fit.fit_circuits or ())
    reuses_name = any(c.name in fitted_names for c in chosen)
    lineage = counts_lineage(counts)
    has_lineage = has_lineage_record(counts)
    damaged_lineage = has_lineage and lineage is None
    recorded_root = lineage_root(counts) if damaged_lineage else None
    root = (
        lineage["root_counts_sha256"] if lineage is not None else (recorded_root or counts.sha256)
    )
    raw_lineage = counts.execution.options.get("lineage")
    counts_digests = set(lineage_digests(counts))
    raw_split_id = raw_lineage.get("split_id") if isinstance(raw_lineage, Mapping) else None
    fit_digests = {
        d for d in (fit.counts, fit.root_counts, fit.split_counts, fit.split_other_counts) if d
    }
    linked_to_fit = (
        counts.sha256 in fit_digests
        or not counts_digests.isdisjoint(fit_digests)
        or (fit.split_id is not None and raw_split_id == fit.split_id)
    )
    same_counts = fit.counts == counts.sha256
    has_partial_lineage = any(
        v is not None
        for v in (
            fit.split_id,
            fit.split_partition,
            fit.split_counts,
            fit.split_other_counts,
            fit.input_circuits,
            fit.fit_circuits,
            fit.fit_programs,
            fit.fit_shots,
            fit.fit_counts_hashes,
        )
    )
    if not same_counts and fit.root_counts is None:
        if root == fit.counts or linked_to_fit:
            contradicts = _fit_contradicts(fit, counts, lineage)
            return "reused" if shares_program or reuses_name or contradicts else None
        if (shares_program or reuses_name) and (
            _reproduces_fitted_input(fit, counts)
            or any(_matches_fitted_histogram(fit, c) for c in chosen)
        ):
            return "reused"
        same_run = fit.calibration == counts.profile.fingerprint
        same_exact_run = (
            fit.run_at == counts.run_at and same_run and profile.device.name == counts.backend
        )
        if (damaged_lineage and (same_run or profile.device.name == counts.backend)) or (
            has_lineage and has_partial_lineage and same_exact_run
        ):
            return "reused" if shares_program or reuses_name else None
        return "unknown" if same_run or profile.device.name == counts.backend else None
    if not same_counts and fit.root_counts != root:
        same_run = (
            fit.run_at == counts.run_at
            and fit.calibration == counts.profile.fingerprint
            and profile.device.name == counts.backend
        )
        if (shares_program or reuses_name) and (
            _reproduces_fitted_input(fit, counts)
            or (
                same_run
                and fit.counts != fit.root_counts
                and _differs_by_one_hex_digit(fit.root_counts, root)
                and _all_fitted_histograms_match(fit, counts)
            )
        ):
            return "reused"
        if (has_lineage or counts.sha256 in fit_digests) and (shares_program or reuses_name):
            matches_histogram = any(_matches_fitted_histogram(fit, c) for c in chosen)
            if same_run or linked_to_fit or matches_histogram:
                return "reused"
        return (
            "unknown"
            if same_run
            and (shares_program or reuses_name or _fit_contradicts(fit, counts, lineage=None))
            else None
        )
    if _fit_contradicts(fit, counts, lineage):
        return "reused"
    if (
        not same_counts
        and lineage is not None
        and _split_separation_verified(fit, counts, lineage, chosen)
    ):
        return None
    return "reused" if shares_program or reuses_name else None


def _holds_fitted_circuits(
    fit: CountsFit, counts: MeasuredCounts, lineage: dict[str, Any] | None
) -> bool:
    """True when ``counts`` hold every circuit of the counts that the fit used.

    Those are the fitted counts, the unsplit root, and each part of a split of the root or of
    the fitted counts. Both parts of the fitted split hold every circuit of its parent too. A
    selection can leave out the fitted circuits, so it is never one of these counts.
    """
    if fit.counts == counts.sha256:
        return True
    if lineage is None:
        return fit.root_counts == counts.sha256
    if lineage.get("op") != "split":
        return False
    parent = lineage.get("parent_counts_sha256")
    same_split = fit.split_id is not None and lineage.get("split_id") == fit.split_id
    return parent in (fit.counts, fit.root_counts) or same_split


def _complete_programs(
    fit: CountsFit, counts: MeasuredCounts, lineage: dict[str, Any] | None, by_name: dict[str, str]
) -> tuple[dict[str, str] | None, bool]:
    """The complete circuit map of the run when known, and whether ``root_programs`` is invalid."""
    if lineage is not None and "root_programs" in lineage:
        recorded = lineage["root_programs"]
        if not isinstance(recorded, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in recorded.items()
        ):
            return None, True
        if any(recorded.get(name) != prog for name, prog in by_name.items()):
            return None, True
        return dict(recorded), False
    if _holds_fitted_circuits(fit, counts, lineage):
        return by_name, False
    return None, False


def _fit_contradicts(
    fit: CountsFit, counts: MeasuredCounts, lineage: dict[str, Any] | None
) -> bool:
    """True when the fit records a program or circuit that disagrees with ``counts``.

    When ``counts`` hold the complete circuit map (directly or via ``root_programs``), each
    fitted name and each fitted program must appear in that map and agree. In all counts, any
    fitted name present in ``counts`` must match its fitted program.
    """
    by_name = {c.name: program_hash(c) for c in counts.circuits}
    complete, invalid = _complete_programs(fit, counts, lineage, by_name)
    if invalid:
        return True
    if complete is not None:
        if fit.fit_circuits is not None and not set(fit.fit_circuits) <= set(complete):
            return True
        if fit.fit_programs is not None and not set(fit.fit_programs) <= set(complete.values()):
            return True
        if fit.fit_circuits is not None and fit.fit_programs is not None:
            if any(
                complete.get(name) != program
                for name, program in zip(fit.fit_circuits, fit.fit_programs, strict=True)
            ):
                return True
    if fit.fit_programs is None or fit.fit_circuits is None:
        return False
    return any(
        name in by_name and by_name[name] != program
        for name, program in zip(fit.fit_circuits, fit.fit_programs, strict=True)
    )


def _split_separation_verified(
    fit: CountsFit,
    counts: MeasuredCounts,
    lineage: dict[str, Any],
    chosen: Sequence[MeasuredCircuit],
) -> bool:
    """True only when the records show that the scored ``chosen`` circuits of ``counts`` come
    from the other half of the fitted split. A missing or contradicting record gives False, so
    overlapping programs stay "reused".

    The counts must record split parameters that give their ``split_id``, the ``split_id`` of
    the fit, the other partition and another split parent. A split half must differ from the
    fitted half, also with the other partition label. A selection carries the digest of its
    split half and of that half with the other partition label, and neither digest can be a
    digest of the fitted half. Each scored circuit with a fitted name or program must have
    another histogram than the fitted circuit, and the shots that the split gives the other
    half.
    """
    params = split_params(lineage)
    if (
        params is None
        or fit.split_id is None
        or lineage.get("split_id") != fit.split_id
        or {fit.split_partition, lineage["partition"]} != {"first", "second"}
        or fit.split_counts is None
        or fit.split_other_counts is None
        or fit.split_counts == fit.split_other_counts
        or fit.fit_circuits is None
        or fit.fit_programs is None
        or fit.fit_shots is None
        or fit.fit_counts_hashes is None
    ):
        return False
    fitted = (fit.counts, fit.split_counts, fit.split_other_counts)
    if params.parent in fitted or lineage.get("parent_counts_sha256") in fitted:
        return False
    if lineage["op"] == "split":
        if counts.sha256 in fitted or _flipped_partition_sha256(counts) in fitted:
            return False
    else:
        half = lineage.get("split_counts_sha256")
        other = lineage.get("split_other_partition_sha256")
        if not (is_sha256(half) and is_sha256(other) and half != other):
            return False
        if fit.split_counts in (half, other) or fit.split_other_counts in (half, other):
            return False
        if _flipped_partition_sha256(counts) == fit.counts:
            return False
    return all(_complements_the_fit(fit, c, params.fraction) for c in chosen)


def _matches_fitted_histogram(fit: CountsFit, circuit: MeasuredCircuit) -> bool:
    """True when ``circuit`` has the exact histogram hash of a matching fitted circuit."""
    if not (fit.fit_circuits and fit.fit_programs and fit.fit_counts_hashes):
        return False
    program = program_hash(circuit)
    matches = {
        i
        for i, (name, prog) in enumerate(zip(fit.fit_circuits, fit.fit_programs, strict=True))
        if name == circuit.name or prog == program
    }
    return any(
        _counts_digest(fit.fit_circuits[i], fit.fit_programs[i], circuit.shots, circuit.counts)
        == fit.fit_counts_hashes[i]
        for i in matches
    )


def _complements_the_fit(fit: CountsFit, circuit: MeasuredCircuit, fraction: float) -> bool:
    """True when ``circuit`` can hold the other split half of each fitted circuit with its name
    or, without a fitted name, its program.

    Such a fitted circuit must have another histogram, and the two shot counts must be the two
    parts that :meth:`MeasuredCounts.split` gives at ``fraction``. A circuit with no fitted
    name or program gives True.
    """
    names, programs = fit.fit_circuits or (), fit.fit_programs or ()
    program = program_hash(circuit)
    by_name = [i for i, name in enumerate(names) if name == circuit.name]
    by_program = [i for i, prog in enumerate(programs) if prog == program]
    for i in {*by_name, *by_program}:
        copied = _counts_digest(names[i], programs[i], circuit.shots, circuit.counts)
        if copied == fit.fit_counts_hashes[i]:
            return False
    for i in by_name or by_program:
        total = fit.fit_shots[i] + circuit.shots
        first = fit.fit_shots[i] if fit.split_partition == "first" else circuit.shots
        if not (0 < first < total and round(fraction * total) == first):
            return False
    return True


def _reproduces_fitted_input(fit: CountsFit, counts: MeasuredCounts) -> bool:
    """True when selecting ``fit.input_circuits`` (or ``fit.fit_circuits``) from ``counts``
    reproduces ``fit.counts`` exactly."""
    if has_lineage_record(counts) and counts_lineage(counts) is None:
        return False
    known = {c.name for c in counts.circuits}
    for candidate in (fit.input_circuits, fit.fit_circuits):
        if not candidate or not all(name in known for name in candidate):
            continue
        try:
            if counts.select(candidate).sha256 == fit.counts:
                return True
        except CountsError:
            continue
    return False


def _differs_by_one_hex_digit(left: str | None, right: str | None) -> bool:
    """True when two valid ``sha256:`` digests differ in exactly one hexadecimal digit."""
    if not (is_sha256(left) and is_sha256(right)):
        return False
    return sum(a != b for a, b in zip(left[7:], right[7:], strict=True)) == 1


def _all_fitted_histograms_match(fit: CountsFit, counts: MeasuredCounts) -> bool:
    """True when every fitted circuit exists in ``counts`` with the exact fitted histogram hash."""
    if not (fit.fit_circuits and fit.fit_programs and fit.fit_counts_hashes):
        return False
    by_name = {c.name: c for c in counts.circuits}
    for name, prog, digest in zip(
        fit.fit_circuits, fit.fit_programs, fit.fit_counts_hashes, strict=True
    ):
        circuit = by_name.get(name)
        if circuit is None or program_hash(circuit) != prog:
            return False
        if _counts_digest(name, prog, circuit.shots, circuit.counts) != digest:
            return False
    return True


def _fit_has_lineage(profile: Profile | None) -> bool:
    """True when ``profile`` records any optional fit lineage field."""
    fit = (
        None if profile is None or profile.unmodeled_error is None else profile.unmodeled_error.fit
    )
    if fit is None:
        return False
    return any(
        v is not None
        for v in (
            fit.root_counts,
            fit.split_id,
            fit.split_partition,
            fit.split_counts,
            fit.split_other_counts,
            fit.input_circuits,
            fit.fit_circuits,
            fit.fit_programs,
            fit.fit_shots,
            fit.fit_counts_hashes,
        )
    )


def overlap_note(overlap: TrainingOverlap | None, *, has_lineage: bool = False) -> str | None:
    """The note that a summary shows for a ``training_overlap`` value, or None."""
    if overlap == "reused":
        return (
            "the profile was fitted on shots of these counts, so the scores show the training"
            " improvement only, with no test"
        )
    if overlap == "unknown":
        if has_lineage:
            return (
                "the lineage of the fit and these counts does not resolve whether they share"
                " shots. The scores are not an independent validation"
            )
        return (
            "the fit of the profile records no lineage, so an overlap of its fitted shots with"
            " these counts is unknown. The scores are not an independent validation"
        )
    return None


def _total(
    profile: Profile,
    counts: MeasuredCounts,
    forecasts: Sequence[CircuitForecast],
    left_out: Sequence[LeftOut] = (),
    *,
    qualification: Qualification | None = None,
    training_overlap: TrainingOverlap | None = None,
) -> Forecast:
    """The forecast of the circuits in ``forecasts``, with the shot-noise reference of its
    excess. The draws depend only on the counts and on these circuits."""
    qual = qualify_run(counts) if qualification is None else qualification
    shots = sum(c.shots for c in forecasts)
    ruled_out = sum(c.ruled_out for c in forecasts)
    excess = _mean([c.excess for c in forecasts], forecasts, shots)
    if qual.suppress_inference or training_overlap == "reused":
        excess_noise_mean: float | None = None
        excess_noise_95: float | None = None
        p_value: float | None = None
    else:
        rng = np.random.default_rng(int(counts.sha256[7:23], 16))
        noise = np.zeros(DRAWS)
        for c in forecasts:
            drawn = rng.multinomial(c.shots, _normalized(c.probabilities), size=DRAWS)
            noise += c.shots * _excess(drawn, c.probabilities)
        noise /= shots
        excess_noise_mean = float(noise.mean())
        excess_noise_95 = float(np.percentile(noise, 95))
        p_value = 0.0 if ruled_out else float((1 + np.sum(noise >= excess)) / (1 + DRAWS))
    return Forecast(
        profile=profile,
        counts=counts,
        circuits=tuple(forecasts),
        shots=shots,
        log_score=_mean([c.log_score for c in forecasts], forecasts, shots),
        quadratic_score=_mean([c.quadratic_score for c in forecasts], forecasts, shots),
        ruled_out=ruled_out,
        excess=excess,
        excess_noise_mean=excess_noise_mean,
        excess_noise_95=excess_noise_95,
        p_value=p_value,
        left_out=tuple(left_out),
        qualification=qual,
        training_overlap=training_overlap,
    )


def paired(a: Forecast, b: Forecast) -> PairedTest:
    """Compare forecast ``a`` and forecast ``b`` shot by shot on their counts.

    For each rule, the comparison gives the mean score difference per shot. The normal values
    divide the summed difference by its standard error, with a two-sided p-value from the
    standard normal distribution. The variance of the difference in each circuit comes from the
    measured frequencies, plus a part for the outcomes that no shot showed. For the log rule, the
    test first combines the rare outcomes of a circuit into one outcome, and it repeats the test
    without this grouping as a check. An outcome is rare when no shot showed it and each model
    expects it under once.

    The normal values are approximate diagnostics. A two-outcome case with 2,000 shots and equal
    expected log scores gives a false decision at the 5% level in about 13% of runs, so no
    result names a better model (see :class:`RuleTest`). A measured shot with probability 0 rules
    out that model on these data. It does not show that the other model is accurate.

    The normal values need independent shots. A profile fitted on the scored shots gives a
    result of the training improvement only, and hardware Class C counts give descriptive
    differences only.

    Raises CountsError when the forecasts score different counts or different circuits.
    """
    if a.counts.sha256 != b.counts.sha256:
        raise CountsError(
            f"the forecasts score different counts, {_digest(a)} and {_digest(b)}",
            hint="score both profiles on the same counts",
        )
    names_a, names_b = [c.name for c in a.circuits], [c.name for c in b.circuits]
    if names_a != names_b:
        raise CountsError(
            f"the forecasts score different circuits, {joined(names_a)} and {joined(names_b)}",
            hint="give both forecasts the same circuits=",
        )
    if a._suppressed or b._suppressed:
        return _without_inference(a, b, "descriptive", "class_c_hardware")
    if "reused" in (a.training_overlap, b.training_overlap):
        return _without_inference(a, b, "training_reuse", "training_reuse")
    measured = {c.name: c.vector() for c in a.counts.circuits if c.name in names_a}
    pairs = [
        (measured[x.name], x.probabilities, y.probabilities)
        for x, y in zip(a.circuits, b.circuits, strict=True)
    ]
    log = rule_test("log", pairs, _log, group_rare=True)
    quadratic = rule_test("quadratic", pairs, _quadratic, group_rare=False)
    return PairedTest(a=a, b=b, log=log, quadratic=quadratic)


def _without_inference(
    a: Forecast, b: Forecast, outcome: Outcome, reason: TestReason
) -> PairedTest:
    log_diff = None if a.ruled_out or b.ruled_out else _finite(a.log_score - b.log_score)
    log = RuleTest("log", outcome, log_diff, None, None, None, "neither", reason)
    quad_diff = _finite(a.quadratic_score - b.quadratic_score)
    quadratic = RuleTest("quadratic", outcome, quad_diff, None, None, None, "neither", reason)
    return PairedTest(a=a, b=b, log=log, quadratic=quadratic)


def ranking_dict(
    counts: MeasuredCounts,
    *,
    models: Sequence[Mapping[str, Any]] = (),
    paired: Sequence[Mapping[str, Any]] = (),
    qualification: Qualification | None = None,
) -> dict[str, Any]:
    """The keys of ``Ranking.to_dict``. With no model, the output for counts with no circuit
    that the score simulates."""
    qual = qualify_run(counts) if qualification is None else qualification
    return {
        "counts": counts.sha256,
        "source": counts.source,
        "backend": counts.backend,
        "run_at": iso_z(counts.run_at),
        "qubits": list(counts.qubits),
        "evidence_class": qual.evidence_class,
        "qualification": qual.to_dict(),
        "models": list(models),
        "paired": list(paired),
    }


@dataclass(frozen=True)
class Ranking:
    """Named forecasts of the same counts, first by score, and the paired comparison of the
    first one with each other one.

    The order puts models with no ruled-out shot first, by log score. Ruled-out models follow,
    by quadratic score. The order is descriptive: it is not a test.
    """

    models: tuple[tuple[str, Forecast], ...]
    tests: tuple[PairedTest, ...]

    def summary(self, *, counts_file: str | None = None, width: int = _WIDTH) -> str:
        """The text that ``nv score`` prints."""
        prose = min(width, _WIDTH)
        counts = self.models[0][1].counts
        qual = self.models[0][1].qualification
        digest = counts.sha256.removeprefix("sha256:")[:12]
        head = [
            (
                f"{counts.source} counts sha256:{digest}"
                if counts_file is None
                else f"counts {counts_file}, {counts.source}, sha256:{digest}"
            ),
            f"run {counts.run_at:%Y-%m-%d %H:%MZ} on {counts.backend},"
            f" {qubit_loci(_measured(self.models[0][1]))}",
        ]
        if qual is not None and qual.device_type == "qpu":
            head.append(f"evidence {_evidence_text(qual)}")
        lines = [part for text in head for part in _wrap(text, prose, "  ")]
        lines += ["", *self._table(width)]
        lines += _left_out_lines(self.models[0][1].left_out, prose)
        for name, forecast in self.models:
            note = overlap_note(
                forecast.training_overlap, has_lineage=_fit_has_lineage(forecast.profile)
            )
            if note is not None:
                lines += ["", *_wrap(f"note on {name}: {note}", prose, "  ")]
        best = self.models[0][0]
        for (name, _), test in zip(self.models[1:], self.tests, strict=True):
            lines += ["", f"{name} against {best}:"]
            for rule in (test.log, test.quadratic):
                text = f"{rule.rule} score: {rule_phrase(rule, test, best, name)}"
                lines += ["  " + part for part in _wrap(text, prose - 2, "  ")]
            text = f"verdict: {verdict_phrase(test, best, name)}"
            lines += ["  " + part for part in _wrap(text, prose - 2, "  ")]
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        best = self.models[0][0]
        return ranking_dict(
            self.models[0][1].counts,
            models=[{"ref": name, **forecast.to_dict()} for name, forecast in self.models],
            paired=[
                {"best": best, "other": name, **test.to_dict()}
                for (name, _), test in zip(self.models[1:], self.tests, strict=True)
            ],
            qualification=self.models[0][1].qualification,
        )

    def _table(self, width: int) -> list[str]:
        # Class C counts suppress the column. A model fitted on these shots shows "-".
        suppressed = all(f.excess_noise_95 is None for _, f in self.models)
        cells: dict[str, Callable[[str, Forecast], str]] = {
            "model": lambda name, f: name,
            "fingerprint": lambda name, f: f.profile.short_fingerprint,
            "age": lambda name, f: age_text(f),
            "log score": lambda name, f: _number(f.log_score),
            "excess": lambda name, f: _number(f.excess),
            **(
                {}
                if suppressed
                else {
                    "noise 95%": lambda name, f: (
                        "-" if f.excess_noise_95 is None else _number(f.excess_noise_95)
                    )
                }
            ),
            "quadratic": lambda name, f: _number(f.quadratic_score),
        }
        if any(f.ruled_out for _, f in self.models):
            cells["ruled out"] = lambda name, f: str(f.ruled_out)
        dropped: list[str] = []
        while True:
            titles = [title for title in cells if title not in dropped]
            rows = [[cells[t](name, f) for t in titles] for name, f in self.models]
            table = _columns(titles, rows)
            if max(map(len, table)) <= width or len(dropped) == len(_DROPPABLE):
                return table
            dropped.append(_DROPPABLE[len(dropped)])


def rank(models: Sequence[tuple[str, Forecast]]) -> Ranking:
    """Order named forecasts of the same counts by score, and compare the first one with each
    other one with :func:`paired`."""
    if not models:
        raise ValueError("rank needs at least one forecast")

    def key(named: tuple[str, Forecast]) -> tuple[bool, float]:
        f = named[1]
        return bool(f.ruled_out), -(f.quadratic_score if f.ruled_out else f.log_score)

    ordered = tuple(sorted(models, key=key))
    best = ordered[0][1]
    return Ranking(ordered, tuple(paired(best, f) for _, f in ordered[1:]))


@dataclass(frozen=True)
class ProbeQubit:
    """The wrong bits of one qubit in one probe circuit, as fractions of the shots.

    A bit is wrong when it differs from ``ideal_bit``. ``baseline`` is the wrong-bit fraction of
    the qubit in ``readout``. It is None when the counts have no gate-free ``readout`` circuit.
    """

    qubit: int
    ideal_bit: str
    measured: float
    forecast: float
    baseline: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "qubit": self.qubit,
            "ideal_bit": self.ideal_bit,
            "measured": self.measured,
            "forecast": self.forecast,
            "baseline": self.baseline,
        }


@dataclass(frozen=True)
class ProbeCircuit:
    """One probe circuit: the probability of its ideal result, measured and forecast, and the
    wrong bits of each qubit."""

    name: str
    qubits: tuple[int, ...]
    shots: int
    ideal_result: str
    measured: float
    forecast: float
    wrong_bits: tuple[ProbeQubit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "qubits": list(self.qubits),
            "shots": self.shots,
            "ideal_result": self.ideal_result,
            "measured": self.measured,
            "forecast": self.forecast,
            "wrong_bits": [q.to_dict() for q in self.wrong_bits],
        }


@dataclass(frozen=True)
class Growth:
    """How the measured wrong bits above the baseline grow from the ``axis_*`` circuit with the
    fewest gates to the one with the most gates.

    ``ratios`` gives, for each qubit in ``qubits``, (wrong fraction minus baseline) of ``more``
    divided by the same of ``fewer``. A missing baseline counts as 0. A ratio is None when the
    divisor is not above 0. With ``gates`` times more gates and small fractions, systematic error
    gives about ``gates**2``. Unbiased error gives about ``gates``.
    """

    fewer: str
    more: str
    gates: float
    qubits: tuple[int, ...]
    ratios: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fewer": self.fewer,
            "more": self.more,
            "gates": self.gates,
            "ratios": [
                {"qubit": q, "ratio": r} for q, r in zip(self.qubits, self.ratios, strict=True)
            ],
        }


@dataclass(frozen=True)
class ProbeReport:
    """The probe circuits of a counts file, measured and forecast by ``profile``.

    A probe circuit repeats gates so that a small systematic error of a gate adds up. A noise
    model from a calibration holds no such error, so it cannot forecast these circuits, and
    :func:`score` leaves them out. ``left_out`` holds the probe circuits that the report cannot
    show: "too_wide" or "no_ideal_result".
    """

    profile: Profile
    counts: MeasuredCounts = field(repr=False)
    circuits: tuple[ProbeCircuit, ...]
    growth: Growth | None
    left_out: tuple[LeftOut, ...]

    def summary(self, name: str | None = None, *, width: int = _WIDTH) -> str:
        """The report as text. ``name`` names the profile."""
        prose = min(width, _WIDTH)
        if name is None:
            name = ref_on_day(self.profile.id, self.profile.device.calibrated_at)
        lines = _wrap(f"probe circuits, not in the score; forecast by {name}", prose, "  ")
        if self.circuits:
            rows = [
                (
                    c.name,
                    str(c.shots),
                    c.ideal_result,
                    _fraction(c.measured),
                    _fraction(c.forecast),
                )
                for c in self.circuits
            ]
            titles = ("circuit", "shots", "ideal result", "measured", "forecast")
            lines += ["", *_columns(titles, rows)]
            lines += ["", "wrong bits, measured / forecast", *self._wrong_table(width)]
        if self.growth is not None:
            g = self.growth
            text = (
                f"growth: wrong bits above the readout value in {g.more}, divided by the same in"
                f" {g.fewer}. When the fractions are small, a systematic rotation error gives"
                f" about {g.gates**2:g}, and an error with no direction about {g.gates:g}."
            )
            lines += ["", *_wrap(text, prose, "  ")]
        lines += _left_out_lines(self.left_out, prose)
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile.id,
            "fingerprint": self.profile.fingerprint,
            "counts": self.counts.sha256,
            "circuits": [c.to_dict() for c in self.circuits],
            "growth": None if self.growth is None else self.growth.to_dict(),
            "left_out": [item.to_dict() for item in self.left_out],
        }

    def _wrong_table(self, width: int) -> list[str]:
        """One row for each qubit, one column for each probe circuit. When the table is wider
        than ``width``, the circuits go in more than one table."""
        qubits = list(dict.fromkeys(q.qubit for c in self.circuits for q in c.wrong_bits))
        cells = {(c.name, q.qubit): q for c in self.circuits for q in c.wrong_bits}
        baseline = {q.qubit: q.baseline for c in self.circuits for q in c.wrong_bits}
        ratio = (
            {}
            if self.growth is None
            else dict(zip(self.growth.qubits, self.growth.ratios, strict=True))
        )

        def table(names: Sequence[str], last: bool) -> list[str]:
            titles = ["qubit", "readout", *names]
            if last and self.growth is not None:
                titles.append("growth")
            rows = []
            for qubit in qubits:
                row = [str(qubit), _optional(baseline[qubit])]
                for circuit in names:
                    cell = cells.get((circuit, qubit))
                    row.append(
                        "-"
                        if cell is None
                        else f"{_fraction(cell.measured)} / {_fraction(cell.forecast)}"
                    )
                if last and self.growth is not None:
                    found = ratio.get(qubit)
                    row.append("-" if found is None else f"{found:.1f}")
                rows.append(row)
            return _columns(titles, rows)

        names = [c.name for c in self.circuits]
        for size in range(len(names), 0, -1):
            parts = [names[i : i + size] for i in range(0, len(names), size)]
            tables = [table(part, i == len(parts) - 1) for i, part in enumerate(parts)]
            if size == 1 or all(max(map(len, t)) <= width for t in tables):
                return [line for i, t in enumerate(tables) for line in ([""] if i else []) + t]
        return []


def probe_report(profile: Profile, counts: MeasuredCounts) -> ProbeReport | None:
    """The probe circuits of ``counts``, measured and forecast by ``profile``.

    For each probe circuit (see :func:`noisevault.suite.role`), the report gives the measured and
    forecast ideal-result probability. It also gives the wrong-bit fraction of each qubit. The
    circuit ``readout`` of the same counts gives the baseline of each qubit. For ``axis_*``
    circuits, :class:`Growth` compares the deepest and shallowest circuits by the ``_d`` count.

    Returns None when the counts hold no probe circuit that the reference simulator can run.
    Raises CountsError for a probe circuit that the profile cannot simulate.
    """
    probes = [c for c in counts.circuits if role(c.name) == "probe"]
    runnable = [c for c in probes if len(c.qubits) <= MAX_QUBITS]
    if not runnable:
        return None
    left_out = [LeftOut(c.name, "too_wide") for c in probes if len(c.qubits) > MAX_QUBITS]
    baselines = _baselines(counts)
    circuits = []
    for c in runnable:
        try:
            ideal = ideal_result(c)
        except NoiseVaultError:
            left_out.append(LeftOut(c.name, "no_ideal_result"))
            continue
        circuits.append(_probe(c, ideal, _probabilities(profile, c), baselines))
    return ProbeReport(
        profile=profile,
        counts=counts,
        circuits=tuple(circuits),
        growth=_growth(circuits),
        left_out=tuple(left_out),
    )


def _probe(
    c: MeasuredCircuit, ideal: str, probs: np.ndarray, baselines: Mapping[int, float]
) -> ProbeCircuit:
    n = c.width
    if c.measured is not None:
        ideal = "".join(ideal[i] for i in c.measured)
    # Axis i of the reshaped array is bit i of a key, the first character of an outcome.
    grid = probs.reshape((2,) * n)
    wrong = []
    for i, qubit in enumerate(c.measured_qubits):
        others = tuple(j for j in range(n) if j != i)
        marginal = grid.sum(axis=others) if others else grid
        bad = "1" if ideal[i] == "0" else "0"
        measured = sum(k for key, k in c.counts.items() if key[i] == bad) / c.shots
        wrong.append(
            ProbeQubit(
                qubit=qubit,
                ideal_bit=ideal[i],
                measured=measured,
                forecast=float(marginal[int(bad)]),
                baseline=baselines.get(qubit),
            )
        )
    return ProbeCircuit(
        name=c.name,
        qubits=tuple(c.qubits),
        shots=c.shots,
        ideal_result=ideal,
        measured=c.counts.get(ideal, 0) / c.shots,
        forecast=float(probs[int(ideal, 2)]),
        wrong_bits=tuple(wrong),
    )


def _baselines(counts: MeasuredCounts) -> dict[int, float]:
    """The fraction of 1 bits of each qubit in the circuit ``readout``, when it has no gate."""
    found = next((c for c in counts.circuits if c.name == "readout"), None)
    if found is None or any(op.name != "delay" for op in found.ops):
        return {}
    return {
        qubit: sum(k for key, k in found.counts.items() if key[i] == "1") / found.shots
        for i, qubit in enumerate(found.measured_qubits)
    }


def _growth(circuits: Sequence[ProbeCircuit]) -> Growth | None:
    gates = {}
    for c in circuits:
        found = re.fullmatch(r"axis_d(\d+)", c.name)
        if found and int(found[1]) > 0:
            gates[c.name] = int(found[1])
    if len(set(gates.values())) < 2:
        return None
    fewer = min(gates, key=gates.__getitem__)
    more = max(gates, key=gates.__getitem__)
    by_name = {c.name: {q.qubit: q for q in c.wrong_bits} for c in circuits}
    qubits = tuple(q for q in by_name[more] if q in by_name[fewer])
    ratios = []
    for qubit in qubits:
        top, bottom = by_name[more][qubit], by_name[fewer][qubit]
        divisor = bottom.measured - (bottom.baseline or 0.0)
        above = top.measured - (top.baseline or 0.0)
        ratios.append(above / divisor if divisor > 0 else None)
    return Growth(fewer, more, gates[more] / gates[fewer], qubits, tuple(ratios))


def age_text(forecast: Forecast) -> str:
    """The calibration age as ``nv score`` shows it, such as "26 h" or "-3 h" for a calibration
    after the run. A profile of another device gives "other device"."""
    if not forecast.same_device:
        return "other device"
    age = forecast.calibration_age
    if age is None:
        return "unknown"
    return f"-{_duration(-age)}" if age < timedelta(0) else _duration(age)


def rule_phrase(test: RuleTest, pair: PairedTest, a: str, b: str) -> str:
    """One rule's result in words, with model a named ``a`` and model b named ``b``."""
    if test.outcome == "ruled_out":
        out, kept, shots = (
            (a, b, pair.a.ruled_out) if test.reason == "a_ruled_out" else (b, a, pair.b.ruled_out)
        )
        return (
            f"{out} is ruled out: it gives probability 0 to {plural(shots, 'measured shot')}."
            f" This does not show that {kept} is accurate"
        )
    if test.outcome == "both_ruled_out":
        return (
            f"both models are ruled out ({a} by {plural(pair.a.ruled_out, 'shot')}, {b} by"
            f" {plural(pair.b.ruled_out, 'shot')}), so the difference is not defined"
        )
    if test.outcome == "unbounded":
        return support_conflict_phrase(test)
    if test.outcome in ("descriptive", "training_reuse"):
        why = (
            "hardware class C, p-value suppressed"
            if test.outcome == "descriptive"
            else "training improvement only, the profile was fitted on these shots"
        )
        if test.difference is None:
            return f"descriptive only ({why})"
        return f"mean difference {_number(test.difference)} per shot ({why})"
    if test.outcome == "identical":
        return "no difference (the models give the same scores)"
    assert test.difference is not None
    if test.difference == 0:
        lead = "equal scores"
    else:
        lead = f"{a if test.difference > 0 else b} scores higher"
    stats = []
    if test.z is not None:
        stats.append(f"z = {test.z:.2f}")
    if test.p_value is not None:
        stats.append(f"p = {test.p_value:.2g}")
    if test.standard_error is not None:
        stats.append(f"standard error {_number(test.standard_error)}")
    diagnostic = f". Approximate normal diagnostic ({', '.join(stats)})" if stats else ""
    why = _NO_WINNER.get(test.reason or "", "no winner")
    return f"mean difference {_number(test.difference)} per shot, {lead}; {why}{diagnostic}"


def support_conflict_phrase(test: RuleTest) -> str:
    """The words for a support conflict: the mean difference of the observed shots, and why no
    normal diagnostic ran."""
    why = (
        "no normal diagnostic (one model gives probability 0 to an unobserved outcome that the"
        " other model expects, a support conflict)"
    )
    if test.difference is None:
        return why
    return f"mean difference {_number(test.difference)} per shot; {why}"


_NO_WINNER = {
    "insufficient_evidence": "no winner, the evidence is insufficient",
    "pooling_sensitive": "no winner, the result changes without the grouping of rare outcomes",
    "numerical_failure": "no winner, no valid standard error",
    "diagnostic_only": "no winner, the normal approximation alone cannot decide",
}


def verdict_phrase(pair: PairedTest, a: str, b: str) -> str:
    """The verdict of a paired comparison in words. No comparison names a better model."""
    reason = pair.log.reason
    if reason == "class_c_hardware":
        return "none, descriptive only (hardware class C)"
    if reason == "training_reuse":
        return "none, training improvement only (a profile was fitted on these shots)"
    if reason in ("a_ruled_out", "b_ruled_out"):
        return f"none, {a if reason == 'a_ruled_out' else b} is ruled out"
    if reason == "both_ruled_out":
        return "none, both models are ruled out"
    return "none, the comparison is descriptive"


def _chosen(
    counts: MeasuredCounts, names: Iterable[str] | None
) -> tuple[list[MeasuredCircuit], list[LeftOut]]:
    """The circuits to score, and the circuits that the default selection leaves out."""
    if names is None:
        chosen, left_out = [], []
        for c in counts.circuits:
            reason = _left_out_reason(c)
            if reason is None:
                chosen.append(c)
            else:
                left_out.append(LeftOut(c.name, reason))
        if not chosen:
            if all(item.reason == "too_wide" for item in left_out):
                refuse_wide(counts.circuits, "score can simulate")
            raise CountsError(
                "the counts hold only probe circuits and circuits on more than"
                f" {MAX_QUBITS} qubits, which a score leaves out",
                hint="name the circuits to score with circuits=",
            )
        return chosen, left_out
    return _named(counts, names), []


def _left_out_reason(c: MeasuredCircuit) -> Reason | None:
    if role(c.name) == "probe":
        return "probe"
    if len(c.qubits) > MAX_QUBITS:
        return "too_wide"
    return None


def _left_out_lines(left_out: Sequence[LeftOut], width: int) -> list[str]:
    """One line for each reason, after a blank line, or no line. The names are not in
    parentheses, so that a long list can break between them."""
    kinds = {
        "probe": "",
        "too_wide": f" on more than {MAX_QUBITS} qubits",
        "no_ideal_result": " with no certain result",
    }
    lines = []
    for reason, kind in kinds.items():
        names = [item.name for item in left_out if item.reason == reason]
        if names:
            shown = ", ".join(names[:_SHOWN_NAMES])
            if len(names) > _SHOWN_NAMES:
                shown += f" and {len(names) - _SHOWN_NAMES} more"
            noun = plural(len(names), "probe circuit" if reason == "probe" else "circuit")
            text = f"{noun}{kind} left out: {shown}"
            lines += _wrap(text, width, "  ")
    return ["", *lines] if lines else []


def _named(counts: MeasuredCounts, names: Iterable[str]) -> list[MeasuredCircuit]:
    wanted = list(dict.fromkeys(names))
    known = [c.name for c in counts.circuits]
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise CountsError(
            f"the counts have no circuit {unknown[0]!r}",
            hint=f"{did_you_mean(unknown[0], known)}give circuit names from {joined(known)}",
        )
    if not wanted:
        raise CountsError("circuits= names no circuit", hint="give at least one circuit name")
    return [c for c in counts.circuits if c.name in wanted]


def _probabilities(profile: Profile, c: MeasuredCircuit) -> np.ndarray:
    try:
        probs = outcome_probabilities(profile, c)
    except NoiseVaultError as exc:
        raise CountsError(
            f"circuit {c.name}: {exc.message}",
            hint="score only circuits that the profile calibrates on their qubits",
        ) from exc
    probs = np.where(probs > 0, probs, 0.0)
    probs.setflags(write=False)
    return probs


def _circuit(c: MeasuredCircuit, probs: np.ndarray, measured: np.ndarray) -> CircuitForecast:
    seen = measured > 0
    ruled_out = int(measured[seen & (probs == 0)].sum())
    n, p = measured[seen], probs[seen]
    if ruled_out:
        log_score, excess = -math.inf, math.inf
    else:
        log_score = float(n @ np.log(p)) / c.shots
        # A ratio n / (shots * p) overflows for a very small p. The logs do not.
        excess = float(n @ (np.log(n) - math.log(c.shots) - np.log(p))) / c.shots
    quadratic = float(2 * (measured @ probs) / c.shots - probs @ probs)
    return CircuitForecast(
        name=c.name,
        qubits=tuple(c.qubits),
        shots=c.shots,
        log_score=log_score,
        quadratic_score=quadratic,
        ruled_out=ruled_out,
        excess=excess,
        probabilities=probs,
    )


def _excess(drawn: np.ndarray, probs: np.ndarray) -> np.ndarray:
    shots = drawn.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(drawn) - np.log(shots) - np.log(probs)
        terms = np.where(drawn > 0, drawn * logs, 0.0)
    return terms.sum(axis=1) / shots[:, 0]


def _normalized(probs: np.ndarray) -> np.ndarray:
    return probs / probs.sum()


def _mean(values: Sequence[float], forecasts: Sequence[CircuitForecast], shots: int) -> float:
    if any(math.isinf(v) for v in values):
        return next(v for v in values if math.isinf(v))
    return sum(v * c.shots for v, c in zip(values, forecasts, strict=True)) / shots


def _log(probs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(probs)


def _quadratic(probs: np.ndarray) -> np.ndarray:
    return 2 * probs - probs @ probs


def rule_test(
    rule: Rule,
    circuits: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    rule_score: Callable[[np.ndarray], np.ndarray],
    *,
    group_rare: bool,
) -> RuleTest:
    """The paired comparison of one rule. Each circuit gives its counts and the outcome
    probabilities of model a and of model b.

    ``rule_score`` gives the score of each outcome from the probabilities, such as ``np.log``
    for the log rule. :func:`paired` calls this function, and a study can call it on
    probabilities that no profile gives. The result never names a better model (see
    :class:`RuleTest`).

    The function first checks the original outcomes of each circuit. A measured outcome with a
    score that is not finite, such as log 0, rules out that model. An outcome that no shot
    showed, with a finite score under one model only, is a support conflict: the log difference
    has no limit, so no normal value is given. The difference is then the mean over the
    observed shots, which all have finite scores. With ``group_rare``, the normal values then take
    the rare outcomes of a circuit together as one outcome, as :func:`paired` does for the log
    rule. The same values without the grouping check that the grouping does not change the
    result.

    The variance of the score difference in a circuit has two parts. The first part comes from
    the measured frequencies. The second part covers outcomes that no shot showed. It multiplies
    their upper probability bound by their largest squared score-difference deviation.
    """
    ruled_a = ruled_b = 0
    conflict = False
    for measured, probs_a, probs_b in circuits:
        with np.errstate(divide="ignore", invalid="ignore"):
            bad_a = ~np.isfinite(rule_score(probs_a))
            bad_b = ~np.isfinite(rule_score(probs_b))
        seen = measured > 0
        ruled_a += int(measured[seen & bad_a].sum())
        ruled_b += int(measured[seen & bad_b].sum())
        conflict = conflict or bool(np.any(~seen & (bad_a != bad_b)))
    if ruled_a and ruled_b:
        return RuleTest(rule, "both_ruled_out", None, None, None, None, "neither", "both_ruled_out")
    if ruled_a or ruled_b:
        reason: TestReason = "a_ruled_out" if ruled_a else "b_ruled_out"
        return RuleTest(rule, "ruled_out", None, None, None, None, "neither", reason)
    if conflict:
        # The conflict is on an outcome that no shot showed, so each observed shot has a finite
        # score difference. The mean stays, and the normal diagnostic is withheld.
        total, observed = 0.0, 0
        for measured, probs_a, probs_b in circuits:
            seen = measured > 0
            n = measured[seen]
            total += float(n @ (rule_score(probs_a[seen]) - rule_score(probs_b[seen])))
            observed += int(n.sum())
        difference = total / observed if observed else None
        return RuleTest(
            rule, "unbounded", difference, None, None, None, "neither", "support_conflict"
        )
    pooled = _normal(circuits, rule_score, group_rare=group_rare)
    if pooled.identical:
        return RuleTest(rule, "identical", 0.0, 0.0, None, None, "neither", "identical_forecasts")
    difference = pooled.total / pooled.shots
    if pooled.z is None or pooled.p_value is None:
        reason = "insufficient_evidence" if pooled.no_difference else "numerical_failure"
        return RuleTest(rule, "tested", difference, None, None, None, "neither", reason)
    if pooled.p_value >= LEVEL:
        reason = "insufficient_evidence"
    elif group_rare and not _same_side(pooled, _normal(circuits, rule_score, group_rare=False)):
        reason = "pooling_sensitive"
    else:
        reason = "diagnostic_only"
    error = pooled.error / pooled.shots
    return RuleTest(rule, "tested", difference, error, pooled.z, pooled.p_value, "neither", reason)


class _Normal(NamedTuple):
    total: float
    error: float
    shots: int
    identical: bool
    z: float | None
    p_value: float | None
    no_difference: bool = False


def _normal(
    circuits: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    rule_score: Callable[[np.ndarray], np.ndarray],
    *,
    group_rare: bool,
) -> _Normal:
    """The summed score difference, its standard error and the normal z and p-value. The
    circuits have no ruled-out shot and no support conflict. ``z`` is None when the standard
    error is not finite or is negligible."""
    total, variance, scale, shots = 0.0, 0.0, 0.0, 0
    raw_identical = True
    for measured, probs_a, probs_b in circuits:
        if raw_identical:
            raw_identical = _scores_identical(measured, probs_a, probs_b, rule_score)
        n = int(measured.sum())
        if group_rare:
            measured, probs_a, probs_b = _grouped(measured, probs_a, probs_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            difference = rule_score(probs_a) - rule_score(probs_b)
        seen = measured > 0
        unseen = ~seen & ((probs_a > 0) | (probs_b > 0))
        d = difference[seen]
        frequency = measured[seen] / n
        mean = float(frequency @ d)
        spread = float(frequency @ (d - mean) ** 2)
        if unseen.any():
            spread += _unseen_mass(measured, n) * float(((difference[unseen] - mean) ** 2).max())
        total += float(measured[seen] @ d)
        variance += n * spread
        scale += n * float(np.abs(difference[seen | unseen]).max())
        shots += n
    error = math.sqrt(variance) if variance >= 0 else math.nan
    if not (math.isfinite(total) and math.isfinite(error)):
        return _Normal(total, error, shots, False, None, None)
    if error <= 1e-12 * scale:
        flat = abs(total) <= 1e-12 * scale
        return _Normal(total, error, shots, raw_identical and flat, None, None, flat)
    z = total / error
    return _Normal(total, error, shots, False, z, math.erfc(abs(z) / math.sqrt(2)))


def _same_side(pooled: _Normal, unpooled: _Normal) -> bool:
    """True when both tests reach ``LEVEL`` with the same sign of z."""
    if unpooled.z is None or unpooled.p_value is None or pooled.z is None:
        return False
    return unpooled.p_value < LEVEL and (unpooled.z > 0) == (pooled.z > 0)


def _scores_identical(
    measured: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    rule_score: Callable[[np.ndarray], np.ndarray],
) -> bool:
    active = (measured > 0) | (probs_a > 0) | (probs_b > 0)
    if not active.any():
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        sa = rule_score(probs_a)[active]
        sb = rule_score(probs_b)[active]
        diff = sa - sb
    if not np.all(np.isfinite(diff)):
        return False
    ref = max(1.0, float(np.max(np.abs(sa))), float(np.max(np.abs(sb))))
    return bool(float(np.max(np.abs(diff))) <= 1e-12 * ref)


def _evidence_text(qualification: Qualification) -> str:
    if qualification.device_type == "simulator":
        return "simulated"
    if qualification.evidence_class == "A":
        return "class A (per-shot)"
    if qualification.evidence_class == "B":
        return "class B (recovered from provider frequencies)"
    return "class C, descriptive only (p-values suppressed)"


def _grouped(
    measured: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outcomes of one circuit with the rare outcomes as one last outcome.

    An outcome is rare when no shot showed it and each model expects it less than one time in
    the shots of the circuit. Counts of this size cannot test the probability of one such
    outcome, so the test takes them together.
    """
    n = int(measured.sum())
    rare = (measured == 0) & (n * np.maximum(probs_a, probs_b) < 1)
    if rare.sum() < 2:
        return measured, probs_a, probs_b
    keep = ~rare
    return (
        np.append(measured[keep], 0),
        np.append(probs_a[keep], probs_a[rare].sum()),
        np.append(probs_b[keep], probs_b[rare].sum()),
    )


def _unseen_mass(measured: np.ndarray, shots: int) -> float:
    """An upper estimate of the probability of all outcomes that no shot showed.

    The Good-Turing estimate is the number of outcomes with exactly one shot, divided by the
    shots. With no such outcome, an event that 3 / shots can hide stays possible at the 5%
    level (the rule of three). The estimate adds both.
    """
    return min(1.0, (int((measured == 1).sum()) + UNSEEN_SHOTS) / shots)


def _names(a: Profile, b: Profile) -> tuple[str, str]:
    first = ref_on_day(a.id, a.device.calibrated_at)
    second = ref_on_day(b.id, b.device.calibrated_at)
    if first == second:
        return f"{first} {a.short_fingerprint}", f"{second} {b.short_fingerprint}"
    return first, second


def _measured(forecast: Forecast) -> tuple[int, ...]:
    """The qubits of the scored circuits, in first-seen order. A circuit that the score leaves
    out can measure many more qubits, and they would make the line very long."""
    return tuple(dict.fromkeys(q for c in forecast.circuits for q in c.qubits))


def _digest(forecast: Forecast) -> str:
    return "sha256:" + forecast.counts.sha256.removeprefix("sha256:")[:12]


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _number(value: float) -> str:
    if math.isinf(value):
        return "-inf" if value < 0 else "inf"
    return f"{value:.{_DIGITS}f}"


def _columns(titles: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(t), *(len(r[i]) for r in rows)) for i, t in enumerate(titles)]
    lines = []
    for cells in (titles, *rows):
        first = cells[0].ljust(widths[0])
        rest = "".join(f"  {cell:>{w}}" for cell, w in zip(cells[1:], widths[1:], strict=True))
        lines.append(first + rest)
    return lines


def _fraction(value: float) -> str:
    return f"{value:.3f}"


def _optional(value: float | None) -> str:
    return "-" if value is None else _fraction(value)
