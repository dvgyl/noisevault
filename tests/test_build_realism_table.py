"""scripts/build_realism_table.py: one row per counts file, as JSON and Markdown."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import noisevault as nv
from noisevault.counts import MeasuredCounts, load_counts, plan, program_hash, simulate
from noisevault.errors import NoiseVaultError
from noisevault.profile import ErrorFactor
from noisevault.suite import suite

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_realism_table.py"
GARNET = ROOT / "tests" / "fixtures" / "braket" / "iqm_garnet_run.json"
H2 = "quantinuum_h2-1@2025-04-30"
RUN_AT = datetime(2025, 5, 1, 12, 0, tzinfo=UTC)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_realism_table", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _simulated(folder: Path, profile: nv.Profile, name: str, gate: float, readout: float) -> Path:
    truth = profile.model_copy(
        update={"unmodeled_error": {"gates": {"factor": gate}, "readout": {"factor": readout}}}
    )
    when = profile.device.calibrated_at
    run_at = RUN_AT if when is None or when < RUN_AT else when
    path = folder / f"{name}.counts.json"
    simulate(truth, plan(profile), shots=2000, seed=7, run_at=run_at).save(path)
    return path


@pytest.fixture(scope="module")
def h2_table(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("h2")
    _simulated(folder, nv.load(H2), "h2", 1.5, 1.2)
    return folder, script.build(folder)


def test_a_row_holds_the_fit_that_nv_compare_gives(h2_table: tuple[Path, dict[str, Any]]) -> None:
    folder, table = h2_table
    (row,) = table["rows"]
    counts = load_counts(folder / "h2.counts.json")
    result = nv.load(H2).compare(counts)
    gates, readout = result.gates, result.readout
    assert isinstance(gates, ErrorFactor) and isinstance(readout, ErrorFactor)
    assert row["device"] == "quantinuum_h2-1"
    assert (row["vendor"], row["technology"]) == ("quantinuum", "trapped_ion")
    assert (row["date"], row["run_at"]) == ("2025-05-01", "2025-05-01T12:00:00Z")
    assert row["source"] == "simulated"
    assert row["simulated_with"] == {"gates": 1.5, "readout": 1.2}
    assert row["gates"]["factor"] == pytest.approx(gates.factor, rel=1e-5)
    assert row["gates"]["low"] == pytest.approx(gates.low, rel=1e-5)
    assert row["gates"]["high"] == pytest.approx(gates.high, rel=1e-5)
    assert row["readout"]["factor"] == pytest.approx(readout.factor, rel=1e-5)
    assert row["p_value"] == pytest.approx(result.p_value, rel=1e-5)
    assert row["calibration"]["fingerprint"] == counts.profile.fingerprint
    assert row["counts"] == counts.sha256
    assert "h2.counts" not in json.dumps(table)
    assert row["shots"] == 2000 * len(counts.circuits)
    assert "job_ids" not in json.dumps(table)


def _main_table_rows(page: str) -> list[str]:
    lines = page.splitlines()
    out: list[str] = []
    in_main = False
    for line in lines:
        if line.startswith("| Device | Vendor |"):
            in_main = True
            continue
        if in_main and line.startswith("| `"):
            out.append(line)
        elif in_main and not line.startswith("|"):
            in_main = False
    return out


def test_the_markdown_labels_every_simulated_row(h2_table: tuple[Path, dict[str, Any]]) -> None:
    _, table = h2_table
    page = script.markdown(table, "Realism table")
    rows = _main_table_rows(page)
    assert len(rows) == 1
    assert rows[0].endswith("| simulated, x1.5 gates, x1.2 readout |")
    assert rows[0].startswith(
        "| `quantinuum_h2-1` | quantinuum | trapped ion | 2025-05-01"
        " | simulated | no held-out split | x"
    )
    assert "Every row is simulated." in page


def test_the_profile_beside_the_counts_binds_a_calibration_outside_the_catalog(
    tmp_path: Path,
) -> None:
    profile = nv.from_braket(json.loads(GARNET.read_text()), device="iqm_garnet")
    path = _simulated(tmp_path, profile, "garnet", 1.0, 1.0)
    with pytest.raises(NoiseVaultError) as caught:
        script.build(tmp_path)
    assert caught.value.message == (
        f"{path}: no profile iqm_garnet nv:{profile.calibration_fingerprint[:12]}"
    )
    assert caught.value.hint == (
        "put the profile file beside the counts as garnet.profile.json, or pull the calibration"
    )
    profile.save(tmp_path / "garnet.profile.json")
    (row,) = script.build(tmp_path)["rows"]
    assert (row["device"], row["vendor"], row["technology"]) == (
        "iqm_garnet",
        "iqm",
        "superconducting",
    )


def test_a_catalog_profile_with_factors_binds_by_its_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calibration = nv.load(H2)
    fitted = calibration.model_copy(update={"unmodeled_error": {"gates": {"factor": 1.4}}})
    path = _simulated(tmp_path, calibration, "h2", 1.0, 1.0)

    class Info:
        id = calibration.id
        fingerprint = fitted.fingerprint

        def load(self) -> nv.Profile:
            return fitted

    monkeypatch.setattr(script.nv, "profiles", lambda: [Info()])
    found = script.profile_for(path, load_counts(path))
    assert found == calibration


def test_simulated_counts_without_their_factors_say_the_factors_are_unknown(tmp_path: Path) -> None:
    path = _simulated(tmp_path, nv.load(H2), "h2", 1.0, 1.0)
    counts = load_counts(path)
    options = {k: v for k, v in counts.execution.options.items() if k != "unmodeled_error"}
    execution = counts.execution.model_dump(mode="json") | {"options": options}
    bare = counts.model_copy(update={"execution": execution})
    result = nv.load(H2).compare(bare)
    found = script.row(bare, result)
    assert found["simulated_with"] is None
    page = script.markdown({"rows": [found]}, "Realism table")
    assert "| simulated, factors unknown |" in page
    with_none = script.row(counts, nv.load(H2).compare(counts))
    assert with_none["simulated_with"] == {"gates": 1.0, "readout": 1.0}


def _factor(factor: float, low: float | None, high: float | None, bound: str | None) -> Any:
    return {"factor": factor, "low": low, "high": high, "bound": bound}


def _row(**changes: Any) -> dict[str, Any]:
    base = {
        "device": "iqm_garnet",
        "vendor": "iqm",
        "technology": "superconducting",
        "date": "2026-11-01",
        "run_at": "2026-11-01T10:00:00Z",
        "source": "hardware",
        "simulated_with": None,
        "scheduled_role": "scheduled",
        "replaces_date": None,
        "gates": _factor(1.84, 1.54, 2.12, None),
        "readout": _factor(0.9, 0.85, 0.95, None),
        "tvd_profile": 0.0412,
        "tvd_fitted": 0.0123,
        "held_out": {
            "circuits": 2,
            "mean_tvd_profile": 0.052,
            "mean_tvd_fitted": 0.019,
            "mean_brier_profile": 0.01,
            "mean_brier_fitted": 0.004,
            "mean_log_loss_profile": 0.5,
            "mean_log_loss_fitted": 0.3,
            "baseline": "unchanged_calibration",
            "circuits_scored": 2,
            "log_gain": 0.0154613,
            "quadratic_gain": 0.0021,
            "worst_ideal_error": 0.0180567,
            "worst_ideal_circuit": "deep_d24_s2",
        },
        "p_value": 0.4,
        "counts": "sha256:00",
        "run_counts": "sha256:00",
        "count_origin": "per_shot",
        "evidence_class": "A",
        "device_type": "qpu",
        "calibration_binding": "bound",
        "completion": "complete",
        "split_valid": True,
        "interval_eligible": True,
        "ineligible_reasons": [],
        "publication_permitted": True,
    }
    return base | changes


@pytest.mark.parametrize(
    ("changes", "cells"),
    [
        (
            {},
            [
                "class A (per-shot)",
                "train / held-out",
                "x1.84 (1.54 to 2.12)",
                "x0.9 (0.85 to 0.95)",
                "0.0412 -> 0.0123",
                "log gain +0.0155 nats/shot over unchanged calibration,"
                " worst ideal-result error 0.0181 on `deep_d24_s2`, TVD 0.0520 -> 0.0190",
                "within shot noise (p = 0.4)",
                "qualified",
            ],
        ),
        (
            {
                "held_out": {
                    "circuits": 2,
                    "mean_tvd_profile": 0.052,
                    "mean_tvd_fitted": 0.019,
                }
            },
            [
                "log gain unavailable (not recorded) over an unrecorded baseline,"
                " worst ideal-result error unavailable (not recorded), TVD 0.0520 -> 0.0190",
            ],
        ),
        (
            {
                "held_out": {
                    "circuits": 2,
                    "mean_tvd_profile": 0.052,
                    "mean_tvd_fitted": 0.019,
                    "baseline": "supplied_without_factors",
                    "log_gain": None,
                    "worst_ideal_error": None,
                    "worst_ideal_circuit": None,
                }
            },
            [
                "log gain unavailable (a forecast gave a measured result probability 0)"
                " over supplied profile without factors, worst ideal-result error unavailable"
                " (no circuit with one ideal result), TVD 0.0520 -> 0.0190",
            ],
        ),
        ({"held_out": None, "fit_on": "train"}, ["unavailable (not recorded)"]),
        ({"held_out": None, "fit_on": "all"}, ["unavailable (no held-out split)"]),
        (
            {"gates": _factor(0.06, None, 0.4, "lower"), "p_value": 0.003},
            [
                "x0.06 (at most 0.4)",
                "two factors do not explain every circuit (p = 0.003)",
            ],
        ),
        (
            {"readout": _factor(19.0, 3.1, None, "upper"), "p_value": None},
            ["x19 (at least 3.1)", "no test"],
        ),
        ({"gates": {"not_identified": "the counts do not move it"}}, ["not identified"]),
        ({"vendor": None}, ["unknown"]),
    ],
)
def test_each_cell_says_what_the_fit_found(changes: dict[str, Any], cells: list[str]) -> None:
    page = script.markdown({"rows": [_row(**changes)]}, "Realism table")
    (line,) = _main_table_rows(page)
    found = [cell.strip() for cell in line.strip("|").split("|")]
    assert all(cell in found for cell in cells), found
    assert "Every row is simulated." not in page
    assert "poor" not in page.lower()


def test_a_table_of_hardware_and_simulated_rows_labels_each_row(tmp_path: Path) -> None:
    rows = [
        _row(),
        _row(
            source="simulated",
            device_type="simulator",
            simulated_with={"gates": 2.0, "readout": 1.0},
            run_counts="sha256:01",
            counts="sha256:01",
        ),
    ]
    page = script.markdown({"rows": rows}, "Realism table")
    lines = _main_table_rows(page)
    assert lines[0].endswith("| qualified |")
    assert lines[1].endswith("| simulated, x2 gates, x1 readout |")


def test_appledouble_files_and_other_files_are_not_counts(tmp_path: Path) -> None:
    for name in ("a.counts.json", "b.counts.json.gz", "._a.counts.json", "a.profile.json"):
        (tmp_path / name).write_text("{}")
    assert [p.name for p in script.counts_files(tmp_path)] == ["a.counts.json", "b.counts.json.gz"]
    with pytest.raises(NoiseVaultError, match="no counts files in"):
        script.build(tmp_path / "missing")


def test_the_committed_demo_holds_every_demo_run_and_labels_each_row_simulated() -> None:
    table = json.loads((ROOT / "docs" / "realism" / "demo.json").read_text(encoding="utf-8"))
    used = sorted(
        (nv.load(ref).id, f"{run_at:%Y-%m-%d}", gate, readout)
        for ref, run_at, gate, readout, _ in script.DEMO_RUNS
    )
    rows = table["rows"]
    assert (
        sorted(
            (r["device"], r["date"], r["simulated_with"]["gates"], r["simulated_with"]["readout"])
            for r in rows
        )
        == used
    )
    assert all(r["source"] == "simulated" for r in rows)
    assert table["realism_table"] == script.TABLE_FORMAT
    page = (ROOT / "docs" / "realism" / "demo.md").read_text(encoding="utf-8")
    assert page == script.markdown(table, "Realism table demo")
    lines = [x for x in page.splitlines() if x.startswith("| `")]
    assert len(lines) == len(rows)
    assert all("| simulated, x" in line for line in lines)


def test_the_demo_simulates_each_run_from_its_catalog_profile(tmp_path: Path) -> None:
    script.demo(tmp_path)
    paths = script.counts_files(tmp_path)
    assert len(paths) == len(script.DEMO_RUNS)
    for path, (ref, run_at, _, _, seed) in zip(paths, script.DEMO_RUNS, strict=True):
        counts = load_counts(path)
        assert counts.source == "simulated"
        assert counts.run_at == run_at
        assert counts.execution.options["seed"] == seed
        assert counts.profile.fingerprint == nv.load(ref).calibration_fingerprint


def test_check_names_each_file_that_is_out_of_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table = {"realism_table": "1", "note": "", "rows": [_row()]}
    monkeypatch.setattr(script, "demo", lambda folder: None)
    monkeypatch.setattr(script, "build", lambda folder: table)
    output = tmp_path / "demo"
    assert script.main(["--demo", "-o", str(output), "--check"]) == 1
    err = capsys.readouterr().err
    assert f"out of date: {output}.json" in err and f"out of date: {output}.md" in err
    assert script.main(["--demo", "-o", str(output)]) == 0
    assert script.main(["--demo", "-o", str(output), "--check"]) == 0
    assert json.loads(output.with_suffix(".json").read_text()) == table


@pytest.mark.parametrize(
    "args", [[], ["folder", "--demo"], ["folder", "--check"]], ids=["none", "both", "check"]
)
def test_the_command_needs_a_folder_or_the_demo(args: list[str]) -> None:
    assert script.main(args) == 2


def test_suite_counts_report_train_fit_and_held_out_score(tmp_path: Path) -> None:
    profile = nv.Profile.uniform(
        "line",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=1e-3,
        two_qubit_error=1e-2,
        readout_error=2e-2,
    )
    truth = profile.model_copy(
        update={"unmodeled_error": {"gates": {"factor": 1.8}, "readout": {"factor": 1.2}}}
    )
    counts = simulate(truth, suite(profile), shots=400, seed=5, run_at=RUN_AT)
    counts.save(tmp_path / "line.counts.json")
    profile.save(tmp_path / "line.profile.json")

    table = script.build(tmp_path)
    (row,) = table["rows"]
    assert row["fit_on"] == "train"
    assert row["held_out"] is not None
    assert row["held_out"]["circuits"] >= 2
    assert row["tvd_profile"] is not None and row["tvd_fitted"] is not None
    held = row["held_out"]
    result = profile.compare(counts)
    assert result.held_out is not None
    assert held["baseline"] == "unchanged_calibration"
    assert held["circuits_scored"] == result.held_out.circuits_scored
    assert held["log_gain"] == pytest.approx(result.held_out.log_gain, rel=1e-5)
    assert held["quadratic_gain"] == pytest.approx(result.held_out.quadratic_gain, rel=1e-5)
    assert held["worst_ideal_circuit"] == result.held_out.worst_ideal_circuit
    page = script.markdown(table, "Realism table")
    (line,) = _main_table_rows(page)
    assert "| train / held-out |" in line
    assert "nats/shot over unchanged calibration" in line
    assert ", TVD " in line


def test_the_shipped_suite_shows_held_out_gain_baseline_and_worst_ideal_error(
    tmp_path: Path,
) -> None:
    source = ROOT / "examples" / "kingston-suite-simulated.counts.json"
    (tmp_path / "suite.counts.json").write_bytes(source.read_bytes())
    (row,) = script.build(tmp_path)["rows"]
    held = row["held_out"]
    assert held["log_gain"] == pytest.approx(0.0154613, abs=5e-6)
    assert held["worst_ideal_error"] == pytest.approx(0.0180567, abs=5e-6)
    assert held["worst_ideal_circuit"] == "deep_d24_s2"
    assert held["baseline"] == "unchanged_calibration"
    page = script.markdown({"rows": [row]}, "Realism table")
    (line,) = _main_table_rows(page)
    assert (
        "log gain +0.0155 nats/shot over unchanged calibration,"
        " worst ideal-result error 0.0181 on `deep_d24_s2`, TVD "
    ) in line


def test_hardware_class_c_refuses_intervals_and_p_value_with_no_override(tmp_path: Path) -> None:
    profile = nv.load(H2)
    sim = simulate(profile, plan(profile), shots=500, seed=3, run_at=RUN_AT)
    execution = sim.execution.model_dump(mode="json") | {
        "client": "amazon-braket-sdk",
        "options": {"count_origin": "unknown"},
    }
    hw_class_c = sim.model_copy(update={"source": "hardware", "execution": execution})
    result = profile.compare(hw_class_c)
    built = script.row(hw_class_c, result)
    assert built["evidence_class"] == "C"
    assert built["interval_eligible"] is False
    assert built["gates"]["low"] is None and built["gates"]["high"] is None
    assert built["readout"]["low"] is None and built["readout"]["high"] is None
    assert built["p_value"] is None

    tampered = _row(
        evidence_class="C",
        count_origin="unknown",
        interval_eligible=False,
        ineligible_reasons=["unknown_origin"],
    )
    page = script.markdown({"rows": [tampered]}, "Realism table")
    (line,) = _main_table_rows(page)
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert "class C (descriptive)" in cells
    assert "x1.84" in cells
    assert "x0.9" in cells
    assert "descriptive only (class C)" in cells
    assert "1.54 to 2.12" not in line
    assert "p = 0.4" not in line


def test_attempt_records_without_counts_emit_descriptive_rows_without_task_ids(
    tmp_path: Path,
) -> None:
    attempt = {
        "device": "rigetti_cepheus",
        "vendor": "rigetti",
        "technology": "superconducting",
        "date": "2026-12-14",
        "planned_at": "2026-12-14T10:00:00Z",
        "route": "braket_program_set",
        "status": "failed",
        "failure_reason": "task_failed",
        "task_id": "arn:aws:braket:us-west-1:123456789012:quantum-task/secret-task-uuid",
        "raw_path": "/private/secret/cepheus-run.json",
    }
    (tmp_path / "cepheus-20261214.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")

    public = script.build(tmp_path)
    assert public["rows"] == []
    assert public["summary"]["per_device"] == {}
    table = script.build(tmp_path, include_unpermitted=True)
    (row,) = table["rows"]
    assert row["counts"] is None and row["run_counts"] is None
    assert row["completion"] == "failed"
    assert row["interval_eligible"] is False
    assert "no_counts" in row["ineligible_reasons"]
    assert "incomplete_run" in row["ineligible_reasons"]
    assert row["attempt_id"].startswith("sha256:")

    summary = table["summary"]
    assert summary["count_1_vendors"] == 0
    assert summary["count_2_vendors"] == 0
    assert summary["per_device"]["rigetti_cepheus"] == {
        "attempted": 1,
        "acquired": 0,
        "scored": 0,
        "permitted": 0,
        "qualified": 0,
        "two_sided": 0,
        "one_sided": 0,
        "spare": 0,
        "distinct_dates": 0,
        "distinct_runs": 0,
    }

    page = script.markdown(table, "Realism table")
    assert "rigetti_cepheus" not in page
    combined = json.dumps(table) + page
    assert "quantum-task" not in combined
    assert "secret-task-uuid" not in combined
    assert "/private/secret" not in combined


def test_summary_counts_separates_count_1_count_2_spares_early_and_deduplicates() -> None:
    r_qual_1 = _row(
        device="rigetti_cepheus",
        vendor="rigetti",
        technology="superconducting",
        date="2026-12-14",
        run_counts="sha256:aa11",
        counts="sha256:aa11",
    )
    r_qual_1_dup = dict(r_qual_1)
    r_spare = _row(
        device="rigetti_cepheus",
        vendor="rigetti",
        technology="superconducting",
        date="2027-02-15",
        scheduled_role="spare",
        replaces_date="2026-12-14",
        run_counts="sha256:aa22",
        counts="sha256:aa22",
    )
    r_class_c = _row(
        device="ionq_forte",
        vendor="ionq",
        technology="trapped_ion",
        date="2027-01-29",
        evidence_class="C",
        count_origin="probabilities_unattested",
        interval_eligible=False,
        ineligible_reasons=["unattested_probabilities"],
        p_value=None,
        run_counts="sha256:bb11",
        counts="sha256:bb11",
    )
    r_failed = script.attempt_row(
        {
            "device": "aqt_ibex",
            "vendor": "aqt",
            "technology": "trapped_ion",
            "date": "2026-12-16",
            "status": "failed",
            "failure_reason": "task_failed",
        }
    )
    r_sim = _row(
        device="quantinuum_h2-1",
        vendor="quantinuum",
        technology="trapped_ion",
        date="2025-05-01",
        source="simulated",
        device_type="simulator",
        interval_eligible=False,
        run_counts="sha256:dd11",
        counts="sha256:dd11",
    )
    r_early = _row(
        device="ibm_fez",
        vendor="ibm",
        technology="superconducting",
        date="2026-11-09",
        scheduled_role="early",
        interval_eligible=False,
        ineligible_reasons=["no_held_out_split"],
        held_out=None,
        run_counts="sha256:ee11",
        counts="sha256:ee11",
    )

    summary = script.summary_counts(
        [r_qual_1, r_qual_1_dup, r_spare, r_class_c, r_failed, r_sim], [r_early]
    )
    assert summary["count_1_vendors"] == 3
    assert summary["count_1_vendor_names"] == ["ibm", "ionq", "rigetti"]
    assert summary["count_2_vendors"] == 1
    assert summary["count_2_vendor_names"] == ["rigetti"]
    assert summary["count_2_devices"] == 1
    assert summary["count_2_technologies"] == 1
    # The failed attempt adds no run and no run date.
    assert summary["distinct_runs"] == 5
    assert summary["distinct_dates"] == 5
    assert summary["per_device"]["rigetti_cepheus"] == {
        "attempted": 2,
        "acquired": 2,
        "scored": 2,
        "permitted": 2,
        "qualified": 2,
        "two_sided": 2,
        "one_sided": 0,
        "spare": 1,
        "distinct_dates": 2,
        "distinct_runs": 2,
    }
    assert summary["per_device"]["aqt_ibex"]["attempted"] == 1
    assert summary["per_device"]["aqt_ibex"]["acquired"] == 0

    page = script.markdown(
        {"rows": [r_qual_1, r_spare, r_class_c, r_failed], "early_rows": [r_early]},
        "Realism table",
    )
    assert "2027-02-15 (spare for 2026-12-14)" in page
    assert "| qualified (spare) |" in page
    assert "## Early runs (suite v1, no held-out split)" in page


def test_committed_table_moves_legacy_ibm_rows_into_early_runs_outside_count_2() -> None:
    table = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))
    page = (ROOT / "docs" / "realism" / "table.md").read_text(encoding="utf-8")
    assert table["rows"] == []
    assert len(table["early_rows"]) == 8
    assert all(r["scheduled_role"] == "early" for r in table["early_rows"])
    assert all(r["interval_eligible"] is False for r in table["early_rows"])
    assert table["summary"]["count_1_vendors"] == 1
    assert table["summary"]["count_1_vendor_names"] == ["ibm"]
    assert table["summary"]["count_2_vendors"] == 0
    assert table["summary"]["count_2_devices"] == 0
    assert table["summary"]["count_2_technologies"] == 0
    assert page == script.markdown(table, "Realism table")
    assert "## Early runs (suite v1, no held-out split)" in page
    assert "TVD (total variation distance)" in page
    assert "statistical power" in page
    assert "poor" not in page.lower()
    assert "non-markovian" not in page.lower()
    assert "!" not in page
    assert ":" not in page
    demo_page = (ROOT / "docs" / "realism" / "demo.md").read_text(encoding="utf-8")
    assert "!" not in demo_page
    assert ":" not in demo_page


def _line_profile() -> nv.Profile:
    return nv.Profile.uniform(
        "line",
        technology="superconducting",
        num_qubits=2,
        one_qubit_error=1e-3,
        two_qubit_error=1e-2,
        readout_error=2e-2,
    )


QUALIFIED_OPTIONS = {
    "route": "ibm_open",
    "count_origin": "per_shot",
    "calibration_binding": "bound",
    "executed_mapping_verified": True,
    "default_shots": 400,
    "publication_permitted": True,
}


def _hardware(
    options: dict[str, Any], seed: int = 5, *, client: str = "qiskit-ibm-runtime 0.49.0 SamplerV2"
) -> MeasuredCounts:
    profile = _line_profile()
    truth = profile.model_copy(
        update={"unmodeled_error": {"gates": {"factor": 1.8}, "readout": {"factor": 1.2}}}
    )
    sim = simulate(truth, suite(profile), shots=400, seed=seed, run_at=RUN_AT)
    data = sim.to_dict()
    data["source"] = "hardware"
    data["execution"]["client"] = client
    data["execution"]["options"] = options
    return MeasuredCounts.model_validate(data)


@pytest.fixture(scope="module")
def scheduled_run() -> MeasuredCounts:
    return _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "scheduled"})


def _save(folder: Path, counts: MeasuredCounts, name: str) -> Path:
    path = counts.save(folder / name)
    stem = name.removesuffix(".gz").removesuffix(".json").removesuffix(".counts")
    _line_profile().save(folder / f"{stem}.profile.json")
    return path


def _device(table: dict[str, Any]) -> dict[str, int]:
    stats = table["summary"]["per_device"]["line"]
    return {key: stats[key] for key in ("attempted", "acquired", "qualified")}


ONE = {"attempted": 1, "acquired": 1, "qualified": 1}


def _collected(counts: MeasuredCounts, **changes: Any) -> dict[str, Any]:
    """The collected attempt record that produced ``counts``."""
    options = counts.execution.options
    attempt = {
        "counts_sha256": counts.sha256,
        "scheduled_role": options.get("scheduled_role", "scheduled"),
        "status": "collected",
        "completion": "complete",
        "device": "line",
    }
    for key in ("attempt_id", "manifest_sha256", "slot_id"):
        if key in options:
            attempt[key] = options[key]
    return attempt | changes


@pytest.mark.parametrize(
    "names",
    [
        (
            "m-run.counts.json",
            "a-half.counts.json",
            "z-half.counts.json",
            "b.counts.json.gz",
            "y-copy.counts.json",
        ),
        (
            "z-run.counts.json",
            "m-half.counts.json",
            "a-half.counts.json",
            "y.counts.json.gz",
            "b-copy.counts.json",
        ),
        (
            "a-run.counts.json",
            "y-half.counts.json",
            "z-half.counts.json",
            "m.counts.json.gz",
            "n-copy.counts.json",
        ),
    ],
    ids=["original_in_the_middle", "original_last", "original_first"],
)
def test_original_halves_gz_copy_and_renamed_copy_give_one_qualified_run(
    tmp_path: Path, scheduled_run: MeasuredCounts, names: tuple[str, ...]
) -> None:
    first, second = scheduled_run.split(0.5, seed=3)
    for counts, name in zip(
        (scheduled_run, first, second, scheduled_run, scheduled_run), names, strict=True
    ):
        _save(tmp_path, counts, name)
    _save(tmp_path, first.select([scheduled_run.circuits[0].name]), "half-select.counts.json")
    table = script.build(tmp_path, attempts=[_collected(scheduled_run)])
    (row,) = table["rows"]
    assert row["run_counts"] == scheduled_run.sha256
    assert row["interval_eligible"] is True, row["ineligible_reasons"]
    assert _device(table) == ONE
    assert table["summary"]["count_2_devices"] == 1
    # Also verify ID-only positive permission when the original carries a unique attempt_id.
    id_dir = tmp_path / "with_id"
    id_dir.mkdir()
    with_id = _with_options(scheduled_run, attempt_id=AID)
    h1, h2 = with_id.split(0.5, seed=3)
    for obj, fname in (
        (with_id, "orig.counts.json"),
        (h1, "h1.counts.json"),
        (h2, "h2.counts.json"),
        (h1.select([with_id.circuits[0].name]), "h1-sel.counts.json"),
    ):
        _save(id_dir, obj, fname)
    id_only = {k: v for k, v in _collected(with_id, attempt_id=AID).items() if k != "counts_sha256"}
    id_table = script.build(id_dir, attempts=[id_only])
    (id_row,) = id_table["rows"]
    assert id_row["run_counts"] == with_id.sha256
    assert id_row["interval_eligible"] is True, id_row["ineligible_reasons"]
    assert id_table["summary"]["count_2_devices"] == 1


def test_any_attempt_order_gives_the_same_table(
    tmp_path: Path, scheduled_run: MeasuredCounts
) -> None:
    _save(tmp_path, scheduled_run, "run.counts.json")
    for half, name in zip(scheduled_run.split(0.5, seed=3), ("h1", "h2"), strict=True):
        _save(tmp_path, half, f"{name}.counts.json")
    attempts = [
        {
            "attempt_id": "att_" + "1" * 16,
            "counts_sha256": scheduled_run.sha256,
            "scheduled_role": "scheduled",
            "status": "collected",
            "completion": "complete",
            "device": "line",
        },
        {
            "attempt_id": "att_" + "2" * 16,
            "device": "line",
            "date": "2025-05-02",
            "status": "failed",
            "scheduled_role": "spare",
        },
    ]
    forward = script.build(tmp_path, attempts=attempts)
    backward = script.build(tmp_path, attempts=list(reversed(attempts)))
    assert forward == backward
    # The unpermitted failed spare attempt stays out of the public table and summary.
    assert _device(forward) == {"attempted": 1, "acquired": 1, "qualified": 1}
    private_forward = script.build(tmp_path, attempts=attempts, include_unpermitted=True)
    private_backward = script.build(
        tmp_path, attempts=list(reversed(attempts)), include_unpermitted=True
    )
    assert private_forward == private_backward
    assert _device(private_forward) == {"attempted": 2, "acquired": 1, "qualified": 1}


def test_halves_without_their_original_keep_the_attempt_and_award_nothing(
    tmp_path: Path, scheduled_run: MeasuredCounts
) -> None:
    for half, name in zip(scheduled_run.split(0.5, seed=3), ("h1", "h2"), strict=True):
        _save(tmp_path, half, f"{name}.counts.json")
    assert script.build(tmp_path)["rows"] == []

    attempt = {
        "attempt_id": "att_" + "3" * 16,
        "device": "line",
        "date": "2025-05-01",
        "counts_sha256": scheduled_run.sha256,
        "scheduled_role": "scheduled",
        "status": "collected",
        "completion": "complete",
    }
    (tmp_path / "run.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")
    table = script.build(tmp_path, include_unpermitted=True)
    (row,) = table["rows"]
    assert row["counts"] is None and row["run_counts"] is None
    assert row["attempt_id"] == attempt["attempt_id"]
    assert row["interval_eligible"] is False
    assert _device(table) == {"attempted": 1, "acquired": 0, "qualified": 0}


def test_two_failed_attempts_with_the_same_manifest_stay_two_attempts(tmp_path: Path) -> None:
    manifest = "ab" * 32
    for i, planned_at in enumerate(("2026-12-14T10:00:00Z", "2026-12-14T11:30:00Z")):
        attempt = {
            "attempt_id": manifest,
            "manifest_sha256": manifest,
            "device": "rigetti_cepheus",
            "vendor": "rigetti",
            "date": "2026-12-14",
            "planned_at": planned_at,
            "route": "braket_program_set",
            "scheduled_role": "scheduled",
            "status": "failed",
        }
        (tmp_path / f"try{i}.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")
    table = script.build(tmp_path, include_unpermitted=True)
    assert len(table["rows"]) == 2
    assert len({r["attempt_id"] for r in table["rows"]}) == 2
    assert table["summary"]["per_device"]["rigetti_cepheus"]["attempted"] == 2


def test_an_exact_copy_of_one_attempt_record_counts_once(tmp_path: Path) -> None:
    attempt = {"attempt_id": "att_" + "4" * 16, "device": "aqt_ibex", "status": "failed"}
    for name in ("a.attempt.json", "b.attempt.json"):
        (tmp_path / name).write_text(json.dumps(attempt), encoding="utf-8")
    assert len(script.build(tmp_path, include_unpermitted=True)["rows"]) == 1


def test_a_copied_early_counts_file_adds_no_main_row(tmp_path: Path) -> None:
    counts = _hardware(QUALIFIED_OPTIONS)
    _save(tmp_path, counts, "early.counts.json")
    early = script.row(counts, _line_profile().compare(counts), scheduled_role="early")
    table = script.build(tmp_path, early_rows=[early])
    assert table["rows"] == []
    assert len(table["early_rows"]) == 1
    assert table["summary"]["distinct_runs"] == 1
    assert table["summary"]["count_2_vendors"] == 0


def test_a_run_with_no_role_is_an_unknown_cohort_and_earns_no_credit(tmp_path: Path) -> None:
    counts = _hardware(QUALIFIED_OPTIONS)
    _save(tmp_path, counts, "run.counts.json")
    table = script.build(tmp_path)
    (row,) = table["rows"]
    assert row["scheduled_role"] == "unknown"
    assert "unknown_cohort" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert table["summary"]["count_1_vendors"] == 0
    assert table["summary"]["count_2_vendors"] == 0

    failed = script.attempt_row({"device": "x", "status": "failed", "scheduled_role": "bogus"})
    assert failed["scheduled_role"] == "unknown"
    assert "unknown_cohort" in failed["ineligible_reasons"]


def test_trial_rows_enter_neither_count() -> None:
    trial = _row(scheduled_role="trial", run_counts="sha256:aa33", counts="sha256:aa33")
    summary = script.summary_counts([trial])
    assert summary["count_1_vendors"] == 0
    assert summary["count_2_vendors"] == 0
    assert summary["per_device"]["iqm_garnet"]["attempted"] == 1
    page = script.markdown({"rows": [trial]}, "Realism table")
    assert "| descriptive (trial run) |" in page


def test_an_attempt_links_by_its_id_and_a_partial_attempt_stays_partial(
    tmp_path: Path,
) -> None:
    attempt_id = "att_" + "5" * 16
    counts = _hardware(QUALIFIED_OPTIONS | {"attempt_id": attempt_id})
    _save(tmp_path, counts, "run.counts.json")
    copies = [
        {"attempt_id": attempt_id, "scheduled_role": "scheduled", "status": "partial"},
        {
            "attempt_id": attempt_id,
            "scheduled_role": "scheduled",
            "status": "collected",
            "completion": "complete",
        },
    ]
    table = script.build(tmp_path, attempts=copies)
    (row,) = table["rows"]
    assert row["attempt_id"] == attempt_id
    assert row["scheduled_role"] == "scheduled"
    assert row["completion"] == "partial"
    assert row["interval_eligible"] is False
    assert _device(table) == {"attempted": 1, "acquired": 1, "qualified": 0}


def test_a_planned_circuit_missing_from_the_counts_marks_the_run_partial(
    tmp_path: Path, scheduled_run: MeasuredCounts
) -> None:
    names = [c.name for c in scheduled_run.circuits]
    _save(tmp_path, scheduled_run, "run.counts.json")
    attempt = {
        "attempt_id": "att_" + "6" * 16,
        "counts_sha256": scheduled_run.sha256,
        "scheduled_role": "scheduled",
        "status": "collected",
        "circuits": [{"name": n} for n in [*names, "missing_circuit"]],
    }
    (row,) = script.build(tmp_path, attempts=[attempt])["rows"]
    assert row["completion"] == "partial"
    assert "missing_planned_circuit" in row["ineligible_reasons"]


def test_contradictory_links_mark_the_run_and_never_qualify(
    tmp_path: Path, scheduled_run: MeasuredCounts
) -> None:
    _save(tmp_path, scheduled_run, "run.counts.json")
    claims = [
        {
            "attempt_id": f"att_{d * 16}",
            "counts_sha256": scheduled_run.sha256,
            "scheduled_role": "scheduled",
            "status": "collected",
        }
        for d in "78"
    ]
    table = script.build(tmp_path, attempts=claims)
    (row,) = table["rows"]
    assert "contradictory_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False

    other = tmp_path / "other"
    other.mkdir()
    recorded = _hardware(QUALIFIED_OPTIONS | {"attempt_id": "att_" + "9" * 16})
    _save(other, recorded, "run.counts.json")
    wrong = {
        "attempt_id": "att_" + "9" * 16,
        "counts_sha256": "sha256:" + "0" * 64,
        "scheduled_role": "scheduled",
        "status": "collected",
    }
    (row,) = script.build(other, attempts=[wrong])["rows"]
    assert "contradictory_attempt" in row["ineligible_reasons"]


def test_an_unambiguous_manifest_links_an_attempt_without_counts_sha(tmp_path: Path) -> None:
    manifest = "cd" * 32
    counts = _hardware(QUALIFIED_OPTIONS | {"manifest_sha256": manifest})
    _save(tmp_path, counts, "run.counts.json")
    attempt = {
        "manifest_sha256": manifest,
        "scheduled_role": "spare",
        "replaces_date": "2025-04-24",
        "status": "collected",
    }
    table = script.build(tmp_path, attempts=[attempt])
    (row,) = table["rows"]
    assert row["scheduled_role"] == "spare"
    assert row["replaces_date"] == "2025-04-24"
    # A manifest hash names a design, so it proves no physical submission.
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False

    twice = [attempt, attempt | {"planned_at": "2025-05-01T13:00:00Z"}]
    table = script.build(tmp_path, attempts=twice, include_unpermitted=True)
    assert len(table["rows"]) == 3
    scored = next(r for r in table["rows"] if r["run_counts"])
    assert scored["scheduled_role"] == "unknown"


def test_early_rows_rebuild_the_committed_table_from_disk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    committed = ROOT / "docs" / "realism" / "table"
    output = tmp_path / "table"
    assert (
        script.main(["--early-rows", str(committed.with_suffix(".json")), "-o", str(output)]) == 0
    )
    for suffix in (".json", ".md"):
        assert output.with_suffix(suffix).read_bytes() == committed.with_suffix(suffix).read_bytes()
    rows = json.loads(committed.with_suffix(".json").read_text(encoding="utf-8"))["early_rows"]
    listed = tmp_path / "rows.json"
    listed.write_text(json.dumps(rows), encoding="utf-8")
    again = tmp_path / "again"
    assert script.main(["--early-rows", str(listed), "-o", str(again)]) == 0
    assert again.with_suffix(".json").read_bytes() == committed.with_suffix(".json").read_bytes()
    assert script.main(["--early-rows", str(listed)]) == 2
    assert "give -o" in capsys.readouterr().err


def test_the_legend_says_a_factor_of_1_proves_no_accuracy() -> None:
    page = script.markdown({"rows": [_row()]}, "Realism table")
    assert "A factor of 1 means that the calibration explains the counts." not in page
    assert "It does not prove that the calibration is accurate." in page


AID = "att_" + "a" * 16
MANIFEST = "sha256:" + "b" * 64


@pytest.fixture(scope="module")
def bound_run() -> MeasuredCounts:
    """A scheduled hardware run that records its plan, attempt, manifest and slot."""
    base = _hardware(QUALIFIED_OPTIONS)
    planned = [{"name": c.name, "program_hash": program_hash(c)} for c in base.circuits]
    return _hardware(
        QUALIFIED_OPTIONS
        | {
            "scheduled_role": "scheduled",
            "attempt_id": AID,
            "manifest_sha256": MANIFEST,
            "slot_id": "A",
            "planned_circuits": planned,
        }
    )


def _counts_of(table: dict[str, Any]) -> tuple[int, int]:
    """The Count 1 and Count 2 contributions of the test device, which has no vendor name."""
    stats = table["summary"]["per_device"]["line"]
    return stats["permitted"], stats["qualified"]


def _with_options(counts: MeasuredCounts, **changes: Any) -> MeasuredCounts:
    data = counts.to_dict()
    data["execution"]["options"] = dict(counts.execution.options) | changes
    return MeasuredCounts.model_validate(data)


def test_the_bound_control_qualifies_with_its_collected_attempt(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    table = script.build(tmp_path, attempts=[_collected(bound_run)])
    (row,) = table["rows"]
    assert row["interval_eligible"] is True, row["ineligible_reasons"]
    assert row["ineligible_reasons"] == []
    assert _counts_of(table) == (1, 1)


@pytest.mark.parametrize(
    ("counts_role", "attempt_role", "role", "count_1"),
    [("trial", "scheduled", "trial", 0), ("early", "scheduled", "early", 1)],
    ids=["counts_trial", "counts_early"],
)
def test_a_scheduled_attempt_never_promotes_a_trial_or_early_run(
    tmp_path: Path,
    bound_run: MeasuredCounts,
    counts_role: str,
    attempt_role: str,
    role: str,
    count_1: int,
) -> None:
    counts = _with_options(bound_run, scheduled_role=counts_role)
    _save(tmp_path, counts, "run.counts.json")
    table = script.build(tmp_path, attempts=[_collected(counts, scheduled_role=attempt_role)])
    (row,) = table["rows"]
    assert row["scheduled_role"] == role
    assert "contradictory_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert _counts_of(table) == (count_1, 0)


def test_copies_of_one_attempt_with_conflicting_roles_keep_the_trial_role(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    copies = [_collected(bound_run), _collected(bound_run, scheduled_role="trial")]
    for attempts in (copies, list(reversed(copies))):
        table = script.build(tmp_path, attempts=attempts)
        (row,) = table["rows"]
        assert row["scheduled_role"] == "trial"
        assert "contradictory_attempt" in row["ineligible_reasons"]
        assert _counts_of(table) == (0, 0)


def test_an_attempt_with_another_manifest_and_slot_is_contradictory(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    other = _collected(bound_run, manifest_sha256="sha256:" + "c" * 64, slot_id="B")
    table = script.build(tmp_path, attempts=[other])
    (row,) = table["rows"]
    assert "contradictory_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert _counts_of(table) == (1, 0)

    slot_only = script.build(tmp_path, attempts=[_collected(bound_run, slot_id="B")])
    assert _counts_of(slot_only) == (1, 0)


def test_copies_of_one_attempt_with_two_counts_digests_keep_the_contradiction(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    copies = [
        _collected(bound_run),
        _collected(bound_run, counts_sha256="sha256:" + "0" * 64),
    ]
    for attempts in (copies, list(reversed(copies))):
        table = script.build(tmp_path, attempts=attempts)
        credited = [r for r in table["rows"] if r["run_counts"] == bound_run.sha256]
        (row,) = credited
        assert "contradictory_attempt" in row["ineligible_reasons"]
        assert row["interval_eligible"] is False
        assert _counts_of(table) == (1, 0)


def test_an_attempt_with_a_mapping_mismatch_and_a_transition_never_qualifies(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    attempt = _collected(
        bound_run,
        mapping_mismatches=[bound_run.circuits[0].name],
        calibration_binding="transition",
    )
    table = script.build(tmp_path, attempts=[attempt])
    (row,) = table["rows"]
    assert "missing_executed_mapping" in row["ineligible_reasons"]
    assert "calibration_transition" in row["ineligible_reasons"]
    assert row["calibration_binding"] == "transition"
    assert _counts_of(table) == (1, 0)


def test_a_hardware_run_without_a_supporting_attempt_earns_no_interval_credit(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    table = script.build(tmp_path)
    (row,) = table["rows"]
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert _counts_of(table) == (1, 0)


def test_a_manifest_link_never_overrides_a_conflicting_attempt_id(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    attempt = {
        "attempt_id": "att_" + "f" * 16,
        "manifest_sha256": MANIFEST,
        "scheduled_role": "scheduled",
        "status": "collected",
    }
    table = script.build(tmp_path, attempts=[attempt])
    (row,) = table["rows"]
    assert row["attempt_id"] == AID
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert _counts_of(table) == (1, 0)
    private = script.build(tmp_path, attempts=[attempt], include_unpermitted=True)
    assert len(private["rows"]) == 2
    assert {r["attempt_id"] for r in private["rows"]} == {AID, "att_" + "f" * 16}

    # A foreign submission with the same manifest and publication_permitted=True never leaks an
    # acquisition that has no permission of its own.
    unpermitted = _hardware(
        {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    )
    dir2 = tmp_path / "unpermitted"
    dir2.mkdir()
    _save(dir2, unpermitted, "run.counts.json")
    permitted = dict(attempt, publication_permitted=True)
    leaked = script.build(dir2, attempts=[permitted])
    assert all(r.get("run_counts") != unpermitted.sha256 for r in leaked["rows"])
    assert "line" not in leaked["summary"]["per_device"]
    assert (leaked["summary"]["count_1_vendors"], leaked["summary"]["count_2_vendors"]) == (0, 0)


def test_a_supplied_qualification_never_erases_a_stricter_comparison_result(
    bound_run: MeasuredCounts,
) -> None:
    result = _line_profile().compare(bound_run)
    assert result.qualification is not None
    permissive = result.qualification
    stricter = replace(
        result,
        qualification=replace(
            permissive,
            split_valid=False,
            interval_eligible=False,
            ineligible_reasons=(*permissive.ineligible_reasons, "held_out_not_scored"),
        ),
    )
    attempt = _collected(bound_run)
    plain = script.row(bound_run, result, scheduled_role="scheduled", attempt=attempt)
    assert plain["interval_eligible"] is True, plain["ineligible_reasons"]
    for supplied in (None, permissive):
        found = script.row(
            bound_run,
            stricter,
            qualification=supplied,
            scheduled_role="scheduled",
            attempt=attempt,
        )
        assert "held_out_not_scored" in found["ineligible_reasons"]
        assert found["interval_eligible"] is False


def test_an_unidentified_factor_is_no_hardware_score() -> None:
    unscored = _row(
        gates={"not_identified": "the counts do not move it"},
        readout={"not_identified": "the counts do not move it"},
        tvd_profile=None,
        tvd_fitted=None,
        held_out=None,
        interval_eligible=False,
    )
    summary = script.summary_counts([unscored])
    assert summary["count_1_vendors"] == 0
    assert summary["per_device"]["iqm_garnet"]["scored"] == 0
    one_factor = _row(
        readout={"not_identified": "the counts do not move it"},
        tvd_profile=None,
        held_out=None,
        deviance=31.5,
        dof=29,
    )
    assert script.summary_counts([one_factor])["count_1_vendors"] == 1


@pytest.mark.parametrize(
    ("permission", "credited"),
    [
        (None, False),
        (True, True),
        ("yes", False),
        (False, False),
        ("denied", False),
        ("pending", False),
    ],
)
def test_publication_permission_gates_public_credit(permission: Any, credited: bool) -> None:
    summary = script.summary_counts([_row(publication_permitted=permission)])
    assert summary["count_1_vendors"] == int(credited)
    assert summary["count_2_vendors"] == int(credited)
    stats = summary["per_device"]["iqm_garnet"]
    assert stats["scored"] == 1
    assert stats["permitted"] == int(credited)


def test_the_totals_keep_one_sided_and_two_sided_intervals_apart() -> None:
    rows = [
        _row(run_counts="sha256:01", counts="sha256:01"),
        _row(
            run_counts="sha256:02",
            counts="sha256:02",
            gates=_factor(0.06, None, 0.4, "lower"),
        ),
        _row(
            run_counts="sha256:03",
            counts="sha256:03",
            interval_eligible=False,
            ineligible_reasons=["shot_shortfall"],
        ),
        script.attempt_row({"device": "iqm_garnet", "status": "failed"}),
    ]
    stats = script.summary_counts(rows)["per_device"]["iqm_garnet"]
    assert stats == {
        "attempted": 4,
        "acquired": 3,
        "scored": 3,
        "permitted": 3,
        "qualified": 2,
        "two_sided": 1,
        "one_sided": 1,
        "spare": 0,
        "distinct_dates": 1,
        "distinct_runs": 3,
    }


def test_publication_permission_flows_from_counts_and_attempt_through_build(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    denied_attempt = tmp_path / "attempt"
    denied_attempt.mkdir()
    _save(denied_attempt, bound_run, "run.counts.json")
    t1 = script.build(
        denied_attempt,
        attempts=[_collected(bound_run, publication_permitted="pending")],
        include_unpermitted=True,
    )
    assert t1["rows"][0]["publication_permitted"] == "pending"
    assert _counts_of(t1) == (0, 0)

    denied_counts = tmp_path / "counts"
    denied_counts.mkdir()
    blocked = _with_options(bound_run, publication_permitted=False)
    _save(denied_counts, blocked, "run.counts.json")
    # Restrictive counts permission beats permissive attempt permission.
    t2 = script.build(
        denied_counts,
        attempts=[_collected(blocked, publication_permitted=True)],
        include_unpermitted=True,
    )
    assert t2["rows"][0]["publication_permitted"] is False
    assert _counts_of(t2) == (0, 0)


def test_a_contradictory_attempt_never_supplies_a_scheduled_role_to_unlabelled_counts(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    data = bound_run.to_dict()
    opts = dict(data["execution"]["options"])
    opts.pop("scheduled_role", None)
    data["execution"]["options"] = opts
    unlabelled = MeasuredCounts.model_validate(data)
    _save(tmp_path, unlabelled, "run.counts.json")
    conflicting = _collected(unlabelled, scheduled_role="scheduled", slot_id="B")
    table = script.build(tmp_path, attempts=[conflicting])
    (built_row,) = table["rows"]
    assert built_row["scheduled_role"] == "unknown"
    assert "contradictory_attempt" in built_row["ineligible_reasons"]
    assert _counts_of(table) == (0, 0)


# Round 2: physical links, execution fields, permission and computed scores ---------------------


def test_a_manifest_hash_alone_never_proves_a_physical_submission(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    design = {"manifest_sha256": MANIFEST, "status": "collected", "publication_permitted": True}
    table = script.build(tmp_path, attempts=[design])
    (row,) = table["rows"]
    assert "unreconciled_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert _counts_of(table) == (1, 0)


@pytest.mark.parametrize(
    "change",
    [
        {"device": "other_device"},
        {"profile_fingerprint": "0" * 64},
        {"route": "braket_single_task"},
        {"requested_shots": 4000},
    ],
    ids=["device", "fingerprint", "route", "requested_shots"],
)
def test_an_attempt_with_other_execution_fields_is_contradictory(
    tmp_path: Path, bound_run: MeasuredCounts, change: dict[str, Any]
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    table = script.build(tmp_path, attempts=[_collected(bound_run, **change)])
    (row,) = table["rows"]
    assert "contradictory_attempt" in row["ineligible_reasons"]
    assert row["interval_eligible"] is False
    assert _counts_of(table) == (1, 0)


def test_an_attempt_with_another_device_capture_is_contradictory(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    captured = _with_options(bound_run, raw_device_sha256="a1" * 32)
    _save(tmp_path, captured, "run.counts.json")
    control = script.build(tmp_path, attempts=[_collected(captured, raw_device_sha256="a1" * 32)])
    assert _counts_of(control) == (1, 1)
    table = script.build(tmp_path, attempts=[_collected(captured, raw_device_sha256="0" * 64)])
    (row,) = table["rows"]
    assert "contradictory_attempt" in row["ineligible_reasons"]
    assert _counts_of(table) == (1, 0)


@pytest.mark.parametrize("status", ["submitted", "queued", "running", "created", "pending"])
def test_a_complete_result_never_hides_an_unfinished_attempt_status(
    tmp_path: Path, bound_run: MeasuredCounts, status: str
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    table = script.build(tmp_path, attempts=[_collected(bound_run, status=status)])
    (row,) = table["rows"]
    assert row["completion"] == "partial"
    assert "incomplete_run" in row["ineligible_reasons"]
    assert _counts_of(table) == (1, 0)


def test_two_attempts_that_claim_one_counts_file_stay_two_attempts(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    claims = [
        _collected(bound_run, attempt_id=AID),
        _collected(bound_run, attempt_id="att_" + "c" * 16),
    ]
    table = script.build(tmp_path, attempts=claims, include_unpermitted=True)
    stats = table["summary"]["per_device"]["line"]
    assert (stats["attempted"], stats["acquired"], stats["qualified"]) == (2, 1, 0)
    assert len(table["rows"]) == 2
    assert all("contradictory_attempt" in r["ineligible_reasons"] for r in table["rows"])


def test_copies_of_one_attempt_with_another_calibration_flag_are_contradictory(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    copies = [_collected(bound_run), _collected(bound_run, calibration_fallback=True)]
    for attempts in (copies, list(reversed(copies))):
        table = script.build(tmp_path, attempts=attempts)
        (row,) = table["rows"]
        assert "contradictory_attempt" in row["ineligible_reasons"]
        assert row["calibration_binding"] == "inconclusive"
        assert _counts_of(table) == (1, 0)


def test_a_direct_row_reconciles_the_role_of_the_counts(bound_run: MeasuredCounts) -> None:
    trial = _with_options(bound_run, scheduled_role="trial")
    built = script.row(
        trial,
        _line_profile().compare(trial),
        scheduled_role="scheduled",
        attempt=_collected(trial, scheduled_role="scheduled"),
    )
    assert built["scheduled_role"] == "trial"
    assert "contradictory_attempt" in built["ineligible_reasons"]
    assert built["interval_eligible"] is False
    plain = script.row(trial, _line_profile().compare(trial), scheduled_role="scheduled")
    assert plain["scheduled_role"] == "trial" and plain["interval_eligible"] is False


def test_a_direct_main_row_without_an_attempt_is_unreconciled(bound_run: MeasuredCounts) -> None:
    for counts in (_with_options(bound_run, route="custom_route"), bound_run):
        built = script.row(counts, _line_profile().compare(counts), scheduled_role="scheduled")
        assert "unreconciled_attempt" in built["ineligible_reasons"]
        assert built["interval_eligible"] is False
    reconciled = script.row(
        bound_run,
        _line_profile().compare(bound_run),
        scheduled_role="scheduled",
        attempt=_collected(bound_run),
    )
    assert reconciled["interval_eligible"] is True, reconciled["ineligible_reasons"]


@pytest.mark.parametrize("permission", [None, False, "pending", "denied", "yes"])
def test_a_main_row_without_explicit_permission_stays_out_of_every_public_output(
    tmp_path: Path, bound_run: MeasuredCounts, permission: Any
) -> None:
    counts = _with_options(bound_run, publication_permitted=None)
    _save(tmp_path, counts, "run.counts.json")
    attempt = _collected(counts, publication_permitted=permission)
    public = script.build(tmp_path, attempts=[attempt])
    assert public["rows"] == []
    assert public["summary"]["count_1_vendors"] == public["summary"]["count_2_vendors"] == 0
    assert (
        public["summary"]["distinct_runs"]
        == public["summary"]["distinct_dates"]
        == public["summary"]["distinct_devices"]
        == public["summary"]["distinct_vendors"]
        == 0
    )
    assert public["summary"]["per_device"] == {}
    page = script.markdown(public, "Realism table")
    assert "0 dates, 0 runs" in page
    assert "`line`" not in page and counts.sha256 not in json.dumps(public)

    private = script.build(tmp_path, attempts=[attempt], include_unpermitted=True)
    (row,) = private["rows"]
    assert _counts_of(private) == (0, 0)
    leaked = script.markdown(private, "Realism table")
    assert "0 dates, 0 runs" in leaked
    assert "`line`" not in leaked and "2025-05-01" not in leaked

    permitted = script.build(tmp_path, attempts=[_collected(counts, publication_permitted=True)])
    assert _counts_of(permitted) == (1, 1)


def test_markdown_never_shows_a_denied_row() -> None:
    denied = _row(publication_permitted=False, p_value=0.005, date="2027-01-04")
    page = script.markdown(
        {"rows": [denied], "summary": script.summary_counts([denied])}, "Realism table"
    )
    assert "iqm_garnet" not in page and "2027-01-04" not in page
    assert "x1.84" not in page and "0.005" not in page and "| qualified |" not in page


def test_a_saved_early_row_never_outlives_a_later_denial(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    early_counts = _with_options(bound_run, scheduled_role="early")
    _save(tmp_path, early_counts, "run.counts.json")
    first = script.build(tmp_path, attempts=[_collected(early_counts, scheduled_role="early")])
    (old,) = first["rows"]
    assert old["publication_permitted"] is True
    assert _counts_of(first) == (1, 0)

    denied = _collected(early_counts, scheduled_role="early", publication_permitted=False)
    table = script.build(tmp_path, attempts=[denied], early_rows=[old], include_unpermitted=True)
    (kept,) = table["early_rows"]
    assert kept["publication_permitted"] is False
    assert _counts_of(table) == (0, 0)
    public = script.build(tmp_path, attempts=[denied], early_rows=[old])
    assert public["rows"] == [] and "early_rows" not in public
    assert public["summary"]["count_1_vendors"] == 0


def test_a_factor_without_a_computed_score_is_no_hardware_score() -> None:
    bare = _row(
        gates={"factor": 1.2},
        readout={"factor": 1.2},
        tvd_profile=None,
        tvd_fitted=None,
        held_out=None,
        deviance=None,
        dof=None,
    )
    summary = script.summary_counts([bare])
    assert summary["count_1_vendors"] == 0
    assert summary["per_device"]["iqm_garnet"]["scored"] == 0


def test_the_committed_early_rows_hold_a_computed_score() -> None:
    table = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))
    for early in table["early_rows"]:
        assert early["deviance"] is not None and early["dof"] is not None
        assert script._is_hardware_scored(early) and script._is_permitted(early)


def test_a_failed_trial_adds_an_attempt_but_no_run_or_run_date() -> None:
    for permitted in (None, True):
        record = {
            "device": "iqm_garnet",
            "vendor": "iqm",
            "date": "2026-12-12",
            "status": "failed",
            "scheduled_role": "trial",
        }
        if permitted is not None:
            record["publication_permitted"] = permitted
        failed = script.attempt_row(record)
        summary = script.summary_counts([failed])
        assert (summary["distinct_dates"], summary["distinct_runs"]) == (0, 0)
        stats = summary["per_device"]["iqm_garnet"]
        assert (stats["attempted"], stats["acquired"]) == (1, 0)
        assert (stats["distinct_dates"], stats["distinct_runs"]) == (0, 0)
        page = script.markdown({"rows": [failed], "summary": summary}, "Realism table")
        assert "0 dates, 0 runs" in page


# Round 3: a direct row needs a physical link, and one restriction blocks every copy -----------


OTHER_AID = "att_" + "c" * 16


@pytest.mark.parametrize(
    "attempt",
    [
        {"status": "collected", "publication_permitted": True, "manifest_sha256": MANIFEST},
        {"status": "collected"},
        {"status": "collected", "attempt_id": OTHER_AID},
        {"status": "collected", "counts_sha256": "sha256:" + "0" * 64},
    ],
    ids=["manifest_only", "status_only", "other_attempt_id", "other_counts"],
)
def test_a_direct_row_needs_an_attempt_that_names_the_physical_run(
    bound_run: MeasuredCounts, attempt: dict[str, Any]
) -> None:
    built = script.row(
        bound_run, _line_profile().compare(bound_run), scheduled_role="scheduled", attempt=attempt
    )
    assert "unreconciled_attempt" in built["ineligible_reasons"]
    assert built["interval_eligible"] is False
    assert script.summary_counts([built])["per_device"]["line"]["qualified"] == 0


@pytest.mark.parametrize(
    "attempt",
    [
        {"status": "collected", "attempt_id": AID},
        {"status": "collected", "counts_sha256": "<counts>"},
    ],
    ids=["attempt_id", "counts_sha256"],
)
def test_a_direct_row_links_by_the_counts_digest_or_the_recorded_attempt_id(
    bound_run: MeasuredCounts, attempt: dict[str, Any]
) -> None:
    if attempt.get("counts_sha256") == "<counts>":
        attempt = attempt | {"counts_sha256": bound_run.sha256}
    built = script.row(
        bound_run, _line_profile().compare(bound_run), scheduled_role="scheduled", attempt=attempt
    )
    assert built["interval_eligible"] is True, built["ineligible_reasons"]


DENIED_DIGEST = "sha256:" + "b" * 64


def _saved_early(**changes: Any) -> dict[str, Any]:
    return (
        _row(
            scheduled_role="early",
            route="braket_program_set",
            date="2027-01-04",
            run_at="2027-01-04T10:00:00Z",
            p_value=0.005,
            publication_permitted=True,
            counts=DENIED_DIGEST,
            run_counts=DENIED_DIGEST,
            attempt_id=AID,
        )
        | changes
    )


def test_a_denial_without_counts_keeps_a_saved_early_row_out_of_every_public_output(
    tmp_path: Path,
) -> None:
    old = _saved_early()
    denial = {key: old[key] for key in ("device", "vendor", "route", "scheduled_role", "date")}
    denial |= {
        "attempt_id": AID,
        "status": "collected",
        "counts_sha256": DENIED_DIGEST,
        "publication_permitted": False,
    }
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "run.attempt.json").write_text(json.dumps(denial), encoding="utf-8")
    saved = tmp_path / "old.json"
    saved.write_text(json.dumps([old]), encoding="utf-8")

    out = tmp_path / "out" / "table"
    assert script.main([str(folder), "--early-rows", str(saved), "-o", str(out)]) == 0
    public = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert public["rows"] == [] and "early_rows" not in public
    assert public["summary"]["count_1_vendors"] == 0
    assert public["summary"]["per_device"] == {}
    page = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "iqm_garnet" not in page and "2027-01-04" not in page and "0.005" not in page

    private = tmp_path / "private" / "table"
    args = [str(folder), "--early-rows", str(saved), "--include-unpermitted", "-o", str(private)]
    assert script.main(args) == 0
    inventory = json.loads(private.with_suffix(".json").read_text(encoding="utf-8"))
    # The denial and the saved early row are one run, so the inventory holds one attempt.
    assert inventory["rows"] == []
    (kept,) = inventory["early_rows"]
    assert kept["publication_permitted"] is False
    stats = inventory["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"], stats["permitted"]) == (1, 1, 0)


@pytest.mark.parametrize("denied_first", [False, True], ids=["permitted_first", "denied_first"])
@pytest.mark.parametrize("copy", ["full_copy", "attempt_id_only"])
def test_a_denied_copy_blocks_the_permitted_copy_in_any_order(
    denied_first: bool, copy: str
) -> None:
    old = _saved_early(scheduled_role="scheduled")
    if copy == "full_copy":
        denied = old | {"publication_permitted": False}
    else:
        denied = script.attempt_row(
            {
                "device": "iqm_garnet",
                "vendor": "iqm",
                "attempt_id": AID,
                "status": "collected",
                "scheduled_role": "scheduled",
                "publication_permitted": False,
            }
        )
    pair = [denied, old] if denied_first else [old, denied]
    for rows, early in ((pair, []), ([], pair), ([pair[0]], [pair[1]])):
        summary = script.summary_counts(rows, early)
        assert summary["count_1_vendors"] == summary["count_2_vendors"] == 0
        assert summary["per_device"]["iqm_garnet"]["permitted"] == 0
        page = script.markdown(
            {"rows": rows, "early_rows": early, "summary": summary}, "Realism table"
        )
        assert "iqm_garnet" not in page and "2027-01-04" not in page
    built = script.build(None, early_rows=pair)
    assert "early_rows" not in built and built["rows"] == []
    assert built["summary"]["count_1_vendors"] == 0


def test_two_denied_claims_of_one_permitted_counts_file_stay_private_with_both_ids(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    assert bound_run.execution.options["publication_permitted"] is True
    _save(tmp_path, bound_run, "run.counts.json")
    claims = [
        _collected(bound_run, attempt_id=AID, publication_permitted=False),
        _collected(bound_run, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    for attempts in (claims, list(reversed(claims))):
        public = script.build(tmp_path, attempts=attempts)
        assert public["rows"] == [] and public["summary"]["per_device"] == {}
        assert "`line`" not in script.markdown(public, "Realism table")

        private = script.build(tmp_path, attempts=attempts, include_unpermitted=True)
        stats = private["summary"]["per_device"]["line"]
        assert (stats["attempted"], stats["acquired"], stats["qualified"]) == (2, 1, 0)
        assert sorted(r["attempt_id"] for r in private["rows"]) == [AID, OTHER_AID]
        assert all(r["publication_permitted"] is False for r in private["rows"])


def test_a_single_denied_claim_of_a_permitted_counts_file_keeps_it_private(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    _save(tmp_path, bound_run, "run.counts.json")
    claims = [
        _collected(bound_run, attempt_id=AID, publication_permitted=True),
        _collected(bound_run, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    public = script.build(tmp_path, attempts=claims)
    assert public["rows"] == [] and public["summary"]["per_device"] == {}


def test_the_committed_table_rebuilds_byte_for_byte_from_its_early_rows(tmp_path: Path) -> None:
    out = tmp_path / "table"
    committed = ROOT / "docs" / "realism" / "table"
    assert script.main(["--early-rows", str(committed.with_suffix(".json")), "-o", str(out)]) == 0
    for suffix in (".json", ".md"):
        assert out.with_suffix(suffix).read_bytes() == committed.with_suffix(suffix).read_bytes()


def test_copies_with_one_row_key_keep_the_denial_whatever_the_digest_form() -> None:
    permitted = _row(counts="sha256:00", run_counts="sha256:00", publication_permitted=True)
    denied = permitted | {"publication_permitted": "pending"}
    for pair in ([permitted, denied], [denied, permitted]):
        summary = script.summary_counts(pair)
        assert summary["count_1_vendors"] == 0
        assert summary["per_device"]["iqm_garnet"]["permitted"] == 0
        page = script.markdown({"rows": pair, "summary": summary}, "Realism table")
        assert "iqm_garnet" not in page


# Round 4: permissions before a merge, saved early rows, and physical links ---------------------


def _claim(old: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A collected attempt record for the run of the saved row ``old``."""
    base = {key: old[key] for key in ("device", "vendor", "route", "scheduled_role", "date")}
    return base | {"status": "collected"} | changes


@pytest.mark.parametrize("denied_first", [False, True], ids=["permitted_first", "denied_first"])
def test_a_conflicting_copy_of_an_attempt_never_hides_its_denial_of_a_saved_row(
    denied_first: bool,
) -> None:
    old = _saved_early(attempt_id=None)
    deny = _claim(old, attempt_id=AID, counts_sha256=DENIED_DIGEST, publication_permitted=False)
    other = deny | {"counts_sha256": "sha256:" + "0" * 64, "publication_permitted": True}
    pair = [deny, other] if denied_first else [other, deny]

    public = script.build(None, attempts=pair, early_rows=[old])
    assert public["rows"] == [] and "early_rows" not in public
    assert public["summary"]["count_1_vendors"] == 0
    assert public["summary"]["per_device"] == {}
    page = script.markdown(public, "Realism table")
    assert "iqm_garnet" not in page and "2027-01-04" not in page

    private = script.build(None, attempts=pair, early_rows=[old], include_unpermitted=True)
    (kept,) = private["early_rows"]
    assert kept["publication_permitted"] is False


@pytest.mark.parametrize("permitted", [True, False], ids=["permitted", "denied"])
@pytest.mark.parametrize(
    "link",
    [
        {"counts_sha256": DENIED_DIGEST},
        {"counts_sha256": DENIED_DIGEST, "attempt_id": "sha256:" + "c" * 64},
        {"attempt_id": AID},
        {"attempt_id": AID, "counts_sha256": DENIED_DIGEST},
    ],
    ids=["counts_only", "counts_and_legacy_id", "attempt_id_only", "attempt_id_and_counts"],
)
def test_an_attempt_that_names_a_saved_early_run_counts_as_that_one_attempt(
    tmp_path: Path, link: dict[str, Any], permitted: bool
) -> None:
    old = _saved_early()
    attempt = _claim(old, completion="complete", publication_permitted=permitted) | link
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "run.attempt.json").write_text(json.dumps(attempt), encoding="utf-8")

    public = script.build(folder, early_rows=[old])
    assert public["rows"] == []
    if permitted:
        assert len(public["early_rows"]) == 1
        assert public["summary"]["per_device"]["iqm_garnet"]["attempted"] == 1
    else:
        assert "early_rows" not in public and public["summary"]["per_device"] == {}

    private = script.build(folder, early_rows=[old], include_unpermitted=True)
    assert private["rows"] == []
    stats = private["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"]) == (1, 1)


def test_a_saved_early_row_holds_only_its_own_attempt_of_shared_counts(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    early = _with_options(bound_run, scheduled_role="early")
    _save(tmp_path, early, "run.counts.json")
    claims = [
        _collected(early, attempt_id=AID, publication_permitted=True),
        _collected(early, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    (saved,) = script.build(tmp_path, attempts=claims[:1])["rows"]
    assert saved["attempt_id"] == AID

    for attempts in (claims, list(reversed(claims))):
        for early_rows in ([], [saved]):
            public = script.build(tmp_path, attempts=attempts, early_rows=early_rows)
            assert public["rows"] == [] and "early_rows" not in public
            assert public["summary"]["per_device"] == {}

            private = script.build(
                tmp_path, attempts=attempts, early_rows=early_rows, include_unpermitted=True
            )
            stats = private["summary"]["per_device"]["line"]
            assert (stats["attempted"], stats["acquired"]) == (2, 1), early_rows
        (other,) = private["rows"]
        assert other["attempt_id"] == OTHER_AID and other["run_counts"] is None

    # M3: when the loaded original verifies AID, a saved acquisition claiming OTHER_AID converts
    # into a conflicting no_counts stub while the verified original keeps the counts.
    saved_other = saved | {"attempt_id": OTHER_AID}
    private = script.build(
        tmp_path, attempts=claims, early_rows=[saved_other], include_unpermitted=True
    )
    stats = private["summary"]["per_device"]["line"]
    assert (stats["attempted"], stats["acquired"]) == (2, 1)
    (first,) = private["rows"]
    assert first["attempt_id"] == AID and first["run_counts"] == early.sha256
    assert first["publication_permitted"] is False
    (other_stub,) = private["early_rows"]
    assert other_stub["attempt_id"] == OTHER_AID and other_stub["run_counts"] is None
    assert "no_counts" in other_stub["ineligible_reasons"]

    # When the loaded original has no attempt_id, saved_other holds the counts and AID stays a stub.
    anon_opts = {k: v for k, v in early.execution.options.items() if k != "attempt_id"}
    anon_early = _hardware(anon_opts)
    anon_dir = tmp_path / "anon_shared"
    _save(anon_dir, anon_early, "run.counts.json")
    anon_claims = [
        _collected(anon_early, attempt_id=AID, publication_permitted=True),
        _collected(anon_early, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    (anon_saved,) = script.build(anon_dir, attempts=anon_claims[:1])["rows"]
    anon_priv = script.build(
        anon_dir,
        attempts=anon_claims,
        early_rows=[anon_saved | {"attempt_id": OTHER_AID}],
        include_unpermitted=True,
    )
    assert _stats(anon_priv, "line") == (2, 1)
    (anon_first,) = anon_priv["rows"]
    assert anon_first["attempt_id"] == AID and anon_first["run_counts"] is None
    assert anon_first["publication_permitted"] is False


def test_copies_of_one_saved_early_row_give_one_row_and_one_acquisition() -> None:
    old = _saved_early()
    for copies in ([old, dict(old)], [old, old | {"publication_permitted": False}]):
        built = script.build(None, early_rows=copies, include_unpermitted=True)
        (kept,) = built["early_rows"]
        assert kept["publication_permitted"] is (copies[1]["publication_permitted"] is True)
        stats = built["summary"]["per_device"]["iqm_garnet"]
        assert (stats["attempted"], stats["acquired"]) == (1, 1)
        assert built["summary"]["distinct_runs"] == 1


@pytest.mark.parametrize(
    ("attempt_id", "linked"),
    [("", False), (" ", False), (MANIFEST, False), ("b" * 64, False), (AID, True)],
    ids=["empty", "blank", "manifest", "bare_hash", "unique_id"],
)
def test_only_a_unique_submission_id_links_a_direct_row_to_its_run(
    bound_run: MeasuredCounts, attempt_id: str, linked: bool
) -> None:
    counts = _with_options(bound_run, attempt_id=attempt_id)
    built = script.row(
        counts,
        _line_profile().compare(counts),
        scheduled_role="scheduled",
        attempt={"status": "collected", "attempt_id": attempt_id},
    )
    assert built["interval_eligible"] is linked, built["ineligible_reasons"]
    assert ("unreconciled_attempt" in built["ineligible_reasons"]) is not linked


# Round 5: duplicate keys, an anonymous saved row, digest case and the attempt's plan ----------


def _duplicated(record: dict[str, Any], key: str, first: Any, second: Any) -> str:
    """The JSON of ``record`` with ``key`` twice, first as ``first`` and then as ``second``."""
    text = json.dumps({k: v for k, v in record.items() if k != key})
    name = json.dumps(key)
    return f"{text[:-1]}, {name}: {json.dumps(first)}, {name}: {json.dumps(second)}}}"


@pytest.mark.parametrize("values", [(False, True), (True, False)], ids=["deny_first", "deny_last"])
def test_an_attempt_record_that_names_a_key_twice_is_an_error(
    tmp_path: Path, values: tuple[bool, bool]
) -> None:
    old = _saved_early(attempt_id=None)
    claim = _claim(old, attempt_id=AID, counts_sha256=old["run_counts"])
    path = tmp_path / "run.attempt.json"
    path.write_text(_duplicated(claim, "publication_permitted", *values), encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="publication_permitted") as caught:
        script.build(tmp_path, early_rows=[old])
    assert str(path) in caught.value.message


def test_an_attempt_record_that_is_not_json_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "run.attempt.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="could not read an attempt record") as caught:
        script.build(tmp_path)
    assert str(path) in caught.value.message


@pytest.mark.parametrize("values", [(False, True), (True, False)], ids=["deny_first", "deny_last"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["list", "table"])
def test_early_rows_that_name_a_key_twice_are_an_error(
    tmp_path: Path, values: tuple[bool, bool], wrapped: bool
) -> None:
    row = _duplicated(_saved_early(), "publication_permitted", *values)
    text = '{"early_rows": [' + row + "]}" if wrapped else "[" + row + "]"
    path = tmp_path / "early.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(NoiseVaultError, match="publication_permitted") as caught:
        script.load_early_rows(path)
    assert str(path) in caught.value.message
    assert script.main(["--early-rows", str(path), "-o", str(tmp_path / "table")]) == 1
    assert not (tmp_path / "table.json").exists()


def _stats(table: dict[str, Any], device: str) -> tuple[int, int]:
    stats = table["summary"]["per_device"][device]
    return stats["attempted"], stats["acquired"]


@pytest.mark.parametrize("saved_id", [AID, None], ids=["saved_first_id", "saved_no_id"])
def test_an_anonymous_saved_row_holds_one_attempt_of_shared_counts(
    tmp_path: Path, bound_run: MeasuredCounts, saved_id: str | None
) -> None:
    # M3: when the loaded original has a verified attempt_id (AID), an anonymous saved copy
    # restores AID while the foreign submission (OTHER_AID) remains a separate no_counts stub.
    named_early = _with_options(bound_run, scheduled_role="early")
    named_dir = tmp_path / "named_orig"
    _save(named_dir, named_early, "run.counts.json")
    named_claims = [
        _collected(named_early, attempt_id=AID, publication_permitted=True),
        _collected(named_early, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    (named_saved,) = script.build(named_dir, attempts=named_claims[:1])["rows"]
    named_saved = named_saved | {"attempt_id": saved_id}
    for attempts in (named_claims, list(reversed(named_claims))):
        priv = script.build(
            named_dir, attempts=attempts, early_rows=[named_saved], include_unpermitted=True
        )
        assert _stats(priv, "line") == (2, 1)
        (other,) = priv["rows"]
        assert other["run_counts"] is None and other["attempt_id"] == OTHER_AID
        (kept_acq,) = priv["early_rows"]
        assert kept_acq["attempt_id"] == AID

    # When the loaded original itself is anonymous, saved_no_id stays ambiguous (J5-A/M3-A) and
    # persists both conflicting named submissions as digest-bearing no_counts stubs in early_rows.
    anon_opts = {k: v for k, v in named_early.execution.options.items() if k != "attempt_id"}
    early = _hardware(anon_opts)
    _save(tmp_path, early, "run.counts.json")
    claims = [
        _collected(early, attempt_id=AID, publication_permitted=True),
        _collected(early, attempt_id=OTHER_AID, publication_permitted=False),
    ]
    (saved,) = script.build(tmp_path, attempts=claims[:1])["rows"]
    saved = saved | {"attempt_id": saved_id}
    tables = [
        script.build(tmp_path, attempts=attempts, early_rows=[saved], include_unpermitted=True)
        for attempts in (claims, list(reversed(claims)))
    ]
    for private in tables:
        assert _stats(private, "line") == (2, 1)
        if saved_id is not None:
            (other,) = private["rows"]
            assert other["run_counts"] is None and other["attempt_id"] == OTHER_AID
            assert len(private["early_rows"]) == 1
        else:
            assert private["rows"] == []
            stub_ids = {
                r["attempt_id"]
                for r in private["early_rows"]
                if "no_counts" in (r.get("ineligible_reasons") or ())
            }
            assert stub_ids == {AID, OTHER_AID}
            acq = next(
                r
                for r in private["early_rows"]
                if "no_counts" not in (r.get("ineligible_reasons") or ())
            )
            assert acq["attempt_id"] is None and acq["linked_attempt_ids"] == sorted(
                [AID, OTHER_AID]
            )
    assert tables[0] == tables[1]
    public = script.build(tmp_path, attempts=claims, early_rows=[saved])
    assert public["rows"] == [] and "early_rows" not in public


@pytest.mark.parametrize("saved_id", [AID, None], ids=["saved_first_id", "saved_no_id"])
def test_an_anonymous_saved_row_without_counts_files_keeps_each_other_known_attempt(
    saved_id: str | None,
) -> None:
    old = _saved_early(attempt_id=saved_id)
    claims = [
        _claim(old, attempt_id=AID, counts_sha256=old["run_counts"], publication_permitted=True),
        _claim(
            old, attempt_id=OTHER_AID, counts_sha256=old["run_counts"], publication_permitted=True
        ),
    ]
    tables = [
        script.build(None, attempts=attempts, early_rows=[old])
        for attempts in (claims, list(reversed(claims)))
    ]
    for public in tables:
        assert _stats(public, "iqm_garnet") == (2, 1)
        assert public["summary"]["distinct_runs"] == 1
        if saved_id is not None:
            (kept,) = public["early_rows"]
            assert kept["run_counts"] == old["run_counts"]
            (other,) = public["rows"]
            assert other["run_counts"] is None
            assert other["attempt_id"] == OTHER_AID
        else:
            assert public["rows"] == []
            stub_ids = {
                r["attempt_id"]
                for r in public["early_rows"]
                if "no_counts" in (r.get("ineligible_reasons") or ())
            }
            assert stub_ids == {AID, OTHER_AID}
    assert tables[0] == tables[1]
    # A single attempt of the run stays the one attempt of the anonymous saved row.
    alone = script.build(None, attempts=claims[:1], early_rows=[old])
    assert _stats(alone, "iqm_garnet") == (1, 1) and alone["rows"] == []


def test_an_anonymous_saved_row_holds_one_of_two_attempts_without_an_id() -> None:
    old = _saved_early(attempt_id=None)
    claims = [
        _claim(old, counts_sha256=old["run_counts"], publication_permitted=True, slot_id=slot)
        for slot in ("A", "B")
    ]
    for attempts in (claims, list(reversed(claims))):
        public = script.build(None, attempts=attempts, early_rows=[old])
        assert _stats(public, "iqm_garnet") == (2, 1)
        # M3-A: both unnamed claimants persist beside the anonymous acquisition in early_rows.
        assert public["rows"] == [] and len(public["early_rows"]) == 3
        reloaded = script.build(None, early_rows=public["early_rows"])
        assert _stats(reloaded, "iqm_garnet") == (2, 1)
        assert reloaded["rows"] == [] and len(reloaded["early_rows"]) == 3


@pytest.mark.parametrize("prefix", ["sha256:", ""], ids=["prefixed", "bare"])
def test_copies_of_a_saved_row_with_digests_in_another_case_give_one_row(prefix: str) -> None:
    old = _saved_early(attempt_id=None)
    upper = prefix + old["run_counts"][7:].upper()
    for copies in ([old, dict(old, counts=upper, run_counts=upper)], [dict(old, run_counts=upper)]):
        built = script.build(None, early_rows=copies)
        (kept,) = built["early_rows"]
        assert kept["run_counts"] == kept["counts"] == old["run_counts"]
        assert _stats(built, "iqm_garnet") == (1, 1)
        assert built["summary"]["distinct_runs"] == 1
    assert script._row_key(old) == script._row_key(dict(old, counts=upper, run_counts=upper))
    assert script._digest(" " + upper + " ") == old["run_counts"]
    assert script._digest("sha256:" + "a" * 63) is None


@pytest.mark.parametrize("reversed_first", [False, True], ids=["original_first", "reversed_first"])
def test_copies_of_an_attempt_with_different_planned_orders_are_contradictory(
    reversed_first: bool,
) -> None:
    planned = [{"name": name, "program_hash": "0" * 64} for name in ("a", "b", "c")]
    original = {"attempt_id": AID, "status": "collected", "planned_circuits": planned}
    edited = original | {"planned_circuits": list(reversed(planned))}
    pair = [edited, original] if reversed_first else [original, edited]
    (merged,) = script._distinct_attempts(pair)
    assert "contradictory_attempt" in merged["ineligible_reasons"]
    (same,) = script._distinct_attempts([original, dict(original)])
    assert "ineligible_reasons" not in same


@pytest.mark.parametrize("edited_first", [False, True], ids=["original_first", "edited_first"])
def test_copies_with_different_program_hashes_or_missing_plan_keep_restrictions(
    edited_first: bool,
) -> None:
    p0 = {"name": "a", "program_hash": "sha256:" + "0" * 64}
    p1 = {"name": "b", "program_hash": "sha256:" + "1" * 64}
    original = {"attempt_id": AID, "status": "collected", "planned_circuits": [p0, p1]}
    swapped = original | {
        "planned_circuits": [
            {"name": "a", "program_hash": p1["program_hash"]},
            {"name": "b", "program_hash": p0["program_hash"]},
        ]
    }
    pair = [swapped, original] if edited_first else [original, swapped]
    (merged,) = script._distinct_attempts(pair)
    assert "contradictory_attempt" in merged["ineligible_reasons"]

    # A copy without a plan never removes another copy's reversed plan.
    no_plan = {"attempt_id": AID, "status": "collected"}
    reversed_plan = {"attempt_id": AID, "status": "collected", "planned_circuits": [p1, p0]}
    pair2 = [reversed_plan, no_plan] if edited_first else [no_plan, reversed_plan]
    (merged2,) = script._distinct_attempts(pair2)
    assert merged2["planned_circuits"] == [p1, p0]

    # Existing pre-counts reasons never erase a contradictory plan merge.
    for prior in ("fit_not_run", "no_counts"):
        x = original | {"ineligible_reasons": [prior]}
        y = swapped | {"ineligible_reasons": [prior]}
        pair_prior = [y, x] if edited_first else [x, y]
        (merged_prior,) = script._distinct_attempts(pair_prior)
        assert "contradictory_attempt" in merged_prior["ineligible_reasons"]
        assert prior in merged_prior["ineligible_reasons"]

    # Partial plans merge hashes per position so a wrong hash in a sparser copy is kept.
    p2 = {"name": "c", "program_hash": "sha256:" + "2" * 64}
    sparse_gap = {
        "attempt_id": AID,
        "status": "collected",
        "planned_circuits": [p0, {"name": "b"}, p2],
    }
    wrong_hash = "sha256:" + "f" * 64
    sparse_wrong = {
        "attempt_id": AID,
        "status": "collected",
        "planned_circuits": ["a", {"name": "b", "program_hash": wrong_hash}, "c"],
    }
    pair3 = [sparse_wrong, sparse_gap] if edited_first else [sparse_gap, sparse_wrong]
    (merged3,) = script._distinct_attempts(pair3)
    assert merged3["planned_circuits"][1]["program_hash"] == wrong_hash
    assert merged3["planned_circuits"][0]["program_hash"] == p0["program_hash"]
    assert merged3["planned_circuits"][2]["program_hash"] == p2["program_hash"]

    # Malformed program hashes mark the merged attempt contradictory and stay in the plan.
    malformed = {
        "attempt_id": AID,
        "status": "collected",
        "planned_circuits": [{"name": "a", "program_hash": {}}, p1],
    }
    pair4 = [malformed, original] if edited_first else [original, malformed]
    (merged4,) = script._distinct_attempts(pair4)
    assert "contradictory_attempt" in merged4["ineligible_reasons"]

    # Uppercase manifest, bare or nv:-prefixed fingerprint, and program digests agree cleanly.
    fp = "a" * 64
    for fp_variant in (fp.upper(), f"nv:{fp}", f"NV:{fp.upper()}"):
        upper_copy = {
            "attempt_id": AID,
            "status": "collected",
            "manifest_sha256": MANIFEST[7:].upper(),
            "profile_fingerprint": fp_variant,
            "planned_circuits": [
                {"name": "a", "program_hash": p0["program_hash"].upper()},
                {"name": "b", "program_hash": p1["program_hash"][7:].upper()},
            ],
        }
        lower_copy = {
            "attempt_id": AID,
            "status": "collected",
            "manifest_sha256": MANIFEST,
            "profile_fingerprint": fp,
            "planned_circuits": [p0, p1],
        }
        pair5 = [upper_copy, lower_copy] if edited_first else [lower_copy, upper_copy]
        (merged5,) = script._distinct_attempts(pair5)
        assert "ineligible_reasons" not in merged5

    # Sole identity fields, capture mismatches, malformed counts, and bad binding/status survive.
    base_copy = {"attempt_id": AID, "status": "collected", "raw_device_sha256": "1" * 64}
    pre_copy = base_copy | {"pre_capture_sha256": "f" * 64}
    (merged_cap,) = script._distinct_attempts(
        [pre_copy, base_copy] if edited_first else [base_copy, pre_copy]
    )
    assert merged_cap["pre_capture_sha256"] == "f" * 64
    assert "contradictory_attempt" in merged_cap["ineligible_reasons"]

    truncated_counts = base_copy | {"counts_sha256": "sha256:" + "a" * 63}
    (merged_trunc,) = script._distinct_attempts(
        [truncated_counts, base_copy] if edited_first else [base_copy, truncated_counts]
    )
    assert "contradictory_attempt" in merged_trunc["ineligible_reasons"]

    bad_binding = base_copy | {"calibration_binding": "unrecognized"}
    good_binding = base_copy | {"calibration_binding": "bound"}
    (merged_bind,) = script._distinct_attempts(
        [bad_binding, good_binding] if edited_first else [good_binding, bad_binding]
    )
    assert merged_bind["calibration_binding"] == "inconclusive"

    bad_status = {"attempt_id": AID, "status": "unrecognized"}
    (merged_stat,) = script._distinct_attempts(
        [bad_status, base_copy] if edited_first else [base_copy, bad_status]
    )
    assert "unreconciled_attempt" in merged_stat["ineligible_reasons"]

    # Single-copy unrecognized status and padded failed/partial status preserve restrictions.
    (single_unk,) = script._distinct_attempts(
        [{"attempt_id": AID, "completion": "complete", "status": "unrecognized"}]
    )
    assert "unreconciled_attempt" in single_unk["ineligible_reasons"]
    (single_pad,) = script._distinct_attempts(
        [{"attempt_id": AID, "status": "collected", "completion": " partial "}]
    )
    assert single_pad["completion"] == "partial"

    # Sole run_counts or counts digest is preserved into counts_sha256 across merges.
    alt_digest = "sha256:" + "e" * 64
    for alt_key in ("run_counts", "counts"):
        alt_copy = base_copy | {alt_key: alt_digest}
        (merged_alt,) = script._distinct_attempts(
            [alt_copy, base_copy] if edited_first else [base_copy, alt_copy]
        )
        assert merged_alt["counts_sha256"] == alt_digest

    # Dual shot requests in one copy and conflicting legacy circuits plans are flagged.
    dual = base_copy | {"requested_shots": 1800, "shots": 10}
    (merged_dual,) = script._distinct_attempts(
        [dual, base_copy] if edited_first else [base_copy, dual]
    )
    assert "contradictory_attempt" in merged_dual["ineligible_reasons"]

    legacy_full = {
        "attempt_id": AID,
        "status": "collected",
        "circuits": [{"name": "a"}, {"name": "b"}],
    }
    legacy_short = {"attempt_id": AID, "status": "collected", "circuits": [{"name": "a"}]}
    (merged_leg,) = script._distinct_attempts(
        [legacy_short, legacy_full] if edited_first else [legacy_full, legacy_short]
    )
    assert "contradictory_attempt" in merged_leg["ineligible_reasons"]
    (merged_mix,) = script._distinct_attempts(
        [legacy_short, original] if edited_first else [original, legacy_short]
    )
    assert "contradictory_attempt" in merged_mix["ineligible_reasons"]

    # Uppercase profile_id matches cleanly across copies without false contradiction.
    up_prof = base_copy | {"profile_id": "IQM_GARNET"}
    lo_prof = base_copy | {"profile_id": "iqm_garnet"}
    (merged_prof,) = script._distinct_attempts(
        [up_prof, lo_prof] if edited_first else [lo_prof, up_prof]
    )
    assert "contradictory_attempt" not in (merged_prof.get("ineligible_reasons") or ())

    # Equivalent scalar and per-circuit shot map merge cleanly while keeping map keys for
    # downstream validation; conflicting maps still flag contradiction.
    scalar_copy = base_copy | {"requested_shots": 1800}
    map_copy = base_copy | {"requested_shots": {"a": 1800, "b": 1800}}
    (merged_shots,) = script._distinct_attempts(
        [map_copy, scalar_copy] if edited_first else [scalar_copy, map_copy]
    )
    assert "contradictory_attempt" not in (merged_shots.get("ineligible_reasons") or ())
    assert merged_shots["requested_shots"] == 1800
    assert merged_shots["shots"] == {"a": 1800, "b": 1800}

    bad_map_copy = base_copy | {"requested_shots": {"a": 1800, "b": 999}}
    (merged_bad_shots,) = script._distinct_attempts(
        [bad_map_copy, scalar_copy] if edited_first else [scalar_copy, bad_map_copy]
    )
    assert "contradictory_attempt" in merged_bad_shots["ineligible_reasons"]


def test_saved_row_validation_rejects_malformed_digests_and_non_string_vendor() -> None:
    valid_digest = "sha256:" + "a" * 64
    base = {"device": "iqm_garnet", "vendor": "iqm", "run_counts": valid_digest}
    assert script._with_digests(base)["run_counts"] == valid_digest
    for key in ("run_counts", "counts"):
        for bad in ("", "x", "sha256:0", "sha256:" + "g" * 64):
            with pytest.raises(NoiseVaultError, match="not a valid SHA-256 digest"):
                script._with_digests(base | {key: bad})
    with pytest.raises(NoiseVaultError, match="vendor"):
        script._with_digests(base | {"vendor": ["iqm"]})
    assert script._parse_utc("2026-12-06T13:00:00Z") == script._parse_utc(
        "2026-12-06T13:00:00+00:00"
    )


def test_normalization_symmetry_no_counts_exclusion_and_saved_copy_id_preservation(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    # R11-5: device and route normalize consistently across merges (matching qualification.py).
    base = {
        "attempt_id": AID,
        "status": "collected",
        "device": "iqm_garnet",
        "route": "braket_program_set",
    }
    alt = {
        "attempt_id": AID,
        "status": "collected",
        "device": "IQM_GARNET",
        "route": " braket_program_set ",
    }
    (merged,) = script._distinct_attempts([base, alt])
    assert "contradictory_attempt" not in (merged.get("ineligible_reasons") or ())

    # R11-5: single malformed manifest_sha256 or series matches duplicate copies on IBM fixture.
    ibm_dir = tmp_path / "ibm_single_vs_dup"
    ibm_dir.mkdir()
    _save(ibm_dir, bound_run, "line.counts.json")
    collected = _collected(bound_run)
    for key in ("manifest_sha256", "series"):
        bad = dict(collected, **{key: "x"})
        for copies in ([bad], [dict(bad), dict(bad)]):
            built = script.build(ibm_dir, attempts=copies)
            assert _counts_of(built) == (1, 0), (key, len(copies))
            assert "contradictory_attempt" in built["rows"][0]["ineligible_reasons"]

    # R11-8a: a saved row marked no_counts adds no acquisition even with a valid digest.
    pending = script.attempt_row(
        {
            "attempt_id": AID,
            "device": "iqm_garnet",
            "vendor": "iqm",
            "scheduled_role": "early",
            "status": "submitted",
            "date": "2026-12-06",
            "run_at": "2026-12-06T13:00:00Z",
            "publication_permitted": True,
        }
    )
    for val in (None, "sha256:" + "a" * 64):
        item = dict(pending, run_counts=val)
        assert script._is_acquired(item) is False
        z = script.build(None, early_rows=[item])
        assert z["summary"]["distinct_runs"] == 0

    # R11-3 (saved copy dedup): unambiguous unique ID on a saved copy survives _unique_rows().
    d = "sha256:" + "b" * 64
    anon_row = _saved_early(run_counts=d, counts=d, attempt_id=None, publication_permitted=True)
    named_row = dict(anon_row, attempt_id=AID)
    rebuilt = script.build(None, early_rows=[anon_row, named_row])
    (kept,) = rebuilt["early_rows"]
    assert kept["attempt_id"] == AID


def test_disputed_saved_ids_legacy_attempts_and_non_displacing_pending_stubs(
    tmp_path: Path, bound_run: MeasuredCounts
) -> None:
    # R12-3: two saved copies with different unique IDs preserve both in linked_attempt_ids across
    # save and reload, clear arbitrary attempt_id, and honor a denial on either ID.
    anon = _saved_early(attempt_id=None)
    copies = [dict(anon, attempt_id=AID), dict(anon, attempt_id=OTHER_AID)]
    for order in (copies, list(reversed(copies))):
        rebuilt = script.build(None, early_rows=order)
        (kept,) = rebuilt["early_rows"]
        assert kept["attempt_id"] is None
        assert kept["linked_attempt_ids"] == sorted([AID, OTHER_AID])
        saved_path = tmp_path / "disputed.json"
        saved_path.write_text(json.dumps(rebuilt), encoding="utf-8")
        reloaded = script.load_early_rows(saved_path)
        for uid in (AID, OTHER_AID):
            deny = {"attempt_id": uid, "status": "submitted", "publication_permitted": False}
            after = script.build(None, early_rows=reloaded, attempts=[deny])
            assert after.get("early_rows", []) == []
            assert after["summary"]["distinct_runs"] == 0

    # Opus R12-3: a raw attempt with a conflicting device never stamps its ID onto a saved row.
    wrong_dev = {
        "attempt_id": "att_" + "e" * 16,
        "device": "ibm_fez",
        "counts_sha256": anon["run_counts"],
        "status": "collected",
    }
    res_wrong = script.build(None, early_rows=[anon], attempts=[wrong_dev])
    assert res_wrong["early_rows"][0]["attempt_id"] is None

    # R12-5: adding one named attempt alongside two distinct unnamed legacy attempts keeps all 3.
    def _legacy_claim(i: int, **extra: Any) -> dict[str, Any]:
        return _claim(
            anon,
            slot_id=str(i),
            planned_at=f"2027-01-0{i}T10:00:00Z",
            counts_sha256=anon["run_counts"],
            publication_permitted=True,
            **extra,
        )

    claims = [_legacy_claim(1), _legacy_claim(2), _legacy_claim(3, attempt_id=AID)]
    for ordered in (claims, list(reversed(claims))):
        inv = script.build(None, early_rows=[anon], attempts=ordered, include_unpermitted=True)
        assert inv["summary"]["per_device"]["iqm_garnet"]["attempted"] == 3

    # R12-6: a saved pending no_counts stub never displaces an arriving live acquisition, while
    # propagating completion and disqualifying restrictions onto it.
    opts = dict(QUALIFIED_OPTIONS, scheduled_role="early", attempt_id=AID)
    completed = _hardware(opts)
    acq_dir = tmp_path / "r12_acq"
    acq_dir.mkdir()
    _save(acq_dir, completed, "c.counts.json")
    pending = script.attempt_row(
        {
            "device": "line",
            "attempt_id": AID,
            "status": "submitted",
            "scheduled_role": "early",
            "publication_permitted": True,
        }
    )
    for early in ([], [pending], [dict(pending, run_counts=completed.sha256)]):
        z = script.build(
            acq_dir, early_rows=early, attempts=[_collected(completed)], include_unpermitted=True
        )
        assert z["summary"]["distinct_runs"] == 1
        assert completed.sha256 in json.dumps(z)
        if early:
            (live_row,) = z["rows"]
            assert live_row["completion"] == "partial"
            assert live_row["interval_eligible"] is False
            assert "incomplete_run" in live_row["ineligible_reasons"]

    # R12-4: two anonymous acquisitions with identical timestamps and different histograms refuse
    # missing-intermediate ambiguity on saved rows and detect histogram conflict on original files.
    left = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"), seed=5)
    right = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"), seed=6)
    pair_dir = tmp_path / "r12_pair"
    pair_dir.mkdir()
    _save(pair_dir, left, "0.counts.json")
    _save(pair_dir, right, "1.counts.json")
    pair_rows = script.build(pair_dir)["rows"]
    mid = left.select([x.name for x in left.circuits[:3]])
    child = mid.select([mid.circuits[0].name])
    d = _with_options(child, publication_permitted=False).to_dict()
    lin = d["execution"]["options"]["lineage"]
    lin["root_counts_sha256"] = right.sha256
    wrong_root_dir = tmp_path / "r12_wrong_root"
    wrong_root_dir.mkdir()
    MeasuredCounts.model_validate(d).save(wrong_root_dir / "child.counts.json")
    with pytest.raises(NoiseVaultError, match="matches multiple runs ambiguously"):
        script.build(wrong_root_dir, early_rows=pair_rows)
    # With original files loaded, circuit histogram evidence directly flags the wrong root.
    _save(wrong_root_dir, left, "0.counts.json")
    _save(wrong_root_dir, right, "1.counts.json")
    with pytest.raises(NoiseVaultError, match="conflicts with matched run"):
        script.build(wrong_root_dir)
    # Intact chain (including intermediate file) unambiguously hides the true parent.
    d_true = _with_options(child, publication_permitted=False).to_dict()
    intact_dir = tmp_path / "r12_intact_chain"
    intact_dir.mkdir()
    mid.save(intact_dir / "mid.counts.json")
    MeasuredCounts.model_validate(d_true).save(intact_dir / "child.counts.json")
    ok = script.build(intact_dir, early_rows=pair_rows)
    assert left.sha256 not in json.dumps(ok) and right.sha256 in json.dumps(ok)

    # Opus N-3: a saved acquisition with digest d1 never holds a live acquisition with digest d2
    # sharing the same attempt_id.
    c_a = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early", attempt_id=AID), seed=5)
    c_b = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early", attempt_id=AID), seed=6)
    dir_a, dir_b = tmp_path / "n3_a", tmp_path / "n3_b"
    dir_a.mkdir()
    dir_b.mkdir()
    _save(dir_a, c_a, "a.counts.json")
    _save(dir_b, c_b, "b.counts.json")
    (saved_a,) = script.build(dir_a)["rows"]
    inv_b = script.build(dir_b, early_rows=[saved_a], include_unpermitted=True)
    assert c_a.sha256 in json.dumps(inv_b) and c_b.sha256 in json.dumps(inv_b)
    assert inv_b["summary"]["distinct_runs"] == 2


def test_stub_dedup_named_holders_legacy_slots_histogram_ids_and_utc_overflow(
    tmp_path: Path,
) -> None:
    # G1: cycle detection in _resolve_root marks cycles cleanly without infinite loops.
    d1, d2 = "sha256:" + "1" * 64, "sha256:" + "2" * 64
    assert script._resolve_root(d1, {d1: d2, d2: d1}) == (None, True)
    assert script._resolve_root(d1, {d1: d2}) == (d2, False)

    # R13-3 (saved-only): a saved acquisition and a matching saved pending stub stay one
    # acquisition and one attempt (whether stub has null digest or matching digest).
    saved = _saved_early()
    pending = script.attempt_row(
        _claim(saved, status="submitted", attempt_id=AID, publication_permitted=True)
    )
    for digest in (None, saved["run_counts"]):
        z_saved = script.build(None, early_rows=[saved, dict(pending, run_counts=digest)])
        assert _stats(z_saved, "iqm_garnet") == (1, 1), digest
        assert z_saved["early_rows"][0]["run_counts"] == saved["run_counts"]
        assert z_saved["early_rows"][0]["completion"] == "partial"

    # R13-4: an unmatched named saved acquisition never consumes a different named submission.
    second = _claim(
        saved, attempt_id=OTHER_AID, counts_sha256=saved["run_counts"], publication_permitted=True
    )
    first = dict(second, attempt_id=AID)
    for claims in ([second], [first, second], [dict(second, status="failed")]):
        z_named = script.build(None, early_rows=[saved], attempts=claims, include_unpermitted=True)
        assert _stats(z_named, "iqm_garnet") == (2, 1), claims
        assert [r["attempt_id"] for r in z_named["rows"]] == [OTHER_AID]

    # R13-5: legacy failed attempts differing only in slot_id stay distinct in summary counts.
    for slots, want_n in ((("A", "A"), 1), (("A", "B"), 2)):
        claims = [
            _claim(saved, status="failed", slot_id=s, manifest_sha256="a" * 64) for s in slots
        ]
        z_slots = script.build(None, attempts=claims, include_unpermitted=True)
        assert len(z_slots["rows"]) == want_n
        assert _stats(z_slots, "iqm_garnet") == (want_n, 0)

    # R13-6: a nested selection whose circuit histogram contradicts the loaded original never
    # stamps its submission ID onto the saved row of that original.
    opts = dict(QUALIFIED_OPTIONS, scheduled_role="early")
    left = _hardware(opts, seed=5)
    right = _hardware(dict(opts, attempt_id=OTHER_AID), seed=6)
    assert left.circuits[0].counts != right.circuits[0].counts
    link_dir = tmp_path / "r13_hist_link"
    link_dir.mkdir()
    _save(link_dir, left, "left.counts.json")
    pair = script.build(link_dir)["rows"]
    names = [c.name for c in right.circuits]
    part_data = right.select(names[:3]).select(names[:1]).to_dict()
    part_data["execution"]["options"]["lineage"]["root_counts_sha256"] = left.sha256
    MeasuredCounts.model_validate(part_data).save(link_dir / "part.counts.json")
    z_hist = script.build(link_dir, early_rows=pair)
    assert z_hist["early_rows"][0]["attempt_id"] is None

    # R13-7 (UTC overflow): extreme out-of-range UTC offsets return None rather than crashing.
    for extreme in ("0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"):
        assert script._parse_utc(extreme) is None
        bad_ts_att = _claim(
            saved, attempt_id=AID, counts_sha256=saved["run_counts"], run_at=extreme
        )
        z_utc = script.build(None, early_rows=[dict(saved, attempt_id=None)], attempts=[bad_ts_att])
        assert z_utc["early_rows"][0]["attempt_id"] is None


def test_r14_stub_links_raw_parity_copy_merging_legacy_ids_and_numerics(
    tmp_path: Path,
) -> None:
    # R14-1: reconciling a digest-bearing stub preserves its restriction link in linked_attempt_ids
    # (never promoting into attempt_id) so a reload + ID-only denial hides the saved acquisition,
    # even when the stub itself lacks publication permission.
    saved = _saved_early(interval_eligible=False)
    digest = saved["run_counts"]
    for stub_perm in (True, None):
        pending = script.attempt_row(
            _claim(saved, attempt_id=AID, status="submitted", publication_permitted=stub_perm)
        )
        stub = dict(pending, run_counts=digest)
        deny = {"attempt_id": AID, "status": "submitted", "publication_permitted": False}
        for uid in (None, "sha256:" + "a" * 64, OTHER_AID, AID):
            pair = [dict(saved, attempt_id=uid), stub]
            first = script.build(None, early_rows=pair)
            acq_row = next(
                r
                for r in first["early_rows"]
                if r.get("run_counts") == digest
                and "no_counts" not in (r.get("ineligible_reasons") or ())
            )
            assert acq_row["attempt_id"] == uid
            reload_path = tmp_path / f"r14_1_{stub_perm}_{str(uid)[:6]}.json"
            reload_path.write_text(json.dumps(first), encoding="utf-8")
            later = script.build(
                None, early_rows=script.load_early_rows(reload_path), attempts=[deny]
            )
            assert later["summary"]["count_1_vendors"] == 0
            assert digest not in json.dumps(later)
            together = script.build(None, early_rows=pair, attempts=[deny])
            assert together["summary"]["count_1_vendors"] == 0

    # R14-4: contradictory source/device_type in saved rows raises NoiseVaultError.
    with pytest.raises(NoiseVaultError, match="conflicting source"):
        script.build(
            None, early_rows=[dict(saved, device_type="simulator", publication_permitted=None)]
        )
    with pytest.raises(NoiseVaultError, match="conflicting source"):
        script.build(None, early_rows=[dict(saved, source="simulated", device_type="qpu")])

    # R14-5: raw attempts and saved attempt_row stubs produce identical results, and a different
    # named submission (OTHER_AID) never contaminates saved AID even when duplicated as a stub.
    base_claim = _claim(saved, attempt_id=AID, counts_sha256=digest, publication_permitted=True)
    for status in ("failed", "submitted", "collected"):
        raw = dict(base_claim, status=status)
        z_raw = script.build(None, early_rows=[saved], attempts=[raw])
        z_sav = script.build(None, early_rows=[saved, script.attempt_row(raw)])
        assert z_raw["summary"] == z_sav["summary"], status
        assert z_raw.get("early_rows") == z_sav.get("early_rows"), status
    other_fail = dict(base_claim, attempt_id=OTHER_AID, status="failed")
    for extra in ([], [script.attempt_row(other_fail)]):
        z_diff = script.build(
            None, early_rows=[saved, *extra], attempts=[other_fail], include_unpermitted=True
        )
        assert _stats(z_diff, "iqm_garnet") == (2, 1)
        acq = next(r for r in z_diff["early_rows"] if r.get("run_counts") == digest)
        assert acq["completion"] == "complete"

    # R14-6 & Opus R14-3 & Consistency Checks 1/2: merging duplicate saved acquisitions preserves
    # neutral null permission, worst role, worst hardware Class C (suppressing stats), stripped
    # padded/invalid completion, and deterministic reason ordering.
    trial = dict(saved, scheduled_role="trial")
    class_c = dict(
        saved,
        evidence_class="C",
        ineligible_reasons=["class_c_origin"],
        p_value=None,
        gates=dict(saved["gates"], low=None, high=None),
        readout=dict(saved["readout"], low=None, high=None),
    )
    for pair in ([saved, trial], [trial, saved]):
        z_tr = script.build(None, early_rows=pair)
        assert z_tr["summary"]["count_1_vendors"] == 0
        assert z_tr["early_rows"][0]["scheduled_role"] == "trial"
        assert "contradictory_attempt" in z_tr["early_rows"][0]["ineligible_reasons"]
    for pair in ([saved, class_c], [class_c, saved]):
        z_cc = script.build(None, early_rows=pair)
        kept = z_cc["early_rows"][0]
        assert kept["evidence_class"] == "C" and kept["p_value"] is None
        assert kept["gates"]["low"] is None and kept["readout"]["high"] is None
    z_null = script.build(None, early_rows=[saved, dict(saved, publication_permitted=None)])
    assert z_null["summary"]["count_1_vendors"] == 1
    z_pad = script.build(None, early_rows=[saved, dict(saved, completion=" failed ")])
    assert z_pad["early_rows"][0]["completion"] == "failed"
    assert z_pad["summary"]["count_1_vendors"] == 0
    z_bogus = script.build(
        None,
        early_rows=[dict(saved, completion="bogus"), dict(saved, completion="complete")],
        include_unpermitted=True,
    )
    assert z_bogus["early_rows"][0]["completion"] == "bogus"
    assert "unreconciled_attempt" in z_bogus["early_rows"][0]["ineligible_reasons"]
    r_copies = [
        dict(saved, ineligible_reasons=[r])
        for r in ("unreconciled_attempt", "contradictory_attempt")
    ]
    assert (
        script.build(None, early_rows=r_copies)["early_rows"][0]["ineligible_reasons"]
        == script.build(None, early_rows=r_copies[::-1])["early_rows"][0]["ineligible_reasons"]
    )

    # R14-8: slotless legacy attempt keeps the historical substitute ID (omitting null/blank slot).
    legacy = _claim(saved, status="failed", manifest_sha256="a" * 64, publication_permitted=True)
    old_payload = {
        "device": legacy["device"],
        "date": legacy["date"],
        "planned_at": None,
        "route": legacy["route"],
        "manifest": "sha256:" + "a" * 64,
        "attempt": None,
    }
    old_id = (
        "sha256:" + hashlib.sha256(json.dumps(old_payload, sort_keys=True).encode()).hexdigest()
    )
    assert script.attempt_row(legacy)["attempt_id"] == old_id
    assert script.attempt_row(dict(legacy, slot_id=None))["attempt_id"] == old_id
    assert script.attempt_row(dict(legacy, slot_id="   "))["attempt_id"] == old_id
    z_leg = script.build(
        None,
        early_rows=[dict(script.attempt_row(legacy), attempt_id=old_id)],
        attempts=[legacy],
        include_unpermitted=True,
    )
    assert _stats(z_leg, "iqm_garnet") == (1, 0)

    # H5: invalid/overflowing numeric fields (including dispersion) raise NoiseVaultError cleanly.
    for bad_fields in (
        {"p_value": 10**400},
        {"dispersion": 10**400},
        {"gates": {"factor": 10**400}},
        {"p_value": True},
        {"tvd_profile": float("nan")},
    ):
        with pytest.raises(NoiseVaultError):
            script.build(None, early_rows=[dict(saved, **bad_fields)])

    # H2 direct row() & _merge_evidence normalized UTC run_at checks.
    hw_opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    hw = _hardware(hw_opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    res = _line_profile().compare(hw)
    id_only_foreign = {k: v for k, v in _collected(hw).items() if k != "counts_sha256"} | {
        "device": "ibm_fez",
        "publication_permitted": True,
    }
    direct_foreign = script.row(hw, res, scheduled_role="scheduled", attempt=id_only_foreign)
    assert direct_foreign.get("publication_permitted") is not True
    id_only_bad_ts = {k: v for k, v in _collected(hw).items() if k != "counts_sha256"} | {
        "run_at": "2020-01-01T00:00:00Z",
        "publication_permitted": True,
    }
    direct_ts = script.row(hw, res, scheduled_role="scheduled", attempt=id_only_bad_ts)
    assert direct_ts.get("publication_permitted") is not True
    assert "contradictory_attempt" in direct_ts["ineligible_reasons"]
    ts_dir = tmp_path / "h2_merge_ts"
    ts_dir.mkdir()
    _save(ts_dir, hw, "hw.counts.json")
    same_ts_base = _collected(hw, attempt_id=AID, publication_permitted=True)
    z_same_ts = script.build(
        ts_dir,
        attempts=[
            dict(same_ts_base, run_at="2025-05-01T12:00:00Z"),
            dict(same_ts_base, run_at="2025-05-01T14:00:00+02:00"),
        ],
    )
    assert z_same_ts["rows"][0]["interval_eligible"] is True
    z_diff_ts = script.build(
        ts_dir,
        attempts=[
            dict(same_ts_base, run_at="2025-05-01T12:00:00Z"),
            dict(same_ts_base, run_at="2025-05-01T13:00:00Z"),
        ],
    )
    assert z_diff_ts["rows"][0]["interval_eligible"] is False
    assert "contradictory_attempt" in z_diff_ts["rows"][0]["ineligible_reasons"]


def test_r15_group_links_pending_stubs_anonymous_ambiguity_ibm_perm_and_direct_checks(
    tmp_path: Path,
) -> None:
    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(z), encoding="utf-8")
        return script.load_early_rows(p)

    saved = _saved_early(interval_eligible=False)
    digest = saved["run_counts"]
    claim_a = _claim(saved, attempt_id=AID, publication_permitted=True)
    stub_a = script.attempt_row(claim_a)
    deny_b = {"attempt_id": OTHER_AID, "status": "submitted", "publication_permitted": False}

    # R15-1 (A1): dropping a stub with linked_attempt_ids=[A, B] preserves B on the saved
    # acquisition so a reload + denial of B hides the run.
    pair_a1 = [saved, dict(stub_a, linked_attempt_ids=[AID, OTHER_AID])]
    first_a1 = script.build(None, early_rows=pair_a1)
    assert OTHER_AID in (first_a1["early_rows"][0].get("linked_attempt_ids") or ())
    later_a1 = script.build(None, early_rows=_reload(first_a1, "a1"), attempts=[deny_b])
    assert later_a1["summary"]["count_1_vendors"] == 0 and digest not in json.dumps(later_a1)

    # R15-5 (A2): contradictory source/device_type on raw attempts without permission stay private,
    # and conflicting copies keep hardware classification + contradictory_attempt.
    for src, kind in (("hardware", "qpu"), ("hardware", "simulator"), ("simulated", "qpu")):
        raw_bad = dict(
            claim_a, source=src, device_type=kind, status="submitted", publication_permitted=None
        )
        z_a2 = script.build(None, attempts=[raw_bad])
        assert z_a2["rows"] == []
    z_a2_priv = script.build(
        None,
        attempts=[
            dict(claim_a, source="hardware", device_type="qpu", status="submitted"),
            dict(claim_a, source="simulated", device_type="simulator", status="submitted"),
        ],
        include_unpermitted=True,
    )
    assert z_a2_priv["rows"][0]["source"] == "hardware"
    assert z_a2_priv["rows"][0]["device_type"] == "qpu"
    assert "contradictory_attempt" in z_a2_priv["rows"][0]["ineligible_reasons"]

    # R15-8 (A3) & Opus R15-2: two conflicting named submissions on an anonymous saved acquisition
    # stay (2, 1) with measured completion preserved in both ID orders and across repeated reloads.
    stub_one = dict(stub_a, run_counts=digest)
    stub_two = dict(
        script.attempt_row(dict(claim_a, attempt_id=OTHER_AID, status="failed")),
        run_counts=digest,
    )
    for uid in (None, AID):
        for idx, order in enumerate(([stub_one, stub_two], [stub_two, stub_one])):
            z1 = script.build(None, early_rows=[dict(saved, attempt_id=uid), *order])
            z2 = script.build(None, early_rows=_reload(z1, f"a3_{uid}_{idx}_1"))
            z3 = script.build(None, early_rows=_reload(z2, f"a3_{uid}_{idx}_2"))
            for z in (z1, z2, z3):
                assert _stats(z, "iqm_garnet") == (2, 1)
                assert z["summary"]["count_1_vendors"] == 1
    for fail_id, ok_id in ((AID, OTHER_AID), (OTHER_AID, AID)):
        raw_f = dict(claim_a, attempt_id=fail_id, counts_sha256=digest, status="failed")
        raw_ok = dict(claim_a, attempt_id=ok_id, counts_sha256=digest, status="collected")
        z_r1 = script.build(
            None, early_rows=[dict(saved, attempt_id=None)], attempts=[raw_f, raw_ok]
        )
        z_r2 = script.build(None, early_rows=_reload(z_r1, f"r15_2_{fail_id}"))
        assert _stats(z_r1, "iqm_garnet") == (2, 1) and _stats(z_r2, "iqm_garnet") == (2, 1)

    # R15-9 (A4): a saved pending stub merges an incoming raw failure before counts arrive.
    raw_fail = dict(claim_a, status="failed")
    mixed_a4 = script.build(None, attempts=[raw_fail], early_rows=[stub_a])
    assert mixed_a4["early_rows"][0]["completion"] == "failed"
    later_a4 = script.build(None, early_rows=[saved, *_reload(mixed_a4, "a4")])
    assert later_a4["early_rows"][0]["completion"] == "failed"
    assert later_a4["summary"]["count_1_vendors"] == 0

    # R15-10 (C & A5): permission-only record with no status keeps historical IBM runs complete,
    # and sparse saved/raw stubs without a role preserve an acquisition's known cohort.
    ibm_rows = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")
    d0 = ibm_rows[0]["run_counts"]
    for atts in (
        [],
        [{"counts_sha256": d0, "publication_permitted": True}],
        [{"counts_sha256": d0, "status": "collected", "publication_permitted": True}],
    ):
        z_ibm = script.build(None, early_rows=ibm_rows, attempts=atts)
        r0 = next(r for r in z_ibm["early_rows"] if r.get("run_counts") == d0)
        assert z_ibm["summary"]["distinct_runs"] == 8 and r0["completion"] == "complete"
    sparse = {"attempt_id": AID, "status": "submitted", "publication_permitted": True}
    z_sp_raw = script.build(None, early_rows=[saved], attempts=[sparse])
    z_sp_sav = script.build(None, early_rows=[saved, script.attempt_row(sparse)])
    assert z_sp_raw["early_rows"][0]["scheduled_role"] == "early"
    assert z_sp_sav["early_rows"][0]["scheduled_role"] == "early"
    assert (
        z_sp_raw["summary"]["count_1_vendors"] == 1 and z_sp_sav["summary"]["count_1_vendors"] == 1
    )
    z_perm_only = script.build(
        None, early_rows=[saved], attempts=[{"attempt_id": AID, "publication_permitted": True}]
    )
    assert z_perm_only["early_rows"][0]["completion"] == "complete"

    # A6 & A7: single Class C copy suppresses p_value/bounds; overflowing simulated_with raises.
    desc_one = dict(saved, evidence_class="C", ineligible_reasons=["class_c_origin"])
    z_a6 = script.build(None, early_rows=[desc_one])
    assert (
        z_a6["early_rows"][0]["p_value"] is None and z_a6["early_rows"][0]["gates"]["low"] is None
    )
    for bad_sim in (
        {"gates": 10**400, "readout": 1.1},
        {"gates": "bad", "readout": 1.1},
        {"gates": True, "readout": 1.1},
    ):
        sim_row = dict(saved, source="simulated", device_type="simulator", simulated_with=bad_sim)
        with pytest.raises(NoiseVaultError):
            script.build(None, early_rows=[sim_row])

    # D: direct row() reconciles attempt scheduled_role and rejects simulator-labeled ID-only perms.
    hw_opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    hw = _hardware(hw_opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    res = _line_profile().compare(hw)
    id_only_hw = {k: v for k, v in _collected(hw).items() if k != "counts_sha256"}
    r_trial = script.row(
        hw, res, scheduled_role="scheduled", attempt=id_only_hw | {"scheduled_role": "trial"}
    )
    assert (
        r_trial["scheduled_role"] == "trial"
        and "contradictory_attempt" in r_trial["ineligible_reasons"]
    )
    for bad_kind in (
        {"source": "hardware", "device_type": "simulator"},
        {"source": "simulated", "device_type": "simulator"},
    ):
        r_kind = script.row(hw, res, scheduled_role="scheduled", attempt=id_only_hw | bad_kind)
        assert r_kind.get("publication_permitted") is not True


def test_private_stub_preserves_denial_and_collision_digests_across_reloads(
    tmp_path: Path,
) -> None:
    hist_row = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    d = hist_row["run_counts"]
    base = {
        "attempt_id": AID,
        "status": "collected",
        "device": hist_row["device"],
        "scheduled_role": "early",
        "route": "ibm_open",
        "publication_permitted": True,
    }
    stub = script.attempt_row(base)
    deny = dict(base, counts_sha256=d, publication_permitted=False)
    failed = dict(deny, status="failed")
    for idx, (saved, raw) in enumerate(
        [([stub], [deny]), ([stub, dict(script.attempt_row(failed), counts_sha256=d)], [])]
    ):
        first = script.build(None, early_rows=saved, attempts=raw, include_unpermitted=True)
        (kept,) = first["early_rows"]
        assert kept["publication_permitted"] is False
        assert kept.get("counts_sha256") == d
        assert kept.get("linked_counts_sha256") is None
        assert kept["counts"] is None and kept["run_counts"] is None
        out = tmp_path / f"priv_{idx}.json"
        out.write_bytes(script.write(first, out, "T")[out])
        reloaded = script.build(None, early_rows=[hist_row, *script.load_early_rows(out)])
        direct = script.build(None, early_rows=[hist_row, *saved], attempts=raw)
        for z in (direct, reloaded):
            assert d not in json.dumps(z)
            assert hist_row["device"] not in script.markdown(z, "T")
            assert z["summary"]["distinct_runs"] == 0

    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    att = {
        "attempt_id": AID,
        "status": "collected",
        "device": "line",
        "scheduled_role": "scheduled",
    }
    stub2 = script.attempt_row(att)
    other = dict(att, counts_sha256="4" * 64)
    perm = dict(att, publication_permitted=True)
    priv = script.build(None, early_rows=[stub2], attempts=[other], include_unpermitted=True)
    folder = tmp_path / "r16_1_col"
    _save(folder, c, "run.counts.json")
    for rows, attempts in (([stub2], [other, perm]), (priv["early_rows"], [perm])):
        z = script.build(folder, early_rows=rows, attempts=attempts)
        assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == (0, 0)


def test_saved_acquisition_preserves_secondary_restriction_digest_across_reloads() -> None:
    s = _saved_early(interval_eligible=False)
    x = "sha256:" + "4" * 64
    a = _claim(s, attempt_id=AID, publication_permitted=True)
    stub = dict(script.attempt_row(a), run_counts=s["run_counts"], counts_sha256=x)
    copy = dict(s, completion="partial", counts_sha256=x)
    deny = {"counts_sha256": x, "publication_permitted": False}
    for is_stub, extra in ((True, stub), (False, copy)):
        for private in (True, False):
            rows = [s, extra]
            first = script.build(None, early_rows=rows, include_unpermitted=private)
            if is_stub:
                assert _stats(first, s["device"]) == (2, 1)
                kept = next(r for r in first["early_rows"] if r.get("counts") == s["counts"])
            else:
                (kept,) = first["early_rows"]
            assert x in kept.get("linked_counts_sha256", [])
            assert "contradictory_attempt" in kept["ineligible_reasons"]
            for bucket in (rows, first["early_rows"]):
                z = script.build(None, early_rows=bucket, attempts=[deny])
                assert z["summary"]["distinct_runs"] == 0
                assert "iqm_garnet" not in script.markdown(z, "T")


def test_simulator_labels_never_override_hardware_evidence_across_merges(tmp_path: Path) -> None:
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "early", "attempt_id": AID})
    folder = tmp_path / "hw_sim"
    _save(folder, c, "run.counts.json")
    (hw_row,) = script.build(folder, include_unpermitted=True)["rows"]
    sim_row = dict(hw_row, source="simulated", device_type="simulator")
    for early in ([], [hw_row], [sim_row], [hw_row, sim_row]):
        z = script.build(folder, early_rows=early)
        assert c.sha256 not in json.dumps(z)
        assert "| `line` |" not in script.markdown(z, "T")
    a_hw = _collected(c, source="hardware", device_type="qpu")
    a_sim = dict(a_hw, source="simulated", device_type="simulator")
    stub_sim = script.attempt_row(a_sim)
    assert script.build(None, attempts=[a_hw, a_sim])["rows"] == []
    z_stub = script.build(None, early_rows=[stub_sim], attempts=[a_hw])
    assert z_stub.get("early_rows", []) == []
    z_priv = script.build(None, early_rows=[stub_sim], attempts=[a_hw], include_unpermitted=True)
    assert z_priv["early_rows"][0]["source"] == "hardware"
    assert z_priv["early_rows"][0]["device_type"] == "qpu"
    assert "contradictory_attempt" in z_priv["early_rows"][0]["ineligible_reasons"]


def test_anonymous_original_with_conflicting_claims_keeps_identity_and_permissions_separate(
    tmp_path: Path,
) -> None:
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "early"})
    folder = tmp_path / "anon_perm"
    _save(folder, c, "run.counts.json")
    base = _collected(c, publication_permitted=True)
    (saved_row,) = script.build(folder, attempts=[base])["rows"]
    saved_anon = [dict(saved_row, attempt_id=None)]
    for bad_id, ok_id in ((AID, OTHER_AID), (OTHER_AID, AID)):
        bad_att = _collected(c, attempt_id=bad_id, status="failed", completion="failed")
        ok_att = dict(base, attempt_id=ok_id)
        for src_folder, private, want_stats, want_bad in (
            (None, False, (1, 1), []),
            (folder, False, (1, 1), []),
            (folder, True, (2, 1), [("failed", None)]),
        ):
            z = script.build(
                src_folder,
                attempts=[bad_att, ok_att],
                early_rows=saved_anon,
                include_unpermitted=private,
            )
            assert _stats(z, "line") == want_stats
            assert z["summary"]["per_device"]["line"]["permitted"] == 1
            got_bad = [
                (v["completion"], v.get("publication_permitted"))
                for v in z["early_rows"]
                if v.get("attempt_id") == bad_id
            ]
            assert got_bad == want_bad
            acqs = [v for v in z["early_rows"] if v.get("counts")]
            assert len(acqs) == 1 and acqs[0]["attempt_id"] is None

    # Opus R16-4: public persisted stubs never expose the digest of an unpermitted saved run,
    # while private output preserves the full link.
    s = _saved_early(interval_eligible=False)
    d = s["run_counts"]
    unperm_anon = dict(s, attempt_id=None, publication_permitted=None)
    claims = [
        _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True),
        _claim(
            s, attempt_id=OTHER_AID, counts_sha256=d, status="failed", publication_permitted=True
        ),
    ]
    for count in (1, 2):
        pub = script.build(None, early_rows=[unperm_anon], attempts=claims[:count])
        assert d not in json.dumps(pub)
    priv = script.build(None, early_rows=[unperm_anon], attempts=claims, include_unpermitted=True)
    assert d in json.dumps(priv) and _stats(priv, "iqm_garnet") == (2, 1)


def test_named_original_reconciles_own_claim_without_duplicating_beside_unnamed_claim(
    tmp_path: Path,
) -> None:
    c = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "early", "attempt_id": AID})
    failed = _collected(c, status="failed", completion="failed", publication_permitted=True)
    unnamed = {
        k: v for k, v in _collected(c, publication_permitted=True).items() if k != "attempt_id"
    }
    folder = tmp_path / "named_unnamed"
    _save(folder, c, "run.counts.json")
    for recs, want in (([failed], (1, 0)), ([failed, unnamed], (2, 0))):
        z = script.build(folder, attempts=recs, include_unpermitted=True)
        assert _stats(z, "line") == want
        own_rows = [r for r in z["rows"] if r.get("attempt_id") == AID]
        assert len(own_rows) == 1
        assert own_rows[0]["completion"] == "failed" and bool(own_rows[0]["counts"])


def test_restriction_only_linked_attempt_ids_never_suppress_sole_claimant_failure() -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a = _claim(s, attempt_id=AID, status="failed", publication_permitted=True)
    stub = dict(script.attempt_row(a), counts_sha256=s["run_counts"])
    for ids in ([], [OTHER_AID]):
        z = script.build(None, early_rows=[s, dict(stub, linked_attempt_ids=ids)])
        assert _stats(z, "iqm_garnet") == (1, 0)
        assert z["summary"]["count_1_vendors"] == 0
        assert z["early_rows"][0]["completion"] == "failed"


def test_nested_split_parent_selection_physical_id_and_declared_lineage_metadata(
    tmp_path: Path,
) -> None:
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    parent = c.select([v.name for v in c.circuits[:2]])
    valid = parent.split(0.5, seed=2)[0]
    bad_dict = c.split(0.5, seed=2)[0].to_dict()
    lin = bad_dict["execution"]["options"]["lineage"]
    actual = {k: lin[k] for k in ("program_hashes", "circuit_roles") if k in lin}
    lin.update(valid.to_dict()["execution"]["options"]["lineage"])
    lin.update(actual)
    wrong = MeasuredCounts.model_validate(bad_dict)
    perm = {"attempt_id": AID, "status": "collected", "publication_permitted": True}

    d_split = tmp_path / "split_parent"
    _save(d_split, c, "run.counts.json")
    parent.save(d_split / "parent.counts.json")
    for obj, want in ((valid, (1, 1)), (wrong, (0, 0))):
        obj.save(d_split / "part.counts.json")
        z = script.build(d_split, attempts=[perm])
        assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == want

    # Wrong-half selection never supplies a physical attempt_id while keeping denial link.
    c_early = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "early"})
    left, right = c_early.split(0.5, seed=1)
    cname = c_early.circuits[0].name
    bad_sel_data = _with_options(left.select([cname]), attempt_id=AID).to_dict()
    bad_sel_data["circuits"][0] = right.select([cname]).to_dict()["circuits"][0]
    bad_sel = MeasuredCounts.model_validate(bad_sel_data)
    d_sel = tmp_path / "wrong_half_id"
    _save(d_sel, c_early, "run.counts.json")
    saved = script.build(d_sel)["rows"]
    for idx, obj in enumerate((left, right, bad_sel)):
        obj.save(d_sel / f"{idx}.counts.json")
    z_sel = script.build(d_sel, early_rows=saved)
    assert z_sel["early_rows"][0]["attempt_id"] is None
    assert AID in z_sel["early_rows"][0].get("linked_attempt_ids", [])
    after_fail = script.build(
        None, early_rows=z_sel["early_rows"], attempts=[{"attempt_id": AID, "status": "failed"}]
    )
    assert after_fail["early_rows"][0]["completion"] == "complete"
    assert after_fail["summary"]["distinct_runs"] == 1
    after_deny = script.build(
        None,
        early_rows=z_sel["early_rows"],
        attempts=[{"attempt_id": AID, "publication_permitted": False}],
    )
    assert after_deny["summary"]["distinct_runs"] == 0

    # Declared selected_circuits and program_hashes must match actual circuits when present.
    d_meta = tmp_path / "declared_meta"
    _save(d_meta, c, "run.counts.json")
    c0 = c.circuits[0].name
    for key, value in (
        ("selected_circuits", [c.circuits[1].name]),
        ("program_hashes", {c0: "sha256:" + "4" * 64}),
    ):
        sel = c.select([c0]).to_dict()
        sel["execution"]["options"]["lineage"][key] = value
        MeasuredCounts.model_validate(sel).save(d_meta / "part.counts.json")
        z_meta = script.build(d_meta, attempts=[perm])
        assert (z_meta["summary"]["distinct_runs"], z_meta["summary"]["count_2_devices"]) == (0, 0)


def test_saved_stubs_preserve_unspecified_role_and_status_markers_until_explicit_evidence(
    tmp_path: Path,
) -> None:
    s = _saved_early(interval_eligible=False)
    a = _claim(s, attempt_id=AID, publication_permitted=True)
    sparse = {k: v for k, v in a.items() if k != "scheduled_role"}
    pending = script.attempt_row(sparse)
    assert pending.get("scheduled_role_unspecified") is True
    merged_pending = script.build(None, early_rows=[pending], attempts=[a])
    assert merged_pending["early_rows"][0]["scheduled_role"] == "early"
    assert "scheduled_role_unspecified" not in merged_pending["early_rows"][0]
    perm_only = {"attempt_id": AID, "publication_permitted": True}
    perm_stub = script.attempt_row(perm_only)
    assert perm_stub.get("status_unspecified") is True
    assert perm_stub.get("scheduled_role_unspecified") is True
    for early, atts in (
        ([s, pending], [a]),
        ([s, *merged_pending["early_rows"]], []),
        ([s], [perm_only]),
        ([s, perm_stub], []),
    ):
        z = script.build(None, early_rows=early, attempts=atts)
        (kept,) = z["early_rows"]
        assert kept["completion"] == "complete" and kept["scheduled_role"] == "early"
        assert z["summary"]["count_1_vendor_names"] == ["iqm"]

    # Explicitly supplied incomplete_run stays restrictive even without status/completion.
    explicit_inc = dict(perm_only, ineligible_reasons=["incomplete_run"])
    inc_stub = script.attempt_row(explicit_inc)
    assert "status_unspecified" not in inc_stub
    z_inc = script.build(None, early_rows=[s, inc_stub])
    assert z_inc["early_rows"][0]["completion"] == "failed"

    # Saved-row reader rejects invalid counts_sha256, linked_counts_sha256, and forged markers.
    bad_path = tmp_path / "bad_early.json"
    for key in ("run_counts", "counts", "counts_sha256"):
        bad_path.write_text(json.dumps([dict(s, **{key: ["bad"]})]), encoding="utf-8")
        assert script.main(["--early-rows", str(bad_path), "-o", str(tmp_path / "out")]) == 1
    for forged in (
        dict(s, status_unspecified=True),
        dict(s, scheduled_role_unspecified=True),
        dict(script.attempt_row(a), status_unspecified=True),
        dict(script.attempt_row(a), scheduled_role_unspecified=True),
        dict(s, linked_counts_sha256=["not-a-digest"]),
    ):
        with pytest.raises(NoiseVaultError):
            script._with_digests(forged)


def test_single_copy_qualification_main_only_device_totals_spares_and_contradictory_summaries() -> (
    None
):
    partial_sched = _saved_early(scheduled_role="scheduled", completion="partial")
    for count in (1, 2):
        z = script.build(None, early_rows=[partial_sched] * count)
        assert z["summary"]["per_device"]["iqm_garnet"]["qualified"] == 0
        assert z["summary"]["count_2_devices"] == 0
        assert script.summary_counts([partial_sched] * count)["count_2_devices"] == 0
    complete_early_sched = script.build(
        None, early_rows=[dict(partial_sched, completion="complete")]
    )
    assert complete_early_sched["summary"]["per_device"]["iqm_garnet"]["qualified"] == 0
    assert complete_early_sched["summary"]["count_2_devices"] == 0

    # Two spare submissions claiming an anonymous spare acquisition give attempted=2, spare=2.
    anon_spare = dict(partial_sched, scheduled_role="spare", completion="complete", attempt_id=None)
    claims = [
        _claim(
            anon_spare,
            attempt_id=uid,
            counts_sha256=partial_sched["run_counts"],
            publication_permitted=True,
        )
        for uid in (AID, OTHER_AID)
    ]
    z_spare = script.build(None, early_rows=[anon_spare], attempts=claims)
    dev_stats = z_spare["summary"]["per_device"]["iqm_garnet"]
    assert (dev_stats["attempted"], dev_stats["spare"]) == (2, 2)

    # Contradictory hardware/simulator stays rejected on direct summary calls for any copy count.
    bad = _saved_early(device_type="simulator", interval_eligible=False)
    for rows in ([bad], [bad, bad], [dict(bad, evidence_class="C")]):
        assert script.summary_counts(rows)["count_1_vendors"] == 0


def _load_site_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_site_test", ROOT / "scripts" / "build_site.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hardware_evidence_reconciles_across_different_ids_and_omitted_source_stays_simulated(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R17-1: hardware measurement evidence reconciles across different IDs and anonymous originals
    # even beside a matching simulator stub so unpermitted hardware never leaks under a sim label.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_named = _hardware(opts | {"scheduled_role": "early", "attempt_id": AID})
    d_named = tmp_path / "r17_1_named"
    _save(d_named, c_named, "run.counts.json")
    (orig_named,) = script.build(d_named, include_unpermitted=True)["rows"]
    for uid in (AID, OTHER_AID):
        sim_copy = dict(orig_named, source="simulated", device_type="simulator", attempt_id=uid)
        pub = script.build(d_named, early_rows=[sim_copy])
        assert c_named.sha256 not in json.dumps(pub)
        assert "| `line` |" not in script.markdown(pub, "T")
        priv = script.build(d_named, early_rows=[sim_copy], include_unpermitted=True)
        for row_p in priv["rows"] + priv.get("early_rows", []):
            assert row_p["source"] == "hardware" and row_p["device_type"] == "qpu"
    c_anon = _hardware(opts | {"scheduled_role": "early"})
    d_anon = tmp_path / "r17_1_anon"
    _save(d_anon, c_anon, "run.counts.json")
    (orig_anon,) = script.build(d_anon, include_unpermitted=True)["rows"]
    sim_labels = {"attempt_id": OTHER_AID, "source": "simulated", "device_type": "simulator"}
    sim_row = dict(orig_anon, **sim_labels)
    sim_stub = script.attempt_row(_collected(c_anon, **sim_labels))
    for saved_in in ([sim_row], [sim_row, sim_stub]):
        pub_a = script.build(d_anon, early_rows=saved_in)
        assert c_anon.sha256 not in json.dumps(pub_a)

    # R17-2: a sparse permission-only record with omitted source/device_type sets
    # source_unspecified and never turns a simulated measurement into a hardware score.
    demo_row = json.loads((ROOT / "docs" / "realism" / "demo.json").read_text(encoding="utf-8"))[
        "rows"
    ][0]
    perm_only = {"counts_sha256": demo_row["run_counts"], "publication_permitted": True}
    perm_stub = script.attempt_row(perm_only)
    assert perm_stub.get("source_unspecified") is True
    for sim_base in (
        demo_row,
        dict(
            demo_row,
            scheduled_role="early",
            publication_permitted=True,
            ineligible_reasons=["no_held_out_split"],
        ),
    ):
        for saved_in, raw_in in (
            ([sim_base], []),
            ([sim_base], [perm_only]),
            ([sim_base, perm_stub], []),
        ):
            z = script.build(None, early_rows=saved_in, attempts=raw_in)
            assert [v["source"] for v in z.get("early_rows", [])] == ["simulated"]
            assert z["summary"]["count_1_vendor_names"] == []
            assert site.hardware_status(z)["count1"] == []

    # Duplicate stubs: source_unspecified yields to explicit simulated or hardware in either order,
    # and forged source_unspecified markers are rejected by the saved-row validator.
    unspec_s = script.attempt_row(
        {"attempt_id": AID, "status": "collected", "device": "line", "publication_permitted": True}
    )
    sim_s = script.attempt_row(
        {
            "attempt_id": AID,
            "status": "collected",
            "device": "line",
            "source": "simulated",
            "device_type": "simulator",
            "publication_permitted": True,
        }
    )
    for pair in ([unspec_s, sim_s], [sim_s, unspec_s]):
        z_dup = script.build(None, early_rows=pair, include_unpermitted=True)
        (kept,) = z_dup["early_rows"]
        assert (kept["source"], kept["device_type"]) == ("simulated", "simulator")
        assert "source_unspecified" not in kept
        assert "contradictory_attempt" not in kept.get("ineligible_reasons", [])
    for bad_marker in (
        _saved_early(source_unspecified=True),
        dict(sim_s, source_unspecified=True),
        dict(unspec_s, source_unspecified="yes"),
        dict(unspec_s, has_invalid_counts_claim="yes"),
    ):
        with pytest.raises(NoiseVaultError):
            script.build(None, early_rows=[bad_marker])


def test_live_hardware_class_c_strips_inference_on_first_build_and_reload(tmp_path: Path) -> None:
    # R17-3: filtered simulation upgraded to hardware strips p_value and bounds immediately.
    profile = _line_profile()
    sim = simulate(profile, suite(profile), shots=400, seed=5, run_at=RUN_AT)
    c = _with_options(
        sim, scheduled_role="scheduled", attempt_id=AID, filtered=True, publication_permitted=True
    )
    hw = _collected(c, source="hardware", device_type="qpu", publication_permitted=True)
    _save(tmp_path, c, "run.counts.json")
    for raw_in, saved_in in (([hw], []), ([], [script.attempt_row(hw)])):
        z = script.build(tmp_path, attempts=raw_in, early_rows=saved_in)
        (live_r,) = z["rows"]
        (reload_r,) = script.build(None, early_rows=[live_r])["early_rows"]
        for v in (live_r, reload_r):
            assert (v["source"], v["device_type"], v["evidence_class"]) == ("hardware", "qpu", "C")
            assert v["p_value"] is None and v["interval_eligible"] is False
            for axis in ("gates", "readout"):
                assert (
                    v[axis]["low"] is None and v[axis]["high"] is None and v[axis]["bound"] is None
                )


def test_raw_copy_restriction_links_and_malformed_claims_survive_private_reload(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R17-4: second raw copy's linked_counts_sha256 and linked_attempt_ids survive private reload.
    hist_row = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    d = hist_row["run_counts"]
    base = {"attempt_id": AID, "device": hist_row["device"], "status": "collected"}
    stub = script.attempt_row(base)
    raw_d = [
        dict(base, publication_permitted=False, linked_counts_sha256=[x])
        for x in ("sha256:" + "0" * 64, d)
    ]
    priv_d = script.build(None, early_rows=[stub], attempts=raw_d, include_unpermitted=True)
    (kept_d,) = priv_d["early_rows"]
    assert kept_d["publication_permitted"] is False
    assert d in kept_d.get("linked_counts_sha256", [])
    p_d = tmp_path / "r17_4_d.json"
    p_d.write_bytes(script.write(priv_d, p_d, "T")[p_d])
    reloaded_d = script.load_early_rows(p_d)
    for rows_in, atts_in in (([stub], raw_d), (reloaded_d, [])):
        out = script.build(None, early_rows=[hist_row, *rows_in], attempts=atts_in)
        assert d not in json.dumps(out)
        assert hist_row["device"] not in script.markdown(out, "T")
        assert site.hardware_status(out)["early"] == 0

    target = _saved_early(attempt_id=OTHER_AID, publication_permitted=True)
    raw_uid = [
        dict(base, publication_permitted=False, linked_attempt_ids=["att_" + "0" * 16]),
        dict(base, publication_permitted=False, linked_attempt_ids=[OTHER_AID]),
    ]
    priv_uid = script.build(None, early_rows=[stub], attempts=raw_uid, include_unpermitted=True)
    (kept_uid,) = priv_uid["early_rows"]
    assert OTHER_AID in kept_uid.get("linked_attempt_ids", [])
    for rows_in, atts_in in (([target, stub], raw_uid), ([target, kept_uid], [])):
        out_u = script.build(None, early_rows=rows_in, attempts=atts_in)
        assert target["run_counts"] not in json.dumps(out_u)

    # R17-5: a malformed counts_sha256 sets has_invalid_counts_claim and keeps blocking ID-only
    # permission after private reload (both pending stub and live row), while exact digest works.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    att = {
        "attempt_id": AID,
        "status": "collected",
        "scheduled_role": "scheduled",
        "device": "line",
    }
    stub_c = script.attempt_row(att)
    perm_id = dict(att, publication_permitted=True)
    perm_exact = dict(att, counts_sha256=c.sha256, publication_permitted=True)
    folder = tmp_path / "r17_5"
    _save(folder, c, "run.counts.json")
    for digest in ("4" * 64, "bad"):
        raw_m = dict(att, counts_sha256=digest)
        first = script.build(None, early_rows=[stub_c], attempts=[raw_m], include_unpermitted=True)
        if digest == "bad":
            assert first["early_rows"][0].get("has_invalid_counts_claim") is True
        for rows_in, atts_in in (([stub_c], [raw_m, perm_id]), (first["early_rows"], [perm_id])):
            z = script.build(folder, early_rows=rows_in, attempts=atts_in)
            assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == (0, 0)
        z_exact = script.build(folder, early_rows=first["early_rows"], attempts=[perm_exact])
        # Q3-A: both a conflicting same-ID digest and a malformed claim flag contradictory_attempt
        # on exact-digest publication (Count 1 = 1, Count 2 = 0, matching all-raw input).
        assert (z_exact["summary"]["distinct_runs"], z_exact["summary"]["count_2_devices"]) == (
            1,
            0,
        )
    priv_live = script.build(
        folder, attempts=[dict(att, counts_sha256="bad")], include_unpermitted=True
    )
    saved_live = priv_live["rows"] + priv_live.get("early_rows", [])
    assert any(r.get("has_invalid_counts_claim") is True for r in saved_live)
    z_live_reload = script.build(None, early_rows=saved_live, attempts=[perm_id])
    assert z_live_reload["summary"]["distinct_runs"] == 0


def test_historical_exception_excludes_stubs_and_secondary_counts_scrubs_private_digests() -> None:
    # R17-6: unpermitted stubs referencing a historical IBM digest never inherit default permission.
    hist_row = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    claims = [
        {
            "attempt_id": "att_" + k * 16,
            "counts_sha256": hist_row["run_counts"],
            "status": "failed",
            "device": "private_device",
            "route": "ibm_open",
            "scheduled_role": "early",
        }
        for k in ("a", "c")
    ]
    for saved_in, raw_in in (
        ([], claims),
        ([hist_row], claims),
        ([hist_row], claims[:1]),
        ([hist_row, script.attempt_row(claims[0])], []),
    ):
        z = script.build(None, early_rows=saved_in, attempts=raw_in)
        kept = z["rows"] + z.get("early_rows", [])
        assert sum(v.get("device") == "private_device" for v in kept) == 0
        assert "private_device" not in script.markdown(z, "T")

    # R17-7: conflicting secondary counts (including forged fit_on='train') flags contradictory and
    # scrubs private acquisition digests from public JSON while preserving them privately.
    x = "sha256:" + "4" * 64
    private = _saved_early(attempt_id=OTHER_AID, counts=x, run_counts=x, publication_permitted=None)
    for extra in (
        {"counts_sha256": x},
        {"linked_counts_sha256": [x]},
        {"counts": x},
        {"fit_on": "train", "counts": x},
    ):
        public = _saved_early(**extra)
        z_pub = script.build(None, early_rows=[public, private])
        assert x not in json.dumps(z_pub), extra
        assert "contradictory_attempt" in z_pub["early_rows"][0]["ineligible_reasons"]
        z_priv = script.build(None, early_rows=[public, private], include_unpermitted=True)
        assert x in json.dumps(z_priv), extra


def test_pending_stub_direct_claim_and_verified_original_id_survive_reloads(tmp_path: Path) -> None:
    site = _load_site_module()
    # R17-8: pending stub retains its unique direct failure in counts_sha256 (separate from
    # linked_counts_sha256) so later anonymous counts fail across both raw and saved paths.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a = _claim(s, attempt_id=AID, publication_permitted=True)
    stub = script.attempt_row(a)
    failure = dict(a, counts_sha256=s["run_counts"], status="failed")
    for rows_in, raw_in in (([stub], [failure]), ([stub, script.attempt_row(failure)], [])):
        first = script.build(None, early_rows=rows_in, attempts=raw_in, include_unpermitted=True)
        (kept,) = first["early_rows"]
        assert kept["completion"] == "failed"
        assert kept.get("counts_sha256") == s["run_counts"]
        assert kept.get("linked_counts_sha256") is None
        for bucket, data in ((rows_in, raw_in), ([kept], [])):
            z = script.build(None, early_rows=[s, *bucket], attempts=data)
            assert _stats(z, s["device"]) == (1, 0)
            assert site.hardware_status(z)["count1"] == []

    # R17-9: verified original ID survives beside a foreign failure on both named and anonymous
    # saved copies and across reload without the original counts file.
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early", attempt_id=AID))
    other = _collected(
        c, attempt_id=OTHER_AID, status="failed", completion="failed", publication_permitted=True
    )
    folder = tmp_path / "r17_9"
    _save(folder, c, "run.counts.json")
    (live_row,) = script.build(folder)["rows"]
    for uid in (AID, None):
        first_z = script.build(
            folder,
            early_rows=[dict(live_row, attempt_id=uid)],
            attempts=[other],
            include_unpermitted=True,
        )
        reloaded_z = script.build(
            None, early_rows=first_z["early_rows"], attempts=[other], include_unpermitted=True
        )
        for tab in (first_z, reloaded_z):
            assert _stats(tab, "line") == (2, 1)
            pairs = sorted(
                (v.get("attempt_id"), v["completion"])
                for v in tab["rows"] + tab.get("early_rows", [])
            )
            assert pairs == [(AID, "complete"), (OTHER_AID, "failed")]


def test_subset_lineage_rejects_inconsistent_split_root_source_and_normalizes_program_hashes(
    tmp_path: Path,
) -> None:
    # R17-10A: split label without split digests, analytical subset as declared root, source
    # mismatch, nested selection split mismatch, grafted split metadata, and normalized hashes.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    n0, n1 = c.circuits[0].name, c.circuits[1].name
    left, right = c.split(0.4, seed=1)
    parent = c.select([n0, n1])
    perm = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    f_a = tmp_path / "r17_10a"
    _save(f_a, c, "run.counts.json")
    for idx, part in enumerate((left, right, parent)):
        part.save(f_a / f"{idx}.counts.json")
    leaf = left.select([n0]).to_dict()
    lin = leaf["execution"]["options"]["lineage"]
    expected = [(1, 1), (0, 0), (0, 0), (0, 0), (0, 0), (1, 1)]
    for step, want in enumerate(expected):
        if step == 1:
            lin["partition"] = "second"
        elif step == 2:
            del lin["split_counts_sha256"], lin["split_other_partition_sha256"]
        elif step == 3:
            leaf = parent.select([n0]).to_dict()
            leaf["execution"]["options"]["lineage"]["root_counts_sha256"] = parent.sha256
        elif step == 4:
            leaf = parent.select([n0]).to_dict()
            leaf["source"] = "simulated"
        elif step == 5:
            leaf = parent.select([n0]).to_dict()
            ph = leaf["execution"]["options"]["lineage"]["program_hashes"]
            ph[n0] = ph[n0].removeprefix("sha256:").upper()
        MeasuredCounts.model_validate(leaf).save(f_a / "leaf.counts.json")
        z = script.build(f_a, attempts=[perm])
        assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == want, step

    # Nested selection of a split (valid, wrong partition, stripped split digests) and grafted
    # split metadata on a non-split selection.
    sel1 = left.select([n0, n1])
    sel2 = sel1.select([n0])
    sel1.save(f_a / "sel1.counts.json")
    sel2.save(f_a / "leaf.counts.json")
    z_nested = script.build(f_a, attempts=[perm])
    assert (z_nested["summary"]["distinct_runs"], z_nested["summary"]["count_2_devices"]) == (1, 1)
    bad_sel2 = sel2.to_dict()
    del bad_sel2["execution"]["options"]["lineage"]["split_counts_sha256"]
    del bad_sel2["execution"]["options"]["lineage"]["split_other_partition_sha256"]
    MeasuredCounts.model_validate(bad_sel2).save(f_a / "leaf.counts.json")
    z_bad_nested = script.build(f_a, attempts=[perm])
    assert (
        z_bad_nested["summary"]["distinct_runs"],
        z_bad_nested["summary"]["count_2_devices"],
    ) == (0, 0)
    grafted = parent.select([n0]).to_dict()
    grafted["execution"]["options"]["lineage"].update(
        {
            "split_id": left.execution.options["lineage"]["split_id"],
            "partition": "first",
            "split_fraction": 0.4,
            "split_seed": 1,
            "split_counts_sha256": left.sha256,
            "split_other_partition_sha256": right.sha256,
        }
    )
    MeasuredCounts.model_validate(grafted).save(f_a / "leaf.counts.json")
    z_grafted = script.build(f_a, attempts=[perm])
    assert (z_grafted["summary"]["distinct_runs"], z_grafted["summary"]["count_2_devices"]) == (
        0,
        0,
    )

    # R17-10B: tampered split-selection cannot supply a physical ID even after stripping digests,
    # and a simulated subset cannot supply an ID to a saved hardware original.
    c_early = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"))
    left_e = c_early.split(0.4, seed=1)[0]
    data_e = _with_options(left_e.select([c_early.circuits[0].name]), attempt_id=AID).to_dict()
    data_e["execution"]["options"]["lineage"]["partition"] = "second"
    f_b = tmp_path / "r17_10b"
    _save(f_b, c_early, "run.counts.json")
    saved_e = script.build(f_b)["rows"]
    left_e.save(f_b / "left.counts.json")
    for strip in (False, True):
        if strip:
            del data_e["execution"]["options"]["lineage"]["split_counts_sha256"]
            del data_e["execution"]["options"]["lineage"]["split_other_partition_sha256"]
        MeasuredCounts.model_validate(data_e).save(f_b / "leaf.counts.json")
        z_b = script.build(f_b, early_rows=saved_e)
        assert z_b["early_rows"][0]["attempt_id"] is None
        later_b = script.build(
            None, early_rows=z_b["early_rows"], attempts=[{"attempt_id": AID, "status": "failed"}]
        )
        assert later_b["summary"]["distinct_runs"] == 1
    f_src = tmp_path / "r17_10_src"
    f_src.mkdir()
    sub_sim = _with_options(c_early.select([c_early.circuits[0].name]), attempt_id=AID).to_dict()
    sub_sim["source"] = "simulated"
    MeasuredCounts.model_validate(sub_sim).save(f_src / "sub.counts.json")
    z_src = script.build(f_src, early_rows=saved_e)
    assert z_src["early_rows"][0]["attempt_id"] is None


def test_explicit_reasons_singular_plural_and_output_parity_across_json_markdown_site(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R17-11: explicit incomplete_run (plural & singular, raw & saved) and explicit unknown_cohort
    # stay restrictive and never get cleared by unspecified-field markers.
    s = _saved_early(interval_eligible=False)
    a = {"attempt_id": AID, "publication_permitted": True}
    for extra in (
        {"ineligible_reasons": ["incomplete_run"]},
        {"ineligible_reason": "incomplete_run"},
    ):
        inc = dict(a, **extra)
        for rows_in, atts_in in (
            ([s], [inc]),
            ([s], [a, inc]),
            ([s, script.attempt_row(inc)], []),
        ):
            z = script.build(None, early_rows=rows_in, attempts=atts_in)
            assert z["early_rows"][0]["completion"] == "failed"
            assert _stats(z, s["device"]) == (1, 0)
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled", attempt_id=AID))
    folder = tmp_path / "r17_11"
    _save(folder, c, "run.counts.json")
    omitted_stub = script.attempt_row(a)
    assert omitted_stub.get("scheduled_role_unspecified") is True
    z_ok = script.build(folder, early_rows=[omitted_stub], attempts=[_collected(c)])
    assert z_ok["rows"][0]["ineligible_reasons"] == []
    assert z_ok["summary"]["count_2_devices"] == 1
    for coh_extra in (
        {"ineligible_reasons": ["unknown_cohort"]},
        {"ineligible_reason": "unknown_cohort"},
    ):
        coh_stub = script.attempt_row(dict(a, **coh_extra))
        assert "scheduled_role_unspecified" not in coh_stub
        z_coh = script.build(folder, early_rows=[coh_stub], attempts=[_collected(c)])
        assert "unknown_cohort" in z_coh["rows"][0]["ineligible_reasons"]
        assert z_coh["summary"]["count_2_devices"] == 0

    # R17-12: JSON summary, JSON row flag, Markdown label (including direct markdown()), and site
    # all agree on linked_counts_sha256, conflicting counts_sha256, and single/double invalid class.
    for links, want_q in (([], True), (["sha256:" + "4" * 64], False)):
        z_l = script.build(folder, attempts=[_collected(c, linked_counts_sha256=links)])
        assert z_l["rows"][0]["interval_eligible"] is want_q
        assert z_l["summary"]["count_2_devices"] == int(want_q)
        assert ("| qualified |" in script.markdown(z_l, "T")) is want_q
        assert site.hardware_status(z_l)["count2Devices"] == int(want_q)
    for extra in ({"evidence_class": "invalid"}, {"counts_sha256": "4" * 64}):
        r_bad = _saved_early(scheduled_role="scheduled", **extra)
        for n in (1, 2):
            built_bad = script.build(None, early_rows=[r_bad] * n)
            row_out = built_bad["early_rows"][0]
            if extra.get("evidence_class") == "invalid":
                assert row_out["evidence_class"] == "C" and row_out["p_value"] is None
            assert row_out["interval_eligible"] is False
            assert script.summary_counts([r_bad] * n)["count_2_devices"] == 0
            assert site.hardware_status({"rows": [r_bad] * n})["count2Devices"] == 0
            assert "| qualified |" not in script.markdown(
                {"rows": [r_bad] * n, "early_rows": []}, "T"
            )


def test_anonymous_ambiguity_matches_across_live_saved_public_private_and_reloads(
    tmp_path: Path,
) -> None:
    # R17-13 & Opus R17-1: raw vs saved permitted claim on anonymous spare gives identical totals.
    c_spare = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="spare"))
    bad = _collected(c_spare, attempt_id=AID, status="failed", completion="failed")
    ok = _collected(c_spare, attempt_id=OTHER_AID, publication_permitted=True)
    unnamed_ok = {k: v for k, v in ok.items() if k != "attempt_id"}
    vis_bad = dict(bad, publication_permitted=True)
    f_spare = tmp_path / "r17_13"
    _save(f_spare, c_spare, "run.counts.json")
    for saved_in, raw_in, want_pub, want_priv in (
        ([], [bad, ok], (1, 1, 1), (2, 1, 2)),
        ([script.attempt_row(ok)], [bad], (1, 1, 1), (2, 1, 2)),
        ([], [vis_bad, unnamed_ok], (2, 1, 2), (2, 1, 2)),
        ([], [ok, unnamed_ok], (2, 1, 2), (2, 1, 2)),
    ):
        for priv, want in ((False, want_pub), (True, want_priv)):
            z = script.build(
                f_spare, attempts=raw_in, early_rows=saved_in, include_unpermitted=priv
            )
            st = z["summary"]["per_device"]["line"]
            assert (st["attempted"], st["acquired"], st["spare"]) == want

    # Opus R17-2 (M3-A): live form, saved form, and reloads agree on IDs, completion, and totals
    # for A+unnamed, A failed+unnamed, and unnamed ok+unnamed failed.
    opts_e = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_early = _hardware(opts_e | {"scheduled_role": "early"})
    f_early = tmp_path / "opus_r17_2"
    _save(f_early, c_early, "run.counts.json")
    claim_ok = _collected(c_early, attempt_id=AID, publication_permitted=True)
    claim_fail = _collected(
        c_early, attempt_id=AID, status="failed", completion="failed", publication_permitted=True
    )
    u_ok = {k: v for k, v in claim_ok.items() if k != "attempt_id"}
    u_fail = dict(u_ok, status="failed", completion="failed")
    (acq_base,) = script.build(f_early, attempts=[claim_ok])["rows"]
    saved_anon = [dict(acq_base, attempt_id=None)]

    def _sig(tab: dict[str, Any]) -> tuple[tuple[int, int, int], list[tuple[str | None, str, str]]]:
        st = tab["summary"]["per_device"]["line"]
        items = sorted(
            (
                (
                    r.get("attempt_id"),
                    r["completion"],
                    "stub" if "no_counts" in (r.get("ineligible_reasons") or ()) else "acq",
                )
                for r in tab["rows"] + tab.get("early_rows", [])
            ),
            key=lambda x: (x[0] or "", x[1], x[2]),
        )
        return (st["attempted"], st["acquired"], st["permitted"]), items

    for claims_in in ([claim_ok, u_ok], [claim_fail, u_ok], [u_ok, u_fail]):
        live = script.build(f_early, attempts=claims_in, include_unpermitted=True)
        saved = script.build(
            None, early_rows=saved_anon, attempts=claims_in, include_unpermitted=True
        )
        reloaded = script.build(None, early_rows=saved["early_rows"], include_unpermitted=True)
        assert _sig(live) == _sig(saved) == _sig(reloaded)
        assert _sig(live)[0] == (2, 1, 1)
        assert any(
            aid is None and comp == "complete" and kind == "acq"
            for aid, comp, kind in _sig(live)[1]
        )


def test_replacement_stub_preserves_secondary_denials_and_multi_direct_claims_ignore_sort_order(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R18-1: converting a conflicting saved acquisition (B != orig A) preserves secondary denials
    # from counts_sha256, counts, and linked_counts_sha256 across private save and reload.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    hist = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    d_hist = hist["run_counts"]
    folder = tmp_path / "r18_1"
    _save(folder, c, "run.counts.json")
    (orig_r,) = script.build(folder, include_unpermitted=True)["rows"]
    for idx, key in enumerate(("counts_sha256", "counts", "linked_counts_sha256")):
        foreign_acq = dict(
            orig_r,
            attempt_id=OTHER_AID,
            publication_permitted=False,
            **{key: [d_hist] if key.startswith("linked") else d_hist},
        )
        priv = script.build(folder, early_rows=[foreign_acq], include_unpermitted=True)
        out_p = tmp_path / f"r18_1_priv_{idx}.json"
        out_p.write_bytes(script.write(priv, out_p, "R")[out_p])
        reloaded = script.load_early_rows(out_p)
        assert d_hist in json.dumps(reloaded)
        for rows_in in ([foreign_acq], reloaded):
            pub = script.build(None, early_rows=[hist, *rows_in])
            assert d_hist not in json.dumps(pub)
            assert site.hardware_status(pub)["early"] == 0

    # R18-8 & N1: multi-direct-claim stubs store extra direct claims in extra_counts_sha256
    # regardless of lexicographical digest sort order, and public scrubbing promotes remaining
    # non-private direct digests into counts_sha256.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a = _claim(s, attempt_id=AID, publication_permitted=True)
    f = dict(a, status="failed", counts_sha256=s["run_counts"])
    for other_d in ("sha256:" + "4" * 64, "sha256:" + "e" * 64):
        raw = [f, dict(a, counts_sha256=other_d)]
        pending = script.build(
            None, early_rows=[script.attempt_row(a)], attempts=raw, include_unpermitted=True
        )
        (stub_p,) = pending["early_rows"]
        assert {stub_p["counts_sha256"], *stub_p.get("extra_counts_sha256", ())} == {
            s["run_counts"],
            other_d,
        }
        assert stub_p.get("linked_counts_sha256") is None
        for rows_in, claims_in in (([s], raw), ([s, stub_p], [])):
            z = script.build(None, early_rows=rows_in, attempts=claims_in)
            assert _stats(z, s["device"]) == (2, 0)
            assert site.hardware_status(z)["count1"] == []

    d_priv, d_pub = "sha256:" + "4" * 64, "sha256:" + "e" * 64
    priv_acq = _saved_early(
        attempt_id=OTHER_AID, counts=d_priv, run_counts=d_priv, publication_permitted=None
    )
    pub_acq = _saved_early(
        attempt_id=AID, counts=d_pub, run_counts=d_pub, publication_permitted=True
    )
    multi = script.attempt_row(
        {
            "attempt_id": "att_" + "9" * 16,
            "device": "line",
            "status": "failed",
            "publication_permitted": True,
            "counts_sha256": d_priv,
        },
        extra_digests={d_pub},
    )
    z_scrub = script.build(None, early_rows=[priv_acq, pub_acq, multi])
    kept_m = next(r for r in z_scrub["early_rows"] if r.get("attempt_id") == "att_" + "9" * 16)
    assert kept_m["counts_sha256"] == d_pub and "extra_counts_sha256" not in kept_m
    assert d_priv not in json.dumps(z_scrub)


def test_raw_linked_ids_direct_row_parity_and_malformed_claim_identity(tmp_path: Path) -> None:
    # R18-2: raw attempts carrying linked_attempt_ids join collision checks identically to stubs.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    a = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    x = "sha256:" + "4" * 64
    folder = tmp_path / "r18_2"
    _save(folder, c, "run.counts.json")
    for dig in (x, "bad"):
        other = {
            "attempt_id": OTHER_AID,
            "counts_sha256": dig,
            "linked_attempt_ids": [AID],
            "status": "collected",
            "device": "line",
        }
        z_raw = script.build(folder, attempts=[a, other])
        z_sav = script.build(folder, attempts=[a], early_rows=[script.attempt_row(other)])
        assert (z_raw["summary"]["distinct_runs"], z_raw["summary"]["count_2_devices"]) == (0, 0)
        assert (z_sav["summary"]["distinct_runs"], z_sav["summary"]["count_2_devices"]) == (0, 0)

    # R18-3 & N1: direct row() matches build() on has_invalid_counts_claim and linked_counts_sha256,
    # and an exact digest never overrides a conflicting unique submission ID.
    result = _line_profile().compare(c)
    for extra in ({"has_invalid_counts_claim": True}, {"linked_counts_sha256": [x]}):
        for claim, want_perm, want_totals in (
            (a, None, (0, 0)),
            (dict(a, counts_sha256=c.sha256), True, (1, 0)),
        ):
            raw = dict(claim, **extra)
            direct_r = script.row(c, result, scheduled_role="scheduled", attempt=raw)
            built_z = script.build(folder, attempts=[raw])
            assert direct_r.get("publication_permitted") is want_perm
            assert direct_r["interval_eligible"] is False
            assert script.summary_counts([direct_r])["count_2_devices"] == 0
            assert (
                built_z["summary"]["distinct_runs"],
                built_z["summary"]["count_2_devices"],
            ) == want_totals
    foreign_exact = script.row(
        c,
        result,
        scheduled_role="scheduled",
        attempt=dict(
            attempt_id=OTHER_AID,
            counts_sha256=c.sha256,
            status="collected",
            publication_permitted=True,
        ),
    )
    assert foreign_exact.get("publication_permitted") is None

    # R18-17: persisted has_invalid_counts_claim=True blocks physical ID assignment just like a
    # live malformed digest.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    base_claim = _claim(s, counts_sha256=s["run_counts"], attempt_id=AID)
    for extra, want_aid, want_runs in (
        ({}, AID, 0),
        ({"device": "other"}, None, 1),
        ({"has_invalid_counts_claim": True}, None, 1),
        ({"counts": "bad"}, None, 1),
    ):
        first = script.build(
            None, early_rows=[s], attempts=[dict(base_claim, **extra)], include_unpermitted=True
        )
        (kept,) = first["early_rows"]
        assert kept.get("attempt_id") == want_aid
        later = script.build(
            None, early_rows=[kept], attempts=[{"attempt_id": AID, "status": "failed"}]
        )
        assert later["summary"]["distinct_runs"] == want_runs


def test_explicit_hardware_evidence_foreign_saved_claims_and_missing_stub_devices(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R18-4: explicit hardware evidence on a foreign direct claim hides a simulated measurement
    # across all four live/saved and raw/stub combinations.
    prof = _line_profile()
    sim = simulate(prof, suite(prof), shots=400, seed=5, run_at=RUN_AT)
    c_sim = _with_options(sim, scheduled_role="early", attempt_id=AID)
    hw_b = _collected(c_sim, attempt_id=OTHER_AID, source="hardware", device_type="qpu")
    f_sim = tmp_path / "r18_4"
    _save(f_sim, c_sim, "run.counts.json")
    (r_sim,) = script.build(f_sim)["rows"]
    for folder_in, rows_in, raw_in in (
        (f_sim, [], [hw_b]),
        (f_sim, [script.attempt_row(hw_b)], []),
        (None, [r_sim], [hw_b]),
        (None, [r_sim, script.attempt_row(hw_b)], []),
    ):
        z = script.build(folder_in, early_rows=rows_in, attempts=raw_in)
        assert c_sim.sha256 not in json.dumps(z)
        assert "| `line` |" not in script.markdown(z, "R")

    # Opus R18-1: all four forms of a foreign claim on a named original flag contradictory_attempt.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_hw = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    perm = _collected(c_hw, publication_permitted=True)
    foreign = _collected(c_hw, attempt_id=OTHER_AID)
    f_op = tmp_path / "opus_r18_1"
    _save(f_op, c_hw, "run.counts.json")
    (r_hw,) = script.build(f_op, include_unpermitted=True)["rows"]
    converted = script.build(
        f_op,
        early_rows=[dict(r_hw, attempt_id=OTHER_AID)],
        attempts=[perm],
        include_unpermitted=True,
    )["early_rows"]
    for saved_in, raw_in in (
        ([], [perm, foreign]),
        ([script.attempt_row(foreign)], [perm]),
        ([dict(r_hw, attempt_id=OTHER_AID)], [perm]),
        (converted, [perm]),
    ):
        z_pub = script.build(f_op, early_rows=saved_in, attempts=raw_in)
        z_priv = script.build(f_op, early_rows=saved_in, attempts=raw_in, include_unpermitted=True)
        assert _stats(z_priv, "line") == (2, 1)
        assert "contradictory_attempt" in z_pub["rows"][0]["ineligible_reasons"]
        assert z_pub["summary"]["count_2_devices"] == 0
        assert site.hardware_status(z_pub)["count2Devices"] == 0

    # R18-16: stubs omitting device resolve their device from an unambiguous primary digest so
    # live+raw, saved+raw, and saved+saved all give {'line': (2, 1, 2)}.
    c_sp = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="spare"))
    a_sp = _collected(c_sp, attempt_id=AID, publication_permitted=True)
    b_sp = dict(a_sp, attempt_id=OTHER_AID)
    del a_sp["device"], b_sp["device"]
    f_sp = tmp_path / "r18_16"
    _save(f_sp, c_sp, "run.counts.json")
    (s_sp,) = script.build(f_sp)["rows"]
    for folder_in, rows_in, raw_in in (
        (f_sp, [], [a_sp, b_sp]),
        (None, [s_sp], [a_sp, b_sp]),
        (None, [s_sp, script.attempt_row(a_sp), script.attempt_row(b_sp)], []),
    ):
        z_sp = script.build(
            folder_in, early_rows=rows_in, attempts=raw_in, include_unpermitted=True
        )
        got = {
            k: (v["attempted"], v["acquired"], v["spare"])
            for k, v in z_sp["summary"]["per_device"].items()
        }
        assert got == {"line": (2, 1, 2)}


def test_direct_markdown_merges_cross_list_copies_and_rejects_invalid_markers() -> None:
    site = _load_site_module()
    # R18-5: direct markdown() reconciles physical evidence across rows and early_rows before
    # public filtering and renders overlapping acquisitions once with early-list precedence.
    r = _saved_early(scheduled_role="scheduled")
    z_hw_sim = {
        "rows": [dict(r, publication_permitted=None)],
        "early_rows": [
            dict(r, source="simulated", device_type="simulator", publication_permitted=None)
        ],
    }
    md1 = script.markdown(z_hw_sim, "R")
    assert "| `iqm_garnet` |" not in md1 and "p = 0.005" not in md1
    assert script.summary_counts(z_hw_sim["rows"], z_hw_sim["early_rows"])["count_2_devices"] == 0
    assert site.hardware_status(z_hw_sim)["count2Devices"] == 0

    z_ac = {"rows": [r], "early_rows": [dict(r, evidence_class="C")]}
    md2 = script.markdown(z_ac, "R")
    assert "| `iqm_garnet` |" in md2 and "| qualified |" not in md2 and "p = 0.005" not in md2
    assert script.summary_counts(z_ac["rows"], z_ac["early_rows"])["count_2_devices"] == 0
    assert site.hardware_status(z_ac)["count2Devices"] == 0

    # R18-14 & N6-A: invalid digests/markers are rejected in build() and withhold Count 2 in direct
    # reports even when accompanied by a valid duplicate copy.
    for extra in (
        {"counts_sha256": "bad"},
        {"linked_counts_sha256": ["bad"]},
        {"extra_counts_sha256": ["bad"]},
        {"has_invalid_counts_claim": 1},
        {"source_unspecified": True},
    ):
        bad = dict(r, **extra)
        with pytest.raises(NoiseVaultError):
            script.build(None, early_rows=[bad])
        for rows_in in ([bad], [r, bad], [bad, r]):
            assert script.summary_counts(rows_in)["count_2_devices"] == 0
            assert "| qualified |" not in script.markdown({"rows": rows_in}, "R")
            assert site.hardware_status({"rows": rows_in})["count2Devices"] == 0


def test_unnamed_claim_identity_named_plus_unnamed_reloads_and_legacy_stub_sorting(
    tmp_path: Path,
) -> None:
    site = _load_site_module()

    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        out_p = tmp_path / f"{name}.json"
        out_p.write_bytes(script.write(z, out_p, "R")[out_p])
        return script.load_early_rows(out_p)

    # R18-6A: duplicate unnamed claims with different status casing merge into one failed claim.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_sp = _hardware(opts | {"scheduled_role": "spare", "publication_permitted": True})
    f_sp = _collected(c_sp, status="failed", completion="failed", publication_permitted=True)
    f_sp.pop("attempt_id", None)
    copies = [f_sp, dict(f_sp, status="FAILED")]
    f_dir = tmp_path / "r18_6a"
    _save(f_dir, c_sp, "run.counts.json")
    for raw_in, saved_in in (
        ([f_sp], []),
        (copies, []),
        ([], list(map(script.attempt_row, copies))),
    ):
        z = script.build(f_dir, attempts=raw_in, early_rows=saved_in)
        assert (z["summary"]["distinct_runs"], z["summary"]["per_device"]["line"]["permitted"]) == (
            0,
            0,
        )
        assert site.hardware_status(z)["weekly"] == 0

    # R18-6B: raw legacy sha256 attempt_id matches its saved stub substitute ID.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a_leg = _claim(
        s,
        counts_sha256=s["run_counts"],
        attempt_id="sha256:" + "4" * 64,
        status="failed",
        publication_permitted=True,
    )
    stub_leg = script.attempt_row(a_leg)
    for rows_in, raw_in in (([s], [a_leg]), ([s, stub_leg], []), ([s, stub_leg], [a_leg])):
        z_leg = script.build(None, early_rows=rows_in, attempts=raw_in, include_unpermitted=True)
        assert _stats(z_leg, s["device"]) == (1, 0) and site.hardware_status(z_leg)["count1"] == []

    # R18-6C & N3 amendment: unspecified + single explicit merges to (1, 0); unspecified + both
    # complete and failed keeps both explicit claims separate at (2, 1) across 3 reloads.
    a_un = _claim(s, counts_sha256=s["run_counts"], publication_permitted=True)
    a_un.pop("status")
    f_un = dict(a_un, status="failed")
    ok_un = dict(a_un, status="collected")
    z_c = script.build(None, early_rows=[s], attempts=[a_un, f_un], include_unpermitted=True)
    for step in range(3):
        assert _stats(z_c, s["device"]) == (1, 0) and site.hardware_status(z_c)["count1"] == []
        z_c = script.build(
            None, early_rows=_reload(z_c, f"r18_6c_{step}"), include_unpermitted=True
        )
    for idx, (er_in, raw_in) in enumerate(
        (
            ([s], [ok_un, f_un, a_un]),
            (
                [s, script.attempt_row(ok_un), script.attempt_row(f_un), script.attempt_row(a_un)],
                [],
            ),
            ([s, script.attempt_row(ok_un), script.attempt_row(f_un)], [a_un]),
            ([s, script.attempt_row(a_un)], [ok_un, f_un]),
        )
    ):
        z_n3 = script.build(None, early_rows=er_in, attempts=raw_in, include_unpermitted=True)
        for step in range(3):
            assert _stats(z_n3, s["device"]) == (2, 1)
            z_n3 = script.build(
                None, early_rows=_reload(z_n3, f"n3_{idx}_{step}"), include_unpermitted=True
            )

    # R18-7 (N3-A): named acquisition + named stub + unnamed failure gives failed (2, 0) on Build 1
    # and across repeated private reloads.
    s_a = _saved_early(interval_eligible=False)
    claim_a = _claim(s_a, counts_sha256=s_a["run_counts"], publication_permitted=True)
    own_a = script.attempt_row(dict(claim_a, attempt_id=AID))
    fail_u = script.attempt_row(dict(claim_a, status="failed"))
    z_7 = script.build(None, early_rows=[s_a, own_a, fail_u], include_unpermitted=True)
    for step in range(3):
        assert len(z_7["early_rows"]) == 2 and _stats(z_7, s_a["device"]) == (2, 0)
        acq_7 = next(r for r in z_7["early_rows"] if r.get("counts"))
        assert acq_7["completion"] == "failed" and site.hardware_status(z_7)["count1"] == []
        z_7 = script.build(None, early_rows=_reload(z_7, f"r18_7_{step}"), include_unpermitted=True)

    # R18-15: legacy stubs lacking attempt_id or completion never raise TypeError and are
    # order-independent and stable across private reloads.
    stub_15 = script.attempt_row(claim_a)
    for legacy_stub, expected_stats in (
        (dict(stub_15, attempt_id=None), (3, 1)),
        (dict(stub_15, completion=None), (1, 1)),
    ):
        z_15_a = script.build(
            None, early_rows=[s_a, stub_15, legacy_stub], include_unpermitted=True
        )
        z_15_b = script.build(
            None, early_rows=[s_a, legacy_stub, stub_15], include_unpermitted=True
        )
        assert z_15_a == z_15_b
        assert _stats(z_15_a, s_a["device"]) == expected_stats
        z_15_r = script.build(
            None,
            early_rows=_reload(z_15_a, f"r18_15_{expected_stats[0]}"),
            include_unpermitted=True,
        )
        assert z_15_r == z_15_a


def test_singular_reasons_no_counts_classification_and_per_copy_raw_merge_parity(
    tmp_path: Path,
) -> None:
    site = _load_site_module()
    # R18-9: singular ineligible_reason="no_counts" stays a stub in build(), summary, and site.
    r = _saved_early(scheduled_role="scheduled")
    for extra in ({"ineligible_reason": "no_counts"}, {"ineligible_reasons": ["no_counts"]}):
        row_nc = dict(r, **extra)
        st = site.hardware_status({"rows": [row_nc]})
        assert (script.summary_counts([row_nc])["distinct_runs"], st["weekly"], st["count1"]) == (
            0,
            0,
            [],
        )
        foreign_nc = dict(
            row_nc, attempt_id=OTHER_AID, completion="failed", publication_permitted=None
        )
        z_nc = script.build(None, early_rows=[r, foreign_nc], include_unpermitted=True)
        assert _stats(z_nc, r["device"]) == (2, 1)

    # R18-10: literal saved JSON stub carrying singular ineligible_reason blocks Count 2 on Build 1
    # as well as after private reload.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    a = _collected(c, publication_permitted=True)
    stub = script.attempt_row(a)
    reason = "missing_executed_mapping"
    folder = tmp_path / "r18_10"
    _save(folder, c, "run.counts.json")
    for idx, u in enumerate(
        (
            dict(stub, ineligible_reason=reason),
            dict(stub, ineligible_reasons=[*stub["ineligible_reasons"], reason]),
        )
    ):
        z1 = script.build(folder, early_rows=[u], attempts=[a])
        assert (z1["summary"]["distinct_runs"], z1["summary"]["count_2_devices"]) == (1, 0)
        assert reason in z1["rows"][0]["ineligible_reasons"]
        assert site.hardware_status(z1)["count2Devices"] == 0
        out_p = tmp_path / f"r18_10_{idx}.json"
        out_p.write_bytes(script.write(z1, out_p, "R")[out_p])
        z2 = script.build(folder, early_rows=script.load_early_rows(out_p), attempts=[a])
        assert (z2["summary"]["distinct_runs"], z2["summary"]["count_2_devices"]) == (1, 0)

    # R18-11: explicit incomplete_run and unknown_cohort restrictions apply per copy before raw
    # merge so raw, mixed, and saved combinations agree in every order.
    s_e = _saved_early(interval_eligible=False)
    base_11 = {"attempt_id": AID, "device": s_e["device"], "publication_permitted": True}
    ok_11 = dict(base_11, status="collected", scheduled_role="early")
    for rsn, want_comp, want_role in (
        ("incomplete_run", "failed", "early"),
        ("unknown_cohort", "complete", "unknown"),
    ):
        for rsn_field in ({"ineligible_reasons": [rsn]}, {"ineligible_reason": rsn}):
            inc = dict(base_11, **rsn_field)
            for rows_in, raw_in in (
                ([s_e], [ok_11, inc]),
                ([s_e], [inc, ok_11]),
                ([s_e, script.attempt_row(inc)], [ok_11]),
                ([s_e, script.attempt_row(ok_11)], [inc]),
                ([s_e, script.attempt_row(inc), script.attempt_row(ok_11)], []),
            ):
                z_11 = script.build(None, early_rows=rows_in, attempts=raw_in)
                (kept_11,) = z_11["early_rows"]
                assert (kept_11["completion"], kept_11["scheduled_role"]) == (want_comp, want_role)
                assert site.hardware_status(z_11)["count1"] == []


def test_subset_lineage_checks_saved_device_type_root_programs_and_split_forbidden_keys(
    tmp_path: Path,
) -> None:
    # R18-12 & N5: saved device_type="qpu" with source=None rejects simulated subsets, wrong
    # root_programs for a selected circuit is rejected even without the original, while extra root
    # circuits in root_programs are accepted when the original is absent.
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"))
    n0 = c.circuits[0].name
    x = "sha256:" + "4" * 64
    f_orig = tmp_path / "r18_12_orig"
    _save(f_orig, c, "run.counts.json")
    (s,) = script.build(f_orig)["rows"]
    f_sub = tmp_path / "r18_12_sub"
    f_sub.mkdir()
    for change, want_aid in (
        ("valid", AID),
        ("extra_root", AID),
        ("source", None),
        ("root_programs", None),
        ("program_hashes", None),
    ):
        data = _with_options(c.select([n0]), attempt_id=AID).to_dict()
        if change == "source":
            data["source"] = "simulated"
        elif change == "extra_root":
            data["execution"]["options"]["lineage"]["root_programs"]["other_root_circuit"] = x
        elif change in ("root_programs", "program_hashes"):
            data["execution"]["options"]["lineage"][change][n0] = x
        MeasuredCounts.model_validate(data).save(f_sub / "leaf.counts.json")
        for row_in in (s, dict(s, source=None)):
            z = script.build(f_sub, early_rows=[row_in], include_unpermitted=True)
            assert z["early_rows"][0]["attempt_id"] == want_aid, (change, row_in["source"])

    # R18-13 & N5: op="split" rejects selection-only fields (split_fraction, split_seed,
    # split_counts_sha256, split_other_partition_sha256, split_parent_sha256, split_algorithm).
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_sp = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    left = c_sp.split(0.4, seed=1)[0]
    perm = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    f_13 = tmp_path / "r18_13"
    _save(f_13, c_sp, "run.counts.json")
    for extra, want in (
        ({}, (1, 1)),
        ({"split_fraction": 0.8}, (0, 0)),
        ({"split_seed": 2}, (0, 0)),
        ({"split_counts_sha256": x}, (0, 0)),
        ({"split_other_partition_sha256": x}, (0, 0)),
        ({"split_parent_sha256": x}, (0, 0)),
        ({"split_algorithm": "other"}, (0, 0)),
        ({"selected_circuits": [n0]}, (0, 0)),
    ):
        data = left.to_dict()
        data["execution"]["options"]["lineage"].update(extra)
        MeasuredCounts.model_validate(data).save(f_13 / "half.counts.json")
        z = script.build(f_13, attempts=[perm])
        assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == want, extra


def test_r19_unspecified_unnamed_restriction_propagation_and_pending_reloads(
    tmp_path: Path,
) -> None:
    """R19-1, R19-7 & Opus N-2: unspecified unnamed copies propagate denials, restriction links,
    explicit roles, and explicit reasons onto every surviving explicit copy across all raw, saved,
    and mixed pending splits, keeping a future acquisition denied after two private saves."""
    site = _load_site_module()

    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        path = tmp_path / f"{name}.json"
        path.write_bytes(script.write(z, path, "R")[path])
        return script.load_early_rows(path)

    hist = script.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    hd = hist["run_counts"]
    d0 = "sha256:" + "0" * 64
    base_ok = {
        "device": "line",
        "counts_sha256": d0,
        "status": "collected",
        "scheduled_role": "spare",
    }
    base_fail = dict(base_ok, status="failed")
    for field in ("linked_counts_sha256", "extra_counts_sha256", "linked_attempt_ids"):
        is_id = field == "linked_attempt_ids"
        target = dict(hist, attempt_id=AID) if is_id else hist
        val = AID if is_id else hd
        unspec = {
            "device": "line",
            "counts_sha256": d0,
            "publication_permitted": False,
            "scheduled_role": "trial",
            "ineligible_reason": "missing_executed_mapping",
            field: [val],
        }
        for split_idx, (sav_in, raw_in) in enumerate(
            (
                ([base_ok, base_fail, unspec], []),
                ([base_ok, base_fail], [unspec]),
                ([unspec], [base_ok, base_fail]),
                ([base_ok, unspec], [base_fail]),
                ([base_ok], [base_fail, unspec]),
                ([], [base_ok, base_fail, unspec]),
            )
        ):
            z1 = script.build(
                None,
                early_rows=list(map(script.attempt_row, sav_in)),
                attempts=raw_in,
                include_unpermitted=True,
            )
            e1 = _reload(
                {"early_rows": [*z1["rows"], *z1.get("early_rows", [])]},
                f"r19_1_{field}_{split_idx}_1",
            )
            z2 = script.build(None, early_rows=e1, include_unpermitted=True)
            e2 = _reload(z2, f"r19_1_{field}_{split_idx}_2")
            assert len(e2) == 2 and sorted(r["completion"] for r in e2) == ["complete", "failed"]
            for row_s in e2:
                assert row_s.get("publication_permitted") is False
                assert row_s.get("scheduled_role") == "trial"
                assert "missing_executed_mapping" in (row_s.get("ineligible_reasons") or ())
            comp_s = next(r for r in e2 if r["completion"] == "complete")
            assert "incomplete_run" not in (comp_s.get("ineligible_reasons") or ())
            pub = script.build(None, early_rows=[target, *e2])
            assert hd not in json.dumps(pub) and site.hardware_status(pub)["early"] == 0

    # R19-7: pending stubs keep both complete and failed completions across all 3 saved/raw forms.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a_c = _claim(s, counts_sha256=s["run_counts"], publication_permitted=True)
    f_c = dict(a_c, status="failed")
    u_c = {k: v for k, v in a_c.items() if k != "status"}
    for idx, (sav_p, raw_p) in enumerate(
        (([a_c, f_c, u_c], []), ([a_c, f_c], [u_c]), ([u_c], [a_c, f_c]))
    ):
        zp = script.build(
            None,
            early_rows=list(map(script.attempt_row, sav_p)),
            attempts=raw_p,
            include_unpermitted=True,
        )
        assert [r["completion"] for r in zp["early_rows"]] == ["complete", "failed"]
        later = script.build(None, early_rows=[s, *_reload(zp, f"r19_7_{idx}")])
        assert _stats(later, s["device"]) == (2, 1) and site.hardware_status(later)["count1"] == [
            "iqm"
        ]


def test_r19_uid_preaggregation_malformed_links_and_physical_id_parity(tmp_path: Path) -> None:
    """R19-2, R19-3, R19-10: per-UID pre-aggregation catches split linked-ID conflicts,
    malformed linked_counts_sha256 / non-boolean invalid markers withhold ID-only permission and
    interval credit while keeping B1 exact-digest permission, and invalid-claim markers block
    physical ID assignment across direct, live, and saved paths."""
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    p = tmp_path / "r19_2"
    _save(p, c, "run.counts.json")
    perm = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    other = {"attempt_id": OTHER_AID, "status": "collected", "device": "line"}
    link = dict(other, linked_attempt_ids=[AID])
    x = "sha256:" + "4" * 64
    for d in (x, "bad"):
        copies = [link, dict(other, counts_sha256=d)]
        stubs = list(map(script.attempt_row, copies))
        z_priv = script.build(p, attempts=[perm], early_rows=stubs, include_unpermitted=True)
        out_p = tmp_path / f"r19_2_{d[:4]}.json"
        out_p.write_bytes(script.write(z_priv, out_p, "R")[out_p])
        reloaded = script.load_early_rows(out_p)
        for z in (
            script.build(p, attempts=[perm, *copies]),
            script.build(p, attempts=[perm], early_rows=stubs),
            script.build(p, attempts=[perm], early_rows=reloaded),
        ):
            assert (z["summary"]["distinct_runs"], z["summary"]["count_2_devices"]) == (0, 0)
        # B1 exception: exact-digest permission on A still succeeds when B holds the bad claim.
        exact_a = dict(perm, counts_sha256=c.sha256)
        z_exact = script.build(p, attempts=[exact_a, *copies])
        assert (z_exact["summary"]["distinct_runs"], z_exact["summary"]["count_2_devices"]) == (
            1,
            1,
        )

    # R19-3: malformed linked_counts_sha256 and non-bool has_invalid_counts_claim withhold credit.
    res = _line_profile().compare(c)
    for fields in (
        {"linked_counts_sha256": [x]},
        {"linked_counts_sha256": ["bad"]},
        {"linked_counts_sha256": "bad"},
        {"has_invalid_counts_claim": 1},
    ):
        claim = dict(perm, **fields)
        r_direct = script.row(c, res, scheduled_role="scheduled", attempt=claim)
        z_build = script.build(p, attempts=[claim])
        assert (
            r_direct.get("publication_permitted") is None and r_direct["interval_eligible"] is False
        )
        assert (z_build["summary"]["distinct_runs"], z_build["summary"]["count_2_devices"]) == (
            0,
            0,
        )

    # R19-10: persisted has_invalid_counts_claim blocks physical ID assignment like live bad counts.
    c_anon = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"))
    res_anon = _line_profile().compare(c_anon)
    s_anon = script.row(c_anon, res_anon, scheduled_role="early")
    a_anon = _collected(c_anon, attempt_id=AID)
    p_anon = tmp_path / "r19_10"
    _save(p_anon, c_anon, "run.counts.json")
    for extra, want_id, want_runs in (
        ({}, AID, 0),
        ({"counts": "bad"}, None, 1),
        ({"has_invalid_counts_claim": True}, None, 1),
    ):
        claim_a = dict(a_anon, **extra)
        direct_a = script.row(c_anon, res_anon, scheduled_role="early", attempt=claim_a)
        (live_a,) = script.build(p_anon, attempts=[claim_a], include_unpermitted=True)["rows"]
        (saved_a,) = script.build(
            None, early_rows=[s_anon], attempts=[claim_a], include_unpermitted=True
        )["early_rows"]
        later_a = script.build(
            None, early_rows=[live_a], attempts=[{"attempt_id": AID, "status": "failed"}]
        )
        assert (direct_a["attempt_id"], live_a["attempt_id"], saved_a["attempt_id"]) == (
            want_id,
            want_id,
            want_id,
        )
        assert later_a["summary"]["distinct_runs"] == want_runs


def test_r19_claim_merging_n3a_mixed_legacy_reasons_and_reconciled_ids(tmp_path: Path) -> None:
    """R19-5, R19-6, R19-8, R19-9, R19-11, R19-14 (P3-A), R19-17, R19-18."""
    site = _load_site_module()
    x = "sha256:" + "4" * 64
    e_hex = "sha256:" + "e" * 64

    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        path = tmp_path / f"{name}.json"
        path.write_bytes(script.write(z, path, "R")[path])
        return script.load_early_rows(path)

    # R19-5: mixed raw and saved own+unnamed claims on a named live original all trigger N3-A.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_n = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    own = _collected(c_n, publication_permitted=True)
    unnamed = {k: v for k, v in own.items() if k != "attempt_id"}
    p_5 = tmp_path / "r19_5"
    _save(p_5, c_n, "run.counts.json")
    for raw_in, sav_in in (([own, unnamed], []), ([own], [unnamed]), ([unnamed], [own])):
        z5 = script.build(p_5, attempts=raw_in, early_rows=list(map(script.attempt_row, sav_in)))
        live_5 = next(r for r in z5["rows"] if r.get("counts"))
        assert (
            _stats(z5, "line") == (2, 1) and "contradictory_attempt" in live_5["ineligible_reasons"]
        )
        assert z5["summary"]["count_2_devices"] == site.hardware_status(z5)["count2Devices"] == 0

    # R19-6: overlapping multi-digest failed copies keep the measurement failed across all
    # storage forms and preserve the unresolved secondary digest as a pending attempt (T4).
    c_sp = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="spare"))
    f_sp = _collected(c_sp, status="failed", completion="failed", publication_permitted=True)
    p_6 = tmp_path / "r19_6"
    _save(p_6, c_sp, "run.counts.json")
    z6_single = script.build(p_6, attempts=[f_sp])
    assert (
        _stats(z6_single, "line") == (1, 0)
        and z6_single["rows"][0]["completion"] == "failed"
        and site.hardware_status(z6_single)["weekly"] == 0
    )
    for d in (x, e_hex):
        alt = dict(f_sp, counts=d)
        for raw_in, sav_in in (
            ([f_sp, alt], []),
            ([f_sp], [script.attempt_row(alt)]),
            ([alt], [script.attempt_row(f_sp)]),
            ([], [script.attempt_row(f_sp), script.attempt_row(alt)]),
        ):
            z6 = script.build(p_6, attempts=raw_in, early_rows=sav_in)
            assert _stats(z6, "line") == (2, 0) and z6["rows"][0]["completion"] == "failed"
            assert site.hardware_status(z6)["weekly"] == 0

    # R19-8: invalid raw status (string or bool) matches saved stub claimant key across reloads.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    a_base = _claim(s, counts_sha256=s["run_counts"], publication_permitted=True)
    for bad_st in ("error", True):
        bad = dict(a_base, status=bad_st)
        stub_bad = script.attempt_row(bad)
        for idx, (sav_in, raw_in) in enumerate(
            (([], [bad]), ([stub_bad], []), ([stub_bad], [bad]))
        ):
            z8 = script.build(
                None, early_rows=[s, *sav_in], attempts=raw_in, include_unpermitted=True
            )
            z8_r = script.build(None, early_rows=_reload(z8, f"r19_8_{bad_st}_{idx}"))
            assert _stats(z8, s["device"]) == _stats(z8_r, s["device"]) == (1, 0)
            assert site.hardware_status(z8)["count1"] == site.hardware_status(z8_r)["count1"] == []

    # R19-9: two copies of one named submission claiming different digests reconcile identically.
    ok_a = dict(a_base, attempt_id=AID)
    fail_a = dict(ok_a, counts_sha256=e_hex, status="failed")
    stubs_9 = list(map(script.attempt_row, [ok_a, fail_a]))
    merged_9 = _reload(script.build(None, early_rows=stubs_9, include_unpermitted=True), "r19_9")
    for idx, (sav_in, raw_in) in enumerate(
        (
            ([], [ok_a, fail_a]),
            (stubs_9, []),
            (merged_9, []),
            ([stubs_9[0]], [fail_a]),
            ([stubs_9[1]], [ok_a]),
        )
    ):
        z9 = script.build(None, early_rows=[s, *sav_in], attempts=raw_in)
        assert _stats(z9, s["device"]) == (2, 0) and site.hardware_status(z9)["count1"] == []
        z9_priv = script.build(
            None, early_rows=[s, *sav_in], attempts=raw_in, include_unpermitted=True
        )
        z9_rel = script.build(
            None,
            early_rows=_reload(z9_priv, f"r19_9_rel_{idx}"),
            attempts=raw_in,
            include_unpermitted=True,
        )
        assert _stats(z9_rel, s["device"]) == (2, 0)
        assert site.hardware_status(z9_rel)["count1"] == []

    # R19-11: legacy stubs missing completion or scheduled_role still apply explicit reasons.
    for reason, missing, want_comp, want_role in (
        ("incomplete_run", "completion", "failed", "early"),
        ("unknown_cohort", "scheduled_role", "complete", "unknown"),
    ):
        raw_11 = dict(a_base, ineligible_reason=reason)
        raw_11.pop("status" if missing == "completion" else "scheduled_role")
        stub_11 = script.attempt_row(raw_11)
        old_11 = {k: v for k, v in stub_11.items() if k != missing} | {
            "ineligible_reasons": ["no_counts"],
            "ineligible_reason": reason,
        }
        for sav_in, raw_in in (([], [raw_11]), ([stub_11], []), ([old_11], [])):
            z11 = script.build(None, early_rows=[s, *sav_in], attempts=raw_in)
            (r11,) = z11["early_rows"]
            assert (r11["completion"], r11["scheduled_role"]) == (want_comp, want_role)
            assert site.hardware_status(z11)["count1"] == []

    # R19-14 (P3-A): reconciled_attempt_ids keeps repeated ID-only failures at (1, 0) with
    # attempt_id=None across reloads, never authorizes publication, and never absorbs other digests.
    stub_14 = script.attempt_row(dict(a_base, attempt_id=AID))
    fail_id_only = dict(a_base, attempt_id=AID, counts_sha256=None, status="failed")
    cur_saved: list[dict[str, Any]] = [s, stub_14]
    for step in range(3):
        z14 = script.build(
            None, early_rows=cur_saved, attempts=[fail_id_only], include_unpermitted=True
        )
        assert _stats(z14, s["device"]) == (1, 0) and len(z14["rows"]) == 0
        assert z14["early_rows"][0]["attempt_id"] is None
        cur_saved = _reload(z14, f"r19_14_{step}")
    s_unperm = _saved_early(attempt_id=None, interval_eligible=False, publication_permitted=None)
    stub_u14 = script.attempt_row(
        _claim(
            s_unperm,
            counts_sha256=s_unperm["run_counts"],
            attempt_id=AID,
            publication_permitted=None,
        )
    )
    rec_u14 = _reload(
        script.build(None, early_rows=[s_unperm, stub_u14], include_unpermitted=True), "r19_14_u"
    )
    assert rec_u14[0]["reconciled_attempt_ids"] == [AID] and rec_u14[0]["attempt_id"] is None
    assert (
        script.build(
            None, early_rows=rec_u14, attempts=[{"attempt_id": AID, "publication_permitted": True}]
        )["summary"]["distinct_runs"]
        == 0
    )
    z_other_14 = script.build(
        None,
        early_rows=rec_u14,
        attempts=[
            {"attempt_id": AID, "counts_sha256": x, "status": "failed", "device": s["device"]}
        ],
        include_unpermitted=True,
    )
    assert len(z_other_14["rows"]) == 1 and _stats(z_other_14, s["device"]) == (2, 1)

    # R19-17 & R19-18: reversed disjoint pending stubs write byte-identical JSON, and missing
    # device keys render as unknown without raising KeyError in the CLI.
    stubs_17 = [script.attempt_row(dict(a_base, counts_sha256=d)) for d in (s["run_counts"], x)]
    b_fwd = script.write(
        script.build(None, early_rows=stubs_17, include_unpermitted=True),
        tmp_path / "fwd.json",
        "R",
    )[tmp_path / "fwd.json"]
    b_rev = script.write(
        script.build(None, early_rows=stubs_17[::-1], include_unpermitted=True),
        tmp_path / "rev.json",
        "R",
    )[tmp_path / "rev.json"]
    assert b_fwd == b_rev
    no_dev = {k: v for k, v in stubs_17[0].items() if k != "device"}
    in_18 = tmp_path / "no_dev.json"
    in_18.write_text(json.dumps([no_dev]), encoding="utf-8")
    assert script.main(["--early-rows", str(in_18), "-o", str(tmp_path / "out_18")]) == 0
    assert "| `unknown` |" in (tmp_path / "out_18.md").read_text(encoding="utf-8")


def test_r19_subset_lineage_cross_ancestor_root_programs_and_split_identities(
    tmp_path: Path,
) -> None:
    """R19-12, R19-13, R19-19 & P4: verify cross-ancestor root_programs consistency, reject
    impossible split-half/root/parent identities and unprefixed split keys on selections, while
    preserving valid first-level splits and nested selections of split halves."""
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="early"))
    n0, n1 = [x.name for x in c.circuits[:2]]
    p_orig = tmp_path / "orig"
    _save(p_orig, c, "run.counts.json")
    (s,) = script.build(p_orig)["rows"]

    # R19-12: leaf root_programs must agree with loaded parent circuits (n1) even without original.
    parent = c.select([n0, n1])
    leaf = _with_options(parent.select([n0]), attempt_id=AID)
    p_12 = tmp_path / "r19_12"
    p_12.mkdir()
    parent.save(p_12 / "parent.counts.json")
    for change, want_id in (("valid", AID), ("leaf", None), ("parent", None), ("missing", None)):
        data = leaf.to_dict()
        rp = data["execution"]["options"]["lineage"]["root_programs"]
        if change == "missing":
            del rp[n1]
        elif change != "valid":
            rp[n0 if change == "leaf" else n1] = "sha256:" + "4" * 64
        MeasuredCounts.model_validate(data).save(p_12 / "leaf.counts.json")
        z12 = script.build(p_12, early_rows=[s], include_unpermitted=True)
        assert z12["early_rows"][0]["attempt_id"] == want_id, change

    # R19-13 & P4: reject impossible self/root/parent split identities while allowing valid chains.
    half = c.split(0.4, seed=1)[0]
    sel_half = _with_options(half.select([n0, n1]), attempt_id=AID)
    sel_nested = _with_options(sel_half.select([n0]), attempt_id=AID)
    p_split_ok = tmp_path / "split_ok"
    p_split_ok.mkdir()
    _with_options(half, attempt_id=AID).save(p_split_ok / "half.counts.json")
    assert (
        script.build(p_split_ok, early_rows=[s], include_unpermitted=True)["early_rows"][0][
            "attempt_id"
        ]
        == AID
    )
    p_chain_ok = tmp_path / "chain_ok"
    p_chain_ok.mkdir()
    half.save(p_chain_ok / "half.counts.json")
    sel_half.save(p_chain_ok / "sel1.counts.json")
    sel_nested.save(p_chain_ok / "sel2.counts.json")
    assert (
        script.build(p_chain_ok, early_rows=[s], include_unpermitted=True)["early_rows"][0][
            "attempt_id"
        ]
        == AID
    )
    p_13 = tmp_path / "r19_13"
    p_13.mkdir()
    for field_mut, target_val in (
        ("parent_counts_sha256", c.sha256),
        ("split_counts_sha256", c.sha256),
        ("split_other_partition_sha256", half.sha256),
        ("split_parent_sha256", half.sha256),
    ):
        data = sel_half.to_dict()
        data["execution"]["options"]["lineage"][field_mut] = target_val
        MeasuredCounts.model_validate(data).save(p_13 / "bad.counts.json")
        assert (
            script.build(p_13, early_rows=[s], include_unpermitted=True)["early_rows"][0][
                "attempt_id"
            ]
            is None
        )

    # R19-19: op="select" rejects unprefixed split-only parameters (fraction, seed, algorithm).
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_19 = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    h_19 = c_19.split(0.4, seed=1)[0]
    l_19 = h_19.select([c_19.circuits[0].name])
    perm_19 = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    p_19 = tmp_path / "r19_19"
    _save(p_19, c_19, "run.counts.json")
    h_19.save(p_19 / "half.counts.json")
    for extra, want in (
        ({}, (1, 1)),
        ({"fraction": 0.8}, (0, 0)),
        ({"seed": 2}, (0, 0)),
        ({"algorithm": "other"}, (0, 0)),
        ({"split_fraction": 0.8}, (0, 0)),
    ):
        data = l_19.to_dict()
        data["execution"]["options"]["lineage"].update(extra)
        MeasuredCounts.model_validate(data).save(p_19 / "leaf.counts.json")
        z19 = script.build(p_19, attempts=[perm_19])
        assert (z19["summary"]["distinct_runs"], z19["summary"]["count_2_devices"]) == want, extra


def test_r19_direct_markdown_hardware_reconciliation_and_stub_device_resolution() -> None:
    """R19-4 & Opus N-3: direct markdown reconciles hardware evidence from stubs and acquisitions
    (ignoring invalid source_unspecified on acquisitions, while respecting valid omitted-source
    stubs and restriction-only links) and resolves missing stub devices without mutating input."""
    r = _saved_early(interval_eligible=False, publication_permitted=None)
    sim = dict(r, source="simulated", device_type="simulator")
    hw_stub = script.attempt_row(
        {
            "attempt_id": OTHER_AID,
            "counts_sha256": r["run_counts"],
            "source": "hardware",
            "status": "collected",
            "device": r["device"],
        }
    )
    for other in (r, hw_stub, dict(r, source_unspecified=True)):
        assert "p = 0.005" not in script.markdown({"rows": [sim], "early_rows": [other]}, "R")
    unspec_stub = script.attempt_row(
        {
            "attempt_id": OTHER_AID,
            "counts_sha256": r["run_counts"],
            "status": "collected",
            "device": r["device"],
        }
    )
    linked_hw_stub = script.attempt_row(
        {
            "attempt_id": OTHER_AID,
            "linked_counts_sha256": [r["run_counts"]],
            "source": "hardware",
            "status": "collected",
            "device": r["device"],
        }
    )
    assert "p = 0.005" in script.markdown({"rows": [sim], "early_rows": [unspec_stub]}, "R")
    assert "p = 0.005" in script.markdown({"rows": [sim], "early_rows": [linked_hw_stub]}, "R")

    # Opus N-3: direct markdown resolves missing stub device without mutating input.
    sched = _saved_early(scheduled_role="scheduled")
    no_dev_stub = script.attempt_row(
        {
            "attempt_id": OTHER_AID,
            "counts_sha256": sched["run_counts"],
            "status": "collected",
            "publication_permitted": True,
        }
    )
    md = script.markdown({"rows": [sched], "early_rows": [no_dev_stub]}, "R")
    assert "| `unknown` |" not in md and no_dev_stub["device"] == "unknown"


def test_r20_transitive_denials_collisions_placeholders_and_source_parity(tmp_path: Path) -> None:
    """R20-1 (Opus F-1 / N-1), R20-2, R20-3, R20-4, R20-5, R20-6, R20-7, R20-16, R20-18, R20-19."""
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)

    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        p = tmp_path / f"{name}.json"
        p.write_bytes(script.write(z, p, "R")[p])
        return script.load_early_rows(p)

    # R20-1 / Opus F-1 / Opus N-1: split unnamed denial + link hides run across first public build,
    # private reload, reversed orders, all storage splits, different completions, and direct views.
    deny_u = {"device": "aux", "status": "collected", "publication_permitted": False}
    for field, val, target in (
        ("linked_counts_sha256", d, s),
        ("linked_attempt_ids", AID, dict(s, attempt_id=AID)),
    ):
        link_u = {"device": "aux", "status": "failed", field: [val]}
        for idx, (sav_c, raw_c) in enumerate(
            (
                ([deny_u, link_u], []),
                ([link_u, deny_u], []),
                ([deny_u], [link_u]),
                ([link_u], [deny_u]),
                ([], [deny_u, link_u]),
            )
        ):
            stubs = list(map(script.attempt_row, sav_c))
            pub = script.build(None, early_rows=[target, *stubs], attempts=raw_c)
            assert d not in json.dumps(pub)
            assert "iqm_garnet" not in script.markdown(pub, "R")
            assert site.hardware_status(pub)["early"] == 0
            priv = script.build(
                None, early_rows=[target, *stubs], attempts=raw_c, include_unpermitted=True
            )
            pub_rel = script.build(
                None, early_rows=_reload(priv, f"r20_1_{field}_{idx}"), attempts=raw_c
            )
            assert d not in json.dumps(pub_rel)
            assert site.hardware_status(pub_rel)["early"] == 0
            if not raw_c:
                direct = [target, *stubs]
                assert "p = 0.005" not in script.markdown({"early_rows": direct}, "R")
                assert script.summary_counts([], direct)["count_1_vendor_names"] == []
                assert site.hardware_status({"early_rows": direct})["early"] == 0

    # R20-2 & R20-3: unnamed component aggregation and loaded original digests in linked ID checks.
    opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_a = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": AID})
    c_b = _hardware(opts | {"scheduled_role": "scheduled", "attempt_id": OTHER_AID}, seed=8)
    perm_id = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    perm_exact = dict(perm_id, counts_sha256=c_a.sha256)
    f_r20_2 = tmp_path / "r20_2"
    _save(f_r20_2, c_a, "a.counts.json")
    u_link = {"device": "aux", "status": "collected", "linked_attempt_ids": [AID]}
    u_other = {"device": "aux", "status": "collected", "linked_counts_sha256": [x]}
    for idx, copies in enumerate(([u_link | u_other], [u_link, u_other], [u_other, u_link])):
        stubs = list(map(script.attempt_row, copies))
        z_raw = script.build(f_r20_2, attempts=[perm_id, *copies])
        z_sav = script.build(f_r20_2, attempts=[perm_id], early_rows=stubs)
        z_priv = script.build(
            f_r20_2, attempts=[perm_id], early_rows=stubs, include_unpermitted=True
        )
        z_rel = script.build(
            f_r20_2, attempts=[perm_id], early_rows=_reload(z_priv, f"r20_2_{idx}")
        )
        for z_chk in (z_raw, z_sav, z_rel):
            assert (z_chk["summary"]["distinct_runs"], z_chk["summary"]["count_2_devices"]) == (
                0,
                0,
            )
            assert c_a.sha256 not in json.dumps(z_chk)
        z_ex = script.build(f_r20_2, attempts=[perm_exact], early_rows=stubs)
        assert (z_ex["summary"]["distinct_runs"], z_ex["summary"]["count_2_devices"]) == (1, 1)

    f_r20_3 = tmp_path / "r20_3"
    _save(f_r20_3, c_a, "a.counts.json")
    _save(f_r20_3, c_b, "b.counts.json")
    b_links_a = {
        "attempt_id": OTHER_AID,
        "status": "collected",
        "device": "line",
        "linked_attempt_ids": [AID],
    }
    for claim in (b_links_a, dict(b_links_a, counts_sha256=c_b.sha256)):
        for raw_in, sav_in in (
            ([perm_id, claim], []),
            ([perm_id], [script.attempt_row(claim)]),
        ):
            z_3 = script.build(f_r20_3, attempts=raw_in, early_rows=sav_in)
            assert (z_3["summary"]["distinct_runs"], z_3["summary"]["count_2_devices"]) == (0, 0)
        z_3_ex = script.build(f_r20_3, attempts=[perm_exact, claim])
        assert (z_3_ex["summary"]["distinct_runs"], z_3_ex["summary"]["count_2_devices"]) == (1, 1)

    # R20-4 & R20-5: explicit raw completions never inherit placeholder positive permission or
    # extra direct claims (and preserve their own explicit permissions across placeholder orders).
    ok_neut = dict(a_base, publication_permitted=None)
    fail_neut = dict(ok_neut, status="failed")
    u_perm = {k: v for k, v in a_base.items() if k != "status"}
    u_neut = dict(u_perm, publication_permitted=None)
    for copies in ([u_perm], [u_neut, u_perm], [u_perm, u_neut]):
        z4 = script.build(
            None, attempts=[ok_neut, fail_neut], early_rows=list(map(script.attempt_row, copies))
        )
        assert z4.get("early_rows", []) == [] and z4["rows"] == []
    ok_perm = dict(a_base, publication_permitted=True)
    fail_perm = dict(ok_perm, status="failed")
    for copies in ([u_neut], [u_neut, u_perm], [u_perm, u_neut]):
        z4_inv = script.build(
            None, attempts=[ok_perm, fail_perm], early_rows=list(map(script.attempt_row, copies))
        )
        got4 = sorted(
            (r["completion"], r.get("publication_permitted")) for r in z4_inv.get("early_rows", [])
        )
        assert got4 == [("complete", True), ("failed", True)]

    other_acq = dict(s, counts=x, run_counts=x)
    u_extra = {k: v for k, v in dict(a_base, extra_counts_sha256=[x]).items() if k != "status"}
    for idx, (sav_c, raw_c) in enumerate(
        (([a_base, fail_perm, u_extra], []), ([a_base, u_extra], [fail_perm]))
    ):
        z5_1 = script.build(
            None,
            early_rows=list(map(script.attempt_row, sav_c)),
            attempts=raw_c,
            include_unpermitted=True,
        )
        re5_1 = _reload(z5_1, f"r20_5_a_{idx}")
        z5_2 = script.build(None, early_rows=re5_1, include_unpermitted=True)
        re5_2 = _reload(z5_2, f"r20_5_b_{idx}")
        stub_f = next(r for r in re5_2 if r["completion"] == "failed")
        assert x not in script._all_counts_claims(stub_f)[0]
        assert x in stub_f.get("linked_counts_sha256", [])
        later5 = script.build(None, early_rows=[*re5_2, other_acq])
        assert _stats(later5, s["device"]) == (3, 1)
        assert site.hardware_status(later5)["count1"] == ["iqm"]

    # R20-6 & R20-7: direct hardware evidence collected pre-merge; malformed source_unspecified and
    # contradictory source/type acquisitions stay hidden in direct Markdown too.
    sim = dict(s, source="simulated", device_type="simulator", publication_permitted=None)
    hw_other = dict(s, run_counts=x, counts=x, publication_permitted=None)
    for change, expect_pub in (
        ({"counts_sha256": d}, False),
        ({"extra_counts_sha256": [d]}, False),
        ({"counts": d}, False),
        ({"linked_counts_sha256": [d]}, True),
    ):
        rows6 = [sim, hw_other | change]
        pub6 = script.build(None, early_rows=rows6)
        assert (d in json.dumps(pub6)) is expect_pub
        assert ("p = 0.005" in script.markdown(pub6, "R")) is expect_pub
        assert ("p = 0.005" in script.markdown({"early_rows": rows6}, "R")) is expect_pub

    stub_unspec = script.attempt_row(dict(a_base, attempt_id=OTHER_AID))
    for other7, expect_ok in (
        (stub_unspec, True),
        (dict(stub_unspec, device_type=None), False),
        (dict(stub_unspec, device_type="simulator"), False),
    ):
        rows7 = [sim, other7]
        if expect_ok:
            script.build(None, early_rows=rows7)
        else:
            with pytest.raises(NoiseVaultError):
                script.build(None, early_rows=rows7)
        assert ("p = 0.005" in script.markdown({"rows": rows7}, "R")) is expect_ok
    for bad7 in (dict(s, device_type="simulator"), dict(s, source="simulated")):
        assert site.hardware_status({"rows": [bad7]})["weekly"] == 0
        assert "p = 0.005" not in script.markdown({"rows": [bad7]}, "R")

    # R20-16, R20-18, R20-19: mixed not_identified rejected, blank stub devices resolve, partial
    # held_out renders unavailable TVD cleanly across CLI and direct Markdown.
    sched = _saved_early(scheduled_role="scheduled")
    for bad_gates in (
        {"not_identified": [], "factor": True},
        {"not_identified": "unknown", "factor": 1, "low": 3, "high": 2},
    ):
        with pytest.raises(NoiseVaultError):
            script.build(None, early_rows=[dict(sched, gates=bad_gates)])
        assert script.summary_counts([dict(sched, gates=bad_gates)])["count_2_devices"] == 0
    for blank_dev in (None, "", "unknown", "  "):
        stubs18 = [
            dict(script.attempt_row(dict(a_base, attempt_id=uid)), device=blank_dev)
            for uid in (AID, OTHER_AID)
        ]
        z18 = script.build(None, early_rows=[s, *stubs18], include_unpermitted=True)
        assert {k: v["attempted"] for k, v in z18["summary"]["per_device"].items()} == {
            "iqm_garnet": 2
        }
        assert "| `unknown` |" not in script.markdown(z18, "R")
    for held in (
        {"log_gain": 0.1},
        {"mean_tvd_profile": 0.1},
        {"mean_tvd_profile": None, "mean_tvd_fitted": None},
    ):
        z19 = script.build(None, early_rows=[dict(sched, held_out=held)])
        assert "TVD unavailable (not recorded)" in script.markdown(z19, "R")


def test_r20_live_matching_unnamed_components_n3a_and_reconciled_ids(tmp_path: Path) -> None:
    """R20-8, R20-9, R20-10, R20-11, R20-12, R20-13, R20-14 (Opus F-2), R20-15, R20-20, R20-21."""
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)

    def _reload(z: dict[str, Any], name: str) -> list[dict[str, Any]]:
        p = tmp_path / f"{name}.json"
        p.write_bytes(script.write(z, p, "R")[p])
        return script.load_early_rows(p)

    # R20-8 (Q3-A): saved failed stub for same submission ID claiming another digest reconciles
    # onto live run (named or anonymous) and stays failed across reloads.
    for with_id in (True, False):
        opts = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
        opts["scheduled_role"] = "scheduled"
        if with_id:
            opts["attempt_id"] = AID
        c_live = _hardware(opts)
        ok_l = {
            "attempt_id": AID,
            "counts_sha256": c_live.sha256,
            "status": "collected",
            "publication_permitted": True,
        }
        fail_l = dict(ok_l, counts_sha256=x, status="failed")
        f_live = tmp_path / f"r20_8_{with_id}"
        _save(f_live, c_live, "run.counts.json")
        z_raw = script.build(f_live, attempts=[ok_l, fail_l])
        z_mix = script.build(f_live, attempts=[ok_l], early_rows=[script.attempt_row(fail_l)])
        z_rel = script.build(
            f_live, attempts=[ok_l], early_rows=_reload(z_mix, f"r20_8_rel_{with_id}")
        )
        for z_chk in (z_raw, z_mix, z_rel):
            assert (z_chk["summary"]["distinct_runs"], z_chk["summary"]["count_2_devices"]) == (
                0,
                0,
            )
            assert site.hardware_status(z_chk)["count2Devices"] == 0

    # R20-9 (Q4-A1): unnamed overlapping component across raw and saved copies gives uniform
    # (2, 0) and [] across all 4 storage forms and reloads.
    u_ov = {k: v for k, v in dict(a_base, extra_counts_sha256=[x]).items() if k != "status"}
    f_ov = dict(a_base, status="failed", counts_sha256=x)
    for idx, (raw_in, sav_in) in enumerate(
        (([u_ov, f_ov], []), ([u_ov], [f_ov]), ([f_ov], [u_ov]), ([], [u_ov, f_ov]))
    ):
        stubs9 = [s, *map(script.attempt_row, sav_in)]
        z9 = script.build(None, early_rows=stubs9, attempts=raw_in)
        assert _stats(z9, s["device"]) == (2, 0) and site.hardware_status(z9)["count1"] == []
        z9_p = script.build(None, early_rows=stubs9, attempts=raw_in, include_unpermitted=True)
        z9_r = script.build(
            None,
            early_rows=_reload(z9_p, f"r20_9_{idx}"),
            attempts=raw_in,
            include_unpermitted=True,
        )
        assert _stats(z9_r, s["device"]) == (2, 0) and site.hardware_status(z9_r)["count1"] == []

    # R20-10 & R20-20: saved ID-only stub triggers N3-A, while duplicate saved acquisition does not.
    opts_n = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_n = _hardware(opts_n | {"scheduled_role": "scheduled", "attempt_id": AID})
    perm_id = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    unnamed_n = _collected(c_n, publication_permitted=True)
    del unnamed_n["attempt_id"]
    f_n10 = tmp_path / "r20_10"
    _save(f_n10, c_n, "run.counts.json")
    for raw_in, sav_in in (
        ([perm_id, unnamed_n], []),
        ([perm_id], [unnamed_n]),
        ([unnamed_n], [perm_id]),
    ):
        z10 = script.build(f_n10, attempts=raw_in, early_rows=list(map(script.attempt_row, sav_in)))
        live10 = next(r for r in z10["rows"] if r.get("counts"))
        assert _stats(z10, "line") == (2, 1)
        assert "contradictory_attempt" in live10["ineligible_reasons"]
        assert z10["summary"]["count_2_devices"] == 0
        assert site.hardware_status(z10)["count2Devices"] == 0

    c_n20 = _hardware(
        opts_n | {"scheduled_role": "scheduled", "attempt_id": AID, "publication_permitted": True}
    )
    unnamed_20 = _collected(c_n20, publication_permitted=True)
    del unnamed_20["attempt_id"]
    f_n20 = tmp_path / "r20_20"
    _save(f_n20, c_n20, "run.counts.json")
    (copy_20,) = script.build(f_n20)["rows"]
    for folder_in, sav_in, raw_in in (
        (f_n20, [], [unnamed_20]),
        (None, [copy_20], [unnamed_20]),
        (f_n20, [copy_20], [unnamed_20]),
        (f_n20, [copy_20, script.attempt_row(unnamed_20)], []),
    ):
        z20 = script.build(folder_in, attempts=raw_in, early_rows=sav_in, include_unpermitted=True)
        acq20 = next(r for r in z20["rows"] + z20.get("early_rows", []) if r.get("counts"))
        assert _stats(z20, "line") == (1, 1)
        assert "contradictory_attempt" not in acq20["ineligible_reasons"]

    # R20-11, R20-12, R20-13, R20-21: reconciled_attempt_ids unambiguous target, malformed claims,
    # immediate retirement on physical ID assignment, and duplicate ID rejection.
    stub_a = script.attempt_row(dict(a_base, attempt_id=AID))
    z_rec = script.build(None, early_rows=[s, stub_a], include_unpermitted=True)
    saved_rec = _reload(z_rec, "r20_rec")
    assert saved_rec[0].get("reconciled_attempt_ids") == [AID]
    other_phys = dict(s, counts=x, run_counts=x, attempt_id=AID)
    fail_id = dict(a_base, attempt_id=AID, status="failed", counts_sha256=None)
    for rec_fail in (dict(fail_id, counts_sha256=x), fail_id):
        z11 = script.build(
            None, early_rows=[*saved_rec, other_phys], attempts=[rec_fail], include_unpermitted=True
        )
        assert z11["summary"]["distinct_runs"] == 1
        anon11 = next(r for r in z11["early_rows"] if r["attempt_id"] is None)
        assert anon11["completion"] == "complete" and anon11.get("reconciled_attempt_ids") is None
    for claim12, want_stats, want_comp in (
        ({"counts_sha256": x}, (2, 1), "complete"),
        ({"counts_sha256": "bad"}, (2, 1), "complete"),
        ({"counts_sha256": None, "has_invalid_counts_claim": True}, (2, 1), "complete"),
        ({"counts_sha256": None}, (1, 0), "failed"),
    ):
        z12 = script.build(
            None, early_rows=saved_rec, attempts=[fail_id | claim12], include_unpermitted=True
        )
        assert _stats(z12, s["device"]) == want_stats
        assert z12["early_rows"][0]["completion"] == want_comp

    raw_confirm = dict(a_base, attempt_id=AID)
    for recs13 in ([s], [s, stub_a], saved_rec):
        z13 = script.build(
            None, early_rows=recs13, attempts=[raw_confirm], include_unpermitted=True
        )
        (r13,) = z13["early_rows"]
        assert r13["attempt_id"] == AID
        assert r13.get("reconciled_attempt_ids") is None
        assert r13["ineligible_reasons"] == []

    with pytest.raises(NoiseVaultError):
        script.build(
            None,
            early_rows=[dict(s, linked_attempt_ids=[AID], reconciled_attempt_ids=[AID, AID])],
        )

    # R20-14 (Opus F-2) & R20-15: conflicting claims keep stable inventory across 3 builds, and
    # invalid or conflicting copies across one submission never create reconciled_attempt_ids.
    ok_a14 = dict(a_base, attempt_id=AID)
    fail_x14 = dict(ok_a14, status="failed", counts_sha256=x)
    for name14, st_in, raw_in, want_stats in (
        ("other_fail", ok_a14, fail_x14, (2, 0)),
        ("other_ok", ok_a14, dict(ok_a14, counts_sha256=x), (2, 1)),
        ("invalid", dict(ok_a14, counts="bad"), dict(fail_x14, counts_sha256=None), (2, 0)),
    ):
        cur_rows = [s, script.attempt_row(st_in)]
        for step in range(3):
            z14 = script.build(
                None, early_rows=cur_rows, attempts=[raw_in], include_unpermitted=True
            )
            assert _stats(z14, s["device"]) == want_stats
            all_14 = z14["rows"] + z14.get("early_rows", [])
            acqs_14 = [r for r in all_14 if r.get("run_counts") == s["run_counts"]]
            assert len(all_14) == 2 and len(acqs_14) == 1 and acqs_14[0]["attempt_id"] is None
            cur_rows = _reload(z14, f"r20_14_{name14}_{step}")

    for change_name, change in (
        ("counts", {"counts": "bad"}),
        ("device", {"device": "other"}),
        ("invalid_flag", {"has_invalid_counts_claim": True}),
    ):
        other15 = script.attempt_row(ok_a14 | change)
        prior15 = script.build(None, early_rows=[stub_a, other15], include_unpermitted=True)
        prior_rel = _reload(prior15, f"r20_15_prior_{change_name}")
        for idx, copies15 in enumerate(([stub_a, other15], [other15, stub_a], prior_rel)):
            z15 = script.build(None, early_rows=[s, *copies15], include_unpermitted=True)
            assert z15["early_rows"][0].get("reconciled_attempt_ids") is None
            later15 = script.build(
                None,
                early_rows=_reload(z15, f"r20_15_{change_name}_{idx}"),
                attempts=[{"attempt_id": AID, "status": "failed"}],
            )
            assert later15["summary"]["distinct_runs"] == 1


def _reload_table(tmp_path: Path, z: dict[str, Any], name: str) -> list[dict[str, Any]]:
    p = tmp_path / f"{name}.json"
    p.write_bytes(script.write(z, p, "R")[p])
    return script.load_early_rows(p)


def test_r21_legacy_sha256_ids_and_collision_denials(tmp_path: Path) -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)

    # R21-1: mixed raw/saved legacy 64-hex sha256: attempt_id propagates denials across all 4
    # storage forms and 3 builds without copying the non-unique ID onto the acquisition.
    legacy_id = "sha256:" + "7" * 64
    raw_deny_leg = {
        "attempt_id": legacy_id,
        "device": s["device"],
        "status": "failed",
        "publication_permitted": False,
        "ineligible_reasons": ["no_counts"],
    }
    raw_link_leg = {
        "attempt_id": legacy_id,
        "device": s["device"],
        "status": "collected",
        "linked_counts_sha256": [d],
        "ineligible_reasons": ["no_counts"],
    }
    for mask in ("RR", "RS", "SR", "SS"):
        sav1 = [
            script.attempt_row(r)
            for r, m in zip((raw_deny_leg, raw_link_leg), mask, strict=True)
            if m == "S"
        ]
        raw1 = [r for r, m in zip((raw_deny_leg, raw_link_leg), mask, strict=True) if m == "R"]
        cur1 = [s, *sav1]
        for step in range(3):
            z1_pub = script.build(None, early_rows=cur1, attempts=raw1)
            assert z1_pub["summary"]["distinct_runs"] == 0
            assert site.hardware_status(z1_pub)["count1"] == []
            z1_priv = script.build(None, early_rows=cur1, attempts=raw1, include_unpermitted=True)
            acq1 = next(r for r in z1_priv["early_rows"] if r.get("run_counts") == d)
            assert acq1["attempt_id"] is None and acq1["publication_permitted"] is False
            cur1 = _reload_table(tmp_path, z1_priv, f"r21_1_{mask}_{step}")

    # R21-2: uppercase or padded sha256: substitute ID matches canonical lowercase across build,
    # summary_counts, and markdown.
    deny_up = {
        "attempt_id": "  SHA256:" + "8" * 64 + " ",
        "device": "aux",
        "completion": "complete",
        "ineligible_reasons": ["no_counts"],
        "publication_permitted": False,
    }
    link_low = {
        "attempt_id": "sha256:" + "8" * 64,
        "device": "aux",
        "completion": "failed",
        "ineligible_reasons": ["no_counts"],
        "linked_counts_sha256": [d],
    }
    z2 = script.build(None, early_rows=[s, deny_up, link_low])
    assert z2["summary"]["distinct_runs"] == 0
    s2 = script.summary_counts([s, deny_up, link_low])
    assert s2["count_1_vendors"] == 0 and s2["per_device"][s["device"]]["permitted"] == 0
    assert s["device"] not in script.markdown({"rows": [s, deny_up, link_low]}, "R")

    # R21-3 & malformed linked_attempt_ids: unnamed digest collision across counts_sha256/counts/
    # run_counts, and invalid linked_attempt_ids entry blocks ID assignment while preserving denial.
    opts_r3 = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c_r3 = _hardware(opts_r3 | {"scheduled_role": "scheduled", "attempt_id": AID})
    f_r3 = tmp_path / "r21_3"
    _save(f_r3, c_r3, "one.counts.json")
    perm_r3 = {"attempt_id": AID, "status": "collected", "publication_permitted": True}
    one_r3 = {
        "device": "line",
        "status": "collected",
        "counts_sha256": c_r3.sha256,
        "linked_attempt_ids": [AID],
    }
    for field in ("counts_sha256", "counts", "run_counts"):
        two_r3 = {
            "device": "line",
            "status": "collected",
            "extra_counts_sha256": [x],
            field: c_r3.sha256,
        }
        z3 = script.build(f_r3, attempts=[perm_r3, one_r3, two_r3])
        assert z3["summary"]["distinct_runs"] == 0
        z3_mix = script.build(
            f_r3, early_rows=[script.attempt_row(one_r3)], attempts=[perm_r3, two_r3]
        )
        assert z3_mix["summary"]["distinct_runs"] == 0
    bad_links = dict(an, linked_attempt_ids=[False, OTHER_AID])
    deny_other = {"attempt_id": OTHER_AID, "publication_permitted": False}
    z3_priv = script.build(
        None, early_rows=[s], attempts=[bad_links, deny_other], include_unpermitted=True
    )
    acq3b = next(r for r in z3_priv["early_rows"] if r.get("run_counts") == d)
    assert acq3b["attempt_id"] is None and acq3b["publication_permitted"] is False
    assert (
        script.build(None, early_rows=[s], attempts=[bad_links, deny_other])["summary"][
            "distinct_runs"
        ]
        == 0
    )


def test_r21_direct_hardware_evidence_and_placeholder_permissions(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    y = "sha256:" + "5" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)
    an = dict(a_base, attempt_id=AID)

    # R21-4: secondary direct hardware evidence survives private save/reload, while link-only
    # secondary digests do not upgrade simulated runs.
    sim_x = dict(
        s,
        counts=x,
        run_counts=x,
        source="simulated",
        device_type="simulator",
        publication_permitted=None,
    )
    for field, val in (("counts_sha256", x), ("extra_counts_sha256", [x]), ("counts", x)):
        hw_copy = dict(s, **{field: val})
        z4_p = script.build(None, early_rows=[s, hw_copy], include_unpermitted=True)
        rel4 = _reload_table(tmp_path, z4_p, f"r21_4_{field}")
        z4_pub = script.build(None, early_rows=[*rel4, sim_x])
        assert all(r.get("run_counts") != x for r in z4_pub["rows"] + z4_pub["early_rows"])
    hw_link_only = dict(s, linked_counts_sha256=[x])
    z4_ctrl = script.build(None, early_rows=[hw_link_only, sim_x])
    assert any(r.get("run_counts") == x for r in z4_ctrl["early_rows"])

    # R21-5: all 16 storage forms of 4-record unnamed placeholder permission check agree and stay
    # private when unpermitted.
    u_ok = {k: v for k, v in a_base.items() if k not in ("status", "publication_permitted")}
    u_x = dict(u_ok, counts_sha256=x, publication_permitted=False)
    f_d = dict(a_base, status="failed", publication_permitted=None)
    f_x = dict(f_d, counts_sha256=x, extra_counts_sha256=[d])
    quad = (u_ok, u_x, f_d, f_x)
    priv_sigs: set[tuple[Any, ...]] = set()
    for bits in range(16):
        mask = tuple("S" if (bits >> i) & 1 else "R" for i in range(4))
        sav5 = [script.attempt_row(r) for r, m in zip(quad, mask, strict=True) if m == "S"]
        raw5 = [r for r, m in zip(quad, mask, strict=True) if m == "R"]
        z5_pub = script.build(None, early_rows=[s, *sav5], attempts=raw5)
        assert z5_pub["summary"]["distinct_runs"] == 0
        z5_priv = script.build(None, early_rows=[s, *sav5], attempts=raw5, include_unpermitted=True)
        priv_sigs.add((_stats(z5_priv, s["device"]), z5_priv["summary"]["distinct_runs"]))
    assert len(priv_sigs) == 1

    # R21-6 & Opus N-2: numeric/non-Boolean permissions terminate deterministically without loops.
    for perm_val in (1, 1.0, 0, False, "1", "pending"):
        stub_p = script.attempt_row(dict(an, publication_permitted=perm_val))
        z6 = script.build(None, early_rows=[s, stub_p])
        assert z6["summary"]["distinct_runs"] == 0
        s6 = script.summary_counts([s, stub_p])
        assert s6["count_1_vendors"] == 0 and s6["per_device"][s["device"]]["permitted"] == 0
        assert s["device"] not in script.markdown({"rows": [s, stub_p]}, "R")
    st_p1 = script.attempt_row(dict(an, publication_permitted="alpha"))
    st_p2 = script.attempt_row(dict(an, publication_permitted="beta"))
    z6_ab = script.build(None, early_rows=[s, st_p1, st_p2], include_unpermitted=True)
    z6_ba = script.build(None, early_rows=[s, st_p2, st_p1], include_unpermitted=True)
    assert (
        z6_ab["early_rows"][0]["publication_permitted"]
        == z6_ba["early_rows"][0]["publication_permitted"]
    )

    # R21-19: first public JSON matches Markdown and reloads after fixed-point hardware upgrade.
    sim_a19 = dict(
        s,
        counts=x,
        run_counts=x,
        attempt_id=AID,
        extra_counts_sha256=[y],
        source="simulated",
        device_type="simulator",
        publication_permitted=True,
    )
    sim_b19 = dict(
        s,
        counts=y,
        run_counts=y,
        attempt_id=None,
        source="simulated",
        device_type="simulator",
        publication_permitted=None,
    )
    hw_st19 = script.attempt_row(
        dict(an, counts_sha256=x, source="hardware", device_type="qpu", publication_permitted=False)
    )
    z19_pub = script.build(None, early_rows=[sim_a19, sim_b19, hw_st19])
    assert z19_pub.get("early_rows", []) == [] and z19_pub["summary"]["distinct_runs"] == 0
    assert s["device"] not in script.markdown(z19_pub, "R")


def test_r21_physical_id_timestamps_and_source_conflicts(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)
    an = dict(a_base, attempt_id=AID)

    # R21-8: physical ID A on other(A, X) prevents re-assigning A onto s(D) across reloads.
    other_a = dict(s, counts=x, run_counts=x, attempt_id=AID)
    ok_d = dict(an, counts_sha256=d)
    ok_x = dict(an, counts_sha256=x)
    z8 = script.build(
        None, early_rows=[s, other_a], attempts=[ok_d, ok_x], include_unpermitted=True
    )
    rel8 = _reload_table(tmp_path, z8, "r21_8")
    later8 = script.build(
        None,
        early_rows=rel8,
        attempts=[{"attempt_id": AID, "status": "failed"}],
        include_unpermitted=True,
    )
    assert later8["summary"]["distinct_runs"] == 1
    assert all(r["run_counts"][:7] == "sha256:" for r in later8["early_rows"])

    # R21-9 & R5-A: UTC run_at conflicts persist across merges and planned_at stays separate.
    t1 = "2026-12-14T10:00:00Z"
    t1_eq = "2026-12-14T10:00:00+00:00"
    t2 = "2026-12-14T11:00:00Z"
    a_t1 = dict(an, run_at=t1)
    a_t2 = dict(an, run_at=t2)
    z9_eq = script.build(
        None,
        early_rows=[dict(s, run_at=t1)],
        attempts=[dict(an, run_at=t1_eq)],
        include_unpermitted=True,
    )
    assert "contradictory_attempt" not in z9_eq["early_rows"][0]["ineligible_reasons"]
    for idx, pair9 in enumerate(([a_t1, a_t2], [a_t2, a_t1])):
        pre9 = script.build(
            None,
            early_rows=[script.attempt_row(pair9[0]), script.attempt_row(pair9[1])],
            include_unpermitted=True,
        )
        z9 = script.build(
            None,
            early_rows=[dict(s, run_at=t1), *_reload_table(tmp_path, pre9, f"r21_9_{idx}")],
            include_unpermitted=True,
        )
        acq9 = next(r for r in z9["early_rows"] if r.get("run_counts") == d)
        assert "contradictory_attempt" in acq9["ineligible_reasons"]
    st_planned = script.attempt_row(
        {
            "attempt_id": AID,
            "device": "   ",
            "planned_at": t1,
            "counts_sha256": d,
            "status": "collected",
            "publication_permitted": True,
        }
    )
    assert st_planned["run_at"] is None and st_planned["planned_at"] == t1
    assert st_planned["device"] == "unknown"
    with pytest.raises(NoiseVaultError):
        script.build(None, early_rows=[dict(s, planned_at="not-a-date")])

    # R21-10: explicit source="simulated" raw attempt with source_unspecified=True still conflicts.
    raw_sim_flag = dict(an, source="simulated", source_unspecified=True)
    z10 = script.build(None, early_rows=[s], attempts=[raw_sim_flag], include_unpermitted=True)
    acq10 = next(r for r in z10["early_rows"] if r.get("run_counts") == d)
    assert "contradictory_attempt" in acq10["ineligible_reasons"]

    # R21-11 & R21-12: saved physical ID enters collision inventory, and physical B retires all
    # reconciled_attempt_ids on an anonymous acquisition.
    s_rec = dict(s, linked_attempt_ids=[AID], reconciled_attempt_ids=[AID])
    raw_b = dict(a_base, attempt_id=OTHER_AID)
    z12 = script.build(None, early_rows=[s_rec], attempts=[raw_b], include_unpermitted=True)
    (r12,) = z12["early_rows"]
    assert r12["attempt_id"] == OTHER_AID and r12.get("reconciled_attempt_ids") is None

    # Opus F-2: blank, whitespace, empty, or unknown stub device never contradicts across forms.
    for blank_dev in (None, "", "   ", "unknown"):
        ok_b = dict(an, device=blank_dev)
        fail_b = {
            k: v
            for k, v in dict(an, status="failed", device=blank_dev).items()
            if k != "counts_sha256"
        }
        for mask in ("RR", "RS", "SR", "SS"):
            sav_f2 = [
                script.attempt_row(r) for r, m in zip((ok_b, fail_b), mask, strict=True) if m == "S"
            ]
            raw_f2 = [r for r, m in zip((ok_b, fail_b), mask, strict=True) if m == "R"]
            cur_f2 = [s, *sav_f2]
            for step in range(3):
                zf2 = script.build(
                    None, early_rows=cur_f2, attempts=raw_f2, include_unpermitted=True
                )
                assert _stats(zf2, s["device"]) == (1, 0)
                acq_f2 = next(r for r in zf2["early_rows"] if r.get("run_counts") == d)
                assert "contradictory_attempt" not in acq_f2["ineligible_reasons"]
                cur_f2 = _reload_table(
                    tmp_path, zf2, f"opus_f2_{blank_dev or 'none'}_{mask}_{step}"
                )


def test_r21_submission_retention_pending_stubs_and_order_parity(tmp_path: Path) -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    y = "sha256:" + "5" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)
    an = dict(a_base, attempt_id=AID)

    # R21-13: summary_counts matches build on superseded vs conflicting stubs.
    st_conflict_13 = script.attempt_row(dict(an, counts_sha256=x, status="failed"))
    st_ok_13 = script.attempt_row(an)
    z13 = script.build(None, early_rows=[s, st_ok_13, st_conflict_13], include_unpermitted=True)
    assert script.summary_counts(z13["early_rows"]) == z13["summary"]

    # R21-14 (R3-A Cases 1-3) & Opus F-1 (Cases 1-2): submission-level retention across all forms.
    ok_ax = dict(an, counts_sha256=x)
    fail_ax = dict(an, status="failed", counts_sha256=x)
    s_named = dict(s, attempt_id=AID)
    z14_c1 = script.build(None, early_rows=[s_named], attempts=[fail_ax], include_unpermitted=True)
    assert _stats(z14_c1, s["device"]) == (2, 0)
    z14_c2 = script.build(None, early_rows=[s], attempts=[an, fail_ax], include_unpermitted=True)
    assert _stats(z14_c2, s["device"]) == (2, 0)
    other_anon = dict(s, counts=x, run_counts=x, attempt_id=None)
    z14_c3 = script.build(
        None, early_rows=[s, other_anon], attempts=[an, ok_ax], include_unpermitted=True
    )
    assert _stats(z14_c3, s["device"]) == (3, 2)

    for case_name, acq_f1, pair_f1, want_priv, want_pub in (
        (
            "f1_case1",
            s_named,
            (
                _claim(s_named, attempt_id=AID, counts_sha256=d),
                _claim(s_named, attempt_id=AID, counts_sha256=x, status="failed"),
            ),
            (2, 0),
            (1, 0),
        ),
        (
            "f1_case2",
            s,
            (
                _claim(s, attempt_id=OTHER_AID, counts_sha256=d, extra_counts_sha256=[x]),
                _claim(
                    s,
                    attempt_id=OTHER_AID,
                    counts_sha256=d,
                    extra_counts_sha256=[x],
                    status="failed",
                    publication_permitted=True,
                ),
            ),
            (2, 0),
            (2, 0),
        ),
    ):
        for mask in ("RR", "RS", "SR", "SS"):
            sav_f1 = [script.attempt_row(r) for r, m in zip(pair_f1, mask, strict=True) if m == "S"]
            raw_f1 = [r for r, m in zip(pair_f1, mask, strict=True) if m == "R"]
            cur_f1 = [acq_f1, *sav_f1]
            for step in range(3):
                zp = script.build(
                    None, early_rows=cur_f1, attempts=raw_f1, include_unpermitted=True
                )
                zpub = script.build(None, early_rows=cur_f1, attempts=raw_f1)
                assert _stats(zp, s["device"]) == want_priv
                assert _stats(zpub, s["device"]) == want_pub
                cur_f1 = _reload_table(tmp_path, zp, f"{case_name}_{mask}_{step}")

    # R21-15 & R21-16: empty-digest unnamed stubs stay distinct by explicit completion, and named
    # pending stubs honor explicit permissions.
    e_ok = script.attempt_row(
        {"device": s["device"], "status": "collected", "publication_permitted": True}
    )
    e_fail = script.attempt_row(
        {"device": s["device"], "status": "failed", "publication_permitted": True}
    )
    z15 = script.build(None, early_rows=[e_ok, e_fail], include_unpermitted=True)
    assert len(z15["early_rows"]) == 2
    p_named_deny = script.attempt_row(
        {
            "attempt_id": AID,
            "device": s["device"],
            "status": "failed",
            "publication_permitted": False,
        }
    )
    p_named_perm = script.attempt_row(
        {
            "attempt_id": AID,
            "device": s["device"],
            "status": "collected",
            "publication_permitted": True,
        }
    )
    assert script.build(None, early_rows=[p_named_deny]).get("early_rows", []) == []
    assert (
        script.build(
            None,
            early_rows=[p_named_perm],
            attempts=[
                {
                    "attempt_id": AID,
                    "device": s["device"],
                    "status": "failed",
                    "publication_permitted": True,
                }
            ],
        )["early_rows"][0]["publication_permitted"]
        is True
    )
    assert (
        script.build(
            None,
            early_rows=[p_named_deny],
            attempts=[
                {
                    "attempt_id": AID,
                    "device": s["device"],
                    "status": "collected",
                    "publication_permitted": True,
                }
            ],
        ).get("early_rows", [])
        == []
    )

    # R21-17 & sorted ineligible_reasons: reversed order gives identical run_counts and reasons.
    s_y = dict(s, counts=y, run_counts=y, attempt_id=None)
    st_xy = script.attempt_row(dict(an, counts_sha256=y, extra_counts_sha256=[x]))
    st_yx = script.attempt_row(dict(an, counts_sha256=x, extra_counts_sha256=[y]))
    z17_a = script.build(None, early_rows=[other_anon, s_y, st_xy], include_unpermitted=True)
    z17_b = script.build(None, early_rows=[s_y, other_anon, st_yx], include_unpermitted=True)
    assert z17_a == z17_b and _stats(z17_a, s["device"]) == (3, 2)
    for row17 in z17_a["early_rows"]:
        reasons17 = row17.get("ineligible_reasons") or []
        assert reasons17 == sorted(reasons17)

    # R21-18: all 8 storage forms x 3 builds (including RSS raw placeholder replay) match (2, 1).
    u_18 = {k: v for k, v in a_base.items() if k != "status"}
    f_x18 = dict(a_base, status="failed", counts_sha256=x)
    ok_d18 = dict(a_base, status="collected", counts_sha256=d)
    tri18 = (ok_d18, u_18, f_x18)
    for bits in range(8):
        mask = "".join("S" if (bits >> i) & 1 else "R" for i in range(3))
        sav18 = [script.attempt_row(r) for r, m in zip(tri18, mask, strict=True) if m == "S"]
        raw18 = [r for r, m in zip(tri18, mask, strict=True) if m == "R"]
        cur18 = [s, *sav18]
        for step in range(3):
            z18 = script.build(None, early_rows=cur18, attempts=raw18, include_unpermitted=True)
            z18_pub = script.build(None, early_rows=cur18, attempts=raw18)
            assert _stats(z18, s["device"]) == (2, 1)
            assert _stats(z18_pub, s["device"]) == (2, 1)
            assert site.hardware_status(z18_pub)["count1"] == ["iqm"]
            cur18 = _reload_table(tmp_path, z18, f"r21_18_{mask}_{step}")


def _split_claims(
    claims: list[dict[str, Any]] | tuple[dict[str, Any], ...], mask: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs = list(zip(claims, mask, strict=True))
    return [script.attempt_row(c) for c, m in pairs if m == "S"], [c for c, m in pairs if m == "R"]


def test_r22_retired_placeholder_denies_live_hardware_permission(tmp_path: Path) -> None:
    site = _load_site_module()
    opts_unperm = {k: v for k, v in QUALIFIED_OPTIONS.items() if k != "publication_permitted"}
    c1 = _hardware(opts_unperm | {"scheduled_role": "scheduled"})
    p1 = {"device": "line", "scheduled_role": "scheduled", "counts_sha256": c1.sha256}
    claims1 = [
        dict(p1, status="collected"),
        dict(p1, status="failed"),
        dict(p1, publication_permitted=True),
    ]
    for mask in ("RRR", "RSR", "SRR", "SSR"):
        folder = tmp_path / f"r22_1_{mask}"
        _save(folder, c1, "one.counts.json")
        ss1, rr1 = _split_claims(claims1, mask)
        for idx, rec in enumerate(rr1):
            (folder / f"{idx}.attempt.json").write_text(json.dumps(rec))
        early = folder / "saved.json"
        early.write_text(json.dumps(ss1))
        out = folder / "public.json"
        assert script.main([str(folder), "--early-rows", str(early), "-o", str(out)]) == 0
        z1 = json.loads(out.read_text())
        assert c1.sha256 not in out.read_text()
        assert z1["summary"]["distinct_runs"] == 0
        assert site.hardware_status(z1)["weekly"] == 0
        assert "`line`" not in out.with_suffix(".md").read_text()


def test_r22_unnamed_claimants_and_placeholder_bridges(tmp_path: Path) -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    a_base = _claim(s, counts_sha256=d, publication_permitted=True)
    an = dict(a_base, attempt_id=AID)
    sim = dict(s, source="simulated", device_type="simulator", publication_permitted=None)

    # R22-3: identical failed no_counts records stay one claimant across all 4 storage forms.
    failed3 = dict(a_base, status="failed", ineligible_reason="no_counts")
    for mask in ("RR", "RS", "SR", "SS"):
        ss3, rr3 = _split_claims([failed3, failed3], mask)
        cur3 = [s, *ss3]
        for step in range(3):
            z3_pub = script.build(None, early_rows=cur3, attempts=rr3)
            z3_priv = script.build(None, early_rows=cur3, attempts=rr3, include_unpermitted=True)
            assert _stats(z3_pub, s["device"]) == (1, 0)
            assert site.hardware_status(z3_pub)["count1"] == []
            cur3 = _reload_table(tmp_path, z3_priv, f"r22_3_{mask}_{step}")

    # R22-4: live anonymous and named counts respect a saved failure bridged by a placeholder.
    for uid in (None, AID):
        c4 = _hardware(
            QUALIFIED_OPTIONS
            | {"scheduled_role": "scheduled"}
            | ({} if uid is None else {"attempt_id": uid})
        )
        folder4 = tmp_path / f"r22_4_{uid or 'anon'}"
        _save(folder4, c4, "one.counts.json")
        p4 = {"device": "line", "scheduled_role": "scheduled"}
        failed4 = dict(p4, counts_sha256=x, status="failed")
        bridge4 = dict(p4, counts_sha256=c4.sha256, extra_counts_sha256=[x])
        for mask in ("RR", "RS", "SR", "SS"):
            ss4, rr4 = _split_claims([failed4, bridge4], mask)
            z4 = script.build(folder4, early_rows=ss4, attempts=rr4)
            assert z4["rows"][0]["completion"] == "failed"
            assert site.hardware_status(z4)["weekly"] == 0

    # R22-15: multi-completion unnamed placeholder does not create an extra claimant before reload.
    u15 = {k: v for k, v in dict(a_base, extra_counts_sha256=[x]).items() if k != "status"}
    claims15 = [
        dict(a_base, status="cancelled"),
        u15,
        a_base,
        dict(an, status="failed", counts_sha256=x),
    ]
    for mask in ("SSRR", "RRRR", "SSSS"):
        ss15, rr15 = _split_claims(claims15, mask)
        cur15 = [s, dict(s, counts=x, run_counts=x), *ss15]
        for step in range(3):
            z15_priv = script.build(None, early_rows=cur15, attempts=rr15, include_unpermitted=True)
            z15_pub = script.build(None, early_rows=cur15, attempts=rr15)
            assert _stats(z15_priv, s["device"]) == (3, 1)
            assert z15_pub["summary"]["distinct_runs"] == 1
            cur15 = _reload_table(tmp_path, z15_priv, f"r22_15_{mask}_{step}")
            row_x15 = next(row for row in cur15 if row.get("counts") == x)
            assert row_x15["completion"] == "failed"

    # R22-20: pending row digest fields remain stable across reloads for RSS and SSR.
    both20 = dict(a_base, extra_counts_sha256=[x])
    u20 = {k: v for k, v in both20.items() if k != "status"}
    f20 = dict(a_base, status="failed", counts_sha256=x)
    for claims20, mask, expected20 in (
        ([dict(a_base, status="failed"), both20, f20], "RSS", (True, False)),
        ([both20, u20, f20], "SSR", (False, True)),
    ):
        ss20, rr20 = _split_claims(claims20, mask)
        cur20 = [s, *ss20]
        seen20: list[tuple[bool, bool]] = []
        for step in range(2):
            z20 = script.build(None, early_rows=cur20, attempts=rr20, include_unpermitted=True)
            pending20 = next(
                row
                for row in z20["rows"] + z20["early_rows"]
                if row.get("completion") == "failed" and "no_counts" in row["ineligible_reasons"]
            )
            seen20.append(
                (pending20.get("run_counts") == d, d in pending20.get("linked_counts_sha256", []))
            )
            cur20 = _reload_table(tmp_path, z20, f"r22_20_{mask}_{step}")
        assert seen20 == [expected20, expected20]

    # R22-21: two-digest unspecified placeholder flags contradictory_attempt on build 0 and 1.
    u21 = {k: v for k, v in dict(a_base, extra_counts_sha256=[x]).items() if k != "status"}
    raw21 = [u21, dict(a_base, linked_counts_sha256=[x]), dict(a_base, status="failed")]
    cur21 = [sim]
    seen21: list[list[tuple[str, bool]]] = []
    for step in range(2):
        z21_pub = script.build(None, early_rows=cur21, attempts=raw21)
        stubs21 = [
            row
            for row in z21_pub["rows"] + z21_pub["early_rows"]
            if "no_counts" in row["ineligible_reasons"]
        ]
        seen21.append(
            [
                (row["completion"], "contradictory_attempt" in row["ineligible_reasons"])
                for row in stubs21
            ]
        )
        cur21 = _reload_table(
            tmp_path,
            script.build(None, early_rows=cur21, attempts=raw21, include_unpermitted=True),
            f"r22_21_{step}",
        )
    assert seen21[0] == seen21[1] == [("complete", True), ("failed", True)]


def test_r22_live_direct_hardware_claim_survives_private_save(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    x = "sha256:" + "4" * 64
    sim = dict(s, source="simulated", device_type="simulator", publication_permitted=None)
    c17 = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "scheduled", "attempt_id": AID})
    folder17 = tmp_path / "r22_17"
    _save(folder17, c17, "one.counts.json")
    (old17,) = script.build(folder17)["rows"]
    xsim17 = dict(sim, run_counts=x, counts=x)
    claim17 = {
        "attempt_id": AID,
        "status": "collected",
        "device": "line",
        "scheduled_role": "scheduled",
        "source": "hardware",
        "counts_sha256": x,
    }
    for mask in ("R", "S"):
        ss17, rr17 = _split_claims([claim17], mask)
        first17 = script.build(
            folder17, early_rows=[old17, *ss17], attempts=rr17, include_unpermitted=True
        )
        saved17 = _reload_table(tmp_path, first17, f"r22_17_{mask}")
        now17 = script.build(folder17, early_rows=[old17, *ss17, xsim17], attempts=rr17)
        next17 = script.build(None, early_rows=[*saved17, xsim17])
        assert not any(row.get("counts") == x for row in now17.get("early_rows", []))
        assert not any(row.get("counts") == x for row in next17.get("early_rows", []))
        assert "p = 0.005" not in script.markdown(next17, "R")
    link_only17 = {
        "attempt_id": AID,
        "status": "collected",
        "device": "line",
        "scheduled_role": "scheduled",
        "source": "hardware",
        "linked_counts_sha256": [x],
    }
    link_pub17 = script.build(folder17, early_rows=[old17, xsim17], attempts=[link_only17])
    assert any(row.get("counts") == x for row in link_pub17.get("early_rows", []))


def test_r22_submission_conflicts_and_unresolved_pending_claims(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    fail_later = {"attempt_id": AID, "device": s["device"], "status": "failed"}

    def _later_runs(z: dict[str, Any], name: str) -> int:
        return script.build(
            None, early_rows=_reload_table(tmp_path, z, name), attempts=[fail_later]
        )["summary"]["distinct_runs"]

    # R22-5: prior conflicts block reconciliation across reloads for device/invalid-claim copies.
    for tag, change in (("dev", {"device": "other"}), ("inv", {"has_invalid_counts_claim": True})):
        cur5 = [s, script.attempt_row(dict(an, **change))]
        for step in range(2):
            z5 = script.build(None, early_rows=cur5, attempts=[an], include_unpermitted=True)
            cur5 = _reload_table(tmp_path, z5, f"r22_5_{tag}_{step}")
            acq5 = next(r for r in cur5 if r.get("run_counts") == d)
            assert acq5.get("reconciled_attempt_ids") is None
            assert _later_runs(z5, f"r22_5_later_{tag}_{step}") == 1

    # R22-6: live physical-ID assignment checks whole-submission saved conflicts across 3 builds.
    c6 = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "scheduled"})
    folder6 = tmp_path / "r22_6"
    _save(folder6, c6, "one.counts.json")
    p6 = {"attempt_id": AID, "device": "line", "scheduled_role": "scheduled", "status": "collected"}
    raw6 = dict(p6, counts_sha256=c6.sha256, publication_permitted=True)
    cur6 = [script.attempt_row(p6), script.attempt_row(dict(p6, device="other", status="failed"))]
    for step in range(3):
        z6 = script.build(folder6, early_rows=cur6, attempts=[raw6], include_unpermitted=True)
        assert z6["rows"][0].get("attempt_id") is None
        assert _stats(z6, "line") == (2, 0)
        cur6 = _reload_table(tmp_path, z6, f"r22_6_{step}")

    # R22-7: selected live claim preserves the unresolved pending attempt across all 4 forms.
    for uid in (None, AID):
        c7 = _hardware(
            QUALIFIED_OPTIONS
            | {"scheduled_role": "scheduled"}
            | ({} if uid is None else {"attempt_id": uid})
        )
        folder7 = tmp_path / f"r22_7_{uid or 'anon'}"
        _save(folder7, c7, "one.counts.json")
        p7 = {"device": "line", "scheduled_role": "scheduled", "attempt_id": AID}
        good7 = dict(p7, counts_sha256=c7.sha256, status="collected", publication_permitted=True)
        bad7 = dict(p7, counts_sha256=x, status="failed")
        for mask in ("RR", "RS", "SR", "SS"):
            ss7, rr7 = _split_claims([good7, bad7], mask)
            z7 = script.build(folder7, early_rows=ss7, attempts=rr7)
            assert _stats(z7, "line") == (2, 0)

    # All 6 R21-11 arrangements (saved-only, live-only, live+saved x raw/saved failure) give (2, 0).
    c11 = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "scheduled", "attempt_id": AID})
    folder11 = tmp_path / "r21_11"
    _save(folder11, c11, "one.counts.json")
    (copy11,) = script.build(folder11)["rows"]
    failed11 = {
        "attempt_id": AID,
        "device": "line",
        "status": "failed",
        "publication_permitted": True,
        "scheduled_role": "scheduled",
        "counts_sha256": x,
    }
    for src11, saved11 in ((None, [copy11]), (folder11, []), (folder11, [copy11])):
        for is_raw11 in (False, True):
            ss11 = saved11 if is_raw11 else [*saved11, script.attempt_row(failed11)]
            z11 = script.build(
                src11,
                early_rows=ss11,
                attempts=[failed11] if is_raw11 else [],
                include_unpermitted=True,
            )
            assert _stats(z11, "line") == (2, 0)


def test_r22_timestamps_profile_persistence_and_live_vs_saved_conflicts(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    fail_later = {"attempt_id": AID, "device": s["device"], "status": "failed"}

    def _later_runs(z: dict[str, Any], name: str) -> int:
        return script.build(
            None, early_rows=_reload_table(tmp_path, z, name), attempts=[fail_later]
        )["summary"]["distinct_runs"]

    # R22-10: sole valid execution time survives stub merge and reload to block bad reconciliation.
    bad10 = script.attempt_row(dict(an, run_at="2027-01-04T10:00:01Z"))
    neutral10 = script.attempt_row(dict(an, device="IQM-Garnet"))
    merged10 = _reload_table(
        tmp_path,
        script.build(None, early_rows=[bad10, neutral10], include_unpermitted=True),
        "r22_10_pre",
    )
    assert merged10[0]["run_at"] == "2027-01-04T10:00:01Z"
    for idx, stubs10 in enumerate(([bad10, neutral10], merged10)):
        z10 = script.build(None, early_rows=[s, *stubs10], include_unpermitted=True)
        acq10 = next(r for r in z10["early_rows"] if r.get("run_counts") == d)
        assert acq10.get("reconciled_attempt_ids") is None
        assert _later_runs(z10, f"r22_10_{idx}") == 1

    # R22-12: equivalent planning timestamps with UTC offset or Z derive identical UTC dates.
    for idx, when in enumerate(("2027-01-03T23:59:00-01:00", "2027-01-04T00:59:00Z")):
        raw12 = {k: v for k, v in dict(an, planned_at=when).items() if k != "date"}
        saved12 = script.attempt_row(raw12)
        assert saved12["date"] == "2027-01-04"
        assert (
            _later_runs(
                script.build(None, early_rows=[s], attempts=[raw12], include_unpermitted=True),
                f"r22_12_raw_{idx}",
            )
            == 0
        )
        assert (
            _later_runs(
                script.build(None, early_rows=[s, saved12], include_unpermitted=True),
                f"r22_12_sav_{idx}",
            )
            == 0
        )

    # R22-14: saved stub preserves profile_id and profile_fingerprint so conflicts survive save.
    target14 = dict(s, calibration={"id": s["device"], "fingerprint": "2" * 64})
    for key, val in (("profile_id", "other"), ("profile_fingerprint", "1" * 64)):
        rec14 = dict(an, **{key: val})
        saved14 = script.attempt_row(rec14)
        assert saved14[key] == val
        assert (
            _later_runs(
                script.build(
                    None, early_rows=[target14], attempts=[rec14], include_unpermitted=True
                ),
                f"r22_14_raw_{key}",
            )
            == 1
        )
        assert (
            _later_runs(
                script.build(None, early_rows=[target14, saved14], include_unpermitted=True),
                f"r22_14_sav_{key}",
            )
            == 1
        )

    # R22-16: strict build() rejects a saved row with a malformed linked_attempt_ids element.
    bad16 = dict(s, linked_attempt_ids=[AID, "bad"])
    with pytest.raises(nv.NoiseVaultError, match="linked_attempt_ids"):
        script.build(None, early_rows=[bad16])

    # R22-18: live-vs-saved device or run_at conflict flags contradiction and keeps live identity.
    c18 = _hardware(QUALIFIED_OPTIONS | {"scheduled_role": "scheduled", "attempt_id": AID})
    folder18 = tmp_path / "r22_18"
    _save(folder18, c18, "one.counts.json")
    raw18 = [_collected(c18)]
    (good18,) = script.build(folder18, attempts=raw18)["rows"]
    for change in ({"device": "other"}, {"run_at": "2027-01-04T10:00:01Z"}):
        bad18 = dict(good18, **change)
        z18_live = script.build(folder18, attempts=raw18, early_rows=[bad18])
        (out18,) = z18_live["early_rows"]
        assert out18["device"] == good18["device"]
        assert out18["run_at"] == good18["run_at"]
        assert out18["interval_eligible"] is False
        assert "contradictory_attempt" in out18["ineligible_reasons"]


def test_r22_direct_reports_hardware_closure_and_physical_id_conflicts() -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    r = _saved_early(
        attempt_id=None, scheduled_role="scheduled", interval_eligible=True, ineligible_reasons=[]
    )
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    sim = dict(s, source="simulated", device_type="simulator", publication_permitted=None)

    # R22-2: direct Markdown, summary_counts, build, and site agree across all 3 cross-list forms.
    hw2 = script.attempt_row({"attempt_id": AID, "status": "collected", "source": "hardware"})
    direct2 = script.attempt_row(dict(an, publication_permitted=None))
    for u2, main2, early2 in (
        (dict(sim, attempt_id=AID), [], [hw2]),
        (sim, [direct2], [hw2]),
        (sim, [], [direct2, hw2]),
    ):
        for perm in (None, True):
            z2 = {"rows": [dict(u2, publication_permitted=perm), *main2], "early_rows": early2}
            pub2 = script.build(None, early_rows=[*z2["rows"], *early2])
            md2 = script.markdown(z2, "R")
            sm2 = script.summary_counts(z2["rows"], early2)
            st2 = site.hardware_status(z2)
            if perm is None:
                assert d not in json.dumps(pub2)
                assert "p = 0.005" not in md2
                assert pub2["summary"]["count_1_vendors"] == 0
                assert sm2["count_1_vendors"] == 0
                assert st2["count1"] == []
            else:
                assert d in json.dumps(pub2)
                assert "p = 0.005" in md2
                assert pub2["summary"]["count_1_vendors"] == 1
                assert sm2["count_1_vendors"] == 1
                assert st2["count1"] == ["iqm"]

    # R22-8: direct reports enforce same-physical-ID conflict and worst completion across lists.
    for state in ("complete", "failed"):
        one8 = dict(r, attempt_id=AID)
        two8 = dict(one8, counts=x, run_counts=x, completion=state)
        for main8, early8 in (([one8, two8], []), ([one8], [two8])):
            sm8 = script.summary_counts(main8, early8)
            z8 = {"rows": main8, "early_rows": early8}
            st8 = site.hardware_status(z8)
            assert sm8["count_2_devices"] == 0
            assert st8["count2Devices"] == 0
            assert "| qualified |" not in script.markdown(z8, "R")
            expected_runs = 0 if state == "failed" else 2
            assert sm8["distinct_runs"] == expected_runs
            assert st8["weekly"] + st8["early"] == expected_runs

    # R22-13: invalid or unhashable attempt_id never links hardware evidence in direct reports.
    for uid, expect_hw in (
        ("att_" + "z" * 16, False),
        ("legacy", False),
        ([], False),
        ({}, False),
        (AID, True),
    ):
        direct13 = dict(script.attempt_row(an), attempt_id=uid)
        hw13 = dict(
            script.attempt_row(dict(an, source="hardware", counts_sha256=x)), attempt_id=uid
        )
        given13 = [dict(sim, publication_permitted=True), direct13, hw13]
        assert script.summary_counts(given13)["count_1_vendors"] == (1 if expect_hw else 0)
        assert site.hardware_status({"rows": given13})["count1"] == (["iqm"] if expect_hw else [])


def test_r22_direct_reports_devices_timestamps_and_matched_stubs(tmp_path: Path) -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    r = _saved_early(
        attempt_id=None, scheduled_role="scheduled", interval_eligible=True, ineligible_reasons=[]
    )
    d = s["run_counts"]
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)

    # R22-9: case-insensitive "unknown" and blank devices never conflict and retain real device.
    for dev in ("unknown", "UNKNOWN", "UnKnown", "  "):
        z9 = script.build(
            None, early_rows=[s], attempts=[an, dict(an, device=dev)], include_unpermitted=True
        )
        p9 = tmp_path / f"r22_9_{dev.strip() or 'blank'}.json"
        p9.write_bytes(script.write(z9, p9, "R")[p9])
        later9 = script.build(
            None,
            early_rows=script.load_early_rows(p9),
            attempts=[{"attempt_id": AID, "device": s["device"], "status": "failed"}],
        )
        assert later9["summary"]["distinct_runs"] == 0
        pair9 = [r, dict(r, device=dev)]
        obj9 = {"rows": pair9}
        assert script.summary_counts(pair9)["count_2_devices"] == 1
        assert site.hardware_status(obj9)["count2Devices"] == 1
        assert "| qualified |" in script.markdown(obj9, "R")

    # R22-11: single-copy invalid, naive, or UTC-overflow run_at receives zero Count 2 credit.
    for bad_when in ("bad", "2027-01-04T10:00:00", "9999-12-31T23:30:00-02:00"):
        pair11 = [dict(r, run_at=bad_when), dict(r, run_at=None)]
        z11 = {"rows": pair11}
        assert script.summary_counts(pair11)["count_2_devices"] == 0
        assert site.hardware_status(z11)["count2Devices"] == 0
        assert "| qualified |" not in script.markdown(z11, "R")
    ok_pair11 = [dict(r, run_at=s["run_at"]), dict(r, run_at=None)]
    assert script.summary_counts(ok_pair11)["count_2_devices"] == 1
    assert site.hardware_status({"rows": ok_pair11})["count2Devices"] == 1

    # R22-19: direct reports apply matched failed stub before suppressing it.
    one19 = dict(r, attempt_id=AID)
    failed19 = script.attempt_row(dict(an, scheduled_role="scheduled", status="failed"))
    for main19, early19 in (([one19], [failed19]), ([], [one19, failed19])):
        sm19 = script.summary_counts(main19, early19)
        z19 = {"rows": main19, "early_rows": early19}
        st19 = site.hardware_status(z19)
        assert sm19["distinct_runs"] == 0
        assert sm19["count_2_devices"] == 0
        assert st19["weekly"] + st19["early"] == 0
        assert st19["count2Devices"] == 0
        assert "| qualified |" not in script.markdown(z19, "R")

    # Direct unmerged R21-13 check: summary_counts, markdown, and site match build on conflicts.
    init13_b = script.build(None, early_rows=[s, script.attempt_row(an)], include_unpermitted=True)[
        "early_rows"
    ]
    for change13 in (
        {"run_at": "2027-01-04T10:00:01Z"},
        {"device": "other"},
        {"source": "simulated"},
    ):
        bad13 = script.attempt_row(dict(an, counts_sha256=None, status="failed") | change13)
        given13_b = [*init13_b, bad13]
        built_z = script.build(None, early_rows=given13_b)
        built_sm = script.build(None, early_rows=given13_b, include_unpermitted=True)["summary"]
        direct_sm = script.summary_counts([], given13_b)
        direct_obj = {"rows": [], "early_rows": given13_b}
        assert {k: v["attempted"] for k, v in direct_sm["per_device"].items()} == {
            k: v["attempted"] for k, v in built_sm["per_device"].items()
        }
        assert direct_sm["distinct_runs"] == 1
        assert "p = 0.005" in script.markdown(direct_obj, "R")
        assert site.hardware_status(direct_obj)["early"] == 1
        assert site.hardware_status(built_z)["early"] == 1


@pytest.mark.parametrize("mask", ["RR", "RS", "SR", "SS"])
def test_r23_1_public_ambiguity_live_pair_parity(tmp_path: Path, mask: str) -> None:
    site = _load_site_module()
    folder = tmp_path / f"live_{mask}"
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled"))
    _save(folder, c, "one.counts.json")
    p = {
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    failed = dict(p, attempt_id=AID, status="failed", publication_permitted=True)
    ss = [script.attempt_row(r) for r, m in zip((p, failed), mask, strict=True) if m == "S"]
    rr = [r for r, m in zip((p, failed), mask, strict=True) if m == "R"]
    z = script.build(folder, early_rows=ss, attempts=rr)
    assert z["summary"] == script.summary_counts(z["rows"], z.get("early_rows", []))
    assert z["summary"]["distinct_runs"] == 1
    assert site.hardware_status(z)["weekly"] == 1
    assert "cover 1 date, 1 run," in script.markdown(z, "R")


def test_r23_1_saved_and_multi_acquisition_stub_ambiguity_parity() -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)

    # Saved case 1412: stored summary, direct summary, Markdown, and site agree on 1 run and IQM.
    other = script.attempt_row(dict(an, device="other"))
    placeholder = {
        k: v
        for k, v in _claim(s, counts_sha256=d, publication_permitted=None).items()
        if k != "status"
    }
    bad = dict(an, status="failed", counts_sha256=None, has_invalid_counts_claim=True)
    z1412 = script.build(None, early_rows=[s, other], attempts=[placeholder, bad])
    assert z1412["summary"] == script.summary_counts(z1412["rows"], z1412.get("early_rows", []))
    assert z1412["summary"]["distinct_runs"] == 1
    assert z1412["summary"]["count_1_vendor_names"] == ["iqm"]
    assert site.hardware_status(z1412)["early"] == 1
    assert site.hardware_status(z1412)["count1"] == ["iqm"]

    # T1 multi-acquisition stub: failed A claims [D, X]; only D is ambiguous (1 valid run), then
    # both D and X are ambiguous (2 valid runs).
    sx = dict(s, counts=x, run_counts=x)
    fail_dx = dict(
        an, status="failed", counts_sha256=d, extra_counts_sha256=[x], publication_permitted=True
    )
    unperm_d = _claim(s, counts_sha256=d, publication_permitted=None)
    z_one = script.build(None, early_rows=[s, sx], attempts=[fail_dx, unperm_d])
    assert z_one["summary"] == script.summary_counts(z_one["rows"], z_one.get("early_rows", []))
    assert z_one["summary"]["distinct_runs"] == 1
    assert site.hardware_status(z_one)["early"] == 1

    unperm_x = _claim(sx, counts_sha256=x, publication_permitted=None)
    z_both = script.build(None, early_rows=[s, sx], attempts=[fail_dx, unperm_d, unperm_x])
    assert z_both["summary"] == script.summary_counts(z_both["rows"], z_both.get("early_rows", []))
    assert z_both["summary"]["distinct_runs"] == 2
    assert site.hardware_status(z_both)["early"] == 2


@pytest.mark.parametrize("named", [False, True], ids=["anon", "named_A"])
def test_r23_2_bound_calibration_kept_on_site_with_saved_stub(tmp_path: Path, named: bool) -> None:
    site = _load_site_module()
    folder = tmp_path / ("named" if named else "anon")
    opts = dict(QUALIFIED_OPTIONS, scheduled_role="scheduled")
    if named:
        opts["attempt_id"] = AID
    c = _hardware(opts)
    _save(folder, c, "one.counts.json")
    raw = {
        "attempt_id": AID,
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    perm = dict(raw, publication_permitted=True)
    for z in (
        script.build(folder, attempts=[raw], early_rows=[script.attempt_row(perm)]),
        script.build(folder, attempts=[raw, perm]),
    ):
        assert z["summary"] == script.summary_counts(z["rows"], z.get("early_rows", []))
        assert z["summary"]["count_2_devices"] == 1
        assert site.hardware_status(z)["count2Devices"] == 1
        assert "| qualified |" in script.markdown(z, "R")


def test_r23_4_conflict_blocks_reconciliation_across_reloads(tmp_path: Path) -> None:
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    id_only = {k: v for k, v in an.items() if k != "counts_sha256"}
    saved = [s, script.attempt_row(dict(an, linked_counts_sha256=[x]))]
    for step in range(3):
        raw = [id_only, id_only]
        priv = script.build(None, early_rows=saved, attempts=raw, include_unpermitted=True)
        pub = script.build(None, early_rows=saved, attempts=raw)
        assert _stats(priv, s["device"]) == (2, 1)
        assert _stats(pub, s["device"]) == (2, 1)
        assert pub["summary"] == script.summary_counts(pub["rows"], pub.get("early_rows", []))
        p = tmp_path / f"r23_4_{step}.json"
        p.write_bytes(script.write(priv, p, "R")[p])
        saved = script.load_early_rows(p)


def test_r23_5_permission_separated_from_identity_and_role_conflicts(tmp_path: Path) -> None:
    # T3-A: conflicting permissions on A keep A, (1, 1), and the denial across all 3 builds.
    folder_p = tmp_path / "perm"
    c_p = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled"))
    _save(folder_p, c_p, "one.counts.json")
    p = {
        "attempt_id": AID,
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c_p.sha256,
    }
    deny = dict(p, publication_permitted=False)
    perm_id = {k: v for k, v in dict(p, publication_permitted=True).items() if k != "counts_sha256"}
    saved_p = [script.attempt_row(perm_id)]
    for step in range(3):
        z_p = script.build(folder_p, early_rows=saved_p, attempts=[deny], include_unpermitted=True)
        assert z_p["rows"][0].get("attempt_id") == AID
        assert z_p["rows"][0].get("publication_permitted") is False
        assert _stats(z_p, "line") == (1, 1)
        path_p = tmp_path / f"r23_5_perm_{step}.json"
        path_p.write_bytes(script.write(z_p, path_p, "R")[path_p])
        saved_p = script.load_early_rows(path_p)

    # Explicit role conflict (scheduled vs trial) withholds A on all 3 builds; unspecified role
    # placeholder does not block A.
    c1 = dict(p, status="failed")
    c29 = dict(p, scheduled_role="trial")
    saved_r = [script.attempt_row(c29), script.attempt_row(perm_id)]
    for step in range(3):
        z_r = script.build(folder_p, early_rows=saved_r, attempts=[c1], include_unpermitted=True)
        assert z_r["rows"][0].get("attempt_id") is None
        path_r = tmp_path / f"r23_5_role_{step}.json"
        path_r.write_bytes(script.write(z_r, path_r, "R")[path_r])
        saved_r = script.load_early_rows(path_r)
    role_unspec = {k: v for k, v in perm_id.items() if k != "scheduled_role"}
    z_ok = script.build(
        folder_p,
        early_rows=[script.attempt_row(role_unspec)],
        attempts=[p],
        include_unpermitted=True,
    )
    assert z_ok["rows"][0].get("attempt_id") == AID


@pytest.mark.parametrize("mask", ["RR", "RS", "SR", "SS"])
def test_r23_6_live_pending_inventories_consistent_across_forms(tmp_path: Path, mask: str) -> None:
    x = "sha256:" + "4" * 64

    def _run_case(
        name: str,
        named: bool,
        claims_fn: Any,
        *,
        private: bool,
        want: dict[str, tuple[int, int]],
    ) -> None:
        folder = tmp_path / f"{name}_{mask}"
        opts = dict(QUALIFIED_OPTIONS, scheduled_role="scheduled")
        if named:
            opts["attempt_id"] = AID
        c = _hardware(opts)
        _save(folder, c, "one.counts.json")
        base = {
            "device": "line",
            "scheduled_role": "scheduled",
            "status": "collected",
            "counts_sha256": c.sha256,
        }
        claims = claims_fn(base)
        ss = [script.attempt_row(r) for r, m in zip(claims, mask, strict=True) if m == "S"]
        rr = [r for r, m in zip(claims, mask, strict=True) if m == "R"]
        for step in range(3):
            z = script.build(folder, early_rows=ss, attempts=rr, include_unpermitted=private)
            got = {
                k: (v["attempted"], v["acquired"]) for k, v in z["summary"]["per_device"].items()
            }
            assert got == want, (name, mask, step, got, want)
            if not private:
                assert z["summary"] == script.summary_counts(z["rows"], z.get("early_rows", []))
            z_priv = (
                z
                if private
                else script.build(folder, early_rows=ss, attempts=rr, include_unpermitted=True)
            )
            p_rel = tmp_path / f"{name}_{mask}_{step}.json"
            p_rel.write_bytes(script.write(z_priv, p_rel, "R")[p_rel])
            ss = script.load_early_rows(p_rel)

    _run_case(
        "p4_11",
        True,
        lambda p: [
            dict(p, attempt_id=AID, status="failed", counts_sha256=x),
            dict(p, publication_permitted=True),
        ],
        private=False,
        want={"line": (2, 0)},
    )
    _run_case(
        "p0_15",
        False,
        lambda p: [
            dict(p, attempt_id=AID),
            {
                "attempt_id": AID,
                "scheduled_role": "scheduled",
                "status": "failed",
                "device": "other",
            },
        ],
        private=True,
        want={"line": (2, 0)},
    )
    _run_case(
        "p11_19",
        False,
        lambda p: [dict(p, publication_permitted=True), dict(p, extra_counts_sha256=[x])],
        private=False,
        want={"line": (2, 1)},
    )


@pytest.mark.parametrize(
    ("case_name", "named_status", "unnamed_has_status", "want"),
    [
        ("p3_19", "collected", True, (3, 1)),
        ("p3_20", "collected", False, (3, 1)),
        ("p4_19", "failed", True, (3, 0)),
        ("p4_20", "failed", False, (3, 0)),
    ],
)
def test_r23_6_named_live_unnamed_stub_keeps_stable_target_on_reload(
    tmp_path: Path,
    case_name: str,
    named_status: str,
    unnamed_has_status: bool,
    want: tuple[int, int],
) -> None:
    x = "sha256:" + "4" * 64
    folder = tmp_path / case_name
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled", attempt_id=AID))
    _save(folder, c, "one.counts.json")
    p = {
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    ss = [script.attempt_row(dict(p, attempt_id=AID, status=named_status, counts_sha256=x))]
    raw_item = dict(p, extra_counts_sha256=[x])
    if not unnamed_has_status:
        raw_item.pop("status")
    raw = [raw_item]
    seen_targets: list[list[str | None]] = []
    for step in range(3):
        z = script.build(folder, early_rows=ss, attempts=raw, include_unpermitted=True)
        z_pub = script.build(folder, early_rows=ss, attempts=raw)
        assert _stats(z, "line") == want
        assert z_pub["summary"] == script.summary_counts(z_pub["rows"], z_pub.get("early_rows", []))
        u_stubs = [
            r
            for r in z["rows"] + z.get("early_rows", [])
            if "no_counts" in r.get("ineligible_reasons", []) and r.get("attempt_id") != AID
        ]
        seen_targets.append([r.get("run_counts") for r in u_stubs])
        ss = _reload_table(tmp_path, z, f"{case_name}_{step}")
    assert seen_targets == [[c.sha256], [c.sha256], [c.sha256]]


@pytest.mark.parametrize(
    ("case_name", "pair_fn", "want"),
    [
        (
            "p2_29_role_conflict",
            lambda a: (dict(a, publication_permitted=True), dict(a, scheduled_role="trial")),
            (1, 1),
        ),
        (
            "p27_27_sim_source",
            lambda a: (
                {k: v for k, v in dict(a, source="simulated").items() if k != "status"},
                {k: v for k, v in dict(a, source="simulated").items() if k != "status"},
            ),
            (1, 1),
        ),
        (
            "p14_14_other_device",
            lambda a: (dict(a, device="other"), dict(a, device="other")),
            (1, 1),
        ),
        (
            "p2_25_invalid_claim",
            lambda a: (dict(a, publication_permitted=True), dict(a, has_invalid_counts_claim=True)),
            (1, 1),
        ),
        (
            "p1_27_genuine_failure",
            lambda a: (
                dict(a, status="failed"),
                {k: v for k, v in dict(a, source="simulated").items() if k != "status"},
            ),
            (1, 0),
        ),
        (
            "p29_31_trial_and_failure",
            lambda a: (
                dict(a, scheduled_role="trial"),
                dict(a, status="failed", publication_permitted=True),
            ),
            (1, 0),
        ),
    ],
)
def test_r24_1_pure_exact_digest_conflicts_give_single_attempt(
    tmp_path: Path,
    case_name: str,
    pair_fn: Any,
    want: tuple[int, int],
) -> None:
    folder = tmp_path / case_name
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled"))
    _save(folder, c, "one.counts.json")
    base = {
        "attempt_id": AID,
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    pair = pair_fn(base)
    for mask in ("RR", "RS", "SR", "SS"):
        ss, rr = _split_claims(pair, mask)
        for step in range(3):
            z_priv = script.build(folder, early_rows=ss, attempts=rr, include_unpermitted=True)
            z_pub = script.build(folder, early_rows=ss, attempts=rr)
            assert _stats(z_priv, "line") == want, (case_name, mask, step)
            assert _stats(z_pub, "line") == want, (case_name, mask, step)
            assert z_pub["summary"] == script.summary_counts(
                z_pub["rows"], z_pub.get("early_rows", [])
            )
            md = script.markdown(z_pub, "R")
            assert f"| `line` | {want[0]} | {want[1]} |" in md
            for r in (*z_priv["rows"], *z_priv.get("early_rows", [])):
                assert "has_unresolved_id_only" not in r
            ss = _reload_table(tmp_path, z_priv, f"{case_name}_{mask}_{step}")


def test_r24_1_unresolved_id_only_marker_persists_through_reloads(tmp_path: Path) -> None:
    # Live (0, 15) across all 4 storage forms keeps has_unresolved_id_only=True through 2 reloads.
    folder = tmp_path / "live_0_15"
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled"))
    _save(folder, c, "one.counts.json")
    p = {
        "attempt_id": AID,
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    bad_id = {
        "attempt_id": AID,
        "scheduled_role": "scheduled",
        "status": "failed",
        "device": "other",
    }
    for mask in ("RR", "RS", "SR", "SS"):
        ss, rr = _split_claims([p, bad_id], mask)
        for step in range(3):
            z = script.build(folder, early_rows=ss, attempts=rr, include_unpermitted=True)
            assert _stats(z, "line") == (2, 0)
            stubs = [
                r for r in z.get("early_rows", []) if "no_counts" in r.get("ineligible_reasons", [])
            ]
            assert len(stubs) == 1 and stubs[0].get("has_unresolved_id_only") is True
            ss = _reload_table(tmp_path, z, f"live_0_15_{mask}_{step}")

    # Saved R23-4 (case 1934) keeps has_unresolved_id_only=True through both reloads even with no
    # new raw attempts on later reloads.
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    x = "sha256:" + "4" * 64
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    id_only = {k: v for k, v in an.items() if k != "counts_sha256"}
    saved = [s, script.attempt_row(dict(an, linked_counts_sha256=[x]))]
    for step, raw_step in enumerate(([id_only, id_only], [], [])):
        z1934 = script.build(None, early_rows=saved, attempts=raw_step, include_unpermitted=True)
        assert _stats(z1934, s["device"]) == (2, 1)
        stubs1934 = [
            r for r in z1934.get("early_rows", []) if "no_counts" in r.get("ineligible_reasons", [])
        ]
        assert len(stubs1934) == 1 and stubs1934[0].get("has_unresolved_id_only") is True
        saved = _reload_table(tmp_path, z1934, f"saved_1934_{step}")


def test_r24_1_direct_reports_distinguish_compatible_and_incompatible_id_only_copies() -> None:
    site = _load_site_module()
    s = _saved_early(attempt_id=None, interval_eligible=False)
    d = s["run_counts"]
    an = _claim(s, attempt_id=AID, counts_sha256=d, publication_permitted=True)
    id_ok = {k: v for k, v in an.items() if k != "counts_sha256"}
    id_bad = dict(id_ok, scheduled_role="trial")
    st_d = script.attempt_row(an)
    st_id_ok = script.attempt_row(id_ok)
    st_id_bad = script.attempt_row(id_bad)
    st_d_trial = script.attempt_row(dict(an, scheduled_role="trial"))

    for other, want, want_count1 in (
        (st_id_ok, (1, 1), ["iqm"]),
        (st_id_bad, (2, 1), []),
        (st_d_trial, (1, 1), []),
    ):
        for main, early in (
            ([s], [st_d, other]),
            ([s, st_d, other], []),
            ([s, st_d], [other]),
            ([s, other], [st_d]),
        ):
            sm = script.summary_counts(main, early)
            dev = sm["per_device"][s["device"]]
            assert (dev["attempted"], dev["acquired"]) == want
            md = script.markdown({"rows": main, "early_rows": early}, "R")
            assert f"| `{s['device']}` | {want[0]} | {want[1]} |" in md
            assert md.count(f"| `{s['device']}` | iqm |") == want[0]
            if want == (1, 1) and want_count1 == ["iqm"]:
                assert "failed (calibration_missing, no_counts)" not in md
            assert (
                site.hardware_status({"rows": main, "early_rows": early})["count1"]
                == want_count1
                == sm["count_1_vendor_names"]
            )


@pytest.mark.parametrize(
    ("mask", "want_aid"),
    [("RR", AID), ("RS", None), ("SR", AID), ("SS", None)],
)
def test_r24_2_permission_change_keeps_single_attempt_and_denial(
    tmp_path: Path, mask: str, want_aid: str | None
) -> None:
    folder = tmp_path / f"r24_2_{mask}"
    c = _hardware(dict(QUALIFIED_OPTIONS, scheduled_role="scheduled"))
    _save(folder, c, "one.counts.json")
    base = {
        "attempt_id": AID,
        "device": "line",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": c.sha256,
    }
    perm_id = {
        k: v for k, v in dict(base, publication_permitted=True).items() if k != "counts_sha256"
    }
    deny_d = dict(base, publication_permitted=False)
    ss, rr = _split_claims([perm_id, deny_d], mask)
    for step in range(3):
        z_priv = script.build(folder, early_rows=ss, attempts=rr, include_unpermitted=True)
        z_pub = script.build(folder, early_rows=ss, attempts=rr)
        assert _stats(z_priv, "line") == (1, 1), (mask, step)
        assert z_pub["summary"]["distinct_runs"] == 0, (mask, step)
        acq = z_priv["rows"][0]
        assert acq.get("attempt_id") == want_aid
        assert acq.get("publication_permitted") is False
        assert "contradictory_attempt" not in acq.get("ineligible_reasons", [])
        for r in (*z_priv["rows"], *z_priv.get("early_rows", [])):
            assert "contradictory_attempt" not in r.get("ineligible_reasons", [])
            assert "has_unresolved_id_only" not in r
        ss = _reload_table(tmp_path, z_priv, f"r24_2_{mask}_{step}")
