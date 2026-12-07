"""scripts/build_realism_table.py: one row per counts file, as JSON and Markdown."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import noisevault as nv
from noisevault.counts import load_counts, plan, simulate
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
                "TVD 0.0520 -> 0.0190",
                "within shot noise (p = 0.4)",
                "qualified",
            ],
        ),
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
    page = script.markdown(table, "Realism table")
    (line,) = _main_table_rows(page)
    assert "| train / held-out |" in line
    assert "| TVD " in line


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

    table = script.build(tmp_path)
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
        "qualified": 0,
        "spare": 0,
        "distinct_dates": 1,
        "distinct_runs": 1,
    }

    page = script.markdown(table, "Realism table")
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
    assert summary["distinct_runs"] == 6
    assert summary["distinct_dates"] == 6
    assert summary["per_device"]["rigetti_cepheus"] == {
        "attempted": 2,
        "acquired": 2,
        "qualified": 2,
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
