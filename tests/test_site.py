"""The website builds from the bundled profiles, and its numbers match their sources."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import noisevault as nv

ROOT = Path(__file__).resolve().parents[1]
REALISM = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))


def script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SITE = script("build_site")
TABLES = script("build_realism_table")


def build(out: Path, *args: str, env: dict[str, str] | None = None) -> str:
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_site.py"), "--out", str(out), *args],
        capture_output=True,
        text=True,
        env=env,
    )
    assert run.returncode == 0, run.stderr
    return (out / "index.html").read_text()


def test_site_builds_with_every_placeholder_filled(tmp_path):
    page = build(tmp_path)
    assert f"Version {nv.__version__}</a>" in page
    assert f"releases/tag/v{nv.__version__}" in page
    for token in ("__DATA__", "__VERSION__", "__RELEASED__", "__HARDWARE__"):
        assert token not in page
    assert status_of(page) == SITE.status_html(SITE.hardware_status(REALISM))


def test_site_shows_the_bundled_profile_when_the_vault_has_a_newer_one(tmp_path):
    bundled = nv.load("ibm_fez")
    data = bundled.to_dict()
    data["device"]["calibrated_at"] = "2099-01-01T00:00:00Z"
    data["qubits"][0]["readout"] = {"error": 0.4}
    newer = nv.Profile.from_dict(data)
    home = tmp_path / "home"
    env = {**os.environ, "NOISEVAULT_HOME": str(home)}
    code = (
        "import sys, noisevault as nv; from noisevault.catalog import vault_path;"
        "p = nv.load(sys.argv[1]); t = vault_path(p); t.parent.mkdir(parents=True); p.save(t)"
    )
    source = newer.save(tmp_path / "newer.json")
    subprocess.run([sys.executable, "-c", code, str(source)], env=env, check=True)
    page = build(tmp_path, env=env)
    assert f'"fingerprint":"{bundled.short_fingerprint}"' in page
    assert newer.short_fingerprint not in page


def table(rows: list[dict[str, Any]], early: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "realism_table": "1",
        "summary": TABLES.summary_counts(rows, early),
        "rows": rows,
        "early_rows": early,
    }


def weekly(device: str, vendor: str, date: str, role: str, qualified: bool) -> dict[str, Any]:
    """An early row turned into a weekly row of the given cohort."""
    row = copy.deepcopy(REALISM["early_rows"][2])
    row.update(
        device=device,
        vendor=vendor,
        date=date,
        run_at=f"{date}T10:00:00Z",
        scheduled_role=role,
        counts=f"sha256:{device[:4]}{date}".ljust(71, "0"),
        run_counts=f"sha256:{device[:4]}{date}".ljust(71, "0"),
        p_value=0.31,
        publication_permitted=True,
        split_valid=qualified,
        interval_eligible=qualified,
        ineligible_reasons=[] if qualified else ["held_out_below_min"],
    )
    return row


STATES = {
    "zero rows": table([], []),
    "early rows only": REALISM,
    "weekly qualified rows": table(
        [
            weekly("rigetti_cepheus-1-108q", "rigetti", "2027-01-04", "scheduled", True),
            weekly("ibm_kingston", "ibm", "2027-01-15", "scheduled", True),
            weekly("iqm_garnet", "iqm", "2027-01-26", "spare", False),
        ],
        REALISM["early_rows"],
    ),
}


def status_of(page: str) -> str:
    return page.split('<p id="hardware-status">', 1)[1].split("</p>", 1)[0]


def test_the_states_cover_zero_early_and_qualified_weekly_rows() -> None:
    assert not STATES["zero rows"]["rows"] and not STATES["zero rows"]["early_rows"]
    assert not REALISM["rows"] and REALISM["early_rows"], "the realism table gained weekly rows"
    assert STATES["weekly qualified rows"]["summary"]["count_2_vendors"] == 2


@pytest.mark.parametrize("state", STATES)
def test_the_hardware_status_matches_the_realism_table(state: str, tmp_path: Path) -> None:
    data = STATES[state]
    path = tmp_path / "table.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    page = build(tmp_path / "site", "--table", str(path))

    status = status_of(page)
    summary, rows, early = data["summary"], data["rows"], data["early_rows"]
    count_1, count_2 = summary["count_1_vendors"], summary["count_2_vendors"]
    assert f"Count 1, the vendors with a hardware score, is {count_1}" in status
    assert f"Count 2, the vendors with an interval-qualified weekly row, is {count_2}" in status
    if rows:
        qualified = sum(r["interval_eligible"] for r in rows)
        assert f"holds {len(rows)} hardware runs" in status
        assert f"and {qualified} of them qualify for an interval" in status
        assert "1 spare" in status and "2 scheduled" in status
    else:
        assert "holds no hardware run yet" in status
    if early:
        assert f"lists {len(early)} early hardware runs as descriptive rows" in status
        latest = max(r["date"] for r in [*rows, *early])
        assert f"the latest ran on {SITE._day(latest)}" in status
    else:
        assert "early" not in status and "latest" not in status and "gate factor" not in status
    assert f'<a href="{SITE.TABLE_PAGE}">realism table</a>' in status
    # The simulated example keeps its label whatever the hardware table holds.
    compare = page.split('id="h-compare"', 1)[1].split("</section>", 1)[0]
    assert (
        "<strong>Simulation.</strong> In this example the counts come from a simulation" in compare
    )
    assert "No profile has been scored" not in page
    assert "A factor of 1 means the errors in the profile already fit the counts" not in page


def test_the_status_names_a_factor_near_1_only_with_a_resampled_poor_fit() -> None:
    status = SITE.hardware_status(REALISM)
    chosen = status["mismatch"]
    assert chosen is not None and 0 < chosen["p"] < SITE.POOR_FIT
    assert (chosen["device"], chosen["date"], chosen["gate"]) == ("ibm_fez", "2026-11-12", 0.936067)
    assert "x0.936 with a fit p-value of 0.0025" in SITE.status_html(status)


def test_a_failed_trial_without_counts_adds_no_hardware_run_or_date() -> None:
    failed = TABLES.attempt_row(
        {
            "device": "iqm_garnet",
            "vendor": "iqm",
            "date": "2026-12-12",
            "status": "failed",
            "scheduled_role": "trial",
        }
    )
    status = SITE.hardware_status(table([failed], []))
    assert status["weekly"] == 0
    assert status["latest"] is None
    assert status["devices"] == 0
    html = SITE.status_html(status)
    assert "holds no hardware run yet" in html
    assert "12 December 2026" not in html
    assert "1 hardware run" not in html
    assert "Count 1, the vendors with a hardware score, is 0." in html
    assert "Count 2, the vendors with an interval-qualified weekly row, is 0." in html


def test_cohort_and_vendor_names_are_escaped() -> None:
    row = weekly("x_dev", "<b>v</b>", "2027-01-04", "scheduled", True)
    status = SITE.hardware_status(table([row], []))
    status = status | {"cohorts": {"<i>c</i>": 1}, "count1": ["<b>v</b>"]}
    html = SITE.status_html(status)
    assert "<b>" not in html and "<i>" not in html
    assert "&lt;b&gt;v&lt;/b&gt;" in html and "&lt;i&gt;c&lt;/i&gt;" in html


def test_the_page_states_what_a_fingerprint_and_an_interval_prove(tmp_path: Path) -> None:
    page = build(tmp_path)
    assert "exactly your noise" not in page
    assert "loads the same saved profile numbers or gets an error at once" in page
    assert "It does not show that a simulator or a device gives the same noise." in page
    assert "On a qualified run, each identified factor comes with a 95% interval" in page
    assert "Hardware runs in evidence class C keep descriptive factors only" in page
    assert "Each factor comes with a 95% interval" not in page
    limits = page.split('id="h-limits"', 1)[1].split("</section>", 1)[0]
    assert "The default noise model" in limits
    assert "leakage and heralded erasure are not in the default calibration model" in limits
    assert "optional effects can approximate them as an erasure in Stim and Cirq" in limits


@pytest.mark.parametrize(
    "permission", [False, "pending", None], ids=["denied", "pending", "not_recorded"]
)
def test_a_row_without_permission_never_reaches_the_page(permission: Any) -> None:
    row = weekly("iqm_garnet", "iqm", "2027-01-04", "scheduled", True)
    row.update(publication_permitted=permission, p_value=0.005)
    status = SITE.hardware_status(table([row], []))
    assert (status["weekly"], status["qualified"], status["devices"]) == (0, 0, 0)
    assert status["latest"] is None and status["mismatch"] is None
    assert status["count1"] == [] and status["count2"] == []
    html = SITE.status_html(status)
    assert "holds no hardware run yet" in html
    for shown in ("iqm_garnet", "4 January 2027", "0.936", "0.005", "qualify for an interval"):
        assert shown not in html


def test_a_permitted_weekly_row_still_reaches_the_page() -> None:
    row = weekly("iqm_garnet", "iqm", "2027-01-04", "scheduled", True)
    status = SITE.hardware_status(table([row], []))
    assert (status["weekly"], status["qualified"]) == (1, 1)
    assert "1 of them qualify for an interval" in SITE.status_html(status)


AID = "att_" + "a" * 16


@pytest.mark.parametrize("denied_first", [False, True], ids=["permitted_first", "denied_first"])
@pytest.mark.parametrize("place", ["rows", "early_rows", "split"])
def test_a_denied_copy_of_a_run_keeps_every_copy_off_the_page(
    denied_first: bool, place: str
) -> None:
    old = weekly("iqm_garnet", "iqm", "2027-01-04", "early", False)
    old.update(route="braket_program_set", p_value=0.005, attempt_id=AID)
    denial = {key: old[key] for key in ("device", "vendor", "route", "scheduled_role", "date")}
    denial.update(attempt_id=AID, status="collected", publication_permitted=False)
    for denied in (old | {"publication_permitted": False}, TABLES.attempt_row(denial)):
        pair = [denied, old] if denied_first else [old, denied]
        if place == "rows":
            given = {"rows": pair, "early_rows": []}
        elif place == "early_rows":
            given = {"rows": [], "early_rows": pair}
        else:
            given = {"rows": [pair[0]], "early_rows": [pair[1]]}
        status = SITE.hardware_status(
            given | {"summary": TABLES.summary_counts(given["rows"], given["early_rows"])}
        )
        assert (status["weekly"], status["early"], status["devices"]) == (0, 0, 0)
        assert status["latest"] is None and status["mismatch"] is None
        assert status["count1"] == []
        html = SITE.status_html(status)
        for shown in ("iqm_garnet", "4 January 2027", "0.936", "0.005"):
            assert shown not in html


def test_a_new_early_ibm_row_without_permission_never_reaches_the_page() -> None:
    row = weekly("ibm_fez", "ibm", "2027-01-04", "early", False)
    del row["publication_permitted"]
    assert row["route"] == "ibm_open"
    status = SITE.hardware_status(table([], [row]))
    assert (status["early"], status["devices"], status["latest"]) == (0, 0, None)
    assert "4 January 2027" not in SITE.status_html(status)
    # The eight committed early rows still need no recorded permission.
    assert SITE.hardware_status(REALISM)["early"] == 8


def _saved_early_garnet() -> dict[str, Any]:
    digest = "sha256:" + "b" * 64
    old = weekly("iqm_garnet", "iqm", "2027-01-04", "early", False)
    old.update(
        route="braket_program_set",
        counts=digest,
        run_counts=digest,
        attempt_id=None,
        publication_permitted=True,
        p_value=0.005,
    )
    return old


@pytest.mark.parametrize("denied_first", [False, True], ids=["permitted_first", "denied_first"])
def test_a_conflicting_copy_of_a_denial_keeps_the_saved_early_row_off_the_page(
    denied_first: bool,
) -> None:
    old = _saved_early_garnet()
    deny = {k: old[k] for k in ("device", "vendor", "route", "scheduled_role", "date")}
    deny.update(
        status="collected",
        attempt_id="att_" + "a" * 16,
        counts_sha256=old["run_counts"],
        publication_permitted=False,
    )
    other = dict(deny, counts_sha256="sha256:" + "0" * 64, publication_permitted=True)
    pair = [deny, other] if denied_first else [other, deny]
    built = TABLES.build(None, attempts=pair, early_rows=[old])
    assert built["summary"]["count_1_vendors"] == 0
    assert "iqm_garnet" not in TABLES.markdown(built, "Table")
    status = SITE.hardware_status(built)
    assert status["early"] == 0 and status["count1"] == []
    assert "4 January 2027" not in SITE.status_html(status)


def test_copies_of_one_saved_early_row_count_as_one_run_on_the_page() -> None:
    old = _saved_early_garnet()
    built = TABLES.build(None, early_rows=[old, dict(old)])
    assert len(built["early_rows"]) == 1
    assert built["summary"]["distinct_runs"] == 1
    assert SITE.hardware_status(built)["early"] == 1
    # A table file with the copies still counts one run.
    status = SITE.hardware_status(table([], [old, dict(old)]))
    assert status["early"] == 1
    assert "lists 1 early hardware run as" in SITE.status_html(status)


# Round 5: duplicate keys, an anonymous saved row, and digest case ------------------------------


def _garnet_claim(old: dict[str, Any], attempt_id: str) -> dict[str, Any]:
    claim = {k: old[k] for k in ("device", "vendor", "route", "scheduled_role", "date")}
    claim.update(status="collected", attempt_id=attempt_id, counts_sha256=old["run_counts"])
    return claim


@pytest.mark.parametrize("order", ["false,true", "true,false"])
@pytest.mark.parametrize("source", ["attempt", "early_rows"])
def test_a_record_that_names_its_permission_twice_never_reaches_the_page(
    tmp_path: Path, order: str, source: str
) -> None:
    old = _saved_early_garnet()
    first, second = order.split(",")
    tail = f',"publication_permitted":{first},"publication_permitted":{second}}}'
    if source == "attempt":
        path = tmp_path / "run.attempt.json"
        path.write_text(json.dumps(_garnet_claim(old, "att_" + "a" * 16))[:-1] + tail)
    else:
        row = {k: v for k, v in old.items() if k != "publication_permitted"}
        path = tmp_path / "early.json"
        path.write_text("[" + json.dumps(row)[:-1] + tail + "]")
    with pytest.raises(nv.NoiseVaultError, match="occurs twice") as caught:
        if source == "attempt":
            TABLES.build(tmp_path, early_rows=[old])
        else:
            TABLES.load_early_rows(path)
    assert str(path) in caught.value.message


@pytest.mark.parametrize("reverse", [False, True], ids=["first_claim_first", "second_first"])
def test_an_anonymous_saved_row_keeps_each_other_known_attempt_on_the_page(reverse: bool) -> None:
    old = _saved_early_garnet()
    claims = [
        _garnet_claim(old, "att_" + "a" * 16) | {"publication_permitted": True},
        _garnet_claim(old, "att_" + "c" * 16) | {"publication_permitted": True},
    ]
    built = TABLES.build(None, attempts=claims[::-1] if reverse else claims, early_rows=[old])
    stats = built["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"]) == (2, 1)
    assert built["summary"]["count_1_vendors"] == 1
    status = SITE.hardware_status(built)
    assert status["early"] == 1 and "lists 1 early hardware run as" in SITE.status_html(status)


@pytest.mark.parametrize("prefix", ["sha256:", ""], ids=["prefixed", "bare"])
def test_a_saved_row_with_an_uppercase_digest_counts_as_the_same_run(prefix: str) -> None:
    old = _saved_early_garnet()
    upper = prefix + old["run_counts"][7:].upper()
    built = TABLES.build(None, early_rows=[old, dict(old, counts=upper, run_counts=upper)])
    (kept,) = built["early_rows"]
    assert kept["run_counts"] == old["run_counts"]
    stats = built["summary"]["per_device"]["iqm_garnet"]
    assert (stats["attempted"], stats["acquired"]) == (1, 1)
    status = SITE.hardware_status(built)
    assert status["early"] == 1 and "lists 1 early hardware run as" in SITE.status_html(status)


def test_site_normalizes_dates_ignores_blank_devices_and_suppresses_class_c_mismatch() -> None:
    committed = json.loads((ROOT / "docs" / "realism" / "table.json").read_text(encoding="utf-8"))
    m = SITE.hardware_status(committed)["mismatch"]
    assert m is not None
    m_row = next(
        r for r in committed["early_rows"] if (r["device"], r["date"]) == (m["device"], m["date"])
    )
    other_row = next(r for r in committed["early_rows"] if r is not m_row)

    # Padded date renders cleanly without crashing _day().
    padded_table = TABLES.build(None, early_rows=[dict(m_row, date=f" {m_row['date']} ")])
    padded_status = SITE.hardware_status(padded_table)
    assert padded_status["latest"] == m_row["date"]
    assert padded_status["mismatch"]["date"] == m_row["date"]
    assert "Count 1" in SITE.status_html(padded_status)

    # Compact ISO date 20260101 compares chronologically before 2026-11-09, not lexicographically.
    compact_table = TABLES.build(None, early_rows=[dict(m_row, date="20260101"), other_row])
    assert SITE.hardware_status(compact_table)["latest"] == other_row["date"]

    # Null or blank device contributes neither to device count nor to latest date.
    for bad_dev in (None, "", "   "):
        dev_table = TABLES.build(None, early_rows=[dict(m_row, device=bad_dev)])
        dev_status = SITE.hardware_status(dev_table)
        assert dev_status["devices"] == 0 and dev_status["latest"] is None
        assert "0 devices" not in SITE.status_html(dev_status)

    # Class C hardware and non-mapping/non-finite/bool fit fields never leak into mismatch or crash.
    for bad_row in (
        dict(m_row, evidence_class="C"),
        dict(m_row, evidence_class="C", p_value=str(m_row["p_value"])),
        dict(m_row, p_value=True),
        dict(m_row, p_value=float("nan")),
        dict(m_row, p_value=10**400),
        dict(m_row, gates="bad"),
        dict(m_row, gates={"factor": float("inf")}),
        dict(m_row, gates={"factor": 10**400}),
        dict(m_row, gates={"factor": True}),
    ):
        bad_table = {
            "rows": [],
            "early_rows": [bad_row],
            "summary": TABLES.summary_counts([], [bad_row]),
        }
        bad_status = SITE.hardware_status(bad_table)
        assert bad_status["mismatch"] is None, bad_row
        assert "Count 1" in SITE.status_html(bad_status)

    # R14-4 / R14-6 / H5: contradictory source/device_type stays private, duplicate copies merge
    # conservatively (Class C + Class A suppresses mismatch), stale summary never leaks Count 1,
    # and cross-list duplicate digests give early_rows precedence.
    s = _saved_early_garnet()
    contradictory = dict(s, device_type="simulator", publication_permitted=None)
    assert SITE.hardware_status(table([], [contradictory]))["early"] == 0
    assert SITE.hardware_status(table([], [contradictory]))["count1"] == []

    class_c_copy = dict(
        s,
        evidence_class="C",
        ineligible_reasons=["class_c_origin"],
        p_value=None,
        gates=dict(s["gates"], low=None, high=None),
        readout=dict(s["readout"], low=None, high=None),
    )
    for pair in ([s, class_c_copy], [class_c_copy, s]):
        st_c = SITE.hardware_status(table([], pair))
        assert st_c["early"] == 1 and st_c["mismatch"] is None

    stale = TABLES.build(None, early_rows=[s])
    stale["early_rows"][0]["publication_permitted"] = False
    st_stale = SITE.hardware_status(stale)
    assert st_stale["early"] == 0 and st_stale["count1"] == [] and st_stale["count2"] == []

    cross = {"rows": [s], "early_rows": [s], "summary": TABLES.summary_counts([s], [s])}
    st_cross = SITE.hardware_status(cross)
    assert (st_cross["weekly"], st_cross["early"]) == (0, 1)
    assert st_cross["count1"] == ["iqm"] and st_cross["count2"] == []

    # R15-5 & E: contradictory source/device_type stays excluded even with explicit permission,
    # and boolean or empty score fields never earn hardware credit on direct site input.
    sched = dict(s, scheduled_role="scheduled", interval_eligible=True)
    for bad_direct in (
        dict(sched, device_type="simulator", publication_permitted=True),
        dict(sched, source="simulated", device_type="qpu", publication_permitted=True),
    ):
        st_bad = SITE.hardware_status({"rows": [bad_direct], "early_rows": []})
        assert (st_bad["weekly"], st_bad["count1"], st_bad["count2"], st_bad["count2Devices"]) == (
            0,
            [],
            [],
            0,
        )
    bool_score = dict(
        sched, tvd_profile=False, tvd_fitted=None, held_out=None, deviance=None, dof=None
    )
    st_bool = SITE.hardware_status({"rows": [bool_score], "early_rows": []})
    assert (st_bool["count1"], st_bool["count2"], st_bool["count2Devices"]) == ([], [], 0)
    empty_held = dict(
        sched,
        tvd_profile=None,
        tvd_fitted=None,
        held_out={"baseline": "unchanged_calibration"},
        deviance=None,
        dof=None,
    )
    st_eh = SITE.hardware_status({"rows": [empty_held], "early_rows": []})
    assert (st_eh["count1"], st_eh["count2"], st_eh["count2Devices"]) == ([], [], 0)


def test_site_matches_table_on_cross_copy_hardware_sim_and_missing_interval_eligible() -> None:
    hw = dict(
        weekly("iqm_garnet", "iqm", "2027-01-04", "scheduled", True),
        counts="sha256:" + "b" * 64,
        run_counts="sha256:" + "b" * 64,
    )
    sim = dict(hw, source="simulated", device_type="simulator")
    for pair in ([hw, sim], [sim, hw]):
        t_sum = TABLES.summary_counts(pair)
        s_st = SITE.hardware_status({"rows": pair, "early_rows": []})
        assert t_sum["count_1_vendor_names"] == s_st["count1"] == ["iqm"]
        assert t_sum["count_2_devices"] == s_st["count2Devices"] == 0
    no_elig = {k: v for k, v in hw.items() if k != "interval_eligible"}
    for pair in ([hw, no_elig], [no_elig, hw]):
        t_sum = TABLES.summary_counts(pair)
        s_st = SITE.hardware_status({"rows": pair, "early_rows": []})
        assert t_sum["count_2_devices"] == s_st["count2Devices"] == 0
    bad_intra = dict(hw, device_type="simulator")
    for rows in ([bad_intra], [bad_intra, bad_intra], [dict(bad_intra, evidence_class="C")]):
        assert TABLES.summary_counts(rows)["count_1_vendors"] == 0
        assert SITE.hardware_status({"rows": rows, "early_rows": []})["count1"] == []


def test_site_rejects_duplicate_json_keys_and_matches_table_on_secondary_digests(
    tmp_path: Path,
) -> None:
    hist = TABLES.load_early_rows(ROOT / "docs" / "realism" / "table.json")[0]
    for idx, replacement in enumerate(
        (
            '"publication_permitted": false, "publication_permitted": true',
            '"publication_permitted": true, "publication_permitted": false',
        )
    ):
        payload = json.dumps({"early_rows": [dict(hist, publication_permitted=False)]}).replace(
            '"publication_permitted": false', replacement
        )
        table_path = tmp_path / f"dup_{idx}.json"
        out_dir = tmp_path / f"out_{idx}"
        table_path.write_text(payload, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(table_path),
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "publication_permitted" in proc.stderr
        assert not (out_dir / "index.html").exists()

    hw = dict(
        weekly("iqm_garnet", "iqm", "2027-01-04", "scheduled", True),
        counts="sha256:" + "b" * 64,
        run_counts="sha256:" + "b" * 64,
    )
    other_d = "sha256:" + "4" * 64
    for extra in (
        {"counts_sha256": other_d},
        {"linked_counts_sha256": [other_d]},
        {"extra_counts_sha256": [other_d]},
        {"counts": other_d},
        {"fit_on": "train", "counts": other_d},
        {"evidence_class": "invalid"},
        {"ineligible_reason": "unknown_cohort"},
        {"has_invalid_counts_claim": True},
        {"counts_sha256": "bad"},
        {"linked_counts_sha256": ["bad"]},
        {"extra_counts_sha256": ["bad"]},
        {"has_invalid_counts_claim": 1},
        {"source_unspecified": True},
    ):
        row = dict(hw, **extra)
        for rows_in in ([row], [row, row], [hw, row], [row, hw]):
            t_sum = TABLES.summary_counts(rows_in)
            s_st = SITE.hardware_status({"rows": rows_in, "early_rows": []})
            assert t_sum["count_2_devices"] == s_st["count2Devices"] == 0, (extra, len(rows_in))
            assert "| qualified |" not in TABLES.markdown({"rows": rows_in, "early_rows": []}, "T")

    # R18-9: singular ineligible_reason="no_counts" is excluded from site hardware totals.
    for extra in ({"ineligible_reason": "no_counts"}, {"ineligible_reasons": ["no_counts"]}):
        no_cnt = dict(hw, **extra)
        st_nc = SITE.hardware_status({"rows": [no_cnt], "early_rows": []})
        assert (st_nc["weekly"], st_nc["count1"], st_nc["mismatch"]) == (0, [], None)

    # R18-14: build_site.py CLI rejects malformed digests and invalid markers before writing HTML.
    for idx, bad_extra in enumerate(
        (
            {"counts_sha256": "bad"},
            {"linked_counts_sha256": ["bad"]},
            {"extra_counts_sha256": ["bad"]},
            {"has_invalid_counts_claim": 1},
            {"source_unspecified": True},
        )
    ):
        bad_path = tmp_path / f"bad_field_{idx}.json"
        bad_out = tmp_path / f"bad_out_{idx}"
        bad_path.write_text(json.dumps({"rows": [dict(hw, **bad_extra)]}), encoding="utf-8")
        proc_bad = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(bad_path),
                "--out",
                str(bad_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 1, bad_extra
        assert not (bad_out / "index.html").exists(), bad_extra

    # R19-15 & Opus N-1: site CLI and direct reports reject invalid numerics, secondary non-hex
    # counts, wrong-typed reasons, and invalid reconciled_attempt_ids even beside a valid copy.
    for idx, bad_extra in enumerate(
        (
            {"p_value": True},
            {"gates": []},
            {"shots": False},
            {"counts": "sha256:" + "z" * 64},
            {"ineligible_reasons": "no_counts"},
            {"ineligible_reason": ["no_counts"]},
            {"reconciled_attempt_ids": ["att_" + "f" * 16]},
        )
    ):
        bad_row = dict(hw, **bad_extra)
        pair = [hw, bad_row]
        assert TABLES.summary_counts(pair)["count_2_devices"] == 0, bad_extra
        assert SITE.hardware_status({"rows": pair, "early_rows": []})["count2Devices"] == 0
        bad_path = tmp_path / f"bad_r19_{idx}.json"
        bad_out = tmp_path / f"bad_r19_out_{idx}"
        bad_path.write_text(json.dumps({"rows": pair}), encoding="utf-8")
        proc_bad = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(bad_path),
                "--out",
                str(bad_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 1, bad_extra
        assert not (bad_out / "index.html").exists(), bad_extra

    # R19-4 & R19-16: direct hardware stub upgrades simulated row before site filtering,
    # nonblank names match between table and site, and early rows never render qualified.
    sim_unperm = dict(hw, source="simulated", device_type="simulator", publication_permitted=None)
    hw_stub = TABLES.attempt_row(
        {
            "attempt_id": "att_" + "9" * 16,
            "counts_sha256": hw["run_counts"],
            "source": "hardware",
            "status": "collected",
            "device": hw["device"],
        }
    )
    assert SITE.hardware_status({"rows": [sim_unperm], "early_rows": [hw_stub]})["count1"] == []
    for blank_field in ("device", "vendor"):
        blank_row = dict(hw, **{blank_field: "   "})
        s_sum = TABLES.summary_counts([blank_row])
        s_site = SITE.hardware_status({"rows": [blank_row], "early_rows": []})
        assert s_sum["count_2_devices"] == s_site["count2Devices"]
        assert s_sum["count_1_vendor_names"] == s_site["count1"]
    assert "| qualified |" not in TABLES.markdown({"rows": [hw], "early_rows": [hw]}, "R")

    # R20-1 / Opus N-1: direct hardware_status closes denials across split unnamed stub copies.
    aid_s = "att_" + "a" * 16
    deny_u = TABLES.attempt_row(
        {"device": "aux", "status": "collected", "publication_permitted": False}
    )
    for link_field, link_val, target in (
        ("linked_counts_sha256", [hw["run_counts"]], dict(hw, attempt_id=None)),
        ("linked_attempt_ids", [aid_s], dict(hw, attempt_id=aid_s)),
    ):
        link_u = TABLES.attempt_row({"device": "aux", "status": "failed", link_field: link_val})
        for pair in ([deny_u, link_u], [link_u, deny_u]):
            st_u = SITE.hardware_status({"early_rows": [target, *pair]})
            assert st_u["early"] == 0 and st_u["count1"] == []

    # R20-7: malformed source_unspecified stubs still upgrade unpermitted simulated rows in site.
    base_unspec = TABLES.attempt_row(
        {
            "attempt_id": "att_" + "8" * 16,
            "counts_sha256": hw["run_counts"],
            "status": "collected",
            "device": hw["device"],
        }
    )
    for bad_unspec in (
        dict(base_unspec, device_type=None),
        dict(base_unspec, device_type="simulator"),
    ):
        st_bad_u = SITE.hardware_status({"rows": [sim_unperm], "early_rows": [bad_unspec]})
        assert st_bad_u["count1"] == []

    # R20-16, R20-21: site CLI refuses mixed not_identified factors and duplicate reconciled IDs.
    for idx, extra in enumerate(
        (
            {"gates": {"not_identified": [], "factor": True}},
            {"gates": {"not_identified": "unknown", "factor": 1, "low": 3, "high": 2}},
            {
                "linked_attempt_ids": [aid_s],
                "reconciled_attempt_ids": [aid_s, aid_s],
            },
        )
    ):
        bad_row = dict(hw, **extra)
        bad_p = tmp_path / f"bad_r20_{idx}.json"
        bad_out = tmp_path / f"bad_r20_out_{idx}"
        bad_p.write_text(json.dumps({"rows": [bad_row]}), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(bad_p),
                "--out",
                str(bad_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1 and not (bad_out / "index.html").exists()

    # R20-17: explicit JSON null for rows or early_rows fails cleanly without a traceback.
    for bucket in ("rows", "early_rows"):
        null_p = tmp_path / f"null_{bucket}.json"
        null_out = tmp_path / f"null_{bucket}_out"
        null_p.write_text(json.dumps({bucket: None}), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(null_p),
                "--out",
                str(null_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        assert f"'{bucket}' must be a list" in proc.stderr
    assert SITE.hardware_status({"rows": None, "early_rows": None})["weekly"] == 0

    # R20-19 (Q5-A): partial legacy held_out rows validate in both site reader and table builder.
    for held in (
        {"log_gain": 0.1},
        {"mean_tvd_profile": 0.1},
        {"mean_tvd_profile": None, "mean_tvd_fitted": None},
    ):
        part_row = dict(hw, held_out=held)
        part_p = tmp_path / "partial_held.json"
        part_p.write_text(json.dumps({"rows": [part_row], "early_rows": []}), encoding="utf-8")
        loaded_part = SITE._read_table_json(part_p)
        assert SITE.hardware_status(loaded_part)["count2Devices"] == 1
        assert "TVD unavailable (not recorded)" in TABLES.markdown(loaded_part, "R")

    # R21-7: conflicting device names on duplicate copies withhold Count 2 in both orders,
    # including in the generated site HTML.
    hw_other = dict(hw, device="other")
    hw_alias = dict(hw, device="IQM-Garnet")
    for idx, pair in enumerate(([hw_other, hw_alias], [hw_alias, hw_other])):
        payload = {"rows": pair, "early_rows": []}
        assert SITE.hardware_status(payload)["count2Devices"] == 0
        assert SITE.hardware_status(payload)["qualified"] == 0
        p_tbl = tmp_path / f"r21_7_{idx}.json"
        p_out = tmp_path / f"r21_7_out_{idx}"
        p_tbl.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_site.py"),
                "--table",
                str(p_tbl),
                "--out",
                str(p_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        html = (p_out / "index.html").read_text(encoding="utf-8")
        assert "and 0 of them qualify for an interval." in html
        assert "Count 2, the vendors with an interval-qualified weekly row, is 0." in html

    # R21-2 & R21-9 in site: uppercase substitute ID denial hides the target, and conflicting
    # UTC run_at values withhold Count 2 while equivalent UTC formats stay qualified.
    sub_id = "sha256:" + "8" * 64
    deny_up = {
        "attempt_id": "  SHA256:" + "8" * 64 + " ",
        "device": "aux",
        "completion": "complete",
        "ineligible_reasons": ["no_counts"],
        "publication_permitted": False,
    }
    link_low = {
        "attempt_id": sub_id,
        "device": "aux",
        "completion": "failed",
        "ineligible_reasons": ["no_counts"],
        "linked_counts_sha256": [hw["run_counts"]],
    }
    assert SITE.hardware_status({"rows": [hw, deny_up, link_low]})["count1"] == []

    hw_t1 = dict(hw, run_at="2026-12-14T10:00:00Z")
    hw_t1_eq = dict(hw, run_at="2026-12-14T10:00:00+00:00")
    hw_t2 = dict(hw, run_at="2026-12-14T11:00:00Z")
    assert SITE.hardware_status({"rows": [hw_t1, hw_t1_eq]})["count2Devices"] == 1
    assert SITE.hardware_status({"rows": [hw_t1, hw_t2]})["count2Devices"] == 0
    assert SITE.hardware_status({"rows": [hw_t2, hw_t1]})["count2Devices"] == 0

    # R2 / R22-2 / R22-13 fixed-point hardware closure with positive and negative controls
    # (no denial hiding the result) across disjoint digests linked by valid unique attempt_id.
    d2_site = "sha256:" + "d" * 64
    d3_site = "sha256:" + "e" * 64
    aid_fp = "att_" + "f" * 16
    hw_stub_fp = TABLES.attempt_row(
        {
            "attempt_id": aid_fp,
            "device": hw["device"],
            "source": "hardware",
            "status": "collected",
            "counts_sha256": d2_site,
        }
    )
    direct_stub_fp = TABLES.attempt_row(
        {
            "attempt_id": aid_fp,
            "device": hw["device"],
            "status": "collected",
            "counts_sha256": d3_site,
        }
    )
    sim_perm_fp = dict(
        hw,
        attempt_id=None,
        counts=d3_site,
        run_counts=d3_site,
        source="simulated",
        device_type="simulator",
        publication_permitted=True,
    )
    sim_unperm_fp = dict(sim_perm_fp, publication_permitted=None)
    for main_fp, early_fp in (
        ([sim_perm_fp, direct_stub_fp], [hw_stub_fp]),
        ([sim_perm_fp], [direct_stub_fp, hw_stub_fp]),
    ):
        assert SITE.hardware_status({"rows": main_fp, "early_rows": early_fp})["count1"] == ["iqm"]
    for main_fp, early_fp in (
        ([sim_unperm_fp, direct_stub_fp], [hw_stub_fp]),
        ([sim_unperm_fp], [direct_stub_fp, hw_stub_fp]),
    ):
        assert SITE.hardware_status({"rows": main_fp, "early_rows": early_fp})["count1"] == []
        assert "iqm_garnet" not in TABLES.markdown({"rows": main_fp, "early_rows": early_fp}, "R")
    # Invalid and unhashable attempt_id values never join hardware evidence or raise TypeError.
    for bad_uid in ("att_" + "z" * 16, "legacy"):
        bad_direct = dict(direct_stub_fp, attempt_id=bad_uid)
        bad_hw = dict(hw_stub_fp, attempt_id=bad_uid)
        assert SITE.hardware_status({"rows": [sim_perm_fp, bad_direct, bad_hw]})["count1"] == []
    for unhash_uid in ([], {}):
        bad_u = dict(direct_stub_fp, attempt_id=unhash_uid)
        assert SITE.hardware_status({"rows": [hw_stub_fp, bad_u]})["weekly"] == 0

    # R22-8, R22-9, R22-11, R22-16, R22-19: same physical ID conflicts, missing/blank device
    # retention, single-copy invalid run_at, malformed linked_attempt_ids, and failed stubs.
    one_p = dict(hw, attempt_id=aid_fp)
    two_ok = dict(one_p, counts=d2_site, run_counts=d2_site, completion="complete")
    two_fail = dict(two_ok, completion="failed")
    for main_p, early_p in (([one_p, two_ok], []), ([one_p], [two_ok])):
        assert SITE.hardware_status({"rows": main_p, "early_rows": early_p})["count2Devices"] == 0
    for main_p, early_p in (([one_p, two_fail], []), ([one_p], [two_fail])):
        st_pf = SITE.hardware_status({"rows": main_p, "early_rows": early_p})
        assert st_pf["weekly"] + st_pf["early"] == 0 and st_pf["count2Devices"] == 0
    for miss_dev in ("unknown", "UNKNOWN", "UnKnown", "  "):
        assert SITE.hardware_status({"rows": [hw, dict(hw, device=miss_dev)]})["count2Devices"] == 1
    for bad_ts in ("bad", "2027-01-04T10:00:00"):
        assert (
            SITE.hardware_status({"rows": [dict(hw, run_at=bad_ts), dict(hw, run_at=None)]})[
                "count2Devices"
            ]
            == 0
        )
    assert (
        SITE.hardware_status({"rows": [dict(hw, linked_attempt_ids=[aid_fp, "bad"])]})[
            "count2Devices"
        ]
        == 0
    )
    failed_own = TABLES.attempt_row(
        {
            "attempt_id": aid_fp,
            "device": hw["device"],
            "counts_sha256": hw["run_counts"],
            "scheduled_role": "scheduled",
            "status": "failed",
        }
    )
    for main_f, early_f in (([one_p], [failed_own]), ([], [one_p, failed_own])):
        st_f = SITE.hardware_status({"rows": main_f, "early_rows": early_f})
        assert st_f["weekly"] + st_f["early"] == 0 and st_f["count2Devices"] == 0

    # Standalone denied-hardware-chain control (R22 review note): explicit denial on a hardware
    # stub hides the linked simulation even when the acquisition carries publication_permitted=True.
    denied_hw_stub = dict(hw_stub_fp, publication_permitted=False)
    assert (
        SITE.hardware_status(
            {"rows": [sim_perm_fp, direct_stub_fp], "early_rows": [denied_hw_stub]}
        )["count1"]
        == []
    )


def _site_base_hardware_row(digest: str, **overrides: Any) -> dict[str, Any]:
    return {
        "device": "iqm_garnet",
        "vendor": "iqm",
        "technology": "superconducting",
        "date": "2027-01-04",
        "run_at": "2027-01-04T10:00:00Z",
        "route": "braket_program_set",
        "source": "hardware",
        "device_type": "qpu",
        "evidence_class": "A",
        "calibration_binding": "bound",
        "scheduled_role": "scheduled",
        "completion": "complete",
        "interval_eligible": True,
        "ineligible_reasons": [],
        "tvd_profile": 0.05,
        "p_value": 0.005,
        "publication_permitted": True,
        "counts": digest,
        "run_counts": digest,
        "attempt_id": None,
        **overrides,
    }


def test_site_r23_1_per_acquisition_ambiguity() -> None:
    """Per-acquisition ambiguous_claimants keeps d1 ambiguous while failing unambiguous d2."""
    aid_a = "att_" + "a" * 16
    d1 = "sha256:" + "b" * 64
    d2 = "sha256:" + "4" * 64
    acq_d1 = _site_base_hardware_row(
        d1,
        interval_eligible=False,
        ineligible_reasons=["contradictory_attempt"],
        ambiguous_claimants=True,
    )
    acq_d2 = _site_base_hardware_row(d2, interval_eligible=False)
    failed_dx = TABLES.attempt_row(
        {
            "attempt_id": aid_a,
            "device": "iqm_garnet",
            "scheduled_role": "scheduled",
            "status": "failed",
            "counts_sha256": d1,
            "extra_counts_sha256": [d2],
            "publication_permitted": True,
        }
    )
    failed_dx["run_counts"] = d1
    st = SITE.hardware_status({"rows": [acq_d1, acq_d2], "early_rows": [failed_dx]})
    assert st["weekly"] == 1 and st["count1"] == ["iqm"]


def test_site_r23_2_bound_calibration_with_saved_stub() -> None:
    """A saved stub carrying calibration_missing never cancels a bound acquisition's Count 2."""
    aid_a = "att_" + "a" * 16
    d1 = "sha256:" + "b" * 64
    bound_named = _site_base_hardware_row(d1, attempt_id=aid_a)
    ok_stub = TABLES.attempt_row(
        {
            "attempt_id": aid_a,
            "device": "iqm_garnet",
            "scheduled_role": "scheduled",
            "status": "collected",
            "counts_sha256": d1,
            "publication_permitted": True,
        }
    )
    assert "calibration_missing" in ok_stub["ineligible_reasons"]
    st = SITE.hardware_status({"rows": [bound_named], "early_rows": [ok_stub]})
    assert st["weekly"] == 1 and st["count2Devices"] == 1


def test_site_r23_3_incompatible_id_only_failure_keeps_reconciled_run() -> None:
    """Incompatible ID-only failures never apply to a previously reconciled anonymous row."""
    aid_a = "att_" + "a" * 16
    d1 = "sha256:" + "b" * 64
    reconciled_early = _site_base_hardware_row(
        d1,
        scheduled_role="early",
        interval_eligible=False,
        linked_attempt_ids=[aid_a],
        reconciled_attempt_ids=[aid_a],
    )
    for change in (
        {"run_at": "2027-01-04T10:00:01Z"},
        {"device": "other"},
        {"source": "simulated"},
    ):
        bad_fail = TABLES.attempt_row(
            {
                "attempt_id": aid_a,
                "device": "iqm_garnet",
                "scheduled_role": "early",
                "status": "failed",
                "publication_permitted": True,
            }
            | change
        )
        st = SITE.hardware_status({"rows": [], "early_rows": [reconciled_early, bad_fail]})
        assert st["early"] == 1 and st["count1"] == ["iqm"]


def test_site_r24_1_direct_reports_id_only_and_pure_digest_conflicts() -> None:
    """Site hardware status matches summary_counts on ID-only and pure exact-digest conflicts."""
    aid_a = "att_" + "a" * 16
    d1 = "sha256:" + "b" * 64
    anon = _site_base_hardware_row(d1)
    base_att = {
        "attempt_id": aid_a,
        "device": "iqm_garnet",
        "scheduled_role": "scheduled",
        "status": "collected",
        "counts_sha256": d1,
        "publication_permitted": True,
    }
    st_d = TABLES.attempt_row(base_att)
    st_d_trial = TABLES.attempt_row(dict(base_att, scheduled_role="trial"))
    st_id_ok = TABLES.attempt_row({k: v for k, v in base_att.items() if k != "counts_sha256"})
    st_id_bad = TABLES.attempt_row(
        {k: v for k, v in dict(base_att, scheduled_role="trial").items() if k != "counts_sha256"}
    )
    for other, want_attempted, want_count1, want_count2, expect_fail_row in (
        (st_id_ok, 1, ["iqm"], 1, False),
        (st_id_bad, 2, [], 0, False),
        (st_d_trial, 1, [], 0, False),
    ):
        for main, early in (
            ([anon], [st_d, other]),
            ([anon, st_d, other], []),
            ([anon, st_d], [other]),
            ([anon, other], [st_d]),
        ):
            table = {"rows": main, "early_rows": early}
            st = SITE.hardware_status(table)
            sm = TABLES.summary_counts(main, early)
            md = TABLES.markdown(table, "R")
            assert st["weekly"] == 1
            assert st["count1"] == want_count1 == sm["count_1_vendor_names"]
            assert st["count2Devices"] == want_count2 == sm["count_2_devices"]
            assert sm["per_device"]["iqm_garnet"]["attempted"] == want_attempted
            data_rows = [
                ln
                for ln in md.splitlines()
                if ln.startswith("| `iqm_garnet` | ")
                and not ln.startswith(f"| `iqm_garnet` | {want_attempted} |")
            ]
            assert len(data_rows) == want_attempted
            assert f"| `iqm_garnet` | {want_attempted} | 1 |" in md
            assert ("failed (calibration_missing, no_counts)" in md) is expect_fail_row
