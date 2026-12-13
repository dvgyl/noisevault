"""The IBM campaign and study workflows: pinned actions, secret scope, the restore of the
campaign archive, the check before submission and the study receipt.

The Python steps of the workflows run here from the workflow files themselves."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CAMPAIGN = WORKFLOWS / "ibm-campaign.yml"
STUDY = WORKFLOWS / "study.yml"
FROZEN_SHA = "a15d6a1750a34fe7cb12f4aeed41157f5487a036"
REPO_ID = 1001
BRANCH = "main"
CAMPAIGN_PATH = ".github/workflows/ibm-campaign.yml"


# A reader for the block style of these workflow files: mappings, sequences, plain and quoted
# scalars, flow sequences and literal blocks. Comments and blank lines outside literal blocks
# are skipped.
def load(path: Path) -> Any:
    lines = path.read_text(encoding="utf-8").splitlines()
    value, end = _block(lines, _next(lines, 0))
    assert _next(lines, end) == len(lines), lines[end]
    return value


def _next(lines: list[str], i: int) -> int:
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
        i += 1
    return i


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block(lines: list[str], i: int) -> tuple[Any, int]:
    indent = _indent(lines[i])
    if lines[i].lstrip().startswith("- "):
        return _sequence(lines, i, indent)
    return _mapping(lines, i, indent)


def _mapping(lines: list[str], i: int, indent: int) -> tuple[dict[str, Any], int]:
    found: dict[str, Any] = {}
    while (i := _next(lines, i)) < len(lines) and _indent(lines[i]) == indent:
        text = lines[i].strip()
        if text.startswith("- "):
            break
        match = re.fullmatch(r"([A-Za-z0-9_.-]+):(?:\s+(.*))?", text)
        assert match, lines[i]
        key, rest = match.group(1), _uncomment(match.group(2) or "")
        assert key not in found, key
        if rest in ("|", "|-"):
            found[key], i = _literal(lines, i + 1, indent)
        elif rest:
            found[key], i = _scalar(rest), i + 1
        else:
            j = _next(lines, i + 1)
            nested = j < len(lines) and (
                _indent(lines[j]) > indent
                or (_indent(lines[j]) == indent and lines[j].lstrip().startswith("- "))
            )
            found[key], i = _block(lines, j) if nested else (None, i + 1)
    assert i >= len(lines) or _indent(lines[i]) <= indent, lines[i]
    return found, i


def _sequence(lines: list[str], i: int, indent: int) -> tuple[list[Any], int]:
    found: list[Any] = []
    while (i := _next(lines, i)) < len(lines) and _indent(lines[i]) == indent:
        text = lines[i].strip()
        if not text.startswith("- "):
            break
        item = text[2:]
        if re.match(r"[A-Za-z0-9_.-]+:(\s|$)", item):
            lines[i] = " " * (indent + 2) + item
            value, i = _mapping(lines, i, indent + 2)
        else:
            value, i = _scalar(_uncomment(item)), i + 1
        found.append(value)
    return found, i


def _literal(lines: list[str], i: int, indent: int) -> tuple[str, int]:
    body: list[str] = []
    while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > indent):
        body.append(lines[i])
        i += 1
    while body and not body[-1].strip():
        body.pop()
    margin = min(_indent(line) for line in body if line.strip())
    return "\n".join(line[margin:] for line in body) + "\n", i


def _uncomment(text: str) -> str:
    if text.startswith(("'", '"')):
        return text
    return re.split(r"\s#", text, maxsplit=1)[0].strip()


def _scalar(text: str) -> Any:
    if text.startswith('"'):
        end = re.match(r'"(?:[^"\\]|\\.)*"', text)
        assert end, text
        return json.loads(end.group(0))
    if text.startswith("'"):
        end = re.match(r"'(?:[^']|'')*'", text)
        assert end, text
        return end.group(0)[1:-1].replace("''", "'")
    if text.startswith("["):
        return [_scalar(part.strip()) for part in text.strip("[]").split(",")]
    return text


def _steps(workflow: dict[str, Any], job: str) -> list[dict[str, Any]]:
    return workflow["jobs"][job]["steps"]


def _step(workflow: dict[str, Any], job: str, name: str) -> dict[str, Any]:
    (found,) = [s for s in _steps(workflow, job) if name in (s.get("name"), s.get("id"))]
    return found


def _python(step: dict[str, Any]) -> str:
    match = re.search(r"<<'PY'[^\n]*\n(.*?)^PY$", step["run"], re.S | re.M)
    assert match, step.get("name")
    return match.group(1)


def _module(workflow: dict[str, Any], job: str, name: str) -> SimpleNamespace:
    namespace: dict[str, Any] = {"__name__": "workflow_step"}
    exec(compile(_python(_step(workflow, job, name)), f"<{name}>", "exec"), namespace)
    return SimpleNamespace(**namespace)


campaign_yml = load(CAMPAIGN)
study_yml = load(STUDY)
restore = _module(campaign_yml, "campaign", "restore")
preflight = _module(campaign_yml, "campaign", "preflight")
study_restore = _module(study_yml, "results", "restore")
receipt = _module(study_yml, "results", "receipt")


def test_the_reader_reads_the_workflow_files() -> None:
    assert campaign_yml["on"]["schedule"] == [
        {"cron": "41 7 * * 1"},
        {"cron": "41 7 * * 2"},
        {"cron": "41 7 * * 4"},
    ]
    assert campaign_yml["on"]["workflow_dispatch"]["inputs"]["circuits"]["options"] == [
        "deep",
        "compare",
        "trial",
        "collect",
    ]
    assert study_yml["on"]["workflow_run"] == {
        "workflows": ["IBM campaign"],
        "types": ["completed"],
    }


@pytest.mark.parametrize("path", [CAMPAIGN, STUDY], ids=["campaign", "study"])
def test_every_action_is_pinned_to_a_full_commit_with_its_version(path: Path) -> None:
    workflow = load(path)
    uses = [s["uses"] for job in workflow["jobs"].values() for s in job["steps"] if "uses" in s]
    assert uses
    for action in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action), action
    lines = [line for line in path.read_text().splitlines() if re.match(r"\s+- uses: ", line)]
    assert len(lines) == len(uses)
    for line in lines:
        assert re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", line), line


def _secret_steps(workflow: dict[str, Any], job: str) -> list[str]:
    return [
        step.get("name") or step.get("uses") or step.get("id")
        for step in _steps(workflow, job)
        if "IBM_QUANTUM_TOKEN" in (step.get("env") or {})
    ]


def test_the_ibm_secrets_reach_only_the_steps_that_use_the_account_or_the_archive() -> None:
    for workflow in (campaign_yml, study_yml):
        assert "IBM_QUANTUM_TOKEN" not in (workflow.get("env") or {})
        for job in workflow["jobs"].values():
            assert "IBM_QUANTUM_TOKEN" not in (job.get("env") or {})
            assert "IBM_QUANTUM_INSTANCE" not in (job.get("env") or {})
            for step in job["steps"]:
                if "uses" in step:
                    assert "IBM_QUANTUM_TOKEN" not in json.dumps(step)
    assert _secret_steps(campaign_yml, "campaign") == [
        "Restore the campaign folder of the last run",
        "Run this week's jobs and collect earlier jobs",
        "Collect earlier jobs only",
        "Encrypt the campaign folder",
    ]
    instance = [
        step["name"]
        for step in _steps(campaign_yml, "campaign")
        if "IBM_QUANTUM_INSTANCE" in (step.get("env") or {})
    ]
    assert instance == [
        "Run this week's jobs and collect earlier jobs",
        "Collect earlier jobs only",
    ]
    assert _secret_steps(study_yml, "results") == ["Restore the campaign archive of the parent run"]


def test_the_checkout_is_verified_before_any_code_of_it_runs() -> None:
    for workflow, job in ((campaign_yml, "campaign"), (study_yml, "results")):
        steps = _steps(workflow, job)
        assert steps[0]["uses"].startswith("actions/checkout@")
        assert steps[0]["with"]["persist-credentials"] == "false"
        assert steps[1]["name"] == "Verify the checked-out revision"
        assert "git rev-parse HEAD" in steps[1]["run"]
        assert workflow["env"]["FROZEN_SHA"] == FROZEN_SHA
        assert workflow["env"]["FROZEN_REF"] == "realism-study-v1"
    assert _steps(study_yml, "results")[0]["with"]["ref"] == "${{ env.FROZEN_REF }}"


def test_the_frozen_tag_is_the_registered_commit() -> None:
    found = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "realism-study-v1^{commit}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if found.returncode != 0:
        pytest.skip("this clone has no tag realism-study-v1")
    assert found.stdout.strip() == FROZEN_SHA


def _gate(tmp_path: Path, ref: str, token: str = "token") -> tuple[int, dict[str, str], str]:
    out = tmp_path / "output"
    out.write_text("")
    env = {
        "PATH": os.environ["PATH"],
        "IBM_QUANTUM_TOKEN": token,
        "DEFAULT_BRANCH": BRANCH,
        "CAMPAIGN_REF": ref,
        "GITHUB_REF_NAME": BRANCH,
        "GITHUB_OUTPUT": str(out),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        **{k: v for k, v in campaign_yml["env"].items()},
    }
    done = subprocess.run(
        ["bash", "-c", _step(campaign_yml, "gate", "check")["run"]],
        env=env,
        capture_output=True,
        text=True,
    )
    values = dict(line.split("=", 1) for line in out.read_text().splitlines())
    return done.returncode, values, done.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_gate_selects_the_frozen_tag_or_a_reviewed_commit_and_nothing_else(
    tmp_path: Path,
) -> None:
    assert _gate(tmp_path, "realism-study-v1")[:2] == (
        0,
        {"run": "true", "ref": "realism-study-v1", "sha": FROZEN_SHA},
    )
    reviewed = "0123456789abcdef0123456789abcdef01234567"
    assert _gate(tmp_path, reviewed)[:2] == (0, {"run": "true", "ref": reviewed, "sha": reviewed})
    for moving in ("main", "realism-study-v2", reviewed[:12], reviewed.upper()):
        status, values, stdout = _gate(tmp_path, moving)
        assert status == 1 and values == {}
        assert "IBM_CAMPAIGN_REF must be realism-study-v1" in stdout
    assert _gate(tmp_path, "realism-study-v1", token="")[:2] == (0, {"run": "false"})
    campaign_job = campaign_yml["jobs"]["campaign"]
    assert campaign_yml["jobs"]["gate"]["steps"][0]["env"]["CAMPAIGN_REF"] == (
        "${{ vars.IBM_CAMPAIGN_REF || 'realism-study-v1' }}"
    )
    assert _steps(campaign_yml, "campaign")[0]["with"]["ref"] == "${{ needs.gate.outputs.ref }}"
    assert campaign_job["env"]["EXPECTED_SHA"] == "${{ needs.gate.outputs.sha }}"


def test_the_submission_runs_only_after_the_check_and_the_check_needs_no_secret() -> None:
    names = [s.get("name") or s.get("uses") for s in _steps(campaign_yml, "campaign")]
    check = names.index("Check the campaign folder before any submission")
    assert names.index("Restore the campaign folder of the last run") < check
    assert check < names.index("Run this week's jobs and collect earlier jobs")
    run = _step(campaign_yml, "campaign", "Run this week's jobs and collect earlier jobs")
    assert run["if"] == "steps.preflight.outputs.mode == 'submit'"
    assert "env" not in _step(campaign_yml, "campaign", "preflight")
    assert "python -I -" in _step(campaign_yml, "campaign", "preflight")["run"]
    blocked = _step(campaign_yml, "campaign", "Stop when submission is blocked")
    assert blocked["if"] == "always() && steps.preflight.outputs.blocked != ''"
    encrypt = _step(campaign_yml, "campaign", "encrypt")
    assert encrypt["if"] == "always() && steps.restore.outcome == 'success'"


def test_the_study_binds_to_the_exact_parent_run_and_attempt() -> None:
    env = _step(study_yml, "results", "restore")["env"]
    assert env["PARENT_RUN_ID"] == "${{ github.event.workflow_run.id || inputs.parent_run_id }}"
    assert env["PARENT_ATTEMPT"] == (
        "${{ github.event.workflow_run.run_attempt || inputs.parent_attempt }}"
    )
    inputs = study_yml["on"]["workflow_dispatch"]["inputs"]
    assert inputs["parent_run_id"]["required"] == "true"
    restore_code = _python(_step(study_yml, "results", "restore"))
    assert "actions/artifacts?" not in restore_code
    upload = [s for s in _steps(study_yml, "results") if s.get("uses", "").startswith("actions/up")]
    assert upload[0]["with"]["name"] == (
        "${{ steps.receipt.outputs.status == 'fresh' && 'study-results' || "
        "'study-results-incomplete' }}"
    )
    assert upload[1]["with"]["name"] == "study-receipt"


# The restore of the campaign archive.


def _when(day: int, hour: int = 8) -> str:
    return f"2026-12-{day:02d}T{hour:02d}:00:00Z"


def _run_record(run_id: int, day: int, **changes: Any) -> dict[str, Any]:
    run = {
        "id": run_id,
        "run_attempt": 1,
        "run_started_at": _when(day),
        "status": "completed",
        "conclusion": "success",
        "event": "schedule",
        "head_branch": BRANCH,
        "head_sha": "c" * 40,
        "path": CAMPAIGN_PATH,
        "repository": {"id": REPO_ID},
        "head_repository": {"id": REPO_ID},
    }
    run.update(changes)
    return run


def _artifact(artifact_id: int, run_id: int, day: int, hour: int = 9, **changes: Any) -> dict:
    artifact = {
        "id": artifact_id,
        "name": "ibm-campaign",
        "expired": False,
        "created_at": _when(day, hour),
        "workflow_run": {
            "id": run_id,
            "repository_id": REPO_ID,
            "head_repository_id": REPO_ID,
            "head_branch": BRANCH,
        },
    }
    artifact.update(changes)
    return artifact


def _jobs(submit: str | None) -> list[dict[str, Any]]:
    """The jobs of a run whose submission step ended with ``submit``, or None for a run whose
    campaign job did not start."""
    if submit is None:
        return [
            {"name": "gate", "conclusion": "success"},
            {"name": "campaign", "conclusion": "skipped", "steps": []},
        ]
    steps = [
        {"name": "Restore the campaign folder of the last run", "conclusion": "success"},
        {"name": "Run this week's jobs and collect earlier jobs", "conclusion": submit},
    ]
    return [{"name": "campaign", "conclusion": "failure", "steps": steps}]


class FakeGitHub:
    def __init__(
        self,
        runs: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
        jobs: dict[tuple[int, int], list[dict[str, Any]]] | None = None,
        attempts: dict[tuple[int, int], dict[str, Any]] | None = None,
    ) -> None:
        self._runs, self._artifacts = runs, artifacts
        self._jobs, self._attempts = jobs or {}, attempts or {}

    def runs(self) -> Iterator[dict[str, Any]]:
        yield from self._runs

    def run(self, run_id: int) -> dict[str, Any]:
        return next(r for r in self._runs if r["id"] == run_id)

    def attempt(self, run_id: int, attempt: int) -> dict[str, Any]:
        if (run_id, attempt) in self._attempts:
            return self._attempts[(run_id, attempt)]
        run = self.run(run_id)
        assert run["run_attempt"] == attempt
        return run

    def jobs(self, run_id: int, attempt: int) -> list[dict[str, Any]]:
        return self._jobs.get((run_id, attempt), _jobs("success"))

    def artifacts(self, run_id: int) -> list[dict[str, Any]]:
        # The API lists the artifacts by run, but a test also hands in wrong ones.
        return [
            a for a in self._artifacts if a.get("listed_for", a["workflow_run"]["id"]) == run_id
        ]


def _ctx(**changes: Any) -> dict[str, Any]:
    ctx = {
        "repo_id": REPO_ID,
        "branch": BRANCH,
        "artifact": "ibm-campaign",
        "run_id": 900,
        "run_attempt": 1,
        "restore_run": None,
    }
    ctx.update(changes)
    return ctx


def _chosen(api: FakeGitHub, **ctx: Any) -> tuple[int, int, int]:
    run_id, attempt, artifact = restore.choose(api, _ctx(**ctx))
    return run_id, attempt, artifact["id"]


def test_the_restore_takes_the_archive_of_a_failed_run_on_11_december() -> None:
    api = FakeGitHub(
        [
            _run_record(48683059379, 11, conclusion="failure"),
            _run_record(48600000000, 8),
        ],
        [_artifact(16472253142, 48683059379, 11), _artifact(16207842803, 48600000000, 8)],
        {(48683059379, 1): _jobs("failure")},
    )
    assert _chosen(api) == (48683059379, 1, 16472253142)


def test_the_restore_ignores_runs_and_artifacts_from_any_other_source() -> None:
    planted = [
        _run_record(801, 12, head_repository={"id": 7}),
        _run_record(802, 12, path=".github/workflows/ci.yml"),
        _run_record(803, 12, event="pull_request"),
        _run_record(804, 12, head_branch="feature"),
        _run_record(805, 12, repository={"id": 7}),
    ]
    artifacts = [_artifact(1, run["id"], 12) for run in planted] + [
        _artifact(2, 700, 12, listed_for=700, workflow_run={"id": 801}),
        _artifact(
            3,
            700,
            12,
            workflow_run={**_artifact(0, 700, 1)["workflow_run"], "head_repository_id": 7},
        ),
        _artifact(4, 700, 12, name="ibm-campaign-x"),
        _artifact(5, 700, 12, expired=True),
        _artifact(6, 700, 10),
    ]
    api = FakeGitHub([*planted, _run_record(700, 10)], artifacts)
    assert _chosen(api) == (700, 1, 6)


def test_a_run_that_may_have_submitted_without_saving_an_archive_stops_the_restore() -> None:
    runs = [_run_record(702, 12), _run_record(701, 10)]
    artifacts = [_artifact(11, 701, 10)]
    for submit in ("success", "failure", "cancelled"):
        api = FakeGitHub(runs, artifacts, {(702, 1): _jobs(submit)})
        with pytest.raises(restore.Blocked, match="run 702 .attempt 1. may have submitted jobs"):
            restore.choose(api, _ctx())
    skipped = FakeGitHub(runs, artifacts, {(702, 1): _jobs("skipped")})
    assert _chosen(skipped) == (701, 1, 11)
    gated = FakeGitHub(runs, artifacts, {(702, 1): _jobs(None)})
    assert _chosen(gated) == (701, 1, 11)


def test_an_expired_archive_of_the_last_run_stops_the_restore() -> None:
    api = FakeGitHub(
        [_run_record(702, 12), _run_record(701, 10)],
        [_artifact(12, 702, 12, expired=True), _artifact(11, 701, 10)],
    )
    with pytest.raises(restore.Blocked, match="may have submitted"):
        restore.choose(api, _ctx())


def test_the_restore_excludes_this_run_and_takes_an_earlier_attempt_of_it() -> None:
    runs = [_run_record(900, 13, run_attempt=2, status="in_progress"), _run_record(701, 10)]
    attempts = {
        (900, 2): _run_record(900, 13, run_attempt=2),
        (900, 1): _run_record(900, 12, run_attempt=1),
    }
    artifacts = [_artifact(21, 900, 12), _artifact(11, 701, 10)]
    api = FakeGitHub(runs, artifacts, attempts=attempts)
    assert _chosen(api, run_attempt=2) == (900, 1, 21)
    assert _chosen(api, run_attempt=1) == (701, 1, 11)


def test_a_rerun_attempt_is_ordered_by_its_own_start() -> None:
    runs = [_run_record(702, 11), _run_record(701, 9, run_attempt=2, run_started_at=_when(12))]
    attempts = {(701, 1): _run_record(701, 9)}
    artifacts = [_artifact(11, 701, 9), _artifact(13, 701, 12), _artifact(12, 702, 11)]
    assert _chosen(FakeGitHub(runs, artifacts, attempts=attempts)) == (701, 2, 13)
    artifacts = [_artifact(11, 701, 9), _artifact(12, 702, 11)]
    api = FakeGitHub(runs, artifacts, {(701, 2): _jobs("skipped")}, attempts)
    assert _chosen(api) == (702, 1, 12)


def test_two_archives_with_one_time_make_the_lineage_ambiguous() -> None:
    api = FakeGitHub([_run_record(701, 10)], [_artifact(11, 701, 10), _artifact(12, 701, 10)])
    with pytest.raises(restore.Blocked, match="same time"):
        restore.choose(api, _ctx())


def test_the_owner_can_name_the_run_to_restore_after_a_lost_upload() -> None:
    runs = [_run_record(703, 13), _run_record(702, 12), _run_record(701, 10)]
    artifacts = [_artifact(11, 701, 10)]
    api = FakeGitHub(runs, artifacts)
    with pytest.raises(restore.Blocked):
        restore.choose(api, _ctx())
    assert _chosen(api, restore_run=701) == (701, 1, 11)
    newer = FakeGitHub(runs, [*artifacts, _artifact(12, 702, 12)])
    with pytest.raises(restore.Blocked, match="Clear IBM_CAMPAIGN_RESTORE_RUN"):
        restore.choose(newer, _ctx(restore_run=701))


def test_no_trusted_run_means_no_archive_and_never_an_older_one() -> None:
    with pytest.raises(restore.NoArchive):
        restore.choose(FakeGitHub([], []), _ctx())
    other = FakeGitHub([_run_record(801, 12, head_repository={"id": 7})], [_artifact(1, 801, 12)])
    with pytest.raises(restore.NoArchive):
        restore.choose(other, _ctx())


@contextlib.contextmanager
def _inside(folder: Path) -> Iterator[None]:
    before = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def _sealed(members: dict[str, bytes], token: str = "token") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    done = subprocess.run(
        ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-salt", "-pass", "env:IBM_QUANTUM_TOKEN"],
        input=buffer.getvalue(),
        capture_output=True,
        env={**os.environ, "IBM_QUANTUM_TOKEN": token},
    )
    if done.returncode != 0:
        pytest.skip("this openssl cannot encrypt with -pbkdf2")
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as zipped:
        zipped.writestr("campaign.tar.gz.enc", done.stdout)
    return bundle.getvalue()


class Downloads:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def download(self, artifact_id: int) -> bytes:
        return self.data


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")
def test_the_restore_extracts_only_a_whole_archive_that_the_token_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", "token")
    good = _sealed({"campaign/ibm_fez/2026-12-07/best-deep.counts.json": b"{}"})
    with _inside(tmp_path):
        restore.restore(
            Downloads(good),
            {"id": 1, "digest": _digest(good)},
            Path("campaign"),
            "campaign.tar.gz.enc",
        )
        assert (
            tmp_path / "campaign/ibm_fez/2026-12-07/best-deep.counts.json"
        ).read_bytes() == b"{}"
        shutil.rmtree("campaign")
        cases = [
            (good, "sha256:" + "0" * 64, "does not match its digest"),
            (_sealed({"campaign/a": b"x"}, token="other"), None, "could not decrypt"),
            (_sealed({"other/a": b"x"}), None, "outside the campaign folder"),
            (_sealed({"campaign/../a": b"x"}), None, "damaged|outside"),
            (b"not a zip file", None, "is damaged"),
        ]
        for data, digest, message in cases:
            with pytest.raises(restore.Blocked, match=message):
                restore.restore(
                    Downloads(data),
                    {"id": 2, "digest": digest},
                    Path("campaign"),
                    "campaign.tar.gz.enc",
                )
            assert list(tmp_path.iterdir()) == []


# The check before submission.


def _usage(week: Path, kind: str, **record: Any) -> None:
    week.mkdir(parents=True, exist_ok=True)
    (week / f"{kind}.usage.json").write_text(json.dumps({"usage_s": 14.0, **record}))


def _check(
    root: Path, today: date, devices: str = "ibm_kingston ibm_fez", circuits: str = "deep"
) -> tuple[str, list[str], str | None]:
    return preflight.check(root, devices.split(), circuits, today, date(2027, 2, 1))


def test_a_submission_with_no_known_outcome_turns_the_run_into_collection(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / "2026-12-07"
    _usage(week, "best-deep")
    (week / "median-deep.job.json").write_text("plan\n")
    assert _check(tmp_path, date(2026, 12, 10)) == ("collect", ["ibm_fez"], "unresolved")


def test_a_chain_with_counts_a_job_or_a_recorded_outcome_blocks_nothing(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / "2026-12-07"
    _usage(week, "best-deep")
    (week / "best-deep.counts.json").write_text("{}")
    _usage(week, "median-deep")
    (week / "median-deep.abc.job.json").write_text("plan\n")
    _usage(week, "best", disposition="no job in the IBM account")
    (tmp_path / "ibm_fez" / "notes").mkdir()
    (tmp_path / "logs").mkdir()
    assert _check(tmp_path, date(2026, 12, 10)) == ("submit", [], None)
    assert _check(tmp_path, date(2026, 12, 10), devices="ibm_kingston") == (
        "submit",
        ["ibm_fez"],
        None,
    )


def test_a_damaged_usage_file_blocks_submission(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / "2026-12-07"
    week.mkdir(parents=True)
    (week / "best-deep.usage.json").write_text("{")
    assert _check(tmp_path, date(2026, 12, 10))[2] == "unresolved"


def test_a_marrakesh_job_of_week_8_is_collected_in_week_9_with_no_new_job(tmp_path: Path) -> None:
    (tmp_path / "ibm_marrakesh" / "2027-01-04").mkdir(parents=True)
    (tmp_path / "ibm_marrakesh" / "2027-01-04" / "best-deep.job.json").write_text("plan\n")
    assert _check(tmp_path, date(2027, 1, 11)) == ("submit", ["ibm_marrakesh"], None)


def test_after_week_12_and_on_request_the_run_only_collects(tmp_path: Path) -> None:
    (tmp_path / "ibm_fez" / "2027-02-01").mkdir(parents=True)
    (tmp_path / "ibm_fez" / "2027-02-01" / "best-deep.job.json").write_text("plan\n")
    assert _check(tmp_path, date(2027, 2, 4)) == ("submit", [], None)
    assert _check(tmp_path, date(2027, 2, 8)) == ("collect", ["ibm_fez"], None)
    assert _check(tmp_path, date(2026, 12, 7), circuits="collect") == ("collect", ["ibm_fez"], None)
    assert _check(tmp_path / "none", date(2026, 12, 7)) == ("submit", [], None)


def test_the_check_writes_only_public_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    week = tmp_path / "campaign" / "ibm_fez" / "2026-12-07"
    _usage(week, "best-deep", job="secret-job-id")
    out = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("DEVICES", "ibm_kingston ibm_fez")
    monkeypatch.setenv("CIRCUITS", "deep")
    monkeypatch.setenv("LAST_SUBMISSION_WEEK", "2027-02-01")
    with _inside(tmp_path):
        assert preflight.main() == 0
    assert out.read_text() == "mode=collect\ncollect=\nblocked=unresolved\n"
    printed = capsys.readouterr().out
    assert "no known outcome" in printed
    for private in ("secret-job-id", "2026-12-07", "ibm_fez", "best-deep", str(tmp_path)):
        assert private not in printed


def test_the_collection_step_submits_nothing_with_the_campaign_code() -> None:
    step = _step(campaign_yml, "campaign", "Collect earlier jobs only")
    code = _python(step)
    assert "kinds=()" in code
    assert 'Budget(lambda: 0.0, float("inf"))' in code
    assert step["if"] == (
        "always() && steps.preflight.outcome == 'success' && steps.preflight.outputs.collect != ''"
    )
    frozen = subprocess.run(
        ["git", "show", "realism-study-v1:scripts/ibm_campaign.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if frozen.returncode != 0:
        pytest.skip("this clone has no tag realism-study-v1")
    for name in ("class Campaign:", "kinds: tuple[str, ...]", "def ibm_account(", "def table("):
        assert name in frozen.stdout
    assert "def _submit(self, device: str, today: date)" in frozen.stdout


# The parent of a study run.


def _study_ctx() -> dict[str, Any]:
    return {"repo_id": REPO_ID, "branch": BRANCH, "artifact": "ibm-campaign"}


def test_the_study_takes_the_archive_of_its_exact_parent_attempt() -> None:
    run = _run_record(
        48683059379, 11, conclusion="failure", run_attempt=2, run_started_at=_when(12)
    )
    attempts = {(48683059379, 1): _run_record(48683059379, 11, conclusion="failure")}
    artifacts = [_artifact(16472253142, 48683059379, 11), _artifact(17000000000, 48683059379, 12)]
    api = FakeGitHub([run], artifacts, attempts=attempts)
    parent, artifact, reason = study_restore.parent_archive(api, _study_ctx(), 48683059379, 1)
    assert (artifact["id"], reason) == (16472253142, None)
    assert parent == {
        "run_id": 48683059379,
        "run_attempt": 1,
        "conclusion": "failure",
        "event": "schedule",
        "head_sha": "c" * 40,
    }
    _, latest, _ = study_restore.parent_archive(api, _study_ctx(), 48683059379, 0)
    assert latest["id"] == 17000000000


def test_a_parent_without_its_own_archive_is_blocked_and_gets_no_other_one() -> None:
    runs = [_run_record(702, 12), _run_record(701, 10)]
    api = FakeGitHub(runs, [_artifact(11, 701, 10), _artifact(13, 703, 13, listed_for=702)])
    assert study_restore.parent_archive(api, _study_ctx(), 702, 1)[1:] == (
        None,
        "parent_archive_missing",
    )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"head_repository": {"id": 7}}, "fork_head"),
        ({"repository": {"id": 7}}, "wrong_repository"),
        ({"head_branch": "main-fork"}, "wrong_branch"),
        ({"path": ".github/workflows/ci.yml"}, "wrong_workflow"),
        ({"event": "pull_request"}, "wrong_event"),
        ({"status": "in_progress"}, "parent_not_finished"),
    ],
)
def test_a_parent_from_a_wrong_source_is_blocked(changes: dict[str, Any], reason: str) -> None:
    api = FakeGitHub([_run_record(702, 12, **changes)], [_artifact(12, 702, 12)])
    assert study_restore.parent_archive(api, _study_ctx(), 702, 1)[1:] == (None, reason)
    assert study_restore.parent_archive(api, _study_ctx(), 702, 3)[2] == "unknown_attempt"


def test_the_study_restore_reports_a_blocked_parent_without_private_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "output"
    for name, value in {
        "GITHUB_OUTPUT": str(out),
        "GITHUB_REPOSITORY_ID": str(REPO_ID),
        "GITHUB_REPOSITORY": "owner/repo",
        "DEFAULT_BRANCH": BRANCH,
        "PARENT_RUN_ID": "",
        "PARENT_ATTEMPT": "",
        "ARTIFACT": "ibm-campaign",
        "ARCHIVE": "campaign.tar.gz.enc",
    }.items():
        monkeypatch.setenv(name, value)
    with _inside(tmp_path):
        assert study_restore.main() == 0
    parent, blocked = out.read_text().splitlines()
    assert json.loads(parent.removeprefix("parent=")) == {
        "parent": {"run_id": None, "run_attempt": None},
        "archive": None,
        "reason": "parent_missing",
    }
    assert blocked == "blocked=parent_missing"
    assert "parent_missing" in capsys.readouterr().out


# The receipt and its slot ledger.

NOW = datetime(2026, 12, 13, 12, tzinfo=UTC)
JOB_ID = "d4c9e1f0-secret-job"


def _counts(week: Path, kind: str, run_at: datetime, *, gz: bool = False) -> None:
    week.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        {
            "run_at": run_at.isoformat().replace("+00:00", "Z"),
            "execution": {"job_ids": [JOB_ID]},
            "circuits": [{"name": "readout_1", "counts": {"0000": 1250}}],
        }
    ).encode()
    path = week / f"{kind}.counts.json"
    if gz:
        path = path.with_name(path.name + ".gz")
        data = gzip.compress(data)
    path.write_bytes(data)


def _row(device: str, chain: str, run_at: datetime, **changes: Any) -> dict[str, Any]:
    row = {
        "device": device,
        "chain": chain,
        "trial": False,
        "run_at": run_at.isoformat().replace("+00:00", "Z"),
        "marked": False,
        "pending": [],
        "scores": {"two_factor": {"test_near": {}}},
    }
    row.update(changes)
    return row


def _week_start(week: int) -> date:
    return date(2026, 11, 16) + timedelta(weeks=week - 1)


def _start(week: int, day: int = 0, hour: int = 9) -> datetime:
    return datetime.combine(
        _week_start(week) + timedelta(days=day), datetime.min.time(), UTC
    ) + timedelta(hours=hour)


def _full_week(root: Path, week: int, rows: list[dict[str, Any]]) -> None:
    for device in ("ibm_kingston", "ibm_fez", "ibm_marrakesh"):
        for chain in ("best", "median"):
            run_at = _start(week, hour=9 + len(rows))
            _counts(root / device / _week_start(week).isoformat(), f"{chain}-deep", run_at)
            rows.append(_row(device, chain, run_at))


def _status(slots: list[dict[str, Any]], week: int, device: str, chain: str) -> tuple[str, Any]:
    (slot,) = [s for s in slots if (s["week"], s["device"], s["chain"]) == (week, device, chain)]
    return slot["status"], slot["start_week"]


def test_the_plan_has_48_registered_slots_and_16_later_slots() -> None:
    slots = receipt.expected_slots()
    assert len(slots) == 64
    assert sum(s["registered"] for s in slots) == 48
    assert len({(s["week"], s["device"], s["chain"]) for s in slots}) == 64
    later = [s for s in slots if not s["registered"]]
    assert {s["device"] for s in later} == {"ibm_kingston", "ibm_fez"}
    assert [s["planned_week"] for s in slots[:: len(slots) - 1]] == ["2026-11-16", "2027-02-01"]
    two_device = [s for s in slots if s["device"] in ("ibm_kingston", "ibm_fez")]
    assert len(two_device) == 48
    assert {s["planned_week"] for s in slots if s["registered"]} == {
        _week_start(w).isoformat() for w in range(1, 9)
    }
    assert max(date.fromisoformat(s["planned_week"]) for s in slots if s["registered"]) < date(
        2027, 1, 11
    )


def test_the_ledger_tells_each_state_of_a_slot(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    _full_week(tmp_path, 1, rows)
    rows[1]["marked"] = True
    rows[2]["scores"] = {}
    rows[3]["pending"] = ["marked"]
    # Week 2 is missing as a whole. In week 3 one job started in week 4, one folder of the same
    # week holds a second run, and one job waits at IBM.
    week_3 = tmp_path / "ibm_fez" / _week_start(3).isoformat()
    _counts(week_3, "best-deep", _start(4, hour=1))
    _counts(week_3, "median-deep", _start(3))
    _counts(
        tmp_path / "ibm_fez" / (_week_start(3) + timedelta(days=2)).isoformat(),
        "median-deep",
        _start(3, 2),
        gz=True,
    )
    (tmp_path / "ibm_kingston" / _week_start(3).isoformat()).mkdir(parents=True)
    (tmp_path / "ibm_kingston" / _week_start(3).isoformat() / "best-deep.job.json").write_text(
        JOB_ID
    )
    _usage(tmp_path / "ibm_marrakesh" / _week_start(3).isoformat(), "median-deep")
    _usage(
        tmp_path / "ibm_kingston" / _week_start(3).isoformat(), "median-deep", disposition="none"
    )
    # A trial run and an early run are in no slot.
    _counts(tmp_path / "ibm_fez" / _week_start(1).isoformat(), "best-trial", _start(1, 3))
    _counts(tmp_path / "ibm_fez" / "2026-11-12", "best-deep", datetime(2026, 11, 12, 9, tzinfo=UTC))
    (tmp_path / "ibm_fez" / "notes").mkdir()
    analysis = {"rows": rows, "failures": []}
    slots, latest, outside = receipt.ledger(tmp_path, analysis, NOW)

    assert _status(slots, 1, "ibm_kingston", "best") == ("complete", "2026-11-16")
    assert _status(slots, 1, "ibm_kingston", "median")[0] == "marked"
    assert _status(slots, 1, "ibm_fez", "best")[0] == "unscorable"
    assert _status(slots, 1, "ibm_fez", "median")[0] == "pending"
    assert {
        _status(slots, 2, d, c)
        for d in ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
        for c in ("best", "median")
    } == {("missing", None)}
    assert _status(slots, 3, "ibm_fez", "best") == ("late", _week_start(4).isoformat())
    assert _status(slots, 3, "ibm_fez", "median") == ("duplicate", None)
    assert _status(slots, 3, "ibm_kingston", "best") == ("pending", None)
    assert _status(slots, 3, "ibm_marrakesh", "median") == ("pending", None)
    assert _status(slots, 3, "ibm_kingston", "median") == ("missing", None)
    assert _status(slots, 4, "ibm_fez", "best") == ("pending", None)
    assert _status(slots, 5, "ibm_fez", "best") == ("future", None)
    assert _status(slots, 12, "ibm_kingston", "median") == ("future", None)
    assert latest == _week_start(4).isoformat()
    assert outside == 1


def test_a_counts_file_that_the_analysis_could_not_read_is_unscorable(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / _week_start(1).isoformat()
    _counts(week, "best-deep", _start(1))
    (week / "median-deep.counts.json").write_text("{")
    digest = _digest((week / "best-deep.counts.json").read_bytes())
    analysis = {
        "rows": [_row("ibm_fez", "best", _start(1))],
        "failures": [{"error": "CountsError", "file": digest}],
    }
    slots, _, _ = receipt.ledger(tmp_path, analysis, NOW)
    assert _status(slots, 1, "ibm_fez", "best")[0] == "unscorable"
    assert _status(slots, 1, "ibm_fez", "median") == ("unscorable", None)
    slots, _, _ = receipt.ledger(tmp_path, None, NOW)
    assert _status(slots, 1, "ibm_fez", "best") == ("pending", "2026-11-16")


def _facts(reason: str | None = None) -> dict[str, Any]:
    return {
        "parent": {
            "run_id": 48683059379,
            "run_attempt": 1,
            "conclusion": "failure",
            "event": "schedule",
            "head_sha": "c" * 40,
        },
        "archive": None
        if reason
        else {"artifact_id": 16472253142, "created_at": _when(11), "sha256": "sha256:" + "a" * 64},
        "reason": reason,
    }


ENV = {
    "GITHUB_WORKFLOW_REF": "owner/repo/.github/workflows/study.yml@refs/heads/main",
    "GITHUB_WORKFLOW_SHA": "d" * 40,
    "GITHUB_RUN_ID": "5",
    "GITHUB_RUN_ATTEMPT": "1",
    "CODE_REVISION": FROZEN_SHA,
}


def test_the_receipt_of_the_11_december_run_names_its_failed_parent_and_its_inputs(
    tmp_path: Path,
) -> None:
    root = tmp_path / "campaign"
    rows: list[dict[str, Any]] = []
    _full_week(root, 1, rows)
    (root / "logs").mkdir()
    (root / "logs" / "run.log").write_text(f"job {JOB_ID}")
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"rows": rows, "failures": []}))
    made = receipt.receipt(_facts(), "success", root, analysis, NOW, ENV)
    assert made["status"] == "fresh" and made["reason"] is None
    assert made["parent"]["conclusion"] == "failure"
    assert made["archive"]["artifact_id"] == 16472253142
    assert made["analysis_sha256"] == _digest(analysis.read_bytes())
    assert made["code_revision"] == FROZEN_SHA
    assert made["workflow"]["sha"] == "d" * 40
    assert made["generated_at"] == "2026-12-13T12:00:00Z"
    assert made["totals"]["registered"] == {
        "complete": 6,
        "future": 24,
        "missing": 12,
        "pending": 6,
    }
    assert made["totals"]["later"] == {"future": 16}
    assert made["latest_execution_week"] == "2026-11-16"

    inputs = made["inputs_sha256"]
    (root / "logs" / "run.log").write_text("another log")
    assert receipt.receipt(_facts(), "success", root, analysis, NOW, ENV)["inputs_sha256"] == inputs
    _counts(root / "ibm_fez" / _week_start(2).isoformat(), "best-deep", _start(2))
    assert receipt.receipt(_facts(), "success", root, analysis, NOW, ENV)["inputs_sha256"] != inputs


def test_the_receipt_holds_no_path_job_or_count(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    rows: list[dict[str, Any]] = []
    _full_week(root, 1, rows)
    week = root / "ibm_fez" / _week_start(2).isoformat()
    week.mkdir(parents=True)
    (week / "best-deep.job.json").write_text(json.dumps({"job_id": JOB_ID}))
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"rows": rows, "failures": []}))
    text = json.dumps(receipt.receipt(_facts(), "success", root, analysis, NOW, ENV))
    for private in (JOB_ID, str(tmp_path), "campaign/", ".json", '"counts"', "readout"):
        assert private not in text


def test_a_blocked_or_incomplete_build_is_never_fresh(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    blocked = receipt.receipt(
        _facts("parent_archive_missing"), "", root, tmp_path / "none", NOW, ENV
    )
    assert (blocked["status"], blocked["reason"], blocked["slots"]) == (
        "blocked",
        "parent_archive_missing",
        [],
    )
    assert blocked["archive"] is None and blocked["inputs_sha256"] is None
    rows: list[dict[str, Any]] = []
    _full_week(root, 1, rows)
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"rows": rows, "failures": []}))
    assert receipt.receipt(_facts(), "failure", root, analysis, NOW, ENV)["status"] == "incomplete"
    assert (
        receipt.receipt(_facts(), "success", root, tmp_path / "none", NOW, ENV)["status"]
        == "incomplete"
    )


def test_the_receipt_step_writes_the_same_receipt_beside_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "analysis.json").write_text('{"rows": [], "failures": []}')
    out = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("PARENT", json.dumps(_facts()))
    monkeypatch.setenv("BUILD", "success")
    with _inside(tmp_path):
        assert receipt.main() == 0
    written = (tmp_path / "receipt" / "receipt.json").read_text()
    assert (tmp_path / "results" / "receipt.json").read_text() == written
    assert json.loads(written)["status"] == "fresh"
    assert out.read_text() == "status=fresh\n"
