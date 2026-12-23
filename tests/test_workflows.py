"""The workflows: pinned actions, checkout credentials, build caches and secret scope. For the
IBM campaign and the study also the restore of the campaign archive, the check before submission
and the study receipt.

The Python steps of the workflows run here from the workflow files themselves."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CAMPAIGN = WORKFLOWS / "ibm-campaign.yml"
STUDY = WORKFLOWS / "study.yml"
RELEASE = WORKFLOWS / "release.yml"
JOB_CHECK = WORKFLOWS / "job-check.yml"
PAGES = WORKFLOWS / "pages.yml"
CI = WORKFLOWS / "ci.yml"
FROZEN_SHA = "a15d6a1750a34fe7cb12f4aeed41157f5487a036"
REPO_ID = 1001
BRANCH = "main"
CAMPAIGN_PATH = ".github/workflows/ibm-campaign.yml"
JOB_CHECK_STEP = "Read the newest finished sampler job"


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
job_check_yml = load(JOB_CHECK)
gate = _module(campaign_yml, "gate", "check")
restore = _module(campaign_yml, "campaign", "restore")
preflight = _module(campaign_yml, "campaign", "preflight")
submit = _module(campaign_yml, "campaign", "submit")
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


@pytest.mark.parametrize(
    "path", [CAMPAIGN, STUDY, RELEASE, JOB_CHECK, PAGES], ids=lambda path: path.stem
)
def test_every_action_is_pinned_to_a_full_commit_with_its_version(path: Path) -> None:
    workflow = load(path)
    uses = [s["uses"] for job in workflow["jobs"].values() for s in job["steps"] if "uses" in s]
    assert uses
    for action in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action), action
    lines = [line for line in path.read_text().splitlines() if re.match(r"\s+(- )?uses: ", line)]
    assert len(lines) == len(uses)
    for line in lines:
        assert re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", line), line


def _inputs(path: Path, action: str) -> list[dict[str, Any]]:
    jobs = load(path)["jobs"].values()
    steps = [step for job in jobs for step in job["steps"]]
    return [s.get("with") or {} for s in steps if s.get("uses", "").startswith(f"{action}@")]


@pytest.mark.parametrize("path", [RELEASE, JOB_CHECK, PAGES], ids=lambda path: path.stem)
def test_no_checkout_keeps_the_git_credentials(path: Path) -> None:
    checkouts = _inputs(path, "actions/checkout")
    assert checkouts
    for inputs in checkouts:
        assert inputs.get("persist-credentials") == "false"


@pytest.mark.parametrize("path", [RELEASE, JOB_CHECK], ids=lambda path: path.stem)
def test_a_privileged_workflow_uses_no_shared_cache(path: Path) -> None:
    setups = _inputs(path, "astral-sh/setup-uv")
    assert setups
    for inputs in setups:
        assert inputs.get("enable-cache") == "false"


def test_the_examples_job_installs_wheels_only_and_a_real_mitiq() -> None:
    (install,) = [
        shlex.split(step["run"])
        for step in _steps(load(CI), "examples")
        if step.get("run", "").startswith("uv pip install ")
    ]
    assert install[install.index("--only-binary") + 1] == ":all:"
    # Mitiq 0.0.0 on PyPI is a placeholder without code.
    assert [word for word in install if word.startswith("mitiq")] == ["mitiq>=1.2"]


def _secret_steps(workflow: dict[str, Any], job: str) -> list[str]:
    return [
        step.get("name") or step.get("uses") or step.get("id")
        for step in _steps(workflow, job)
        if "IBM_QUANTUM_TOKEN" in (step.get("env") or {})
    ]


def test_the_ibm_secrets_reach_only_the_steps_that_use_the_account_or_the_archive() -> None:
    for workflow in (campaign_yml, study_yml, job_check_yml):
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
    with_a_secret = [
        step.get("name")
        for step in _steps(job_check_yml, "check")
        if "secrets." in json.dumps(step)
    ]
    assert with_a_secret == [JOB_CHECK_STEP]


def test_the_job_check_runs_only_on_the_default_branch() -> None:
    assert list(job_check_yml["jobs"]) == ["check"]
    assert job_check_yml["jobs"]["check"]["if"] == (
        "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    ("ending", "status"), [("exit 3", 3), ("kill -TERM $PPID", -signal.SIGTERM)]
)
def test_the_job_check_deletes_the_raw_output_and_keeps_it_out_of_the_log(
    tmp_path: Path, ending: str, status: int
) -> None:
    raw = tmp_path / "job-check-output.txt"
    seen = tmp_path / "seen.txt"
    program = tmp_path / "bin" / "python"
    program.parent.mkdir()
    program.write_text(f'#!/bin/sh\necho "account text"\ncp "{raw}" "{seen}"\n{ending}\n')
    program.chmod(0o755)
    done = subprocess.run(
        # GitHub runs a step with "bash -e".
        ["bash", "-e", "-c", _step(job_check_yml, "check", JOB_CHECK_STEP)["run"]],
        env={
            "PATH": f"{program.parent}{os.pathsep}{os.environ['PATH']}",
            "IBM_QUANTUM_TOKEN": "token",
            "RUNNER_TEMP": str(tmp_path),
            "RESULT": str(tmp_path / "job-check-result.txt"),
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == status
    assert seen.read_text() == "account text\n"
    assert not raw.exists()
    assert "account text" not in done.stdout + done.stderr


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
        # The step runs python3. The one of this environment is new enough for every case.
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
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


FOLLOWUP_SHA = "0123456789abcdef0123456789abcdef01234567"
WEEK_8 = date(2027, 1, 4)
WEEK_9 = date(2027, 1, 11)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_gate_selects_the_frozen_tag_or_a_reviewed_commit_and_nothing_else(
    tmp_path: Path,
) -> None:
    assert _gate(tmp_path, "realism-study-v1")[:2] == (
        0,
        {"run": "true", "ref": "realism-study-v1", "sha": FROZEN_SHA},
    )
    for moving in ("main", "realism-study-v2", FOLLOWUP_SHA[:12], FOLLOWUP_SHA.upper()):
        status, values, stdout = _gate(tmp_path, moving)
        assert status == 1 and values == {}
        assert "IBM_CAMPAIGN_REF must be realism-study-v1" in stdout
    assert _gate(tmp_path, "realism-study-v1", token="")[:2] == (0, {"run": "false"})
    env = campaign_yml["env"]
    for day in (date(2026, 12, 14), WEEK_8 + timedelta(days=6), WEEK_9, date(2027, 2, 8)):
        assert gate.revision("realism-study-v1", day, env) == (FROZEN_SHA, None)
        assert gate.revision(FROZEN_SHA, day, env) == (FROZEN_SHA, None)
    for day in (date(2026, 12, 14), WEEK_8 + timedelta(days=6)):
        sha, stop = gate.revision(FOLLOWUP_SHA, day, env)
        assert sha is None and "Weeks 1 to 8 run only the registered revision" in stop
    for day in (WEEK_9, date(2027, 2, 1), date(2027, 2, 8)):
        assert gate.revision(FOLLOWUP_SHA, day, env) == (FOLLOWUP_SHA, None)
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
    assert run["id"] == "submit"
    assert run["if"] == "steps.preflight.outputs.mode == 'submit'"
    assert _step(campaign_yml, "campaign", "preflight")["env"] == {
        "RESTORE_STATE": "${{ steps.restore.outputs.state }}"
    }
    check_run = _step(campaign_yml, "campaign", "preflight")["run"]
    assert "cat > \"$RUNNER_TEMP/campaign_check.py\" <<'PY'" in check_run
    assert check_run.rstrip().endswith('python -I "$RUNNER_TEMP/campaign_check.py"')
    # The submission step never calls the command line of the campaign with every chain at once.
    assert "scripts/ibm_campaign.py" not in run["run"]
    assert "python -I - > \"$log\" 2>&1 <<'PY'" in run["run"]
    blocked = _step(campaign_yml, "campaign", "Stop when submission is blocked")
    assert blocked["if"] == (
        "always() && (steps.preflight.outputs.blocked != '' || steps.submit.outputs.blocked != '')"
    )
    assert blocked["env"] == {"STOPPED": "${{ steps.submit.outputs.blocked }}"}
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
        "updated_at": _when(day, 10),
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


def test_a_run_whose_jobs_prove_nothing_may_have_submitted() -> None:
    campaign_job = {"name": "campaign", "conclusion": "failure"}
    for jobs in (
        [],
        None,
        [{"name": "gate", "conclusion": "success"}],
        [{**campaign_job, "steps": []}],
        [campaign_job],
        [{**campaign_job, "steps": [{"name": "Set up job", "conclusion": "success"}]}],
    ):
        assert restore.may_have_submitted(jobs) is True, jobs
    assert restore.may_have_submitted(_jobs(None)) is False
    assert restore.may_have_submitted(_jobs("skipped")) is False
    runs = [_run_record(702, 12), _run_record(701, 10)]
    api = FakeGitHub(runs, [_artifact(11, 701, 10)], {(702, 1): [{**campaign_job, "steps": []}]})
    with pytest.raises(restore.Blocked, match="run 702 .attempt 1. may have submitted jobs"):
        restore.choose(api, _ctx())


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


@pytest.mark.parametrize("status", ["queued", "pending", "waiting", "requested"])
def test_a_queued_rerun_never_hides_the_archive_of_its_earlier_attempt(status: str) -> None:
    # Run 800 saved artifact 100 on 10 December. Attempt 1 of run 801 saved artifact 101 on 11
    # December. Attempt 2 of run 801 waits to start since 12 December.
    queued = _run_record(801, 12, run_attempt=2, status=status, conclusion=None)
    runs = [queued, _run_record(800, 10)]
    attempts = {(801, 1): _run_record(801, 11)}
    artifacts = [_artifact(100, 800, 10), _artifact(101, 801, 11)]
    assert _chosen(FakeGitHub(runs, artifacts, attempts=attempts)) == (801, 1, 101)
    # With no start time, or with the earlier attempt's start echoed, no upper bound hides it.
    for start in (None, _when(11)):
        unstarted = [{**queued, "run_started_at": start}, _run_record(800, 10)]
        assert _chosen(FakeGitHub(unstarted, artifacts, attempts=attempts)) == (801, 1, 101)
    # The earlier attempt saved no archive, so the older archive of run 800 is never taken.
    lost = FakeGitHub(runs, [_artifact(100, 800, 10)], attempts=attempts)
    with pytest.raises(restore.Blocked, match="run 801 .attempt 1. may have submitted jobs"):
        restore.choose(lost, _ctx())
    skipped = FakeGitHub(runs, [_artifact(100, 800, 10)], {(801, 1): _jobs("skipped")}, attempts)
    assert _chosen(skipped) == (800, 1, 100)
    # An earlier attempt that has not finished stops the restore.
    running = {(801, 1): _run_record(801, 11, status="in_progress")}
    with pytest.raises(restore.Blocked, match="run 801 .attempt 1. has not finished"):
        restore.choose(FakeGitHub(runs, artifacts, attempts=running), _ctx())
    # A first attempt that waits to start has no earlier attempt, so it is skipped.
    first = [_run_record(801, 12, status=status, conclusion=None), _run_record(800, 10)]
    assert _chosen(FakeGitHub(first, artifacts)) == (800, 1, 100)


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
        broken = [
            (_sealed({"campaign/a": b"x"}, token="other"), "could not decrypt"),
            (_sealed({"other/a": b"x"}), "outside the campaign folder"),
            (_sealed({"campaign/../a": b"x"}), "damaged|outside"),
            (b"not a zip file", "is damaged"),
        ]
        cases = [
            (good, "sha256:" + "0" * 64, "does not match its digest"),
            # An artifact with no digest is never restored: its bytes cannot be verified.
            (good, None, "has no SHA-256 digest"),
            (good, "", "has no SHA-256 digest"),
            (good, "md5:" + "0" * 32, "has no SHA-256 digest"),
            *((data, _digest(data), message) for data, message in broken),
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

PLAN = preflight.schedule(campaign_yml["env"])
DECEMBER_14 = date(2026, 12, 14)


def _usage(week: Path, kind: str, **record: Any) -> None:
    week.mkdir(parents=True, exist_ok=True)
    (week / f"{kind}.usage.json").write_text(json.dumps({"usage_s": 14.0, **record}))


# The plan line of a job file: the frozen runner saves the planned circuits before it submits.
PLAN_LINE = {"planned": [{"name": "readout", "qubits": [0, 1, 2, 3], "ops": []}]}


def _job_file(week: Path, name: str, *lines: Any) -> None:
    """A job file of JSON lines. The default is a plan and a confirmed job id."""
    week.mkdir(parents=True, exist_ok=True)
    found = lines or (PLAN_LINE, {"job_id": "job-1"})
    text = "".join(line if isinstance(line, str) else json.dumps(line) + "\n" for line in found)
    (week / name).write_text(text)


def _check(
    root: Path,
    today: date,
    devices: str = "ibm_kingston ibm_fez",
    circuits: str = "deep",
    *,
    sha: str = FROZEN_SHA,
    origin: str = "restored",
) -> tuple[str, list[str], str | None]:
    return preflight.check(root, devices.split(), circuits, today, PLAN, sha, origin)


def test_the_calendar_of_the_check_is_the_calendar_of_the_study() -> None:
    assert PLAN == {
        "frozen_sha": FROZEN_SHA,
        "followup_start": WEEK_9,
        "last_week": date(2027, 2, 1),
        "registered_devices": ("ibm_kingston", "ibm_fez", "ibm_marrakesh"),
        "followup_devices": ("ibm_kingston", "ibm_fez"),
    }
    assert campaign_yml["env"]["FIRST_WEEK"] == "2026-11-16"
    assert campaign_yml["jobs"]["campaign"]["timeout-minutes"] == "345"


def test_a_submission_with_no_known_outcome_turns_the_run_into_collection(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / "2026-12-07"
    _usage(week, "best-deep")
    _job_file(week, "median-deep.job.json")
    assert _check(tmp_path, date(2026, 12, 10)) == ("collect", ["ibm_fez"], "unresolved")


def test_a_chain_with_counts_a_job_or_a_recorded_outcome_blocks_nothing(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / "2026-12-07"
    _usage(week, "best-deep")
    _counts(week, "best-deep", datetime(2026, 12, 8, 9, tzinfo=UTC))
    _usage(week, "median-deep")
    _job_file(week, "median-deep.abc.job.json", PLAN_LINE, {"job_id": "abc"})
    _usage(week, "best", disposition="no job in the IBM account")
    _usage(week, "median", disposition="not submitted", detail="IBM refused the job")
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
    # A damaged file is no usable record, so the folder alone proves no restored state.
    assert _check(tmp_path, date(2026, 12, 10))[2] == "restore_unverified"
    assert preflight.exposure(tmp_path) == "unresolved"
    _usage(week, "median-deep", disposition="not submitted")
    assert _check(tmp_path, date(2026, 12, 10))[2] == "unresolved"


CIRCUIT = {"name": "readout_1", "qubits": [0, 1, 2, 3], "shots": 1250, "counts": {"0000": 1250}}
# A circuit on one qubit, for the cases of one damaged field.
ONE = {"name": "r", "qubits": [0]}


def _circuits(*circuits: Any) -> str:
    """The text of a counts file with a valid start and ``circuits``."""
    return json.dumps({"run_at": "2026-12-15T09:00:00Z", "circuits": list(circuits)})


DAMAGED_COUNTS = {
    "cut short": "{",
    "empty object": "{}",
    "not an object": "[]",
    "no circuits": _circuits(),
    "circuits not a list": json.dumps({"run_at": "2026-12-15T09:00:00Z", "circuits": {}}),
    "no start": json.dumps({"circuits": [CIRCUIT]}),
    "empty start": json.dumps({"run_at": " ", "circuits": [CIRCUIT]}),
    # The cases of the review of 13 December: a start that is no time, and a circuit of null.
    "invalid start, null circuit": json.dumps({"run_at": "invalid", "circuits": [None]}),
    "invalid start": json.dumps({"run_at": "invalid", "circuits": [CIRCUIT]}),
    "null circuit": _circuits(None),
    "start with no time zone": json.dumps({"run_at": "2026-12-15T09:00:00", "circuits": [CIRCUIT]}),
    "date only": json.dumps({"run_at": "2026-12-15", "circuits": [CIRCUIT]}),
    "start not text": json.dumps({"run_at": 1765789200, "circuits": [CIRCUIT]}),
    "no name": _circuits(CIRCUIT | {"name": ""}),
    "no shots": _circuits(ONE | {"counts": {"0": 5}}),
    "shots true": _circuits(ONE | {"shots": True, "counts": {"0": 1}}),
    "zero shots": _circuits(ONE | {"shots": 0, "counts": {"0": 0}}),
    "no counts": _circuits(ONE | {"shots": 5, "counts": {}}),
    "negative count": _circuits(ONE | {"shots": 1, "counts": {"0": 2, "1": -1}}),
    "count true": _circuits(ONE | {"shots": 1, "counts": {"0": True}}),
    "empty bit string": _circuits(ONE | {"shots": 1, "counts": {"": 1}}),
    "counts that do not sum to the shots": _circuits(ONE | {"shots": 9, "counts": {"0": 5}}),
    "one whole circuit and one damaged circuit": _circuits(CIRCUIT, {"name": "r"}),
    # The cases of the review of 13 December, round 4: a key that is no bit string, and keys of
    # two widths. The counts reader requires bit strings with one bit for each measured qubit.
    "key that is no bit string": _circuits(CIRCUIT | {"counts": {"not-bits": 1250}}),
    "keys of two widths": _circuits(CIRCUIT | {"counts": {"0": 400, "11": 850}}),
    "key of 0, 1 and 2": _circuits(CIRCUIT | {"counts": {"0102": 1250}}),
    "keys wider than the qubits": _circuits(CIRCUIT | {"counts": {"00000": 1250}}),
    "keys wider than the measured qubits": _circuits(CIRCUIT | {"measured": [0, 2]}),
    "no qubits": _circuits({k: v for k, v in CIRCUIT.items() if k != "qubits"}),
    "empty qubits": _circuits(CIRCUIT | {"qubits": []}),
    "qubits not a list": _circuits(CIRCUIT | {"qubits": 4}),
    "qubit true": _circuits(CIRCUIT | {"qubits": [True, 1, 2, 3]}),
    "measured qubit outside the circuit": _circuits(
        CIRCUIT | {"measured": [0, 4], "counts": {"00": 1250}}
    ),
    "empty measured": _circuits(CIRCUIT | {"measured": [], "counts": {"": 1250}}),
}


@pytest.mark.parametrize("text", DAMAGED_COUNTS.values(), ids=list(DAMAGED_COUNTS))
def test_a_damaged_counts_file_is_no_known_outcome_and_blocks_every_chain(
    tmp_path: Path, text: str
) -> None:
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    # A 14 s reservation with a null disposition, beside a counts file that holds only "{".
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    _usage(week, "best-deep", disposition=None)
    (week / "best-deep.counts.json").write_text(text)
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    assert preflight.unresolved(week, "best-deep") is script._unresolved(week, "best-deep") is True
    # With no usage file, the damaged counts file still blocks a chain of another device.
    (week / "best-deep.usage.json").unlink()
    _usage(tmp_path / "ibm_kingston" / "2026-12-07", "median-deep", disposition="not submitted")
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    assert preflight.exposure(tmp_path) == "unresolved"
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == [
        ("ibm_fez", DECEMBER_14.isoformat(), "best-deep")
    ]
    _counts(week, "best-deep", datetime(2026, 12, 15, 9, tzinfo=UTC))
    assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == []


def test_compressed_counts_alone_are_no_known_outcome_in_either_check(tmp_path: Path) -> None:
    # The frozen code reads only best-deep.counts.json. With the compressed file alone it would
    # submit the chain again, so both checks block every new job.
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    _usage(week, "best-deep")
    _counts(week, "best-deep", datetime(2026, 12, 15, 9, tzinfo=UTC), gz=True)
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    for unresolved in (preflight.unresolved, script._unresolved):
        assert unresolved(week, "best-deep") is True
    (week / "best-deep.usage.json").unlink()
    # A compressed counts file is no usable record of a restored folder, so the run would be
    # blocked for that reason. A resolved chain beside it is a usable record.
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "restore_unverified")
    _usage(week, "median-deep", disposition="not submitted")
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == [
        ("ibm_fez", DECEMBER_14.isoformat(), "best-deep")
    ]
    # A whole .counts.json beside the compressed file is a known outcome in both checks.
    _usage(week, "best-deep")
    _counts(week, "best-deep", datetime(2026, 12, 15, 9, tzinfo=UTC))
    assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)
    for unresolved in (preflight.unresolved, script._unresolved):
        assert unresolved(week, "best-deep") is False
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == []


# A lone usage file of a 14 s job under ibm_fez/2026-12-14 blocks the run of 14 December. No file
# beside it is a known outcome unless it holds a job id that IBM confirmed under a name that
# agrees with it.
NOT_A_KNOWN_JOB = {
    "truncated": ("best-deep.job.json", ["{"]),
    "plan only": ("best-deep.job.json", [PLAN_LINE]),
    "unconfirmed": ("best-deep.job.json", [PLAN_LINE, {"unconfirmed": "timeout"}]),
    "confirmed, then unconfirmed": (
        "best-deep.job.json",
        [PLAN_LINE, {"job_id": "job-1"}, {"unconfirmed": "timeout"}],
    ),
    "null id": ("best-deep.job.json", [PLAN_LINE, {"job_id": None}]),
    "empty id": ("best-deep.job.json", [PLAN_LINE, {"job_id": " "}]),
    "padded id": ("best-deep.job.json", [PLAN_LINE, {"job_id": " job-1"}]),
    "not an object": ("best-deep.job.json", [["job_id", "job-1"]]),
    "blank line": ("best-deep.job.json", [PLAN_LINE, {"job_id": "job-1"}, "\n"]),
    "two different ids": (
        "best-deep.job.json",
        [PLAN_LINE, {"job_id": "a"}, {"job_id": "b"}],
    ),
    "the same id twice": (
        "best-deep.job.json",
        [PLAN_LINE, {"job_id": "a"}, {"job_id": "a"}],
    ),
    "an id in the plan and after it": (
        "best-deep.job.json",
        [PLAN_LINE | {"job_id": "a"}, {"job_id": "a"}],
    ),
    # The cases of the review of 13 December. The JSON reader keeps only the last of two equal
    # keys, so a line with two job ids looked like a line with one.
    "two ids in one line": ("best-deep.job.json", [PLAN_LINE, '{"job_id":"a","job_id":"b"}\n']),
    "the same id two times in one line": (
        "best-deep.job.json",
        [PLAN_LINE, '{"job_id":"a","job_id":"a"}\n'],
    ),
    "two plans in one line": (
        "best-deep.job.json",
        ['{"planned":[{"name":"r"}],"planned":[{"name":"r"}]}\n', {"job_id": "a"}],
    ),
    "no plan": ("best-deep.job.json", [{"job_id": "a"}]),
    "empty plan": ("best-deep.job.json", [{"planned": []}, {"job_id": "a"}]),
    "plan not a list": ("best-deep.job.json", [{"planned": {"name": "r"}}, {"job_id": "a"}]),
    "null plan": ("best-deep.job.json", [{"planned": None}, {"job_id": "a"}]),
    # The case of the review of 13 December, round 4: a plan of one null item.
    "null plan item": ("best-deep.job.json", [{"planned": [None]}, {"job_id": "x"}]),
    "a whole plan item and a null item": (
        "best-deep.job.json",
        [{"planned": [*PLAN_LINE["planned"], None]}, {"job_id": "x"}],
    ),
    "plan item that is text": ("best-deep.job.json", [{"planned": ["readout"]}, {"job_id": "x"}]),
    "plan item with no qubits": (
        "best-deep.job.json",
        [{"planned": [{"name": "readout"}]}, {"job_id": "x"}],
    ),
    "plan item with no name": (
        "best-deep.job.json",
        [{"planned": [{"name": "", "qubits": [0]}]}, {"job_id": "x"}],
    ),
    "plan item with empty qubits": (
        "best-deep.job.json",
        [{"planned": [{"name": "readout", "qubits": []}]}, {"job_id": "x"}],
    ),
    "suffix under another name": ("best-deep.other.job.json", [PLAN_LINE, {"job_id": "job-1"}]),
    "junk under the chain name": ("best-deep.x.job.json", ["plan\n"]),
    "unknown chain": ("best-deeper.job.json", [PLAN_LINE, {"job_id": "job-1"}]),
}


@pytest.mark.parametrize("case", NOT_A_KNOWN_JOB, ids=list(NOT_A_KNOWN_JOB))
def test_only_a_confirmed_job_file_is_a_known_outcome(tmp_path: Path, case: str) -> None:
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    _usage(week, "best-deep")
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    name, lines = NOT_A_KNOWN_JOB[case]
    _job_file(week, name, *lines)
    assert _check(tmp_path, DECEMBER_14) == ("collect", ["ibm_fez"], "unresolved")
    for known in ("best-deep.job.json", "best-deep.job-1.job.json"):
        clean = tmp_path / known
        _job_file(clean / "ibm_fez" / DECEMBER_14.isoformat(), known)
        _usage(clean / "ibm_fez" / DECEMBER_14.isoformat(), "best-deep")
        assert _check(clean, DECEMBER_14) == ("submit", [], None)


def test_the_check_and_the_campaign_script_agree_on_known_outcomes(tmp_path: Path) -> None:
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    assert preflight.TERMINAL == receipt.TERMINAL == script.TERMINAL
    assert set(preflight.KINDS) == {*script.CHAINS, *script.SUITE_CHAINS, *script.TRIAL_CHAINS}
    for i, (name, lines) in enumerate(NOT_A_KNOWN_JOB.values()):
        _job_file(tmp_path / str(i), name, *lines)
        path = tmp_path / str(i) / name
        assert preflight.known_job(path) is False and script._known_job(path) is False, name
    for name in ("best-deep.job.json", "best-deep.job-1.job.json", "median.job.json"):
        _job_file(tmp_path / "known", name)
        path = tmp_path / "known" / name
        assert preflight.known_job(path) is True and script._known_job(path) is True, name


@pytest.mark.parametrize(
    "disposition", [None, "", "none", "refused", "IBM refused the job", True, 0, {"status": "x"}]
)
def test_only_a_terminal_disposition_resolves_a_usage_file(
    tmp_path: Path, disposition: Any
) -> None:
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    _usage(week, "best-deep", disposition=disposition)
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "unresolved")
    for terminal in ("no job in the IBM account", "not submitted"):
        _usage(week, "best-deep", disposition=terminal)
        assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)


def test_unknown_exposure_on_one_chain_blocks_new_jobs_on_every_chain(tmp_path: Path) -> None:
    # The week of 14 December is clean on both devices. One damaged job file of an earlier
    # week, with no usage file, blocks the whole run.
    for device in ("ibm_kingston", "ibm_fez"):
        _usage(
            tmp_path / device / DECEMBER_14.isoformat(), "best-deep", disposition="not submitted"
        )
    assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)
    _job_file(tmp_path / "ibm_marrakesh" / "2026-12-07", "median-deep.job.json", "{")
    assert _check(tmp_path, DECEMBER_14) == ("collect", ["ibm_marrakesh"], "unresolved")
    assert _check(tmp_path, DECEMBER_14, devices="ibm_kingston") == (
        "collect",
        ["ibm_marrakesh"],
        "unresolved",
    )


def test_a_campaign_folder_without_a_proven_origin_blocks_submission(tmp_path: Path) -> None:
    missing = tmp_path / "campaign"
    assert _check(missing, DECEMBER_14, origin="start_empty") == ("submit", [], None)
    for origin in ("restored", "", "unknown"):
        assert _check(missing, DECEMBER_14, origin=origin) == (
            "collect",
            [],
            "restore_unverified",
        )
    missing.mkdir()
    (missing / "._junk").write_text("")
    assert _check(missing, DECEMBER_14) == ("collect", [], "restore_unverified")
    # Logs, or device and week folders with no file, are no campaign state.
    (missing / "logs").mkdir()
    (missing / "logs" / "2026-12-07T0741Z.log").write_text("log")
    (missing / "logs" / "2026-12-07T0741Z.packages.txt").write_text("numpy==2")
    (missing / "ibm_fez" / "2026-12-07").mkdir(parents=True)
    assert _check(missing, DECEMBER_14) == ("collect", [], "restore_unverified")
    assert _check(missing, DECEMBER_14, origin="start_empty") == ("submit", [], None)
    _usage(missing / "ibm_fez" / "2026-12-07", "best-deep", disposition="not submitted")
    assert _check(missing, DECEMBER_14) == ("submit", [], None)
    assert _check(missing, DECEMBER_14, origin="")[2] == "restore_unverified"


CALIBRATION = {"noisevault": "1.0", "device": {"name": "ibm_fez"}}
# The usage records of the review of 13 December, round 4, in the order of its table: the value
# of the disposition that the JSON reader keeps is the last one.
DUPLICATE_DISPOSITION = (
    '{"usage_s":14,"disposition":null}',
    '{"usage_s":14,"disposition":null,"disposition":"not submitted"}',
    '{"usage_s":14,"disposition":"not submitted","disposition":null}',
)
CHAINS = {"best": {"qubits": [0, 1], "error": 0.1}, "median": {"qubits": [2, 3], "error": 0.2}}


def _week_plan(week: Path) -> None:
    """The calibration and the chains that the first run of a week saves."""
    week.mkdir(parents=True, exist_ok=True)
    (week / "calibration.json").write_text(json.dumps(CALIBRATION))
    (week / "chains.json").write_text(json.dumps(CHAINS))


def test_two_week_folders_of_one_iso_week_block_every_submission(tmp_path: Path) -> None:
    # The case of the review of 13 December: the plan of the week in 2026-12-14, and the
    # accepted median job in 2026-12-15. The frozen runner reads only 2026-12-14, so it would
    # submit the median chain a second time.
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    device = tmp_path / "ibm_fez"
    _week_plan(device / "2026-12-14")
    _job_file(device / "2026-12-15", "median.job.json", PLAN_LINE, {"job_id": "fake-job-2"})
    _usage(device / "2026-12-15", "median")
    today = date(2026, 12, 16)
    assert _check(tmp_path, today, "ibm_fez", "compare") == ("collect", ["ibm_fez"], "unresolved")
    assert preflight.exposure(tmp_path) == "unresolved"
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == [
        ("ibm_fez", "2026-12-14", script.DUPLICATE_WEEK),
        ("ibm_fez", "2026-12-15", script.DUPLICATE_WEEK),
    ]
    # The submission step submits nothing and only collects.
    calls: list[tuple[Any, ...]] = []
    statuses, blocked = submit.submit_week(
        _fake_campaign(set(), calls),
        SimpleNamespace(remaining_s=lambda: 600.0),
        tmp_path,
        ["ibm_fez"],
        ("median",),
        100,
        today,
        preflight.exposure,
    )
    assert blocked == "unresolved"
    assert calls == [(("ibm_fez",), (), True, 100)]
    # An empty second folder of the week blocks too: the frozen runner would choose it first.
    for name in ("median.job.json", "median.usage.json"):
        (device / "2026-12-15" / name).rename(device / "2026-12-14" / name)
    assert _check(tmp_path, today, "ibm_fez", "compare")[2] == "unresolved"
    # One folder for the week submits again.
    (device / "2026-12-15").rmdir()
    assert _check(tmp_path, today, "ibm_fez", "compare") == ("submit", [], None)
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == []
    # Folders of different ISO weeks, or of one week on different devices, are not duplicates.
    _week_plan(device / "2026-12-13")
    _week_plan(tmp_path / "ibm_kingston" / "2026-12-15")
    assert _check(tmp_path, today, "ibm_fez", "compare") == ("submit", [], None)
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == []


USABLE_RECORDS: dict[str, tuple[str, Any]] = {
    "counts": ("best-deep.counts.json", None),
    "confirmed job": ("best-deep.job.json", None),
    "usage estimate": ("best-deep.usage.json", {"usage_s": 14.0}),
    "whole-number usage estimate": ("best-deep.usage.json", {"usage_s": 14}),
    "usage disposition": ("best-deep.usage.json", {"disposition": "not submitted"}),
    "chains": ("chains.json", CHAINS),
    "chains as the campaign saves them": ("chains.json", {"calibration": "abc", **CHAINS}),
    "one chain": ("chains.json", {"median": CHAINS["median"]}),
    "calibration": ("calibration.json", CALIBRATION),
    # A usage file with a disposition two times keeps its estimate, so it is a record. It is a
    # submission with no known outcome all the same.
    "usage with a disposition two times": ("best-deep.usage.json", DUPLICATE_DISPOSITION[1]),
}
NO_RECORD: dict[str, tuple[str, Any]] = {
    "empty profile": ("best-deep.profile.json", {}),
    "whole profile": ("best-deep.profile.json", CALIBRATION),
    "damaged counts": ("best-deep.counts.json", {"run_at": "invalid", "circuits": [None]}),
    "unconfirmed job": ("best-deep.job.json", [PLAN_LINE, {"unconfirmed": "timeout"}]),
    "job with no plan": ("best-deep.job.json", [{"job_id": "a"}]),
    "empty usage": ("best-deep.usage.json", {}),
    "usage as text": ("best-deep.usage.json", {"usage_s": "14"}),
    "usage true": ("best-deep.usage.json", {"usage_s": True}),
    "usage not an object": ("best-deep.usage.json", [14.0]),
    "empty chains": ("chains.json", {}),
    "chains of other names": ("chains.json", {"third": {}}),
    # The cases of the review of 13 December, round 4.
    "null chain": ("chains.json", {"best": None}),
    "null calibration": ("calibration.json", {"noisevault": None, "device": None}),
    "a null chain beside a whole chain": ("chains.json", {**CHAINS, "best": None}),
    "chain with no qubits": ("chains.json", {"best": {"error": 0.1}}),
    "chain with empty qubits": ("chains.json", {"best": {"qubits": [], "error": 0.1}}),
    "chain with no error": ("chains.json", {"best": {"qubits": [0, 1]}}),
    "chain error true": ("chains.json", {"best": {"qubits": [0, 1], "error": True}}),
    "calibration with an empty format": ("calibration.json", CALIBRATION | {"noisevault": ""}),
    "calibration with a device of no name": ("calibration.json", CALIBRATION | {"device": {}}),
    "calibration with a device name of null": (
        "calibration.json",
        CALIBRATION | {"device": {"name": None}},
    ),
    "calibration with a device as text": ("calibration.json", CALIBRATION | {"device": "ibm_fez"}),
    "usage with a disposition two times and no estimate": (
        "best-deep.usage.json",
        '{"disposition":null,"disposition":"not submitted"}',
    ),
    "calibration with no device": ("calibration.json", {"noisevault": "1"}),
    "calibration with no format": ("calibration.json", {"device": {"name": "ibm_fez"}}),
    "damaged calibration": ("calibration.json", "{"),
    "other file": ("notes.txt", "notes"),
    "AppleDouble file": ("._chains.json", CHAINS),
}


def _record(week: Path, name: str, data: Any) -> None:
    week.mkdir(parents=True, exist_ok=True)
    if name.endswith(".counts.json") and data is None:
        _counts(week, name.removesuffix(".counts.json"), datetime(2026, 12, 15, 9, tzinfo=UTC))
    elif name.endswith(".job.json"):
        _job_file(week, name, *(data or ()))
    elif isinstance(data, str):
        (week / name).write_text(data)
    else:
        (week / name).write_text(json.dumps(data))


@pytest.mark.parametrize("case", USABLE_RECORDS, ids=list(USABLE_RECORDS))
def test_a_usable_campaign_record_proves_a_restored_folder(tmp_path: Path, case: str) -> None:
    _record(tmp_path / "ibm_fez" / "2026-12-07", *USABLE_RECORDS[case])
    assert preflight.has_state(tmp_path) is True
    assert _check(tmp_path, DECEMBER_14)[2] != "restore_unverified"


@pytest.mark.parametrize("case", NO_RECORD, ids=list(NO_RECORD))
def test_a_folder_with_no_usable_campaign_record_is_no_restored_state(
    tmp_path: Path, case: str
) -> None:
    name, data = NO_RECORD[case]
    _record(tmp_path / "ibm_fez" / "2026-12-14", name, data)
    assert preflight.has_state(tmp_path) is False
    waiting = ["ibm_fez"] if name.endswith(".job.json") else []
    assert _check(tmp_path, DECEMBER_14) == ("collect", waiting, "restore_unverified")


def test_logs_or_records_in_a_subfolder_of_a_week_are_no_restored_state(tmp_path: Path) -> None:
    # The case of the review of 13 December: only ibm_fez/2026-12-14/logs/ in the folder.
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    (week / "logs").mkdir(parents=True)
    (week / "logs" / "2026-12-14T0741Z.log").write_text("log")
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "restore_unverified")
    _week_plan(week / "logs")
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "restore_unverified")
    _week_plan(week)
    assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)


REVIEW_INPUTS = {
    "counts with no time and a null circuit": (
        "best-deep.counts.json",
        '{"run_at":"invalid","circuits":[null]}',
    ),
    "two job ids in one line": (
        "best-deep.job.json",
        json.dumps(PLAN_LINE) + '\n{"job_id":"a","job_id":"b"}\n',
    ),
    "a job id with no plan": ("best-deep.job.json", '{"job_id":"a"}\n'),
    # The cases of the review of 13 December, round 4.
    "a null plan item": ("best-deep.job.json", '{"planned":[null]}\n{"job_id":"x"}\n'),
    "a key that is no bit string": (
        "best-deep.counts.json",
        _circuits(CIRCUIT | {"counts": {"not-bits": 1250}}),
    ),
    "keys of two widths": (
        "best-deep.counts.json",
        _circuits(CIRCUIT | {"counts": {"0": 400, "11": 850}}),
    ),
}


@pytest.mark.parametrize("case", REVIEW_INPUTS, ids=list(REVIEW_INPUTS))
def test_each_input_of_the_review_blocks_submission_in_both_checks(
    tmp_path: Path, case: str
) -> None:
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    # The reservation of the review: 14 s with a null disposition, beside the plan of the week.
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    _week_plan(week)
    _usage(week, "best-deep", disposition=None)
    name, text = REVIEW_INPUTS[case]
    (week / name).write_text(text)
    assert _check(tmp_path, DECEMBER_14)[2] == "unresolved"
    assert preflight.unresolved(week, "best-deep") is script._unresolved(week, "best-deep") is True
    assert script.Campaign(root=tmp_path, account=None, budget=None)._unknown() == [
        ("ibm_fez", DECEMBER_14.isoformat(), "best-deep")
    ]


# Each usage record leaves the 14 s reservation of best-deep with no known outcome: the record
# has no single terminal disposition. A key two times in one object is no single value.
UNKNOWN_USAGE = {
    "null": DUPLICATE_DISPOSITION[0],
    "null, then not submitted": DUPLICATE_DISPOSITION[1],
    "not submitted, then null": DUPLICATE_DISPOSITION[2],
    "not submitted two times": '{"usage_s":14,"disposition":"not submitted",'
    '"disposition":"not submitted"}',
    "terminal values of both kinds": '{"usage_s":14,"disposition":"not submitted",'
    '"disposition":"no job in the IBM account"}',
    "estimate two times": '{"usage_s":14,"usage_s":0,"disposition":"not submitted"}',
    "a smaller estimate last": '{"usage_s":14,"usage_s":2,"disposition":null}',
    "a key two times in an inner object": '{"usage_s":14,"disposition":"not submitted",'
    '"detail":{"a":1,"a":2}}',
}


def _local(root: Path) -> Any:
    """The campaign script of the checkout on ``root``, with 600 s of QPU time left."""
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    account = script.Account(
        pull=lambda device, at: pytest.fail("pulled"),
        open_backend=lambda device, fractional: pytest.fail("opened"),
        open_job=lambda job_id: pytest.fail("opened a job"),
        remaining_s=lambda: 600.0,
    )
    budget = script.Budget(lambda: 600.0, script.DEFAULT_RESERVE_S)
    return script.Campaign(root=root, account=account, budget=budget)


@pytest.mark.parametrize("case", UNKNOWN_USAGE, ids=list(UNKNOWN_USAGE))
def test_a_usage_record_with_no_single_terminal_disposition_keeps_its_reservation(
    tmp_path: Path, case: str
) -> None:
    from noisevault.errors import NoiseVaultError

    # The table of R4-1: a fresh campaign root with only this usage file, on 14 December.
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    week.mkdir(parents=True)
    usage = week / "best-deep.usage.json"
    usage.write_text(UNKNOWN_USAGE[case] + "\n")
    assert _check(tmp_path, DECEMBER_14, "ibm_fez") == ("collect", [], "unresolved")
    assert preflight.unresolved(week, "best-deep") is True
    assert preflight.exposure(tmp_path) == "unresolved"
    local = _local(tmp_path)
    assert local._unknown() == [("ibm_fez", DECEMBER_14.isoformat(), "best-deep")]
    assert local._reserved_s() == 14.0
    before = usage.read_bytes()
    with pytest.raises(NoiseVaultError, match="no known outcome"):
        local._approve(week, "best-deep", SimpleNamespace(usage_s=14.0))
    assert usage.read_bytes() == before
    # The study receipt gives the chain no verified terminal disposition.
    assert receipt.open_usage(usage) is True
    assert receipt.observe(tmp_path)[("ibm_fez", DECEMBER_14, "best")]["waiting"] is True


@pytest.mark.parametrize("disposition", ["not submitted", "no job in the IBM account"])
def test_a_usage_record_with_one_terminal_disposition_releases_its_reservation(
    tmp_path: Path, disposition: str
) -> None:
    # The control of the table: the same record with one terminal disposition.
    week = tmp_path / "ibm_fez" / DECEMBER_14.isoformat()
    week.mkdir(parents=True)
    usage = week / "best-deep.usage.json"
    usage.write_text(json.dumps({"usage_s": 14, "disposition": disposition}) + "\n")
    assert _check(tmp_path, DECEMBER_14, "ibm_fez") == ("submit", [], None)
    local = _local(tmp_path)
    assert local._unknown() == [] and local._reserved_s() == 0.0
    local._approve(week, "best-deep", SimpleNamespace(usage_s=14.0))
    assert json.loads(usage.read_text()) == {"usage_s": 14.0}
    assert receipt.open_usage(usage) is True
    usage.write_text(json.dumps({"usage_s": 14, "disposition": disposition}) + "\n")
    assert receipt.open_usage(usage) is False
    assert receipt.observe(tmp_path) == {}


@pytest.mark.parametrize(
    "circuit",
    [
        CIRCUIT,
        CIRCUIT | {"measured": None},
        CIRCUIT | {"measured": [0, 2], "counts": {"01": 1000, "10": 250}},
        CIRCUIT | {"qubits": [7], "counts": {"0": 600, "1": 650}},
    ],
    ids=["all qubits", "measured null", "two measured qubits", "one qubit"],
)
def test_counts_of_bit_strings_of_the_measured_width_are_whole_in_both_checks(
    tmp_path: Path, circuit: dict[str, Any]
) -> None:
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    path = tmp_path / "best-deep.counts.json"
    path.write_text(_circuits(circuit))
    assert preflight.valid_counts(path) is script._valid_counts(path) is True


def test_counts_and_job_files_of_the_counts_library_are_whole_in_both_checks(
    tmp_path: Path,
) -> None:
    from fake_ibm import load_script

    import noisevault as nv
    from noisevault.counts import plan, simulate

    script = load_script("ibm_campaign")
    profile = nv.Profile.uniform(
        "ibm_fez",
        technology="superconducting",
        num_qubits=4,
        one_qubit_error=0.002,
        two_qubit_error=0.02,
        readout_error=0.02,
        one_qubit_ns=30,
        two_qubit_ns=60,
        connectivity=[(0, 1), (1, 2), (2, 3)],
    )
    planned = plan(profile)
    simulate(profile, planned, shots=100, seed=1).save(tmp_path / "best.counts.json")
    path = tmp_path / "best.counts.json"
    assert preflight.valid_counts(path) is script._valid_counts(path) is True
    # The plan line as run_on_ibm.py saves it, then the job id.
    plan_line = {"planned": [c.model_dump(mode="json") for c in planned]}
    _job_file(tmp_path, "best.job.json", plan_line, {"job_id": "job-1"})
    job = tmp_path / "best.job.json"
    assert preflight.known_job(job) is script._known_job(job) is True


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("chains.json", {"best": None}),
        ("calibration.json", {"noisevault": None, "device": None}),
    ],
    ids=["null chain", "null calibration"],
)
def test_a_restored_folder_with_only_a_null_plan_of_the_week_is_no_restored_state(
    tmp_path: Path, name: str, data: Any
) -> None:
    # The cases of the review of 13 December, round 4: a Fez folder of 7 December with one file.
    _record(tmp_path / "ibm_fez" / "2026-12-07", name, data)
    assert preflight.has_state(tmp_path) is False
    assert _check(tmp_path, DECEMBER_14) == ("collect", [], "restore_unverified")
    _week_plan(tmp_path / "ibm_fez" / "2026-12-07")
    assert preflight.has_state(tmp_path) is True
    assert _check(tmp_path, DECEMBER_14) == ("submit", [], None)


def test_weeks_1_to_8_submit_only_the_registered_revision_on_the_registered_devices(
    tmp_path: Path,
) -> None:
    _usage(tmp_path / "ibm_fez" / "2026-12-07", "best-deep", disposition="not submitted")
    for day in (DECEMBER_14, WEEK_8 + timedelta(days=6)):
        assert _check(tmp_path, day, "ibm_kingston ibm_fez ibm_marrakesh") == ("submit", [], None)
        assert _check(tmp_path, day, sha=FOLLOWUP_SHA) == (
            "collect",
            [],
            "unregistered_revision",
        )
        for devices in ("ibm_torino", "ibm_fez ibm_torino", ""):
            assert _check(tmp_path, day, devices) == ("collect", [], "unregistered_device")


def test_week_9_with_the_default_devices_or_the_frozen_revision_only_collects(
    tmp_path: Path,
) -> None:
    (tmp_path / "ibm_marrakesh" / "2027-01-04").mkdir(parents=True)
    _job_file(tmp_path / "ibm_marrakesh" / "2027-01-04", "best-deep.job.json")
    three = "ibm_kingston ibm_fez ibm_marrakesh"
    incomplete = ("collect", ["ibm_marrakesh"], "followup_transition_incomplete")
    for day in (WEEK_9, date(2027, 2, 1) + timedelta(days=6)):
        assert _check(tmp_path, day, three) == incomplete
        assert _check(tmp_path, day, three, sha=FOLLOWUP_SHA) == incomplete
        assert _check(tmp_path, day) == incomplete
        assert _check(tmp_path, day, "ibm_fez", sha="not-a-sha") == incomplete
        assert _check(tmp_path, day, "", sha=FOLLOWUP_SHA) == incomplete
        assert _check(tmp_path, day, sha=FOLLOWUP_SHA) == ("submit", ["ibm_marrakesh"], None)
        assert _check(tmp_path, day, "ibm_fez", sha=FOLLOWUP_SHA) == (
            "submit",
            ["ibm_marrakesh"],
            None,
        )


def test_after_week_12_and_on_request_the_run_only_collects(tmp_path: Path) -> None:
    _job_file(tmp_path / "ibm_fez" / "2027-02-01", "best-deep.job.json")
    assert _check(tmp_path, date(2027, 2, 4), sha=FOLLOWUP_SHA) == ("submit", [], None)
    for sha in (FOLLOWUP_SHA, FROZEN_SHA):
        assert _check(tmp_path, date(2027, 2, 8), sha=sha) == ("collect", ["ibm_fez"], None)
    assert _check(tmp_path, date(2026, 12, 7), circuits="collect") == ("collect", ["ibm_fez"], None)
    assert _check(tmp_path / "none", date(2026, 12, 7), origin="start_empty") == (
        "submit",
        [],
        None,
    )


@pytest.mark.parametrize(
    ("origin", "sha", "message"),
    [
        ("restored", FROZEN_SHA, "no known outcome"),
        ("", FROZEN_SHA, "did not prove the origin"),
        ("restored", FOLLOWUP_SHA, "only with the registered revision"),
    ],
)
def test_the_check_writes_only_public_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    origin: str,
    sha: str,
    message: str,
) -> None:
    week = tmp_path / "campaign" / "ibm_fez" / "2026-12-07"
    if message == "no known outcome":
        _usage(week, "best-deep", job="secret-job-id")
    else:
        _usage(week, "best-deep", disposition="not submitted", detail="secret-job-id")
    out = tmp_path / "output"
    for name, value in campaign_yml["env"].items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("DEVICES", "ibm_kingston ibm_fez")
    monkeypatch.setenv("CIRCUITS", "deep")
    monkeypatch.setenv("EXPECTED_SHA", sha)
    monkeypatch.setenv("RESTORE_STATE", origin)
    with _inside(tmp_path):
        assert preflight.main() == 0
    blocked = preflight.check(
        Path(tmp_path / "campaign"),
        ["ibm_kingston", "ibm_fez"],
        "deep",
        datetime.now(UTC).date(),
        PLAN,
        sha,
        origin,
    )[2]
    if blocked is None:
        pytest.skip("on this date the case submits")
    assert out.read_text() == f"mode=collect\ncollect=\nblocked={blocked}\n"
    printed = capsys.readouterr().out
    assert message in printed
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


# The submission step: one device and one chain at a time, with the check before and after each.


@dataclass(frozen=True)
class _Status:
    device: str
    week: str
    chain: str
    state: str
    detail: str = ""


def _fake_campaign(lost: set[str], calls: list[tuple[Any, ...]]) -> SimpleNamespace:
    """A campaign module whose Campaign saves the files of a submission. A chain in ``lost``
    keeps only its usage file, as after a reply that IBM never sent."""

    @dataclass
    class Campaign:
        root: Path
        account: Any
        budget: Any
        shots: int
        wait: bool
        kinds: tuple[str, ...]

        def run(self, devices: list[str], today: date) -> list[_Status]:
            calls.append((tuple(devices), self.kinds, self.wait, self.shots))
            found = []
            for device in devices:
                week = self.root / device / today.isoformat()
                for kind in self.kinds:
                    _usage(week, kind)
                    if kind in lost:
                        found.append(_Status(device, week.name, kind, "error", "secret-job"))
                        continue
                    _job_file(week, f"{kind}.job.json")
                    found.append(_Status(device, week.name, kind, "submitted", "now"))
                for job in sorted(week.glob("*.job.json")) if self.kinds else ():
                    found.append(_Status(device, week.name, job.name, "submitted", "earlier"))
                if self.wait:
                    found += [_Status(device, week.name, "-", "collected")]
            return found

    return SimpleNamespace(
        Campaign=Campaign,
        Budget=lambda remaining, reserve: ("budget", remaining, reserve),
        DEFAULT_RESERVE_S=20.0,
        Status=_Status,
        SUITE_CHAINS=("best-deep", "median-deep"),
        TRIAL_CHAINS=("best-trial", "median-trial"),
        CHAINS=("best", "median"),
    )


def test_the_submission_step_submits_one_chain_at_a_time_and_stops_at_an_unknown_outcome(
    tmp_path: Path,
) -> None:
    account = SimpleNamespace(remaining_s=lambda: 600.0)
    devices = ["ibm_fez", "ibm_kingston"]
    calls: list[tuple[Any, ...]] = []
    module = _fake_campaign(set(), calls)
    kinds = submit.kinds_of(module, "deep")
    assert kinds == ("best-deep", "median-deep")
    clean = tmp_path / "clean"
    statuses, blocked = submit.submit_week(
        module, account, clean, devices, kinds, 1250, DECEMBER_14, preflight.exposure
    )
    assert blocked is None
    assert calls == [
        (("ibm_fez",), ("best-deep",), False, 1250),
        (("ibm_fez",), ("median-deep",), False, 1250),
        (("ibm_kingston",), ("best-deep",), False, 1250),
        (("ibm_kingston",), ("median-deep",), False, 1250),
        (("ibm_fez", "ibm_kingston"), (), True, 1250),
    ]
    assert all(s.detail != "earlier" for s in statuses)
    assert [s.state for s in statuses].count("submitted") == 4

    # IBM accepts best-deep of Fez, and the reply is lost. No other chain gets a job.
    calls.clear()
    lost = tmp_path / "lost"
    statuses, blocked = submit.submit_week(
        _fake_campaign({"best-deep"}, calls),
        account,
        lost,
        devices,
        kinds,
        1250,
        DECEMBER_14,
        preflight.exposure,
    )
    assert blocked == "unresolved"
    assert calls == [
        (("ibm_fez",), ("best-deep",), False, 1250),
        (("ibm_fez", "ibm_kingston"), (), True, 1250),
    ]
    week = lost / "ibm_fez" / DECEMBER_14.isoformat()
    assert sorted(p.name for p in week.iterdir()) == ["best-deep.usage.json"]
    assert not (lost / "ibm_kingston").exists()
    assert ("best-deep", "error") in [(s.chain, s.state) for s in statuses]

    # A folder that already holds an unknown outcome submits nothing and only collects.
    calls.clear()
    statuses, blocked = submit.submit_week(
        _fake_campaign(set(), calls),
        account,
        lost,
        devices,
        kinds,
        1250,
        DECEMBER_14,
        preflight.exposure,
    )
    assert blocked == "unresolved"
    assert calls == [(("ibm_fez", "ibm_kingston"), (), True, 1250)]


def test_an_exception_of_the_campaign_code_stops_every_later_submission(tmp_path: Path) -> None:
    calls: list[tuple[Any, ...]] = []
    module = _fake_campaign(set(), calls)
    real = module.Campaign.run

    def broken(self: Any, devices: list[str], today: date) -> list[_Status]:
        if self.kinds == ("best-deep",):
            calls.append((tuple(devices), self.kinds, self.wait, self.shots))
            raise RuntimeError("secret-job")
        return real(self, devices, today)

    module.Campaign.run = broken
    statuses, blocked = submit.submit_week(
        module,
        SimpleNamespace(remaining_s=lambda: 600.0),
        tmp_path,
        ["ibm_fez"],
        ("best-deep", "median-deep"),
        1250,
        DECEMBER_14,
        preflight.exposure,
    )
    assert blocked == "unresolved"
    assert [c[1] for c in calls] == [("best-deep",), ()]
    assert (statuses[0].chain, statuses[0].state, statuses[0].detail) == (
        "best-deep",
        "error",
        "RuntimeError",
    )


_FROZEN_DRIVER = """
import json
import contextlib
import importlib.util
import io
import sys
import warnings
from datetime import date
from pathlib import Path

frozen, check_path, step_path, work = map(Path, sys.argv[1:5])
sys.path[:0] = [str(frozen / "src"), str(frozen / "scripts")]

import noisevault as nv
import ibm_campaign as campaign
import run_on_ibm
from noisevault import compat

assert Path(nv.__file__).is_relative_to(frozen), nv.__file__
assert Path(campaign.__file__).parent == frozen / "scripts"
assert Path(run_on_ibm.__file__).parent == frozen / "scripts"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load(check_path, "campaign_check")
step = load(step_path, "submit_step")

from qiskit_ibm_runtime.fake_provider import FakeFez

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fez = FakeFez()
profile = nv.from_qiskit_backend(fez)
base = compat.ibm_sampler()


class _AcceptedJob:
    def __init__(self, job_id):
        self._id = job_id

    def job_id(self):
        return self._id


# An account whose sampler loses the reply of the first job that IBM accepts, and the list of
# the accepted jobs.
def lost_first_reply():
    accepted, jobs = [], {}

    class LostReply(base):
        def run(self, pubs, **options):
            job_id = f"fake-job-{len(accepted) + 1}"
            job = _AcceptedJob(job_id)
            accepted.append(job_id)
            jobs[job_id] = job
            if len(accepted) == 1:
                raise TimeoutError("read timed out")
            return job

    compat.ibm_sampler = lambda: LostReply
    account = campaign.Account(
        pull=lambda device, at: profile,
        open_backend=lambda device, fractional: fez,
        open_job=lambda job_id: jobs[job_id],
        remaining_s=lambda: 600.0,
    )
    return account, accepted


def scenario(root, control):
    account, accepted = lost_first_reply()
    today = date(2026, 12, 14)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if control:
            statuses, blocked = step.submit_week(
                campaign,
                account,
                root,
                ["ibm_fez"],
                campaign.CHAINS,
                100,
                today,
                check.exposure,
            )
        else:
            budget = campaign.Budget(account.remaining_s, campaign.DEFAULT_RESERVE_S)
            statuses = campaign.Campaign(
                root=root,
                account=account,
                budget=budget,
                shots=100,
                wait=False,
                kinds=campaign.CHAINS,
            ).run(["ibm_fez"], today)
            blocked = None
    week = root / "ibm_fez" / today.isoformat()
    return {
        "accepted": len(accepted),
        "blocked": blocked,
        "statuses": [[s.chain, s.state] for s in statuses],
        "files": sorted(p.name for p in week.iterdir() if ".job." in p.name or ".usage." in p.name),
        "known": sorted(p.name for p in week.glob("*.job.json") if check.known_job(p)),
        "after": check.exposure(root),
    }


# The step for the best chain of Fez on 14 December: IBM accepts one job and the reply is lost.
# Then record replaces the usage file of the chain, with its estimate in place of USAGE, and the
# step runs again.
def again(root, record):
    account, accepted = lost_first_reply()
    today = date(2026, 12, 14)
    week = root / "ibm_fez" / today.isoformat()

    def run():
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return step.submit_week(
                campaign, account, root, ["ibm_fez"], ("best",), 100, today, check.exposure
            )[1]

    first = run()
    files = sorted(p.name for p in week.iterdir() if ".job." in p.name or ".usage." in p.name)
    usage = week / "best.usage.json"
    seconds = json.loads(usage.read_text())["usage_s"]
    usage.write_text(record.replace("USAGE", json.dumps(seconds)))
    before = check.exposure(root)
    second = run()
    return {
        "first": first,
        "files": files,
        "before": before,
        "blocked": second,
        "accepted": len(accepted),
    }


RECORDS = {
    "null, then not submitted": '{"usage_s":USAGE,"disposition":null,'
    '"disposition":"not submitted"}',
    "not submitted, then null": '{"usage_s":USAGE,"disposition":"not submitted",'
    '"disposition":null}',
    "not submitted": '{"usage_s":USAGE,"disposition":"not submitted"}',
}
print(
    json.dumps(
        {
            "deep_kinds": list(step.kinds_of(campaign, "deep")),
            "alone": scenario(work / "alone", False),
            "step": scenario(work / "step", True),
            "again": {
                name: again(work / f"again-{i}", text)
                for i, (name, text) in enumerate(RECORDS.items())
            },
        }
    )
)
"""


def test_the_frozen_campaign_code_gets_one_job_after_a_lost_reply(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_ibm_runtime")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    archive = subprocess.run(
        ["git", "archive", "--format=tar", FROZEN_SHA, "src", "scripts"],
        cwd=ROOT,
        capture_output=True,
    )
    if archive.returncode != 0:
        pytest.skip("this clone has no commit of realism-study-v1")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(frozen, filter="data")
    check_path, step_path = tmp_path / "campaign_check.py", tmp_path / "submit_step.py"
    check_path.write_text(_python(_step(campaign_yml, "campaign", "preflight")))
    step_path.write_text(_python(_step(campaign_yml, "campaign", "submit")))
    driver = tmp_path / "driver.py"
    driver.write_text(_FROZEN_DRIVER)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["NOISEVAULT_HOME"] = str(tmp_path / "nv_home")
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(driver),
            str(frozen),
            str(check_path),
            str(step_path),
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["deep_kinds"] == ["best-deep", "median-deep"]
    # The frozen code alone goes on after the lost reply: IBM accepts a second job.
    alone = found["alone"]
    assert alone["accepted"] == 2
    assert alone["statuses"] == [["best", "error"], ["median", "submitted"]]
    # The step stops at once: one job, the usage file of best, and no median file.
    step = found["step"]
    assert step["accepted"] == 1
    assert step["blocked"] == "unresolved" and step["after"] == "unresolved"
    assert step["files"] == ["best.usage.json"]
    assert ["median", "submitted"] not in step["statuses"]
    assert step["statuses"][0] == ["best", "error"]
    # The job file of the frozen runner is a known job in both checks.
    from fake_ibm import load_script

    script = load_script("ibm_campaign")
    assert alone["known"] == ["median.job.json"]
    job = tmp_path / "alone" / "ibm_fez" / "2026-12-14" / "median.job.json"
    assert preflight.known_job(job) is script._known_job(job) is True
    # The acceptance check of R4-1: the step stops at the lost reply with only the usage file of
    # best. A usage record with the disposition two times, in either order, keeps the step from
    # a second job. One terminal disposition is the control: the step then submits again.
    again = found["again"]
    for name, case in again.items():
        assert case["first"] == "unresolved" and case["files"] == ["best.usage.json"], name
    for name in ("null, then not submitted", "not submitted, then null"):
        assert again[name]["before"] == again[name]["blocked"] == "unresolved", name
        assert again[name]["accepted"] == 1, name
    control = again["not submitted"]
    assert control["before"] is None and control["blocked"] is None
    assert control["accepted"] == 2


# The parent of a study run.


def _study_ctx() -> dict[str, Any]:
    return {"repo_id": REPO_ID, "branch": BRANCH, "artifact": "ibm-campaign"}


def test_the_study_takes_the_archive_of_its_exact_parent_attempt() -> None:
    run = _run_record(
        48683059379,
        11,
        conclusion="failure",
        run_attempt=2,
        run_started_at=_when(12),
        updated_at=_when(12, 10),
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
    _, latest, _ = study_restore.parent_archive(
        api, _study_ctx(), 48683059379, 0, require_attempt=False
    )
    assert latest["id"] == 17000000000
    assert study_restore.parent_archive(api, _study_ctx(), 48683059379, 0)[1:] == (
        None,
        "missing_attempt",
    )


class Rerun(FakeGitHub):
    """A rerun of the parent starts after the first read of the run: the next read of the run
    gives attempt 2, and the list holds the archive of the rerun."""

    def __init__(self, runs: list[dict[str, Any]], artifacts: list[dict[str, Any]]) -> None:
        super().__init__(runs, artifacts)
        self.reads = 0

    def run(self, run_id: int) -> dict[str, Any]:
        self.reads += 1
        found = super().run(run_id)
        if self.reads == 1:
            return found
        return {**found, "run_attempt": 2, "status": "in_progress"}

    def attempt(self, run_id: int, attempt: int) -> dict[str, Any]:
        assert attempt == 1
        return super().run(run_id)


def test_an_archive_of_a_rerun_never_counts_for_an_earlier_attempt() -> None:
    # Run 801, attempt 1, ran on 11 December. Artifact 101 is its archive. Artifact 102 is the
    # archive of a rerun on 12 December.
    run = _run_record(801, 11, updated_at=_when(11, 10))
    artifacts = [_artifact(101, 801, 11, 9), _artifact(102, 801, 12, 9)]
    parent, found, reason = study_restore.parent_archive(
        FakeGitHub([run], artifacts), _study_ctx(), 801, 1
    )
    assert (parent["run_attempt"], found["id"], reason) == (1, 101, None)
    late = [_artifact(102, 801, 12, 9)]
    assert study_restore.parent_archive(FakeGitHub([run], late), _study_ctx(), 801, 1)[1:] == (
        None,
        "parent_archive_missing",
    )
    for listed in (artifacts, late):
        rerun = Rerun([_run_record(801, 11)], listed)
        assert study_restore.parent_archive(rerun, _study_ctx(), 801, 1)[1:] == (
            None,
            "parent_attempt_changed",
        )


@pytest.mark.parametrize(
    "updated_at",
    [None, "", "not a time", 5, "2026-12-11T10:00:00", "2026-12-12"],
    ids=["null", "empty", "text", "number", "no time zone", "date only"],
)
def test_a_latest_parent_attempt_with_no_verified_end_is_blocked(updated_at: Any) -> None:
    # Run 801, attempt 1, gives no valid time of its last update. Without that upper bound the
    # archive 102 of a later rerun could count for attempt 1.
    artifacts = [_artifact(101, 801, 11, 9), _artifact(102, 801, 12, 9)]
    missing = _run_record(801, 11)
    del missing["updated_at"]
    for run in (
        missing,
        _run_record(801, 11, updated_at=updated_at),
        _run_record(801, 11, updated_at=_when(10, 10)),
    ):
        assert study_restore.parent_archive(FakeGitHub([run], artifacts), _study_ctx(), 801, 1)[
            1:
        ] == (None, "parent_window_unverified")
    bounded = _run_record(801, 11, updated_at=_when(11, 10))
    found = study_restore.parent_archive(FakeGitHub([bounded], artifacts), _study_ctx(), 801, 1)
    assert (found[1]["id"], found[2]) == (101, None)


@pytest.mark.parametrize("started", ["2026-12-11T08:00:00", "2026-12-11"])
def test_a_parent_start_with_no_time_zone_is_blocked(started: str) -> None:
    # A time with no offset cannot be compared with the times of the archives. Before the
    # review of 13 December the comparison raised TypeError and lost the reason.
    artifacts = [_artifact(101, 801, 11, 9), _artifact(102, 801, 12, 9)]
    run = _run_record(801, 11, run_started_at=started)
    found = study_restore.parent_archive(FakeGitHub([run], artifacts), _study_ctx(), 801, 1)
    assert found[1:] == (None, "parent_window_unverified")


@pytest.mark.parametrize("created", ["2026-12-11T09:00:00", "2026-12-11", None, 5])
def test_an_archive_with_no_readable_time_makes_the_parent_archive_ambiguous(
    created: Any,
) -> None:
    artifacts = [_artifact(101, 801, 11, 9), _artifact(102, 801, 11, 9, created_at=created)]
    run = _run_record(801, 11, updated_at=_when(11, 10))
    found = study_restore.parent_archive(FakeGitHub([run], artifacts), _study_ctx(), 801, 1)
    assert found[1:] == (None, "parent_archive_ambiguous")


@pytest.mark.parametrize("module", ["restore", "study_restore", "receipt"])
@pytest.mark.parametrize("text", ["2026-12-11T10:00:00", "2026-12-12", None, 5])
def test_every_time_of_the_workflows_needs_a_time_zone_offset(module: str, text: Any) -> None:
    when = {"restore": restore, "study_restore": study_restore, "receipt": receipt}[module].when
    with pytest.raises(ValueError, match="timestamp"):
        when(text)
    assert when("2026-12-11T10:00:00Z") == datetime(2026, 12, 11, 10, tzinfo=UTC)
    assert when("2026-12-11T11:00:00+01:00") == datetime(2026, 12, 11, 10, tzinfo=UTC)


def test_the_campaign_restore_stops_at_a_run_start_with_no_time_zone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    runs = [_run_record(701, 10, run_started_at="2026-12-10T08:00:00")]
    api = FakeGitHub(runs, [_artifact(1, 701, 10)])
    with pytest.raises(ValueError, match="timezone"):
        restore.choose(api, _ctx())
    env = {
        "GITHUB_REPOSITORY_ID": str(REPO_ID),
        "DEFAULT_BRANCH": BRANCH,
        "ARTIFACT": "ibm-campaign",
        "ARCHIVE": "campaign.tar.gz.enc",
        "GITHUB_RUN_ID": "900",
        "GITHUB_RUN_ATTEMPT": "1",
        "RESTORE_RUN": "",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    # The step is a namespace copy, so main() reads GitHub from the globals of the step.
    monkeypatch.setitem(restore.main.__globals__, "GitHub", lambda repo, branch: api)
    with _inside(tmp_path):
        assert restore.main() == 1
    assert "timestamp lacks timezone offset" in capsys.readouterr().out
    assert not (tmp_path / "output").exists() and not (tmp_path / "campaign").exists()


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


def _study_env(monkeypatch: pytest.MonkeyPatch, out: Path, **changes: str) -> None:
    for name, value in {
        "GITHUB_OUTPUT": str(out),
        "GITHUB_REPOSITORY_ID": str(REPO_ID),
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_EVENT_NAME": "workflow_run",
        "DEFAULT_BRANCH": BRANCH,
        "PARENT_RUN_ID": "",
        "PARENT_ATTEMPT": "",
        "ARTIFACT": "ibm-campaign",
        "ARCHIVE": "campaign.tar.gz.enc",
        **changes,
    }.items():
        monkeypatch.setenv(name, value)


def test_an_automatic_start_must_name_the_attempt_of_its_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "output"
    _study_env(monkeypatch, out, PARENT_RUN_ID="702")
    with _inside(tmp_path):
        assert study_restore.main() == 0
    parent, blocked = out.read_text().splitlines()
    assert json.loads(parent.removeprefix("parent="))["reason"] == "missing_attempt"
    assert blocked == "blocked=missing_attempt"


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")
@pytest.mark.parametrize(
    ("digest", "reason", "verified"),
    [
        ("good", None, True),
        (None, None, False),
        ("sha256:" + "0" * 64, "archive_digest_mismatch", None),
    ],
    ids=["verified", "no digest", "mismatch"],
)
def test_the_receipt_records_whether_the_archive_digest_was_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    digest: str | None,
    reason: str | None,
    verified: bool | None,
) -> None:
    data = _sealed({"campaign/ibm_fez/2026-12-07/best-deep.counts.json": b"{}"})
    artifact = _artifact(101, 801, 11, 9, digest=_digest(data) if digest == "good" else digest)

    class Api(FakeGitHub):
        def __init__(self, repo: str) -> None:
            super().__init__([_run_record(801, 11)], [artifact])

        def download(self, artifact_id: int) -> bytes:
            return data

    monkeypatch.setitem(study_restore.main.__globals__, "GitHub", Api)
    out = tmp_path / "output"
    _study_env(monkeypatch, out, PARENT_RUN_ID="801", PARENT_ATTEMPT="1", IBM_QUANTUM_TOKEN="token")
    with _inside(tmp_path):
        assert study_restore.main() == 0
    facts = json.loads(out.read_text().splitlines()[0].removeprefix("parent="))
    assert facts["reason"] == reason
    if verified is None:
        assert facts["archive"] is None
    else:
        assert facts["archive"]["digest_verified"] is verified
        assert facts["archive"]["sha256"] == _digest(data)


def test_the_study_restore_reports_a_blocked_parent_without_private_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "output"
    _study_env(monkeypatch, out)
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


def _canonical(parsed: Any) -> str:
    text = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _digest(text.encode("utf-8"))


def _counts(week: Path, kind: str, run_at: datetime, *, gz: bool = False) -> str:
    """Save a counts file and give the SHA-256 of its counts, as a row of the analysis has it."""
    week.mkdir(parents=True, exist_ok=True)
    parsed = {
        "run_at": run_at.isoformat().replace("+00:00", "Z"),
        "execution": {"job_ids": [JOB_ID]},
        "circuits": [
            {"name": "readout_1", "qubits": [0, 1, 2, 3], "shots": 1250, "counts": {"0000": 1250}}
        ],
    }
    data = json.dumps(parsed, indent=1).encode()
    path = week / f"{kind}.counts.json"
    if gz:
        path = path.with_name(path.name + ".gz")
        data = gzip.compress(data)
    path.write_bytes(data)
    return _canonical(parsed)


def _row(
    device: str, chain: str, run_at: datetime, digest: str | None = None, **changes: Any
) -> dict[str, Any]:
    row = {
        "device": device,
        "chain": chain,
        "counts_sha256": digest,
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
            digest = _counts(root / device / _week_start(week).isoformat(), f"{chain}-deep", run_at)
            rows.append(_row(device, chain, run_at, digest))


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
        tmp_path / "ibm_kingston" / _week_start(3).isoformat(),
        "median-deep",
        disposition="no job in the IBM account",
    )
    # A usage file with a disposition that is not terminal keeps its slot pending.
    _usage(tmp_path / "ibm_fez" / _week_start(4).isoformat(), "median-deep", disposition="none")
    # A trial run and an early run are in no slot.
    _counts(tmp_path / "ibm_fez" / _week_start(1).isoformat(), "best-trial", _start(1, 3))
    _counts(tmp_path / "ibm_fez" / "2026-11-12", "best-deep", datetime(2026, 11, 12, 9, tzinfo=UTC))
    (tmp_path / "ibm_fez" / "notes").mkdir()
    analysis = {"rows": rows, "failures": []}
    slots, latest, outside, without_file = receipt.ledger(tmp_path, analysis, NOW)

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
    assert _status(slots, 4, "ibm_fez", "median") == ("pending", None)
    assert _status(slots, 5, "ibm_fez", "best") == ("future", None)
    assert _status(slots, 12, "ibm_kingston", "median") == ("future", None)
    assert latest == _week_start(4).isoformat()
    assert outside == [
        {
            "device": "ibm_fez",
            "planned_week": "2026-11-09",
            "chain": "best",
            "counts": 1,
            "unread": 0,
            "start_weeks": ["2026-11-09"],
            "waiting": False,
        }
    ]
    assert without_file == 0


def test_the_canonical_counts_hash_is_the_hash_of_the_counts(tmp_path: Path) -> None:
    from noisevault.counts import load_counts

    source = ROOT / "examples" / "kingston-suite-simulated.counts.json"
    counts = load_counts(source)
    counts.save(tmp_path / "copy.counts.json.gz")
    for path in (source, tmp_path / "copy.counts.json.gz"):
        start, raw, canonical = receipt.read_counts(path)
        assert canonical == counts.sha256
        assert raw == _digest(path.read_bytes())
        assert start == counts.run_at
    (tmp_path / "damaged.counts.json").write_text("{")
    assert receipt.read_counts(tmp_path / "damaged.counts.json")[::2] == (None, None)


def test_a_slot_credits_only_a_run_of_its_own_week_with_its_own_counts(tmp_path: Path) -> None:
    week_5 = tmp_path / "ibm_fez" / "2026-12-14"
    now = datetime(2026, 12, 20, 12, tzinfo=UTC)
    # A file under the slot of 14 December whose job ran on 7 December, with a scored row of
    # unrelated counts.
    early = datetime(2026, 12, 7, 9, tzinfo=UTC)
    _counts(week_5, "best-deep", early)
    unrelated = "sha256:" + "0" * 64
    rows = [_row("ibm_fez", "best", early, unrelated)]
    slots, _, _, without_file = receipt.ledger(tmp_path, {"rows": rows, "failures": []}, now)
    assert _status(slots, 5, "ibm_fez", "best") == ("early", "2026-12-07")
    assert without_file == 1

    on_time = datetime(2026, 12, 15, 9, tzinfo=UTC)
    digest = _counts(week_5, "best-deep", on_time)
    for found, status in (
        ([_row("ibm_fez", "best", on_time, unrelated)], "unmatched"),
        ([_row("ibm_fez", "best", on_time)], "unmatched"),
        ([_row("ibm_fez", "best", on_time, digest), _row("ibm_fez", "best", on_time)], "unmatched"),
        ([_row("ibm_fez", "best", on_time, digest)], "complete"),
    ):
        slots, _, _, _ = receipt.ledger(tmp_path, {"rows": found, "failures": []}, now)
        assert _status(slots, 5, "ibm_fez", "best") == (status, "2026-12-14")
    late = datetime(2026, 12, 21, 9, tzinfo=UTC)
    _counts(week_5, "best-deep", late)
    slots, _, _, _ = receipt.ledger(tmp_path, None, now)
    assert _status(slots, 5, "ibm_fez", "best") == ("late", "2026-12-21")


def test_every_row_of_a_slot_counts_in_any_order(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / _week_start(1).isoformat()
    run_at = _start(1)
    digest = _counts(week, "best-deep", run_at)
    clean = _row("ibm_fez", "best", run_at, digest)
    cases = [
        ([clean, {**clean, "marked": True}], "marked"),
        ([clean, {**clean, "pending": ["ages"]}], "pending"),
        ([clean, {**clean, "scores": {}}], "unscorable"),
        ([clean, {**clean, "scores": {"two_factor": {"test_far": {}}}}], "duplicate"),
        ([clean, dict(clean)], "complete"),
        ([clean, {**clean, "marked": True, "counts_sha256": "sha256:" + "0" * 64}], "unmatched"),
        ([clean, {**clean, "trial": True}], "unmatched"),
        ([clean, {**clean, "device": "ibm_kingston"}], "unmatched"),
    ]
    for rows, status in cases:
        for ordered in (rows, rows[::-1]):
            slots, _, _, _ = receipt.ledger(tmp_path, {"rows": ordered, "failures": []}, NOW)
            assert _status(slots, 1, "ibm_fez", "best") == (status, "2026-11-16"), ordered


def test_a_counts_start_with_no_time_zone_credits_no_slot(tmp_path: Path) -> None:
    # Before the review of 13 December the receipt read such a start as UTC and could credit
    # the slot. The start is no known time, so the slot is unscorable.
    week = tmp_path / "ibm_fez" / _week_start(1).isoformat()
    _counts(week, "best-deep", _start(1))
    path = week / "best-deep.counts.json"
    data = json.loads(path.read_text())
    data["run_at"] = data["run_at"].removesuffix("Z")
    path.write_text(json.dumps(data))
    rows = [_row("ibm_fez", "best", _start(1), _canonical(data))]
    slots = receipt.ledger(tmp_path, {"rows": rows}, NOW)[0]
    assert _status(slots, 1, "ibm_fez", "best") == ("unscorable", None)
    data["run_at"] += "Z"
    path.write_text(json.dumps(data))
    rows = [_row("ibm_fez", "best", _start(1), _canonical(data))]
    slots = receipt.ledger(tmp_path, {"rows": rows}, NOW)[0]
    assert _status(slots, 1, "ibm_fez", "best") == ("complete", _week_start(1).isoformat())


def test_a_counts_file_that_the_analysis_could_not_read_is_unscorable(tmp_path: Path) -> None:
    week = tmp_path / "ibm_fez" / _week_start(1).isoformat()
    _counts(week, "best-deep", _start(1))
    (week / "median-deep.counts.json").write_text("{")
    digest = _digest((week / "best-deep.counts.json").read_bytes())
    analysis = {
        "rows": [_row("ibm_fez", "best", _start(1))],
        "failures": [{"error": "CountsError", "file": digest}],
    }
    slots, _, _, _ = receipt.ledger(tmp_path, analysis, NOW)
    assert _status(slots, 1, "ibm_fez", "best")[0] == "unscorable"
    assert _status(slots, 1, "ibm_fez", "median") == ("unscorable", None)
    slots, _, _, _ = receipt.ledger(tmp_path, None, NOW)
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
    assert (made["outside_slots"], made["outside"], made["rows_without_file"]) == (0, [], 0)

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
