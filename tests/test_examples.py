"""The examples and the code in docs/ run as written, and docs/schema matches the code.

Each example and each Python block in docs/ runs alone in a fresh interpreter with an empty
vault. The ``# `` comment lines after a block's last print show its output and must appear in
what it prints. A missing optional package skips the run, unless NOISEVAULT_REQUIRE_ALL=1.
Tests that need the network run only with NOISEVAULT_NETWORK=1. A Python block preceded by a
``<!-- not-run: reason -->`` comment is skipped.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import SAVED_CLIENT, check_saved_counts, close_text, with_client
from test_compare import example_counts
from typer.testing import CliRunner

import noisevault as nv
from noisevault.channels import ChannelSpec, pauli_kraus, superoperator
from noisevault.cli import app
from noisevault.counts import load_counts
from noisevault.diff import METRICS
from noisevault.suite import role

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
SCHEMA = DOCS / "schema" / "profile-1.0.json"
HAS_MITIQ = find_spec("mitiq") is not None and find_spec("ply") is not None
HAS_MITIQ_CIRQ = find_spec("mitiq") is not None and find_spec("cirq") is not None
TUTORIALS = DOCS / "tutorials"
# optional packages that the "all" extra does not install, so NOISEVAULT_REQUIRE_ALL never demands
OUTSIDE_ALL = {"mitiq", "ply"}

# example -> text its output must contain
LOCAL_EXAMPLES = {
    "quickstart.py": "GHZ success (000 or 111)",
    "pennylane_gradient.py": "step 30",
    "cirq_google.py": "linear XEB fidelity",
    "custom_device.py": "approximated: effect atom_loss on readout",
    "qec_surface_code.py": "d=5: logical error",
    "neutral_atom_erasure.py": "logical error, heralds used:",
}
OTHER_EXAMPLES = {
    "compare_devices.py",
    "drift.py",
    "mitigation_zne.py",
    "mitiq_zne_pec.py",
    "workshop_check.py",
}

FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```", re.S | re.M)
NOT_RUN = re.compile(r"<!--\s*not-run:[^>]*-->\s*$")
INDENTED_FENCE = re.compile(r"^ *```(\w*)\n(.*?)^ *```", re.S | re.M)


def run(
    tmp_path: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    environment = {
        **os.environ,
        "NOISEVAULT_HOME": str(tmp_path / "nv_home"),
        "MPLBACKEND": "Agg",
        **(env or {}),
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )


def skip_if_optional_missing(result: subprocess.CompletedProcess) -> None:
    """Skip when the run failed only because an optional package is not installed."""
    missing = re.search(r"ModuleNotFoundError: No module named '(\w+)", result.stderr)
    if result.returncode == 0 or missing is None or missing.group(1) == "noisevault":
        return
    if os.environ.get("NOISEVAULT_REQUIRE_ALL") == "1" and missing.group(1) not in OUTSIDE_ALL:
        pytest.fail(f"{missing.group(1)} must be installed when NOISEVAULT_REQUIRE_ALL=1")
    pytest.skip(f"{missing.group(1)} is not installed")


def check(result: subprocess.CompletedProcess, expected: str) -> None:
    skip_if_optional_missing(result)
    assert result.returncode == 0, result.stderr[-3000:]
    assert expected in result.stdout, result.stdout[-3000:]


def test_every_example_is_listed() -> None:
    found = {p.name for p in EXAMPLES.glob("*.py") if not p.name.startswith("._")}
    assert found == set(LOCAL_EXAMPLES) | OTHER_EXAMPLES


@pytest.mark.parametrize("name", sorted(LOCAL_EXAMPLES))
def test_example_runs(name: str, tmp_path: Path) -> None:
    check(run(tmp_path, str(EXAMPLES / name)), LOCAL_EXAMPLES[name])


def test_compare_devices_writes_the_figure(tmp_path: Path) -> None:
    out = tmp_path / "compare.svg"
    check(run(tmp_path, str(EXAMPLES / "compare_devices.py"), str(out)), "toy-atoms")
    assert out.read_text(encoding="utf-8").lstrip().startswith("<?xml")


def test_compare_devices_writes_to_the_current_folder_by_default(tmp_path: Path) -> None:
    check(run(tmp_path, str(EXAMPLES / "compare_devices.py")), "wrote compare_devices.svg")
    assert (tmp_path / "compare_devices.svg").is_file()
    assert not (ROOT / "assets" / "compare_devices.svg").exists()


def test_drift_exits_cleanly_offline(tmp_path: Path) -> None:
    closed_port = "http://127.0.0.1:9"
    result = run(
        tmp_path,
        str(EXAMPLES / "drift.py"),
        env={"HTTPS_PROXY": closed_port, "https_proxy": closed_port},
    )
    check(result, "skipped: could not reach IBM's public endpoint")


@pytest.mark.network
def test_drift_pulls_and_diffs(tmp_path: Path) -> None:
    check(run(tmp_path, str(EXAMPLES / "drift.py")), "device median")


@pytest.mark.skipif(not HAS_MITIQ, reason="mitiq and ply are not installed (Python <= 3.12)")
def test_mitigation_zne_runs(tmp_path: Path) -> None:
    check(run(tmp_path, str(EXAMPLES / "mitigation_zne.py")), "ZNE       P(000)")


@pytest.mark.skipif(HAS_MITIQ, reason="mitiq is installed")
def test_mitigation_zne_says_how_to_install_mitiq(tmp_path: Path) -> None:
    result = run(tmp_path, str(EXAMPLES / "mitigation_zne.py"))
    assert result.returncode == 1
    assert "pip install mitiq ply" in result.stdout


@pytest.mark.skipif(not HAS_MITIQ_CIRQ, reason="mitiq or cirq is not installed")
def test_mitiq_zne_pec_prints_the_values_the_tutorial_shows(tmp_path: Path) -> None:
    result = run(tmp_path, str(EXAMPLES / "mitiq_zne_pec.py"), "200")
    check(result, "PEC    <ZZ>")
    shown = next(
        body
        for language, body in FENCE.findall((TUTORIALS / "mitiq.md").read_text(encoding="utf-8"))
        if language == "text" and "ideal  <ZZ>" in body
    )
    shown_lines, printed = shown.splitlines(), result.stdout.splitlines()
    assert [line for line in shown_lines if not line.startswith("PEC    <ZZ>")] == [
        line for line in printed if not line.startswith("PEC    <ZZ>")
    ]
    # The tutorial shows a run with more samples than this quick run, so the PEC values agree
    # only within their standard errors.
    pec = re.compile(r"PEC    <ZZ> = ([-+.\d]+).*standard error ([.\d]+)")
    shown_pec = [m for m in map(pec.match, shown_lines) if m]
    printed_pec = [m for m in map(pec.match, printed) if m]
    assert len(shown_pec) == len(printed_pec) == 2
    for shown_match, printed_match in zip(shown_pec, printed_pec, strict=True):
        (shown_value, shown_error), (value, error) = (
            map(float, match.groups()) for match in (shown_match, printed_match)
        )
        assert abs(shown_value - value) <= 4 * math.hypot(shown_error, error)


@pytest.mark.skipif(HAS_MITIQ_CIRQ, reason="mitiq and cirq are installed")
def test_mitiq_zne_pec_says_how_to_install_mitiq(tmp_path: Path) -> None:
    result = run(tmp_path, str(EXAMPLES / "mitiq_zne_pec.py"))
    skip_if_optional_missing(result)
    assert result.returncode == 1
    assert "pip install mitiq" in result.stdout


# The workshop kit: the check script and the two counts files that it reads from its own folder.
KIT = (
    "workshop_check.py",
    "kingston-simulated.counts.json",
    "kingston-suite-simulated.counts.json",
)
FRAMEWORK_MODULES = ("qiskit", "qiskit_aer", "cirq", "pennylane", "stim")
KIT_RUN = """
import runpy, sys
runpy.run_path(sys.argv[1], run_name="__main__")
loaded = sorted({m.split(".")[0] for m in sys.modules} & set(sys.argv[2:]))
print(f"framework modules loaded: {loaded}")
"""


def _kit(folder: Path) -> Path:
    for name in KIT:
        shutil.copy(EXAMPLES / name, folder / name)
    return folder / KIT[0]


@pytest.fixture(scope="module")
def kit_run(tmp_path_factory: pytest.TempPathFactory) -> subprocess.CompletedProcess:
    """The kit copied to a new folder and run from another folder, away from the repository."""
    script = _kit(tmp_path_factory.mktemp("kit"))
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    return run(elsewhere, "-c", KIT_RUN, str(script), *FRAMEWORK_MODULES)


def test_the_workshop_kit_runs_alone_with_the_core_package(
    kit_run: subprocess.CompletedProcess,
) -> None:
    assert kit_run.returncode == 0, kit_run.stderr[-3000:]
    assert "workshop check passed" in kit_run.stdout
    assert "framework modules loaded: []" in kit_run.stdout, kit_run.stdout[-500:]


def test_the_workshop_page_shows_what_the_kit_prints(kit_run: subprocess.CompletedProcess) -> None:
    page = (DOCS / "workshop.md").read_text(encoding="utf-8")
    shown = page.split("```text\n$ python workshop_check.py\n", 1)[1].split("\n```", 1)[0]
    printed = kit_run.stdout.split("framework modules loaded", 1)[0]

    def steady(text: str) -> str:
        # The versions of Python and NumPy differ between computers.
        return "\n".join(line for line in text.splitlines() if not line.startswith("  python "))

    assert close_text(steady(shown), steady(printed)), printed


def test_the_workshop_kit_refuses_a_changed_counts_file(tmp_path: Path) -> None:
    script = _kit(tmp_path)
    path = tmp_path / "kingston-suite-simulated.counts.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data["circuits"][0]["counts"]
    first, second = list(counts)[:2]
    counts[first], counts[second] = counts[second], counts[first]
    path.write_text(json.dumps(data), encoding="utf-8")

    result = run(tmp_path, str(script))

    assert result.returncode != 0
    assert "kingston-suite-simulated.counts.json has the digest" in result.stderr
    assert "workshop check passed" not in result.stdout


def test_a_version_bump_keeps_the_workshop_kit_and_changes_only_the_client_of_new_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("noisevault.__version__", "99.0.0")
    monkeypatch.setattr("noisevault.counts.__version__", "99.0.0")

    whole, suite_run = (load_counts(EXAMPLES / name) for name in KIT[1:])
    published = ("b1b70f902611", "7c227e48c5ae", "5976b6755a6d", "39e4adb7c25d")
    digests = [c.sha256 for c in (whole, *whole.split(0.5, seed=1), suite_run)]
    assert [d.removeprefix("sha256:")[:12] for d in digests] == list(published)

    runpy.run_path(str(EXAMPLES / KIT[0]), run_name="__main__")
    printed = capsys.readouterr().out
    assert "noisevault 99.0.0," in printed and "workshop check passed" in printed
    assert all(f"sha256:{digest}" in printed for digest in published), printed

    rebuilt = example_counts()
    assert {path.name for path in rebuilt} == set(KIT[1:])
    for path, made in rebuilt.items():
        check_saved_counts(made, path)
        assert made.execution.client == "noisevault 99.0.0 simulate"
        assert made.sha256 != load_counts(path).sha256
        assert with_client(made, SAVED_CLIENT).sha256 == load_counts(path).sha256


def test_the_suite_example_has_circuits_of_each_role() -> None:
    roles = {role(c.name) for c in load_counts(EXAMPLES / KIT[2]).circuits}
    assert roles == {"train", "test_near", "test_far"}


def test_the_first_score_page_shows_the_suite_split_of_a_current_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = (DOCS / "first-score.md").read_text(encoding="utf-8")
    marker = "```text\n$ nv compare ibm_kingston@2026-04-15 kingston-suite-simulated.counts.json\n"
    shown = page.split(marker, 1)[1].split("\n```", 1)[0]
    shutil.copy(EXAMPLES / KIT[2], tmp_path)
    monkeypatch.chdir(tmp_path)
    command = marker.split("$ nv ", 1)[1].split()
    result = CliRunner().invoke(app, command, env={"COLUMNS": "80"})
    assert result.exit_code == 0, result.output
    assert close_text(shown, result.stdout.rstrip("\n")), result.stdout


def _functions(example: str, *names: str) -> dict[str, Any]:
    """Functions of an example that need only NumPy, without a run of the example."""
    tree = ast.parse((EXAMPLES / example).read_text(encoding="utf-8"))
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in found) == sorted(names)
    scope: dict[str, Any] = {"np": np}
    exec(compile(ast.Module(found, type_ignores=[]), example, "exec"), scope)
    return scope


PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


@pytest.mark.parametrize(("gate", "qubits"), [("sx", (96,)), ("cz", (96, 103))])
def test_the_pec_coefficients_of_the_mitiq_example_invert_the_pauli_channel(
    gate: str, qubits: tuple[int, ...]
) -> None:
    # PEC is exact only if the sum of q_P * (P after the noise) is the identity channel. The
    # sampled values of the example cannot show this: their standard error is too large.
    error = nv.load("ibm_fez@2025-02-26").pauli_error(gate, qubits)
    assert sum(error.values()) > 1e-4
    functions = _functions("mitiq_zne_pec.py", "commute", "inverse_coefficients")
    quasi = functions["inverse_coefficients"](error)
    assert sum(quasi.values()) == pytest.approx(1.0)
    wires = tuple(range(len(qubits)))

    def channel(kraus: list[np.ndarray]) -> np.ndarray:
        return superoperator([ChannelSpec("pauli", wires, tuple(kraus))], wires)

    def unitary(label: str) -> np.ndarray:
        out = np.eye(1)
        for letter in label:
            out = np.kron(out, PAULIS[letter])
        return out

    noise = channel(pauli_kraus(list(error.values())))
    inverse = sum(q * channel([unitary(label)]) for label, q in quasi.items())
    np.testing.assert_allclose(inverse @ noise, np.eye(4 ** len(qubits)), atol=1e-12)


def test_each_block_of_the_mitiq_tutorial_is_part_of_its_example() -> None:
    example = (EXAMPLES / "mitiq_zne_pec.py").read_text(encoding="utf-8")
    blocks = fenced(TUTORIALS / "mitiq.md", "python", runnable_only=False)
    assert len(blocks) >= 4
    for block in blocks:
        assert block.code in example, f"mitiq.md:{block.line} is not in examples/mitiq_zne_pec.py"


@dataclass(frozen=True)
class Block:
    doc: str
    line: int
    code: str

    @property
    def expected(self) -> list[str]:
        """Output lines a ``# `` comment after the last print shows; text before ``...`` only."""
        lines = self.code.splitlines()
        prints = [i for i, line in enumerate(lines) if "print(" in line]
        if not prints:
            return []
        shown = [line[2:] for line in lines[prints[-1] + 1 :] if line.startswith("# ")]
        return [text.split("...", 1)[0].rstrip() for text in shown if not text.startswith("...")]


def fenced(path: Path, language: str, *, runnable_only: bool = True) -> list[Block]:
    text = path.read_text(encoding="utf-8")
    blocks = []
    for match in FENCE.finditer(text):
        before = text[: match.start()].rstrip().rsplit("\n", 1)[-1]
        skipped = runnable_only and NOT_RUN.search(before)
        if match.group(1) == language and not skipped:
            line = text.count("\n", 0, match.start()) + 1
            blocks.append(Block(path.relative_to(DOCS).as_posix(), line, match.group(2)))
    return blocks


# macOS writes a "._name" companion file for each file on a disk with no extended attributes.
DOC_PAGES = sorted(p for p in DOCS.rglob("*.md") if not p.name.startswith("._"))
DOC_BLOCKS = [block for path in DOC_PAGES for block in fenced(path, "python")]


def test_docs_have_code() -> None:
    assert len({block.doc for block in DOC_BLOCKS}) >= 5, DOC_BLOCKS


@pytest.mark.parametrize("block", DOC_BLOCKS, ids=lambda block: f"{block.doc}:{block.line}")
def test_doc_python_block_runs_and_prints_what_it_shows(block: Block, tmp_path: Path) -> None:
    script = tmp_path / "doc.py"
    script.write_text(block.code, encoding="utf-8")
    result = run(tmp_path, str(script))
    skip_if_optional_missing(result)
    assert result.returncode == 0, result.stderr[-3000:]
    for line in block.expected:
        assert line in result.stdout, f"{line!r} not in output:\n{result.stdout[-3000:]}"


@pytest.mark.parametrize("path", DOC_PAGES, ids=lambda path: str(path.relative_to(DOCS)))
def test_doc_profiles_are_valid(path: Path) -> None:
    for block in fenced(path, "json"):
        if '"noisevault"' in block.code:
            nv.Profile.from_dict(json.loads(block.code))


def test_pin_and_cite_commands_cite_the_calibration_the_code_pins() -> None:
    text = (DOCS / "recipes.md").read_text(encoding="utf-8")
    start = text.index("## Pin and cite")
    blocks = INDENTED_FENCE.findall(text[start : text.index("\n## ", start + 1)])
    code = "".join(body for language, body in blocks if language == "python")
    ref, expect = re.search(r'nv\.load\("([^"]+)", expect="([^"]+)"\)', code).groups()
    commands = [
        line.split()[1:]
        for language, body in blocks
        if language == "bash"
        for line in body.splitlines()
        if line.strip().startswith("nv ")
    ]
    assert [args[:2] for args in commands] == [["cite", ref]] * len(commands)
    fingerprint = nv.load(ref, expect=expect).fingerprint
    for args in commands:
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert fingerprint in result.output


def test_the_drift_recipe_shows_the_labels_nv_diff_prints() -> None:
    text = (DOCS / "recipes.md").read_text(encoding="utf-8")
    start = text.index("## Compare drift")
    shown = next(
        body for language, body in FENCE.findall(text[start:]) if body.startswith("ibm_fez")
    )
    title, *lines = shown.splitlines()
    assert re.fullmatch(r"ibm_fez \d{4}-\d\d-\d\d -> \d{4}-\d\d-\d\d  \(\d+ days later\)", title), (
        title
    )
    labels = {label for label, _ in METRICS.values()}
    medians = lines[1 : lines.index("")]
    qubits = lines[lines.index("largest changes by qubit") + 2 : -1]
    assert {re.split(r"  +", row)[0] for row in medians} <= labels
    assert {re.split(r"  +", row)[1] for row in qubits} <= labels
    assert len(medians) == len(METRICS) and qubits


_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _schema_accepts(schema: dict[str, Any], value: Any) -> bool:
    """True when ``value`` has a type, pattern, value, range and items that ``schema`` allows."""
    if "anyOf" in schema:
        return any(_schema_accepts(option, value) for option in schema["anyOf"])
    kind = schema.get("type")
    if kind is not None:
        if isinstance(value, bool) and kind in ("integer", "number"):
            return False
        if not isinstance(value, _JSON_TYPES[kind]):
            return False
    if "pattern" in schema and not re.search(schema["pattern"], value):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "minimum" in schema and value < schema["minimum"]:
        return False
    if "maximum" in schema and value > schema["maximum"]:
        return False
    if kind == "array":
        if len(value) < schema.get("minItems", 0):
            return False
        return all(_schema_accepts(schema.get("items", {}), item) for item in value)
    return True


def test_the_published_schema_declares_every_field_of_a_saved_split_fit() -> None:
    root = load_counts(EXAMPLES / "kingston-suite-simulated.counts.json")
    first, _ = root.split(0.5, seed=3)
    kingston = nv.load("ibm_kingston@2026-04-15")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    fit_schema = schema["$defs"]["CountsFit"]
    for part in (first, first.select(["readout", "readout_1", "deep_d24_s0"])):
        fit = kingston.compare(part).fitted_profile().to_dict()["unmodeled_error"]["fit"]
        assert {
            "split_counts",
            "split_other_counts",
            "input_circuits",
            "fit_shots",
            "fit_counts_hashes",
        } <= set(fit)
        assert set(fit) <= set(fit_schema["properties"])
        assert set(fit_schema["required"]) <= set(fit)
        for key, value in fit.items():
            assert _schema_accepts(fit_schema["properties"][key], value), (key, value)


def test_schema_file_is_current() -> None:
    expected = json.dumps(nv.json_schema(), indent=2) + "\n"
    assert SCHEMA.read_text(encoding="utf-8") == expected, (
        "docs/schema/profile-1.0.json is stale; regenerate it with:"
        " nv schema > docs/schema/profile-1.0.json"
    )
