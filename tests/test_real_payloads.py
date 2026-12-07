"""Real saved vendor payloads import, keep their pinned values, and pass nv check.

NoiseVault tracks each importer slot separately across ``rigetti``, ``braket``, ``ionq``, and
``iqm``. Apache-2.0 Rigetti QCS ISA fixtures live under ``tests/fixtures/rigetti/real/`` and run
offline in every test run. CC BY 4.0 Braket and IonQ fixtures stay out of the repository, and
this module pins them by SHA-256 and independent expected values. They run automatically when
cached under ``NOISEVAULT_REAL_PAYLOAD_CACHE`` or ``NOISEVAULT_REAL_PAYLOADS``, or when
``NOISEVAULT_FETCH_REAL_PAYLOADS=1`` opts into network downloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

import noisevault as nv
from noisevault.sources import ionq as ionq_source
from noisevault.sources.braket import from_braket
from noisevault.sources.iqm import from_iqm
from noisevault.sources.rigetti import from_rigetti

Importer = Literal["rigetti", "braket", "ionq", "iqm"]

FIXTURES = Path(__file__).parent / "fixtures"
ENV = "NOISEVAULT_REAL_PAYLOADS"
CACHE_ENV = "NOISEVAULT_REAL_PAYLOAD_CACHE"
FETCH_ENV = "NOISEVAULT_FETCH_REAL_PAYLOADS"
CURRENT_RELEASE = "0.6.0"

_REQUIRED: dict[Importer, str] = {
    "iqm": "metrics.json",
    "rigetti": "isa.json",
    "braket": "properties.json",
    "ionq": "characterization.json",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ACTUAL_KEYS = frozenset(
    {
        "id",
        "num_qubits",
        "active_qubits",
        "edges",
        "calibrated_at",
        "gates",
        "calibrated",
        "calibrations",
        "readout_qubits",
        "t1_qubits",
        "t2_qubits",
        "fingerprint",
        "artifact_hash",
    }
)

BUNDLED_RIGETTI_SHA256: dict[str, str] = {
    "qcs-isa-Aspen-8.json": "525ce6805432be4ace8a21a93a6c0afb8fab9a748f06b3ba0385400442b244cd",
    "aspen_9_isa.json": "5dc5ae5f943630293c3aeeed13b6f369ae090babf494af74c5ff6ad7f10ce3e8",
    "aspen-m-3.json": "a757f72eaf1d478f1bd8dcf0d43f3bc38b0d9a00ff2c35d9ddfbf48cc5863e1e",
}


@dataclass(frozen=True)
class ExternalFixture:
    """One SHA-256-pinned external real payload with independently derived expectations."""

    name: str
    url: str
    sha256: str
    license: str
    expected: Mapping[str, Any]
    zip_member: str | None = None
    extract_path: tuple[str, ...] = ()
    device: str | None = None
    listing: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RealPayloadSlot:
    """One tracked importer slot for real-payload CI."""

    importer: Importer
    promised_in: str | None
    bundled_dir: Path | None
    external_fixtures: tuple[ExternalFixture, ...] = ()


SLOTS: tuple[RealPayloadSlot, ...] = (
    RealPayloadSlot(
        importer="rigetti",
        promised_in="0.6.0",
        bundled_dir=FIXTURES / "rigetti" / "real",
    ),
    RealPayloadSlot(
        importer="braket",
        promised_in="0.6.0",
        bundled_dir=FIXTURES / "braket" / "real",
        external_fixtures=(
            ExternalFixture(
                name="iqm_garnet_20260714_083356.json",
                url="https://zenodo.org/api/records/23340620/files/ghz-benchmarking.zip/content",
                zip_member="ghz-benchmarking/normalized_results/iqm_garnet_20260714_083356.json",
                extract_path=("calibration", "device_properties"),
                sha256="6abbf19640f7ab28f18bc1e7aff6318256a81afc62c064c6bddb188882b9c05d",
                license="CC-BY-4.0",
                device="iqm_garnet",
                expected={
                    "id": "iqm_garnet",
                    "num_qubits": 21,
                    "active_qubits": 20,
                    "edges": 30,
                    "calibrated_at": None,
                    "gates": ["cz", "r", "rz"],
                    "calibrated": ["cz", "r"],
                    "calibrations": 50,
                    "readout_qubits": 20,
                    "t1_qubits": 20,
                    "t2_qubits": 20,
                },
            ),
            ExternalFixture(
                name="iqm_emerald_20260714_205259.json",
                url="https://zenodo.org/api/records/23340620/files/ghz-benchmarking.zip/content",
                zip_member="ghz-benchmarking/normalized_results/iqm_emerald_20260714_205259.json",
                extract_path=("calibration", "device_properties"),
                sha256="7086e224d5886c2f862fb88ada3af0d35315de364b6ea50af744518c8ae1dcee",
                license="CC-BY-4.0",
                device="iqm_emerald",
                expected={
                    "id": "iqm_emerald",
                    "num_qubits": 55,
                    "active_qubits": 54,
                    "edges": 85,
                    "calibrated_at": None,
                    "gates": ["cz", "r", "rz"],
                    "calibrated": ["cz", "r"],
                    "calibrations": 139,
                    "readout_qubits": 54,
                    "t1_qubits": 54,
                    "t2_qubits": 53,
                },
            ),
        ),
    ),
    RealPayloadSlot(
        importer="ionq",
        promised_in="0.6.0",
        bundled_dir=FIXTURES / "ionq" / "real",
        external_fixtures=(
            ExternalFixture(
                name="qpu.forte-enterprise-1-characterization-data.json",
                url=(
                    "https://zenodo.org/api/records/21775462/files/"
                    "qpu.forte-enterprise-1-characterization-data.json/content"
                ),
                sha256="2dc1a8c83652694675f75465c4e4791d343491edfaacd707a82c5cb79c137f4b",
                license="CC-BY-4.0",
                listing={
                    "backend": "qpu.forte-enterprise-1",
                    "qubits": 36,
                    "supported_native_gates": ["gpi", "gpi2", "zz"],
                },
                expected={
                    "id": "ionq_forte-enterprise-1",
                    "num_qubits": 36,
                    "calibrated_at": "2025-04-28T00:00:00+00:00",
                    "gates": ["r", "reset", "rz", "rzz"],
                    "calibrated": ["r", "rzz"],
                },
            ),
        ),
    ),
    RealPayloadSlot(
        importer="iqm",
        promised_in=None,
        bundled_dir=FIXTURES / "iqm" / "real",
    ),
)


@dataclass(frozen=True)
class Payload:
    """One local payload on disk, either a folder or a flat JSON file."""

    vendor: Importer
    path: Path
    origin: str = "repo"

    @property
    def folder(self) -> Path:
        return self.path if self.path.is_dir() else self.path.parent

    @property
    def id(self) -> str:
        return f"{self.origin}:{self.vendor}/{self.path.name}"

    def load(self) -> nv.Profile:
        if self.path.is_dir():
            required = self.path / _REQUIRED[self.vendor]
            assert required.is_file(), f"{self.path} has no {_REQUIRED[self.vendor]}"
            return _FOLDER_IMPORTERS[self.vendor](self.path)
        return _FILE_IMPORTERS[self.vendor](self.path)

    def expected(self) -> dict[str, Any]:
        if self.path.is_dir():
            expect = self.path / "expect.json"
            return json.loads(expect.read_text(encoding="utf-8")) if expect.exists() else {}
        expect = self.path.parent / "expect.json"
        if not expect.exists():
            return {}
        table = json.loads(expect.read_text(encoding="utf-8"))
        entry = table.get(self.path.name, {})
        return dict(entry) if isinstance(entry, dict) else {}


def _iqm_folder(folder: Path) -> nv.Profile:
    architecture = folder / "architecture.json"
    return from_iqm(
        folder / "metrics.json",
        architecture=architecture if architecture.exists() else None,
        device=folder.name,
    )


def _rigetti_folder(folder: Path) -> nv.Profile:
    return from_rigetti(folder / "isa.json")


def _braket_folder(folder: Path) -> nv.Profile:
    return from_braket(folder / "properties.json", device=folder.name)


def _ionq_from_bytes(
    raw: bytes,
    *,
    source_url: str,
    listing: Mapping[str, Any] | None = None,
) -> nv.Profile:
    record = json.loads(raw.decode("utf-8"))
    meta = dict(listing) if listing is not None else {"backend": record["backend"]}
    return ionq_source.to_profile(
        record,
        meta,
        source_url=source_url,
        source_hash="sha256:" + hashlib.sha256(raw).hexdigest(),
    )


def _ionq_folder(folder: Path) -> nv.Profile:
    listing_path = folder / "listing.json"
    listing = (
        json.loads(listing_path.read_text(encoding="utf-8")) if listing_path.exists() else None
    )
    raw = (folder / "characterization.json").read_bytes()
    return _ionq_from_bytes(raw, source_url=str(folder / "characterization.json"), listing=listing)


def _iqm_file(path: Path) -> nv.Profile:
    return from_iqm(path, device=path.stem)


def _braket_file(path: Path) -> nv.Profile:
    return from_braket(path, device=path.stem)


def _ionq_file(path: Path) -> nv.Profile:
    return _ionq_from_bytes(path.read_bytes(), source_url=str(path))


_FOLDER_IMPORTERS: dict[Importer, Callable[[Path], nv.Profile]] = {
    "iqm": _iqm_folder,
    "rigetti": _rigetti_folder,
    "braket": _braket_folder,
    "ionq": _ionq_folder,
}
_FILE_IMPORTERS: dict[Importer, Callable[[Path], nv.Profile]] = {
    "iqm": _iqm_file,
    "rigetti": from_rigetti,
    "braket": _braket_file,
    "ionq": _ionq_file,
}


def _actual(profile: nv.Profile) -> dict[str, Any]:
    """The values that expect.json can pin, by key."""
    calibrated_at = profile.device.calibrated_at
    calibrated = sorted(
        {r.gate for r in profile.calibrations if r.avg_infidelity}
        | {name for name, spec in profile.gates.items() if spec.avg_infidelity}
    )
    edges = 0 if isinstance(profile.connectivity, str) else len(profile.connectivity.edges or ())
    return {
        "id": profile.id,
        "num_qubits": profile.device.num_qubits,
        "active_qubits": sum(1 for q in profile.qubits if not q.disabled),
        "edges": edges,
        "calibrated_at": calibrated_at.isoformat() if calibrated_at else None,
        "gates": sorted(profile.gates),
        "calibrated": calibrated,
        "calibrations": len(profile.calibrations),
        "readout_qubits": sum(1 for q in profile.qubits if q.readout is not None),
        "t1_qubits": sum(1 for q in profile.qubits if q.t1_us is not None),
        "t2_qubits": sum(1 for q in profile.qubits if q.t2_us is not None),
        "fingerprint": profile.fingerprint,
        "artifact_hash": profile.artifact_hash,
    }


def _has_readout(profile: nv.Profile) -> bool:
    return profile.readout is not None or any(q.readout is not None for q in profile.qubits)


def _ignored_entry(name: str) -> bool:
    return name.startswith((".", "_"))


def find_payloads(bases: list[tuple[Importer, Path, str]]) -> list[Payload]:
    """Every payload folder or flat JSON fixture in each (vendor, base folder, origin).

    This helper skips entries starting with ``.`` or ``_`` (including AppleDouble ``._`` files).
    ``expect.json`` holds expected values rather than a payload. A folder without its required
    file stays in the list so its test fails instead of skipping silently.
    """
    found: list[Payload] = []
    for vendor, base, origin in bases:
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if _ignored_entry(entry.name):
                continue
            if entry.is_dir():
                found.append(Payload(vendor, entry, origin))
            elif entry.is_file() and entry.suffix == ".json" and entry.name != "expect.json":
                found.append(Payload(vendor, entry, origin))
    return found


def validate_slot(slot: RealPayloadSlot, *, release: str = CURRENT_RELEASE) -> None:
    """Verify that a promised importer slot has at least one fixture and non-empty expectations."""
    local = find_payloads([(slot.importer, slot.bundled_dir, "repo")]) if slot.bundled_dir else []
    total = len(local) + len(slot.external_fixtures)
    if slot.promised_in == release:
        assert total > 0, f"promised {release} importer '{slot.importer}' has 0 real fixtures"
    for payload in local:
        expected = payload.expected()
        if slot.promised_in == release:
            assert expected, f"fixture {payload.id} has an empty expected-values map"
        unknown = set(expected) - _ACTUAL_KEYS
        assert not unknown, f"{payload.id} expect.json has unknown keys {sorted(unknown)}"
    for ext in slot.external_fixtures:
        assert _SHA256_RE.fullmatch(ext.sha256), f"{ext.name} has an invalid sha256"
        assert ext.url.startswith("https://"), f"{ext.name} URL must use https"
        assert ext.license, f"{ext.name} must record its license"
        assert ext.expected, f"external fixture {ext.name} has an empty expected-values map"
        unknown = set(ext.expected) - _ACTUAL_KEYS
        assert not unknown, f"{ext.name} expected map has unknown keys {sorted(unknown)}"


class _RemoteRangeFile:
    """Seekable HTTP Range reader so ZIP members fetch without downloading full archives."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "noisevault-ci/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
        self.pos = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "noisevault-ci/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
        self.pos += len(data)
        return data


def _fetch_external_bytes(fixture: ExternalFixture) -> bytes:
    if fixture.zip_member is not None:
        with zipfile.ZipFile(_RemoteRangeFile(fixture.url)) as archive:
            return archive.read(fixture.zip_member)
    req = urllib.request.Request(fixture.url, headers={"User-Agent": "noisevault-ci/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read()


def _load_external_fixture(
    importer: Importer,
    fixture: ExternalFixture,
    raw: bytes,
) -> nv.Profile:
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == fixture.sha256, f"{fixture.name} sha256 {digest} != pinned {fixture.sha256}"
    if importer == "braket":
        doc: Any = json.loads(raw.decode("utf-8"))
        for key in fixture.extract_path:
            doc = doc[key]
        return from_braket(doc, device=fixture.device or Path(fixture.name).stem)
    if importer == "ionq":
        return _ionq_from_bytes(raw, source_url=fixture.url, listing=fixture.listing)
    if importer == "rigetti":
        return from_rigetti(json.loads(raw.decode("utf-8")))
    raise AssertionError(f"unsupported external importer {importer!r}")


def _cached_external_path(importer: Importer, fixture: ExternalFixture) -> Path | None:
    for env_name in (CACHE_ENV, ENV):
        root = os.environ.get(env_name)
        if not root:
            continue
        candidate = Path(root) / importer / fixture.name
        if candidate.is_file():
            return candidate
    return None


def _bases() -> list[tuple[Importer, Path, str]]:
    bases: list[tuple[Importer, Path, str]] = [
        (slot.importer, slot.bundled_dir, "repo") for slot in SLOTS if slot.bundled_dir is not None
    ]
    private = os.environ.get(ENV)
    if private:
        bases += [(vendor, Path(private) / vendor, "private") for vendor in _REQUIRED]
    return bases


_EXTERNAL_FILES = frozenset(
    (slot.importer, ext.name) for slot in SLOTS for ext in slot.external_fixtures
)


def _local_payloads(bases: list[tuple[Importer, Path, str]]) -> list[Payload]:
    return [
        p
        for p in find_payloads(bases)
        if not (p.path.is_file() and (p.vendor, p.path.name) in _EXTERNAL_FILES)
    ]


PAYLOADS = _local_payloads(_bases())


def _cases() -> list[Any]:
    return [pytest.param(p, id=p.id) for p in PAYLOADS]


def _external_cases() -> list[Any]:
    return [
        pytest.param(slot.importer, ext, id=f"external:{slot.importer}/{ext.name}")
        for slot in SLOTS
        for ext in slot.external_fixtures
    ]


def test_all_four_importer_slots_exist_and_promised_slots_have_fixtures() -> None:
    assert [slot.importer for slot in SLOTS] == ["rigetti", "braket", "ionq", "iqm"]
    for slot in SLOTS:
        validate_slot(slot, release=CURRENT_RELEASE)
    rigetti_slot = next(s for s in SLOTS if s.importer == "rigetti")
    assert rigetti_slot.bundled_dir is not None
    bundled_rigetti = find_payloads([("rigetti", rigetti_slot.bundled_dir, "repo")])
    assert len(bundled_rigetti) == len(BUNDLED_RIGETTI_SHA256)
    assert all(p.expected() for p in bundled_rigetti)


def test_slot_gate_fails_when_promised_slot_has_no_fixtures(tmp_path: Path) -> None:
    empty_slot = RealPayloadSlot(importer="rigetti", promised_in="0.6.0", bundled_dir=tmp_path)
    with pytest.raises(AssertionError, match="has 0 real fixtures"):
        validate_slot(empty_slot, release="0.6.0")


def test_slot_gate_fails_when_expected_values_map_is_empty(tmp_path: Path) -> None:
    (tmp_path / "sample.json").write_bytes((FIXTURES / "rigetti" / "cepheus_isa.json").read_bytes())
    slot = RealPayloadSlot(importer="rigetti", promised_in="0.6.0", bundled_dir=tmp_path)
    with pytest.raises(AssertionError, match="empty expected-values map"):
        validate_slot(slot, release="0.6.0")


@pytest.mark.parametrize("payload", _cases())
def test_a_real_payload_imports_with_data(payload: Payload) -> None:
    profile = payload.load()
    assert _actual(profile)["calibrated"], "no gate has a calibrated record"
    assert _has_readout(profile), "profile has no readout error"


@pytest.mark.parametrize("payload", _cases())
def test_a_real_payload_keeps_its_expected_values(payload: Payload) -> None:
    expected = payload.expected()
    if payload.origin == "repo":
        assert expected, f"{payload.id} has no expected values in expect.json"
    actual = _actual(payload.load())
    unknown = set(expected) - set(actual)
    assert not unknown, f"expect.json has unknown keys {sorted(unknown)}"
    assert {key: actual[key] for key in expected} == expected


@pytest.mark.parametrize("payload", _cases())
def test_a_real_payload_passes_nv_check(payload: Payload) -> None:
    result = payload.load().check()
    if not result.frameworks:
        pytest.skip("no framework is installed, so nv check runs nothing")
    assert result.passed, result.summary()


@pytest.mark.parametrize(
    ("filename", "expected_sha256"),
    sorted(BUNDLED_RIGETTI_SHA256.items()),
)
def test_bundled_rigetti_fixtures_match_raw_isa_numbers(
    filename: str, expected_sha256: str
) -> None:
    """Verify bundled Rigetti ISA hashes and numeric fields directly against raw JSON."""
    path = FIXTURES / "rigetti" / "real" / filename
    raw_bytes = path.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == expected_sha256
    raw = json.loads(raw_bytes.decode("utf-8"))
    profile = from_rigetti(path)

    ops = {op["name"]: op["sites"] for op in raw["instructions"]}
    benches = {b["name"]: b["sites"] for b in raw["benchmarks"]}

    raw_ro = {
        site["node_ids"][0]: 1.0 - c["value"]
        for site in ops.get("MEASURE", [])
        for c in site.get("characteristics", [])
        if c["name"] == "fRO"
    }
    prof_ro = {q.index: q.readout.error for q in profile.qubits if q.readout is not None}
    assert set(raw_ro) == set(prof_ro)
    assert all(math.isclose(raw_ro[q], prof_ro[q], abs_tol=1e-12) for q in raw_ro)

    raw_t1 = {
        site["node_ids"][0]: c["value"] * 1e6
        for site in benches.get("FreeInversionRecovery", [])
        for c in site.get("characteristics", [])
        if c["name"] == "T1"
    }
    prof_t1 = {q.index: q.t1_us for q in profile.qubits if q.t1_us is not None}
    assert set(raw_t1) == set(prof_t1)
    assert all(math.isclose(raw_t1[q], prof_t1[q], rel_tol=1e-9, abs_tol=1e-9) for q in raw_t1)

    raw_t2 = {
        site["node_ids"][0]: c["value"] * 1e6
        for site in benches.get("FreeInductionDecay", [])
        for c in site.get("characteristics", [])
        if c["name"] == "T2"
    }
    prof_t2 = {q.index: q.t2_us for q in profile.qubits if q.t2_us is not None}
    assert set(raw_t2) == set(prof_t2)
    assert all(math.isclose(raw_t2[q], prof_t2[q], rel_tol=1e-9, abs_tol=1e-9) for q in raw_t2)

    raw_rx = {
        site["node_ids"][0]: 1.0 - c["value"]
        for site in benches.get("randomized_benchmark_1q", [])
        for c in site.get("characteristics", [])
        if c["name"] == "fRB"
    }
    prof_rx = {
        r.qubits[0]: r.avg_infidelity
        for r in profile.calibrations
        if r.gate == "rx" and r.avg_infidelity is not None
    }
    assert set(raw_rx) == set(prof_rx)
    assert all(math.isclose(raw_rx[q], prof_rx[q], abs_tol=1e-11) for q in raw_rx)

    raw_cz = {
        tuple(sorted(site["node_ids"])): 1.0 - c["value"]
        for site in ops.get("CZ", [])
        for c in site.get("characteristics", [])
        if c["name"] == "fCZ"
    }
    prof_cz = {
        tuple(sorted(r.qubits)): r.avg_infidelity
        for r in profile.calibrations
        if r.gate == "cz" and r.avg_infidelity is not None
    }
    assert set(raw_cz) == set(prof_cz)
    assert all(math.isclose(raw_cz[e], prof_cz[e], abs_tol=1e-11) for e in raw_cz)


@pytest.mark.parametrize(("importer", "fixture"), _external_cases())
def test_external_real_payload_imports_when_cached_or_fetched(
    importer: Importer, fixture: ExternalFixture
) -> None:
    cached = _cached_external_path(importer, fixture)
    if cached is not None:
        raw = cached.read_bytes()
    elif os.environ.get(FETCH_ENV) == "1":
        raw = _fetch_external_bytes(fixture)
        cache_root = os.environ.get(CACHE_ENV)
        if cache_root:
            target = Path(cache_root) / importer / fixture.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    else:
        pytest.skip(
            f"offline test skips network fetch for {fixture.name} "
            f"(cache in {CACHE_ENV} or set {FETCH_ENV}=1)"
        )

    profile = _load_external_fixture(importer, fixture, raw)
    actual = _actual(profile)
    assert actual["calibrated"], f"{fixture.name} has no calibrated gate"
    assert _has_readout(profile), f"{fixture.name} has no readout error"
    assert {key: actual[key] for key in fixture.expected} == dict(fixture.expected)
    result = profile.check()
    if result.frameworks:
        assert result.passed, result.summary()


def test_external_fixture_loader_verifies_sha256_and_imports_from_cache() -> None:
    raw = (FIXTURES / "braket" / "iqm_garnet_run.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    good = ExternalFixture(
        name="iqm_garnet_run.json",
        url="https://example.invalid/iqm_garnet_run.json",
        sha256=digest,
        license="CC-BY-4.0",
        device="iqm_garnet",
        expected={"id": "iqm_garnet", "calibrated": ["cz", "r"]},
    )
    profile = _load_external_fixture("braket", good, raw)
    actual = _actual(profile)
    assert {key: actual[key] for key in good.expected} == dict(good.expected)

    bad = ExternalFixture(
        name="iqm_garnet_run.json",
        url="https://example.invalid/iqm_garnet_run.json",
        sha256="0" * 64,
        license="CC-BY-4.0",
        expected={"id": "iqm_garnet"},
    )
    with pytest.raises(AssertionError, match="sha256"):
        _load_external_fixture("braket", bad, raw)


def test_the_private_folder_exists() -> None:
    private = os.environ.get(ENV)
    if private is None:
        pytest.skip(f"{ENV} is not set")
    assert Path(private).is_dir(), f"{ENV} names {private}, which is not a folder"


def test_the_layout_finds_payload_folders_and_flat_files_and_ignores_appledouble(
    tmp_path: Path,
) -> None:
    for folder in ("iqm/garnet-2026-11-01", "rigetti/ankaa-3", "iqm/_notes", "braket/._hidden"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "iqm" / "README.md").write_text("")
    (tmp_path / "rigetti" / "aspen.json").write_text("{}")
    (tmp_path / "rigetti" / "._aspen.json").write_text("{}")
    (tmp_path / "rigetti" / "expect.json").write_text("{}")
    bases: list[tuple[Importer, Path, str]] = [
        ("iqm", tmp_path / "iqm", "repo"),
        ("rigetti", tmp_path / "rigetti", "private"),
        ("braket", tmp_path / "braket", "private"),
    ]
    assert [p.id for p in find_payloads(bases)] == [
        "repo:iqm/garnet-2026-11-01",
        "private:rigetti/ankaa-3",
        "private:rigetti/aspen.json",
    ]
    cached_ext = tmp_path / "braket" / "iqm_garnet_20260714_083356.json"
    cached_ext.write_text("{}")
    assert [p.id for p in _local_payloads(bases)] == [
        "repo:iqm/garnet-2026-11-01",
        "private:rigetti/ankaa-3",
        "private:rigetti/aspen.json",
    ]


def test_a_payload_folder_without_its_file_fails_its_test(tmp_path: Path) -> None:
    (tmp_path / "ankaa-3").mkdir()
    (tmp_path / "ankaa-3" / "ankaa.json").write_text("{}")
    (payload,) = find_payloads([("rigetti", tmp_path, "repo")])
    with pytest.raises(AssertionError, match="has no isa.json"):
        test_a_real_payload_imports_with_data(payload)


def test_the_synthetic_fixtures_pass_the_real_payload_checks(tmp_path: Path) -> None:
    """The checks accept payloads of all four documented shapes and detect changed values."""
    iqm = tmp_path / "iqm" / "synthetic"
    rigetti = tmp_path / "rigetti" / "synthetic"
    braket = tmp_path / "braket" / "synthetic"
    ionq = tmp_path / "ionq" / "synthetic"
    for folder in (iqm, rigetti, braket, ionq):
        folder.mkdir(parents=True)

    (iqm / "metrics.json").write_bytes((FIXTURES / "iqm" / "metrics.json").read_bytes())
    (rigetti / "isa.json").write_bytes((FIXTURES / "rigetti" / "cepheus_isa.json").read_bytes())
    (braket / "properties.json").write_bytes(
        (FIXTURES / "braket" / "iqm_garnet_run.json").read_bytes()
    )

    replies = json.loads((FIXTURES / "ionq" / "responses.json").read_text(encoding="utf-8"))
    listing = replies["https://api.ionq.co/v0.4/backends"][0]
    record = next(
        rec
        for key, value in replies.items()
        if "characterizations" in key and isinstance(value, dict)
        for rec in (value.get("characterizations") or [])
        if rec.get("fidelity")
        and rec["fidelity"].get("1q")
        and (rec["fidelity"]["1q"].get("median") or 0) > 0.99
    )
    (ionq / "characterization.json").write_text(json.dumps(record), encoding="utf-8")
    (ionq / "listing.json").write_text(json.dumps(listing), encoding="utf-8")

    payloads = find_payloads(
        [
            ("iqm", iqm.parent, "repo"),
            ("rigetti", rigetti.parent, "repo"),
            ("braket", braket.parent, "repo"),
            ("ionq", ionq.parent, "repo"),
        ]
    )
    assert len(payloads) == 4
    for payload in payloads:
        profile = payload.load()
        expected = _actual(profile)
        if profile.provenance.retrieved_at is not None:
            expected.pop("artifact_hash", None)
        (payload.folder / "expect.json").write_text(json.dumps(expected), encoding="utf-8")
        test_a_real_payload_imports_with_data(payload)
        test_a_real_payload_keeps_its_expected_values(payload)

    (iqm / "expect.json").write_text(json.dumps({"fingerprint": "0" * 64}), encoding="utf-8")
    with pytest.raises(AssertionError):
        test_a_real_payload_keeps_its_expected_values(payloads[0])
