# Contributing

Bug reports, new data sources, and fixes are welcome.
Open an issue before starting work larger than a small fix so we can align on the design.

## Set up

NoiseVault uses [uv](https://docs.astral.sh/uv/) for local development.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
```

The `dev` extra installs every framework extra, PyMatching, pytest, ruff, and build.

## Run the tests

```bash
pytest                                 # missing frameworks skip
NOISEVAULT_REQUIRE_ALL=1 pytest        # a missing framework fails instead of skipping
NOISEVAULT_NETWORK=1 pytest -m network # tests that reach live calibration endpoints
ruff check .
ruff format --check .
```

- `NOISEVAULT_REQUIRE_ALL=1` ensures a full environment runs every test, matching the full CI job.
- Network tests carry `@pytest.mark.network` and skip unless `NOISEVAULT_NETWORK=1` is set. All other tests run offline on saved fixtures.
- The `vault` fixture in `tests/conftest.py` isolates every test from `~/.noisevault`.

`tests/test_examples.py` executes every script in `examples/` and every Python block in `docs/`.
`examples/compare_devices.py` needs matplotlib, and `examples/mitigation_zne.py` needs Mitiq and `ply` (Python up to 3.12).

```bash
uv run --no-project --python 3.12 --with-editable '.[dev]' --with matplotlib --with 'mitiq>=1.2' \
  --with ply python -m pytest tests/test_examples.py
```

`--no-project` runs that check in a temporary environment without modifying `.venv`.

## Style

- Write small typed functions, prefer data structures over branching, and comment only non-obvious reasons.
- Keep optional framework and source imports inside their modules so core installs import cleanly.
- Raise `NoiseVaultError` subclasses with a clear message and actionable `hint=` for expected failures.
- Assert observable behavior in tests so each test fails when its target defect returns.
- Write docs in plain, concrete sentences with no colons, semicolons, exclamation marks, or em dashes in prose. Keep every `python` fence in `README.md` and `docs/*.md` runnable offline with printed output, and use `text` fences for pseudocode.
- Line length is 100 characters, formatted by `ruff format`.

## Add a data source

Follow [Add a source](docs/data-sources.md#add-a-source).
Set `provenance.redistributable` to `"yes"` only when the upstream license allows redistribution, because only `"yes"` profiles can enter the bundle.

## Add a framework export

1. Create `src/noisevault/frameworks/<name>.py` with `to_<name>(profile, *, layout=None, unknown_gates="typical", ...)`, raising `ImportError` naming the extra if the framework is absent.
2. Map qubits with `noisevault.layout.normalize_layout` and fetch channels with `noisevault.conversion.resolve_op` and `idle_channel`.
3. Build `.report` via `Report.start(...)` and `report.record_effects(profile.effects)`, marking exact, approximated, omitted, and unknown items.
4. Return the framework's native object with `.report` and `.profile` attached.
5. Add `Profile.to_<name>` in `src/noisevault/profile.py`, an extra in `pyproject.toml`, and a runner in `src/noisevault/check.py`.
6. Test against `noisevault.reference.probabilities` to `1e-9` TVD across every bundled technology, including reversed operands, non-contiguous layouts, and asymmetric readout.
7. Document the export in [docs/frameworks.md](docs/frameworks.md).

## Add or update a bundled profile

1. Verify the source has an open license and returns the profile from `bundled_profiles()`.
2. Rebuild the catalog and `NOTICE`, then verify determinism.

   ```bash
   python scripts/build_catalog.py
   python scripts/build_catalog.py --check   # prints "up to date"
   ```

3. Commit `src/noisevault/data/profiles/` and `NOTICE` together, keeping the wheel under 3 MB.

After changing Pydantic models in `src/noisevault/profile.py`, regenerate the JSON Schema.

```bash
nv schema > docs/schema/profile-1.0.json
```

## Release

1. Update `version` in `pyproject.toml` and `__version__` in `src/noisevault/__init__.py`.
2. Add a dated `## X.Y.Z (YYYY-MM-DD)` section to `CHANGELOG.md`, and update `version` and `date-released` in `CITATION.cff`.
3. Regenerate the catalog, the terminal images, and the command output in `README.md`.

   ```bash
   python scripts/build_catalog.py    # with the qiskit-ibm-runtime release named in the bundle
   python tests/test_readme.py
   ```

   Set the new version by hand in the `sim.report.summary()` output of `README.md`.

   Do not regenerate the counts files in `examples/` and `tests/fixtures/compare/` for a new version.
   They are frozen data from NoiseVault 0.5.0, and the tests compare every field except the recorded version with a new simulation.

4. Merge to `main` after CI passes, then tag and push (`git tag v0.6.0 && git push origin v0.6.0`).

Pushing the tag triggers `.github/workflows/release.yml`, which checks the version, builds wheel and sdist artifacts, and creates a GitHub release from `CHANGELOG.md`.
Tagging does not upload to PyPI.
To publish to PyPI, trigger the workflow manually on that tag using the repository's `pypi` trusted publisher (`dvgyl/noisevault`, `release.yml`).

### Regenerate the frozen counts files

Regenerate these files only when the simulated counts themselves change, for example after a change to the circuits of `plan` or to the counts format.

1. Set `SAVED_CLIENT` in `tests/conftest.py` to `noisevault X.Y.Z simulate` with the current version. The scripts refuse to replace a file before this step.
2. Run the scripts.

   ```bash
   python tests/test_compare.py    # examples/
   python tests/test_cli.py        # tests/fixtures/compare/
   python tests/test_readme.py     # README.md
   ```

3. Search the repository for the old digests, and update `examples/workshop_check.py`, the tests, and the docs.

## Website

`site/index.html` is the website template, built into `_site/` from bundled profiles and live `nv show` and `nv cite` output.

```bash
python scripts/build_site.py
```

The build fails if any displayed number drifts from the catalog.
Pushes to `main` run the Website workflow and publish to GitHub Pages.
