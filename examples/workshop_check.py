"""Check a workshop computer offline, then run the two held-out exercises.

Keep this script in the same folder as kingston-simulated.counts.json and
kingston-suite-simulated.counts.json, and run it from any folder. It needs the core
noisevault package only, with no simulator framework, account or network.

Exercise 1 splits the shots of each circuit in two. The fit sees one half, and the score uses
the other half. Exercise 2 fits on the train circuits of a suite and scores circuits that the
fit never saw. Each exercise prints the held-out log gain, the worst error in the probability
of an ideal result and the training mismatch.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np

import noisevault as nv
from noisevault.compare import Comparison, FactorResult
from noisevault.counts import MeasuredCounts, load_counts
from noisevault.errors import NoiseVaultError
from noisevault.profile import ErrorFactor
from noisevault.score import Forecast, paired
from noisevault.suite import ideal_result, role

HERE = Path(__file__).resolve().parent
PROFILE = "ibm_kingston@2026-04-15"
FINGERPRINT = "nv:609c845ed934"
# The counts digest of each file. A digest ignores line ends and spaces, so a copy with other
# line ends passes.
FILES = {
    "kingston-simulated.counts.json": (
        "sha256:b1b70f9026116b40864b8b74b97b707986c1ce9cc73523828e926e3a6e5923c5"
    ),
    "kingston-suite-simulated.counts.json": (
        "sha256:39e4adb7c25d344c04c4baecccb48482ddfe24e3ba12eb8f1e9b73a35ad28739"
    ),
}


def short(digest: str) -> str:
    return digest[:19]


def worst_ideal_error(forecast: Forecast, counts: MeasuredCounts) -> tuple[float, str] | None:
    """The largest difference between the measured and the forecast probability of the one
    ideal result of a circuit, and the circuit name. None when no circuit has one ideal result.
    """
    worst = None
    for circuit, scored in zip(counts.circuits, forecast.circuits, strict=True):
        try:
            ideal = ideal_result(circuit)
        except NoiseVaultError:
            continue
        index = int(ideal, 2)
        measured = circuit.vector()[index] / circuit.shots
        error = abs(float(measured - scored.probabilities[index]))
        if worst is None or error > worst[0]:
            worst = (error, circuit.name)
    return worst


def environment() -> tuple[nv.Profile, dict[str, MeasuredCounts]]:
    print("environment")
    print(
        f"  python {platform.python_version()}, noisevault {nv.__version__}, numpy {np.__version__}"
    )
    base = nv.load(PROFILE, expect=FINGERPRINT)
    print(f"  profile {PROFILE} {base.short_fingerprint}")
    found = {}
    for name, expected in FILES.items():
        path = HERE / name
        if not path.is_file():
            sys.exit(f"error: {name} is missing. Put it in {HERE}")
        counts = load_counts(path)
        if counts.sha256 != expected:
            sys.exit(f"error: {name} has the digest {short(counts.sha256)}, not {short(expected)}")
        print(f"  {name} {short(counts.sha256)} ok")
        found[name] = counts
    return base, found


def factor(result: FactorResult) -> str:
    return f"x{result.factor:.3g}" if isinstance(result, ErrorFactor) else "not identified"


def report(comparison: Comparison, log_gain: float, worst: tuple[float, str] | None) -> None:
    print(f"  gate factor {factor(comparison.gates)}, readout factor {factor(comparison.readout)}")
    print(f"  training mismatch p = {comparison.p_value:.2g}")
    print(f"  held-out log gain {log_gain:+.5f} nats per shot")
    if worst is None:
        print("  worst ideal-result error unavailable")
    else:
        print(f"  worst ideal-result error {worst[0]:.4f} on {worst[1]}")


def shot_split(base: nv.Profile, data: MeasuredCounts) -> None:
    print()
    print("exercise 1: shot split, new shots of the same circuits")
    train, test = data.split(0.5, seed=1)
    comparison = base.compare(train)
    fit = comparison.fitted_profile()
    result = paired(fit.score(test), base.score(test))
    worst = worst_ideal_error(fit.score(test), test)
    print(f"  train {short(train.sha256)}, test {short(test.sha256)}")
    report(comparison, result.log.difference, worst)
    reused = paired(fit.score(train), base.score(train))
    print(
        f"  on its own training shots: log gain {reused.log.difference:+.5f},"
        f" p-value {reused.log.p_value}, reason {reused.log.reason}"
    )


def suite_split(base: nv.Profile, data: MeasuredCounts) -> None:
    print()
    print("exercise 2: suite split, circuits that the fit never saw")
    comparison = base.compare(data)
    held = comparison.held_out
    assert held is not None and held.log_gain is not None
    for wanted in ("train", "test_near", "test_far"):
        names = [c.name for c in data.circuits if role(c.name) == wanted]
        print(f"  {wanted}: {', '.join(names)}")
    worst = None
    if held.worst_ideal_error is not None and held.worst_ideal_circuit is not None:
        worst = (held.worst_ideal_error, held.worst_ideal_circuit)
    report(comparison, held.log_gain, worst)


def main() -> None:
    base, found = environment()
    shot_split(base, found["kingston-simulated.counts.json"])
    suite_split(base, found["kingston-suite-simulated.counts.json"])
    print()
    print("workshop check passed")


if __name__ == "__main__":
    main()
