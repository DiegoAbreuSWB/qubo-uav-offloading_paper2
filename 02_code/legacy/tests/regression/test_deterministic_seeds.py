"""Two production scripts derive a seed offset from an explicit,
reproducible NAME -> int offset table -- not Python's built-in hash() of
a string, which CPython randomizes between process invocations by
default (PYTHONHASHSEED), specifically to prevent hash-based algorithmic
attacks. A hash()-derived offset, and every seed derived from it, would
not be reproducible across independent runs of the same script with the
same nominal seed, even though nothing about the *code* would look
non-deterministic within a single run.

Three tests, matching three reproducibility properties:
  A) no production script (or test file) calls the builtin hash() at all
     -- parsed via ast, not grepped, so this file's own docstring/comments
     mentioning the substring "hash(" cannot false-positive against
     itself.
  B) the offset tables give the IDENTICAL value across two independent
     `python` process invocations -- the property a hash()-derived offset
     would lack.
  C) run_instance() (the noise battery's per-instance entry point) is a
     pure function of (config, seed, profile) -- same inputs, same
     output dict, called twice in-process.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Every production script that derives randomness from a seed, so a
# regression (e.g. a new script reintroducing hash()) is caught.
PRODUCTION_SCRIPTS = [
    ROOT / name
    for name in [
        "run_all_experiments.py",
        "run_unit_tests.py",
        "run_article_extended_experiments.py",
        "additional_experiments.py",
        "heterogeneous_duration_experiments.py",
        "non_adversarial_experiments.py",
        "run_noisy_fake_backend_experiments.py",
        "scalability_experiments.py",
        "run_qiskit_compact_conflict_battery.py",
        "run_qiskit_conflict_sanity_check.py",
        "qubo_builder.py",
        "compact_conflict_qubo.py",
        "generate_manuscript_tables.py",
        "penalty_resensitivity_sweep.py",
    ]
]


def _bare_builtin_hash_call_lines(path: Path) -> list[int]:
    """Line numbers of AST Call nodes that invoke the bare `hash` name
    (the builtin) -- not `x.hash(...)` (an attribute/method call), and not
    any textual occurrence of "hash(" inside a string or comment."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash"
    ]


def test_no_production_script_uses_builtin_hash_for_seeds():
    offenders = {}
    for path in PRODUCTION_SCRIPTS:
        assert path.exists(), f"expected production script missing: {path}"
        hits = _bare_builtin_hash_call_lines(path)
        if hits:
            offenders[str(path.relative_to(ROOT))] = hits
    assert not offenders, (
        "builtin hash() used in production scripts -- not reproducible "
        f"across independent process runs: {offenders}"
    )


def test_no_test_file_uses_builtin_hash_either():
    offenders = {}
    for path in (ROOT / "tests").rglob("test_*.py"):
        hits = _bare_builtin_hash_call_lines(path)
        if hits:
            offenders[str(path.relative_to(ROOT))] = hits
    assert not offenders, f"builtin hash() used in test files: {offenders}"


_OFFSET_PROBE = (
    "import penalty_resensitivity_sweep as p;"
    "import run_noisy_fake_backend_experiments as n;"
    "print(p.SCENARIO_SEED_OFFSETS['overload_medium']);"
    "print(n.PROFILE_SEED_OFFSETS['ibm_fake_osprey_433_like_high_noise'])"
)


def _run_offset_probe() -> str:
    result = subprocess.run(
        [sys.executable, "-c", _OFFSET_PROBE],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_seed_offsets_are_identical_across_independent_python_processes():
    run_a = _run_offset_probe()
    run_b = _run_offset_probe()
    assert run_a == run_b == "3000\n4000\n"


def test_noisy_run_instance_is_reproducible_for_a_fixed_config_seed_and_profile():
    import run_noisy_fake_backend_experiments as noisy

    config = noisy.CONFIGS[0]
    profile = noisy.PROFILES[1]
    row_a = noisy.run_instance(config, seed=90_000, profile=profile)
    row_b = noisy.run_instance(config, seed=90_000, profile=profile)
    assert row_a == row_b
