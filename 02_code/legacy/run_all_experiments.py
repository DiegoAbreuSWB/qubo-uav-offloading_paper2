"""Single entry point to reproduce the manuscript's experiments.

    .venv_qiskit\\Scripts\\python.exe run_all_experiments.py
    .venv_qiskit\\Scripts\\python.exe run_all_experiments.py --include-slow
    .venv_qiskit\\Scripts\\python.exe run_unit_tests.py

Default run reproduces every table/figure in the manuscript EXCEPT the
scalability battery (~40 minutes, N up to 1000) and the QAOA fake-backend
batteries (real Qiskit circuit simulation, several minutes); pass
--include-slow to also run those. Each stage is a plain `python
script.py` subprocess -- identical to running the scripts individually,
just sequenced and logged with timing and a manifest (experiment_id, git
commit, timestamp, config, seed, software versions).

Stages, in dependency order:
  1. run_article_extended_experiments.py  (main 7-scenario battery; must
     run before additional_experiments.py, which reads its output CSV)
  2. additional_experiments.py            (statistics, exact/MILP
     validation, overload/cloud-relief, figures)
  3. heterogeneous_duration_experiments.py
  4. non_adversarial_experiments.py
  5. run_noisy_fake_backend_experiments.py (classical parametric noise
     stress test -- no qiskit import, always fast)
  [--include-slow only:]
  6. scalability_experiments.py
  7. run_qiskit_compact_conflict_battery.py
  8. run_qiskit_conflict_sanity_check.py
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FAST_STAGES = [
    "run_article_extended_experiments.py",
    "additional_experiments.py",
    "heterogeneous_duration_experiments.py",
    "non_adversarial_experiments.py",
    "run_noisy_fake_backend_experiments.py",
]
SLOW_STAGES = [
    "scalability_experiments.py",
    "run_qiskit_compact_conflict_battery.py",
    "run_qiskit_conflict_sanity_check.py",
]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown (git unavailable)"


def package_versions() -> dict[str, str]:
    versions = {}
    for name in ("numpy", "scipy", "qiskit", "qiskit_aer"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def run_stage(script: str) -> dict:
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    elapsed = time.perf_counter() - start
    return {"script": script, "returncode": result.returncode, "elapsed_s": round(elapsed, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-slow", action="store_true", help="also run scalability + QAOA batteries")
    args = parser.parse_args()

    stages = FAST_STAGES + (SLOW_STAGES if args.include_slow else [])
    manifest = {
        "experiment_id": f"audit_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions(),
        "stages_planned": stages,
        "stages_run": [],
    }

    print(f"Reproducibility run {manifest['experiment_id']} (commit {manifest['git_commit'][:12]})")
    for script in stages:
        print(f"--- {script} ---")
        outcome = run_stage(script)
        manifest["stages_run"].append(outcome)
        if outcome["returncode"] != 0:
            print(f"STAGE FAILED: {script} (exit {outcome['returncode']}) -- stopping.")
            break
        print(f"{script} finished in {outcome['elapsed_s']:.1f}s")

    manifest_path = ROOT / "reports" / f"{manifest['experiment_id']}_manifest.json"
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written to {manifest_path}")

    failed = any(s["returncode"] != 0 for s in manifest["stages_run"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
