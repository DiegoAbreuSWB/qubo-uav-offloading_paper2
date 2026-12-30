from __future__ import annotations

import importlib
import inspect
import sys
import traceback
from pathlib import Path


def main() -> int:
    test_dir = Path("tests")
    failures = 0
    tests_run = 0
    for path in sorted(test_dir.rglob("test_*.py")):
        module_name = ".".join(path.with_suffix("").parts)
        module = importlib.import_module(module_name)
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            tests_run += 1
            try:
                fn()
                print(f"PASS {module_name}.{name}")
            except Exception:
                failures += 1
                print(f"FAIL {module_name}.{name}")
                traceback.print_exc()
    print(f"tests_run={tests_run} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
