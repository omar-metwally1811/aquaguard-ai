"""
Run every test suite in tests/ and print a summary.
    .venv/bin/python run_tests.py
Exit code 0 = all passed (useful for scripts / CI).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = ["test_preprocessing.py", "test_model.py", "test_explainability.py",
          "test_prediction.py", "test_app.py", "test_cases.py"]

failed = []
start = time.time()
for suite in SUITES:
    t = time.time()
    proc = subprocess.run([sys.executable, str(ROOT / "tests" / suite)], cwd=ROOT,
                          capture_output=True, text=True)
    summary = next((l for l in proc.stdout.splitlines() if "tests passed" in l or "checks passed" in l), "")
    status = "OK  " if proc.returncode == 0 else "FAIL"
    print(f"[{status}] {suite:<26} {summary:<22} ({time.time() - t:.1f}s)")
    if proc.returncode != 0:
        failed.append(suite)
        print(proc.stdout[-1500:], proc.stderr[-3000:], sep="\n")

print(f"\n{len(SUITES) - len(failed)}/{len(SUITES)} suites passed in {time.time() - start:.0f}s")
sys.exit(1 if failed else 0)
