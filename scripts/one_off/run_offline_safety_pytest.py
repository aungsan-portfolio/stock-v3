"""Offline-only pytest wrapper for the stock-v3 isolated safety review worktree.

Run it from the isolated worktree directory (not the production bot folder):
    python "%USERPROFILE%\\Downloads\\run_offline_safety_pytest.py"

This intentionally blocks sockets in the pytest process and ordinary child
Python processes, strips broker/API credentials from the child environment,
and runs pytest only (not bot executables). It is a regression aid, NOT proof
of live/paper broker correctness or a hermetic OS-level sandbox.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile


GUARD_SOURCE = '''# Automatically imported by Python during startup via PYTHONPATH.
import socket


def _deny_network(*args, **kwargs):
    raise RuntimeError("OFFLINE_NETWORK_BLOCKED_BY_SAFETY_TEST_RUNNER")

socket.socket.connect = _deny_network
socket.socket.connect_ex = _deny_network
socket.create_connection = _deny_network
socket.socket.sendto = _deny_network
socket.getaddrinfo = _deny_network
'''


def main() -> int:
    root = Path.cwd().resolve()
    if not (root / "tests" / "conftest.py").is_file():
        print("ERROR: Run inside the isolated stock-v3 worktree (tests/conftest.py missing).")
        return 2
    if "stock-v3-safety-review" not in root.name.lower():
        print("ERROR: Refusing to run outside a stock-v3-safety-review worktree.")
        return 2
    with tempfile.TemporaryDirectory(prefix="stock_v3_network_guard_") as tmp:
        guarddir = Path(tmp)
        (guarddir / "sitecustomize.py").write_text(GUARD_SOURCE, encoding="utf-8")
        env = dict(os.environ)
        secret_prefixes = (
            "APCA_", "DAYTRADE_APCA_", "SWING_APCA_", "ALPACA_",
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "BASE_TEN_",
            "BASETEN_", "IBKR_", "POLYGON_API_KEY", "FINNHUB_API_KEY",
        )
        for key in tuple(env):
            if key.upper().startswith(secret_prefixes):
                env.pop(key, None)
        env["APCA_API_BASE_URL"] = "https://paper-api.alpaca.markets"
        env["TEST_RUNNING"] = "1"
        env["OFFLINE_SAFETY_TEST"] = "1"
        previous = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            v for v in (str(guarddir), str(root), previous) if v
        )

        # Confirm the child Python interpreter actually imports the guard.
        probe = subprocess.run(
            [sys.executable, "-c", "import socket; socket.create_connection(('127.0.0.1', 9999))"],
            env=env, cwd=root, capture_output=True, text=True, timeout=12,
        )
        if "OFFLINE_NETWORK_BLOCKED_BY_SAFETY_TEST_RUNNER" not in probe.stderr:
            print("ERROR: Child Python socket guard failed its self-test. Aborting.")
            print(probe.stderr[-1200:])
            return 3
        print("PASS: Child-Python network-block self-test", flush=True)

        if "--check-only" in sys.argv:
            print("No pytest tests run (--check-only).")
            return 0

        # Explicitly exclude manual tests; subprocesses ordinarily inherit the
        # guard via PYTHONPATH but this is not a kernel-level network sandbox.
        args = [
            sys.executable, "-m", "pytest", "-q", "tests",
            "--ignore=tests/manual", "-o", "addopts=", "--tb=short",
            "--maxfail=20", "-p", "no:cacheprovider",
        ]
        log = root / "safety_full_regression_offline.log"
        print("Running isolated full regression with network disabled in Python processes.")
        print(f"Output log: {log}", flush=True)
        with log.open("w", encoding="utf-8", errors="replace") as stream:
            try:
                completed = subprocess.run(
                    args, env=env, cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                    timeout=1800,
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                print("Regression timed out after 30 minutes; still NO-GO.")
                code = 124
        print(f"Pytest exit code: {code}")
        if log.exists():
            print("---------- Last 45 log lines ----------")
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]:
                print(line)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
