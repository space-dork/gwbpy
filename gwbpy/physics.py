"""
gwbpy.physics

Bridges Blender's Python to the separate physics environment (pyseobnr on
Python 3.11), located at ~/.gwbpy/dynamics-env.

On Linux/macOS the environment's Python is called directly. On Windows,
Blender runs natively while the environment lives inside WSL, so calls go
through wsl.exe, using the default WSL distribution (override with the
GWBPY_WSL_DISTRO environment variable).
"""

import os
import re
import subprocess
import sys
import tempfile
import numpy as np

WORKER_DIR = os.path.join(os.path.dirname(__file__), "workers")
IS_WINDOWS = sys.platform == "win32"

ENV_PYTHON_REL = ".gwbpy/dynamics-env/bin/python"

_python_cache = None


def _wsl_prefix() -> list:
    distro = os.environ.get("GWBPY_WSL_DISTRO")
    return ["wsl.exe", "-d", distro] if distro else ["wsl.exe"]


def _to_wsl_path(path: str) -> str:
    """Convert a Windows path (drive letter or \\\\wsl$ share) to the path
    WSL itself sees. Returns the input unchanged if it isn't a Windows path."""
    m = re.match(r"^\\\\wsl(?:\$|\.localhost)\\[^\\]+\\(.*)$", path)
    if m:
        return "/" + m.group(1).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):\\(.*)$", path)
    if m:
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return path


def _find_env_python() -> str:
    """Locate the physics environment's Python (inside WSL on Windows)."""
    global _python_cache
    if _python_cache:
        return _python_cache

    if IS_WINDOWS:
        res = subprocess.run(
            _wsl_prefix() + ["-e", "sh", "-c", "echo $HOME"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120,
        )
        home = res.stdout.strip()
        if res.returncode != 0 or not home.startswith("/"):
            raise RuntimeError(
                "Could not reach WSL. Install WSL with a Linux distribution, "
                "or set GWBPY_WSL_DISTRO to the distribution that holds the "
                "gwbpy physics environment."
            )
        python = f"{home}/{ENV_PYTHON_REL}"
        ok = subprocess.run(
            _wsl_prefix() + ["-e", "test", "-x", python],
            capture_output=True, timeout=120,
        ).returncode == 0
    else:
        python = os.path.expanduser(f"~/{ENV_PYTHON_REL}")
        ok = os.path.exists(python)

    if not ok:
        raise RuntimeError(
            f"gwbpy physics environment not found at {python}. "
            "See the README for how to create it."
        )

    print(f"[gwbpy] Using physics environment: {python}")
    _python_cache = python
    return python


def _run_worker(worker_name: str, args: list) -> None:
    worker_path = os.path.join(WORKER_DIR, worker_name)
    if not os.path.exists(worker_path):
        raise RuntimeError(f"Worker script not found: {worker_path}")

    python = _find_env_python()

    if IS_WINDOWS:
        cmd = _wsl_prefix() + ["-e", python, _to_wsl_path(worker_path),
                               *[_to_wsl_path(a) for a in args]]
    else:
        cmd = [python, worker_path, *args]

    print(f"[gwbpy] Running physics worker: {worker_name}")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
    if process.stdout:
        for line in process.stdout:
            print(f"    {line.rstrip()}")
    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            f"Physics worker '{worker_name}' failed (exit code {process.returncode})."
        )


def _load_npz(out_path: str) -> dict:
    data = np.load(out_path)
    result = {key: data[key] for key in data.files}
    data.close()  # Windows is strict about open handles before tempdir cleanup
    return result


def generate_dynamics(m1: float, m2: float, f_lower: float = 20.0,
                       chi1: float = 0.0, chi2: float = 0.0) -> dict:
    """
    EOB dynamics (SEOBNRv5HM via pyseobnr): separation and orbital phase
    vs time. Returns times (s), radius_m, orbital_angle, merger_idx,
    f_start_hz. m1, m2 in solar masses; chi1, chi2 are aligned
    dimensionless spins.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "dynamics_result.npz")
        _run_worker(
            "dynamics_worker.py",
            ["--m1", str(m1), "--m2", str(m2), "--f-lower", str(f_lower),
             "--chi1", str(chi1), "--chi2", str(chi2), "--out", out_path],
        )
        return _load_npz(out_path)
