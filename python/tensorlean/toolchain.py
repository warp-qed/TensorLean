"""Locate and validate the Lean 4.34.1 toolchain, Z3, and upstream TensorLean paths."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
UPSTREAM_DIR = REPO_ROOT
UPSTREAM_LEAN_DIR = UPSTREAM_DIR / "lean"
UPSTREAM_SPECS_DIR = UPSTREAM_DIR / "specs"
UPSTREAM_PROOFS_DIR = UPSTREAM_DIR / "proofs"

REQUIRED_LEAN_VERSION = "4.34.1"


@dataclass(frozen=True)
class ToolchainInfo:
    lean_bin: Path | None
    lake_bin: Path | None
    lean_version: str | None
    z3_bin: Path | None
    z3_python: bool
    upstream_ready: bool
    engine_ready: bool


def _candidate_lean_dirs() -> list[Path]:
    dirs: list[Path] = []
    if env_dir := os.environ.get("TENSORLEAN_LEAN_BIN"):
        dirs.append(Path(env_dir))
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    dirs.append(xdg_data / "tensorlean" / f"lean-{REQUIRED_LEAN_VERSION}" / "bin")
    dirs.append(Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{REQUIRED_LEAN_VERSION}" / "bin")
    dirs.append(Path.home() / ".elan" / "bin")
    return dirs


def find_lean_bin_dir() -> Path | None:
    """Return directory containing `lean` and `lake` for Lean 4.34.1."""
    for cand in _candidate_lean_dirs():
        if (cand / "lake").is_file() and (cand / "lean").is_file():
            return cand
    lake_on_path = shutil.which("lake")
    if lake_on_path:
        return Path(lake_on_path).resolve().parent
    return None


def build_lean_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return process environment with Lean 4.34.1 and local pixi bin directories prepended to PATH."""
    env = os.environ.copy()
    prefix_dirs: list[str] = []
    lean_dir = find_lean_bin_dir()
    if lean_dir is not None:
        prefix_dirs.append(str(lean_dir))
    pixi_bin = REPO_ROOT / ".pixi" / "envs" / "default" / "bin"
    if pixi_bin.is_dir():
        prefix_dirs.append(str(pixi_bin))
    if prefix_dirs:
        cur_path = env.get("PATH", "")
        env["PATH"] = ":".join(prefix_dirs) + (f":{cur_path}" if cur_path else "")
    if extra_env:
        env.update(extra_env)
    return env


def _probe_version(cmd: list[str], env: dict[str, str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.STDOUT)
        return out.strip().splitlines()[0] if out.strip() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def inspect_toolchain() -> ToolchainInfo:
    env = build_lean_env()
    lean_dir = find_lean_bin_dir()
    lean_bin = (lean_dir / "lean") if lean_dir and (lean_dir / "lean").is_file() else None
    lake_bin = (lean_dir / "lake") if lean_dir and (lean_dir / "lake").is_file() else None
    lean_version = _probe_version([str(lean_bin), "--version"], env) if lean_bin else None
    z3_path = shutil.which("z3", path=env.get("PATH"))
    try:
        import z3 as _z3  # noqa: F401
        z3_python = True
    except ImportError:
        z3_python = False
    upstream_ready = (UPSTREAM_LEAN_DIR / ".lake" / "build" / "lib" / "lean" / "ProofCore.olean").is_file()
    engine_ready = (ENGINE_DIR / "lakefile.toml").is_file()
    return ToolchainInfo(
        lean_bin=lean_bin,
        lake_bin=lake_bin,
        lean_version=lean_version,
        z3_bin=Path(z3_path) if z3_path else None,
        z3_python=z3_python,
        upstream_ready=upstream_ready,
        engine_ready=engine_ready,
    )
