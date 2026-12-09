"""Command-line interface for the TensorLean reconstruction project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tensorlean.benchmark import run_benchmark
from tensorlean.toolchain import inspect_toolchain
from tensorlean.verifier import build_engine, run_engine_cli, test_engine, verify_proof_package


def cmd_doctor(_args: argparse.Namespace) -> int:
    info = inspect_toolchain()
    print("=== TensorLean Reconstruction Environment ===")
    print(f"Lean binary     : {info.lean_bin or 'NOT FOUND'}")
    print(f"Lake binary     : {info.lake_bin or 'NOT FOUND'}")
    print(f"Lean version    : {info.lean_version or 'UNKNOWN'}")
    print(f"Z3 CLI          : {info.z3_bin or 'NOT FOUND'}")
    print(f"Z3 Python       : {'OK' if info.z3_python else 'NOT INSTALLED'}")
    print(f"ProofCore olean : {'OK' if info.upstream_ready else 'NOT BUILT'}")
    print(f"Engine workspace: {'OK' if info.engine_ready else 'MISSING'}")
    return 0 if (info.lake_bin and info.upstream_ready and info.engine_ready) else 1


def cmd_build_engine(args: argparse.Namespace) -> int:
    res = build_engine(target=args.target)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


def cmd_test_engine(_args: argparse.Namespace) -> int:
    res = test_engine()
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


def cmd_inspect(args: argparse.Namespace) -> int:
    cli_args = ["inspect", str(args.ptx.resolve())]
    if args.entry:
        cli_args += ["--entry", args.entry]
    if args.spec:
        cli_args += ["--spec", args.spec]
    if args.spec_file:
        cli_args += ["--spec-file", str(args.spec_file.resolve())]
    res = run_engine_cli(cli_args)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


def cmd_verify(args: argparse.Namespace) -> int:
    cli_args = ["verify", str(args.ptx.resolve())]
    if args.entry:
        cli_args += ["--entry", args.entry]
    if args.spec:
        cli_args += ["--spec", args.spec]
    if args.spec_file:
        cli_args += ["--spec-file", str(args.spec_file.resolve())]
    if args.out:
        cli_args += ["--out", str(args.out.resolve())]
    res = run_engine_cli(cli_args)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        return res.returncode
    if args.check:
        if not args.out:
            print("Error: --check requires --out <dir>", file=sys.stderr)
            return 2
        print(f"\n=== Lean Kernel Check & Axiom Audit ({args.out}) ===")
        all_ok, results = verify_proof_package(args.out)
        for name, ok, log in results:
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name}")
            if log:
                for line in log.splitlines():
                    if not ok or "depends on axioms:" in line:
                        print(f"    {line}")
        if all_ok:
            from tensorlean.verifier import classify_proof_tier
            print(f"Proof Tier      : {classify_proof_tier(args.out)}")
        return 0 if all_ok else 1
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    outcomes = run_benchmark(args.out)
    print(f"\n{'Kernel':<34} {'Category':<24} {'Certs':<8} {'Time':<7} Status")
    print("-" * 86)
    all_ok = True
    for o in outcomes:
        ok = o.generated and o.files_passed == o.files_total and o.files_total > 0
        if not ok:
            all_ok = False
        status = "PASS (0 sorryAx)" if ok else f"FAIL ({o.error})"
        print(f"{o.case.name:<34} {o.case.category:<24} {o.files_passed}/{o.files_total:<6} {o.elapsed_s:5.1f}s  {status}")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensorlean",
        description="TensorLean verification engine reconstruction CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Lean 4.34.1, Z3, and ProofCore availability")
    p_doc.set_defaults(func=cmd_doctor)

    p_build = sub.add_parser("build-engine", help="Build the Lean 4 reconstruction engine")
    p_build.add_argument("target", nargs="?", default=None, help="Optional lake build target")
    p_build.set_defaults(func=cmd_build_engine)

    p_test = sub.add_parser("test-engine", help="Build and verify Lean 4 smoke tests")
    p_test.set_defaults(func=cmd_test_engine)

    p_ins = sub.add_parser("inspect", help="Parse PTX via official Frontend and print structured analysis summary")
    p_ins.add_argument("ptx", type=Path, help="Path to .ptx file")
    p_ins.add_argument("--entry", default=None, help="Specific .entry kernel name")
    p_ins.add_argument("--spec", default=None, help="Explicit official Lowered.* spec module override")
    p_ins.add_argument("--spec-file", type=Path, default=None, help="Path to an arbitrary external Lean 4 spec file")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Run the reconstructed TensorLean pipeline and export Lean proof package")
    p_ver.add_argument("ptx", type=Path, help="Path to .ptx file")
    p_ver.add_argument("--entry", default=None, help="Specific .entry kernel name")
    p_ver.add_argument("--spec", default=None, help="Explicit official Lowered.* spec module override")
    p_ver.add_argument("--spec-file", type=Path, default=None, help="Path to an arbitrary external Lean 4 spec file")
    p_ver.add_argument("--out", type=Path, default=None, help="Output directory for exported Lean proof package")
    p_ver.add_argument("--check", action="store_true", help="Compile all exported Lean proofs and audit #print axioms (zero sorryAx/native_decide)")
    p_ver.set_defaults(func=cmd_verify)

    p_bench = sub.add_parser("benchmark", help="Run automated verify + Lean kernel check across production & model kernels")
    p_bench.add_argument("--out", type=Path, default=Path("proofs_auto"), help="Root directory for generated proof packages")
    p_bench.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
