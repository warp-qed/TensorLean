"""Command-line interface for the TensorLean reconstruction project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tensorlean.benchmark import run_benchmark
from tensorlean.contract_audit import (
    GRADE_RANK,
    audit_package_contract,
    format_scoreboard_markdown,
    run_family_scoreboard,
    write_scoreboard_artifacts,
)
from tensorlean.toolchain import inspect_toolchain
from tensorlean.verifier import (
    build_engine,
    classify_proof_tier,
    list_official_proofs,
    run_engine_cli,
    test_engine,
    verify_proof_package,
)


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
    if args.source_file:
        cli_args += ["--source-file", str(args.source_file.resolve())]
    if args.asserted_ptx:
        cli_args += ["--asserted-ptx", str(args.asserted_ptx.resolve())]
    if getattr(args, "no_smt", False):
        cli_args.append("--no-smt")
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
    if args.source_file:
        cli_args += ["--source-file", str(args.source_file.resolve())]
    if args.asserted_ptx:
        cli_args += ["--asserted-ptx", str(args.asserted_ptx.resolve())]
    if args.out:
        cli_args += ["--out", str(args.out.resolve())]
    if getattr(args, "no_smt", False):
        cli_args.append("--no-smt")
    res = run_engine_cli(cli_args)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        return res.returncode
    strict_contract = getattr(args, "strict_contract", False)
    if args.check or args.require_post or args.require_online_row or strict_contract:
        if not args.out:
            print("Error: --check/--require-post/--require-online-row/--strict-contract requires --out <dir>", file=sys.stderr)
            return 2
        print(f"\n=== Lean Kernel Check & Axiom Audit ({args.out}) ===")
        all_ok, results = verify_proof_package(
            args.out, require_post=args.require_post, require_online_row=args.require_online_row
        )
        for name, ok, log in results:
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name}")
            if log:
                for line in log.splitlines():
                    if not ok or "depends on axioms:" in line:
                        print(f"    {line}")
        if all_ok:
            print(f"Proof Tier      : {classify_proof_tier(args.out)}")
            audit = audit_package_contract(args.out)
            dims_str = ", ".join(f"{k}={v.grade}" for k, v in audit.dimensions.items())
            print(f"Contract Audit  : overall={audit.overall_grade} ({dims_str})")
            if strict_contract and GRADE_RANK[audit.overall_grade] < GRADE_RANK["KERNEL_BOUND"]:
                print(
                    f"[STRICT CONTRACT FAILED] Overall grade is {audit.overall_grade}; "
                    "fallback placeholders and synthetic models are rejected.",
                    file=sys.stderr,
                )
                return 1
        return 0 if all_ok else 1
    return 0


def cmd_check_proof(args: argparse.Namespace) -> int:
    proof_dir = args.proof_dir.resolve()
    print(f"=== Lean Kernel Check & Axiom Audit ({proof_dir}) ===")
    all_ok, results = verify_proof_package(
        proof_dir, require_post=args.require_post, require_online_row=args.require_online_row
    )
    for name, ok, log in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}")
        if log:
            is_goal_check = name.startswith("Goal.lean")
            for line in log.splitlines():
                if (
                    not ok
                    or "depends on axioms:" in line
                    or "0 sorry" in line
                    or (is_goal_check and " : " in line and not line.startswith(" "))
                ):
                    print(f"    {line}")
    if all_ok:
        print(f"Proof Tier      : {classify_proof_tier(proof_dir)}")
        if getattr(args, "strict_contract", False):
            audit = audit_package_contract(proof_dir)
            dims_str = ", ".join(f"{k}={v.grade}" for k, v in audit.dimensions.items())
            print(f"Contract Audit  : overall={audit.overall_grade} ({dims_str})")
            if GRADE_RANK[audit.overall_grade] < GRADE_RANK["KERNEL_BOUND"]:
                print(
                    f"[STRICT CONTRACT FAILED] Overall grade is {audit.overall_grade}; "
                    "fallback placeholders and synthetic models are rejected.",
                    file=sys.stderr,
                )
                return 1
    return 0 if all_ok else 1


def cmd_audit_contract(args: argparse.Namespace) -> int:
    audit = audit_package_contract(args.proof_dir.resolve())
    if args.json:
        print(json.dumps(audit.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"=== Contract Audit ({args.proof_dir}) ===")
        print(f"Kernel          : {audit.kernel_name}")
        print(f"Overall Grade   : {audit.overall_grade}")
        print(f"Hardcoded Spec  : {audit.has_hardcoded_spec_proof}")
        if audit.smt_summary:
            print(f"SMT Online      : {audit.smt_summary}")
        for dim, d in audit.dimensions.items():
            print(f"  [{d.grade:<20}] {dim:<10} ({d.file}): {d.reason}")
            for w in d.warnings:
                print(f"      warning: {w}")
    if args.min_grade and GRADE_RANK[audit.overall_grade] < GRADE_RANK[args.min_grade]:
        return 1
    return 0


def cmd_scoreboard(args: argparse.Namespace) -> int:
    data = run_family_scoreboard(
        args.out.resolve(),
        suite=args.suite,
        limit=args.limit,
        check_lean=args.check,
        use_smt=not args.no_smt,
    )
    json_p, md_p = write_scoreboard_artifacts(data, args.out.resolve())
    print(format_scoreboard_markdown(data))
    print(f"Saved scoreboard artifacts: {json_p} and {md_p}")
    return 0


def cmd_inspect_spec(args: argparse.Namespace) -> int:
    cli_args = ["inspect-spec", args.lowered_module]
    if args.entry:
        cli_args += ["--entry", args.entry]
    res = run_engine_cli(cli_args)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


def cmd_list_official(args: argparse.Namespace) -> int:
    entries = list_official_proofs(suite=args.suite)
    print(f"Found {len(entries)} official proof packages:")
    for e in entries:
        built = " [built]" if e.built_olean else ""
        if e.goal_checks:
            bug = " +BugDisproof" if e.has_bug_disproof else ""
            desc = f"{len(e.goal_checks)} Goal checks{bug}"
        else:
            desc = "BugDisproof only"
        print(f"  {e.suite}/{e.kernel}/{e.instance} ({desc}){built}")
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
    p_ins.add_argument("--source-file", type=Path, default=None, help="Path to operator source with TENSORLEAN_ASSERT")
    p_ins.add_argument("--asserted-ptx", type=Path, default=None, help="Optional PTX compiled with asserts enabled (zero-codegen check)")
    p_ins.add_argument("--no-smt", action="store_true", help="Disable online Z3 SMT solving during pipeline execution")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Run the reconstructed TensorLean pipeline and export Lean proof package")
    p_ver.add_argument("ptx", type=Path, help="Path to .ptx file")
    p_ver.add_argument("--entry", default=None, help="Specific .entry kernel name")
    p_ver.add_argument("--spec", default=None, help="Explicit official Lowered.* spec module override")
    p_ver.add_argument("--spec-file", type=Path, default=None, help="Path to an arbitrary external Lean 4 spec file")
    p_ver.add_argument("--source-file", type=Path, default=None, help="Path to operator source with TENSORLEAN_ASSERT")
    p_ver.add_argument("--asserted-ptx", type=Path, default=None, help="Optional PTX compiled with asserts enabled (zero-codegen check)")
    p_ver.add_argument("--out", type=Path, default=None, help="Output directory for exported Lean proof package")
    p_ver.add_argument("--check", action="store_true", help="Compile all exported Lean proofs and audit theorem dependencies")
    p_ver.add_argument("--no-smt", action="store_true", help="Disable online Z3 SMT solving during pipeline execution")
    p_ver.set_defaults(func=cmd_verify)

    p_chk = sub.add_parser("check-proof", help="Kernel-verify and axiom-audit an official proofs/ directory or generated proof package")
    p_chk.add_argument("proof_dir", type=Path, help="Path to official proofs/<Suite>/<Kernel>/<Hash> or generated output directory")
    for subparser in (p_ver, p_chk):
        subparser.add_argument(
            "--require-post", action="store_true",
            help="Also require a supported PTX MemSpec.post theorem in a generated package (implies --check)",
        )
        subparser.add_argument(
            "--require-online-row", action="store_true",
            help="Require a PTX-derived exact-real delayed row reduction in a generated package (implies --check)",
        )
        subparser.add_argument(
            "--strict-contract", action="store_true",
            help="Reject FALLBACK_PLACEHOLDER and MODEL_ONLY certificates (implies --check)",
        )
    p_chk.set_defaults(func=cmd_check_proof)

    p_aud = sub.add_parser("audit-contract", help="Run 6-dimension contract-strength audit on a generated proof package")
    p_aud.add_argument("proof_dir", type=Path, help="Path to generated proof package directory")
    p_aud.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable table")
    p_aud.add_argument(
        "--min-grade",
        choices=("OFFICIAL_EQUIV", "KERNEL_BOUND", "MODEL_ONLY", "FALLBACK_PLACEHOLDER"),
        default=None,
        help="Exit non-zero if overall grade is below this threshold",
    )
    p_aud.set_defaults(func=cmd_audit_contract)

    p_sb = sub.add_parser("scoreboard", help="Run 36-family official contract-audit scoreboard")
    p_sb.add_argument("--out", type=Path, default=Path("output/scoreboard"), help="Directory for generated packages and scoreboard")
    p_sb.add_argument("--suite", default=None, help="Optional suite filter (FA4, FA3, FA2, DeepGEMM)")
    p_sb.add_argument("--limit", type=int, default=None, help="Optional limit on number of families")
    p_sb.add_argument("--check", action="store_true", help="Also run Lean kernel verification on every generated package")
    p_sb.add_argument("--no-smt", action="store_true", help="Disable online Z3 SMT solving")
    p_sb.set_defaults(func=cmd_scoreboard)

    p_ms = sub.add_parser("inspect-spec", help="Extract structured MemSpec metadata directly via Lean 4 MetaM (.olean)")
    p_ms.add_argument("lowered_module", help="Official Lowered.* Lean module name")
    p_ms.add_argument("--entry", default=None, help="Optional namespace/entry filter inside the Lowered module")
    p_ms.set_defaults(func=cmd_inspect_spec)

    p_lst = sub.add_parser("list-official", help="List all official proof packages under proofs/")
    p_lst.add_argument("--suite", default=None, help="Optional suite filter (FA4, FA3, FA2, DeepGEMM)")
    p_lst.set_defaults(func=cmd_list_official)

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
