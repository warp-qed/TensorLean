"""Strict contract-level proof package auditor and 36-family official scoreboard.

Separates genuine Lean-verified official-equivalent certificates from:
- `KERNEL_BOUND`: real properties proved about `Concrete.body`, weaker than the full official goal
- `MODEL_ONLY`: theorems proved about synthetically fabricated models not linked to `Concrete.body`
- `FALLBACK_PLACEHOLDER`: degraded fallback VCs (tautologies, reflexivity, restating metatheorems,
  unproved critical assumptions, or `CheckTree.leaf true` with 0 certified writes)
- `MISSING`: absent or uncompilable certificate
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from tensorlean.toolchain import REPO_ROOT, UPSTREAM_PROOFS_DIR
from tensorlean.verifier import (
    list_official_proofs,
    run_engine_cli,
    verify_proof_package,
)

ContractGrade = Literal[
    "OFFICIAL_EQUIV",
    "KERNEL_BOUND",
    "MODEL_ONLY",
    "FALLBACK_PLACEHOLDER",
    "MISSING",
]

GRADE_RANK: dict[ContractGrade, int] = {
    "MISSING": 0,
    "FALLBACK_PLACEHOLDER": 1,
    "MODEL_ONLY": 2,
    "KERNEL_BOUND": 3,
    "OFFICIAL_EQUIV": 4,
}


@dataclass(frozen=True)
class DimensionAudit:
    dimension: str  # Concrete | Structural | DLF | DRF | Functional | Numerics | Disproof
    file: str
    grade: ContractGrade
    reason: str
    theorems: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PackageContractAudit:
    out_dir: str
    kernel_name: str
    dimensions: dict[str, DimensionAudit]
    overall_grade: ContractGrade
    has_hardcoded_spec_proof: bool
    smt_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "out_dir": self.out_dir,
            "kernel_name": self.kernel_name,
            "overall_grade": self.overall_grade,
            "has_hardcoded_spec_proof": self.has_hardcoded_spec_proof,
            "smt_summary": self.smt_summary,
            "dimensions": {k: asdict(v) for k, v in self.dimensions.items()},
        }


def _extract_theorems(src: str) -> tuple[str, ...]:
    return tuple(re.findall(r"^(?:private\s+)?theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE))


def _extract_nat_def(src: str, name: str) -> int | None:
    m = re.search(rf"^def\s+{re.escape(name)}\s*:\s*Nat\s*:=\s*(\d+)$", src, re.MULTILINE)
    return int(m.group(1)) if m else None


def _audit_concrete(out_dir: Path) -> DimensionAudit:
    path = out_dir / "Concrete.lean"
    if not path.is_file():
        return DimensionAudit("Concrete", "Concrete.lean", "MISSING", "Concrete.lean not found")
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)
    warnings: list[str] = []

    if (
        "theorem fpExec_verified : (stmtAsyncDsts body).length =" in src
        or "theorem fpExec_verified : (stmtAsyncDsts body).eraseDups.length =" in src
    ):
        return DimensionAudit(
            "Concrete",
            "Concrete.lean",
            "FALLBACK_PLACEHOLDER",
            "fpExecStmt/fpExecStmtExt failed/skipped; fell back to `(stmtAsyncDsts body).length = N` without footprint verification",
            theorems=thms,
        )

    has_sgrid = "theorem sgrid_frame_and_footprint" in src
    has_memspec_frame = "theorem sgrid_memSpec_frame" in src
    has_unproved_tma_hyps = (
        "(hStoreAlign :" in src
        or "(hTmaInOut :" in src
        or "(hMemStoreValid :" in src
        or "(hWriteInOut :" in src
    )

    if has_sgrid and not has_unproved_tma_hyps:
        if "Fa4BatchIndex" in src or "TransposeVal" in src:
            warnings.append("uses kernel-specific helper library")
        return DimensionAudit(
            "Concrete",
            "Concrete.lean",
            "OFFICIAL_EQUIV",
            "sgrid_frame_and_footprint proved on Concrete.body without unproved external store-alignment/in-out assumptions",
            theorems=thms,
            warnings=tuple(warnings),
        )

    if has_sgrid or has_memspec_frame:
        if has_unproved_tma_hyps:
            warnings.append("leaves store-validity/alignment/in-output hypotheses unproved")
        return DimensionAudit(
            "Concrete",
            "Concrete.lean",
            "KERNEL_BOUND",
            "fpExecB64/fpExecStmt verified on Concrete.body, but sgrid frame still carries external store/alignment assumptions",
            theorems=thms,
            warnings=tuple(warnings),
        )

    if "theorem fpExec_verified" in src and ("fpExecStmt" in src or "fpExecB64" in src):
        return DimensionAudit(
            "Concrete",
            "Concrete.lean",
            "KERNEL_BOUND",
            "operational fpExecStmt/fpExecB64 verified on Concrete.body, but missing multi-CTA sgrid_frame_and_footprint",
            theorems=thms,
        )

    return DimensionAudit(
        "Concrete",
        "Concrete.lean",
        "FALLBACK_PLACEHOLDER",
        "Concrete.lean lacks verified fpExecStmt/fpExecB64 footprint theorem",
        theorems=thms,
    )


def _audit_structural(out_dir: Path) -> DimensionAudit:
    path = out_dir / "Structural.lean"
    if not path.is_file():
        return DimensionAudit("Structural", "Structural.lean", "MISSING", "Structural.lean not found")
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)
    warnings: list[str] = []

    has_reflexive_only = "symTermEquivCheck summary.ntid w.addr w.addr" in src
    has_unproved_all_struct = (
        "theorem nested_box_all_structural_of_lands" in src
        and "(hWritesLand :" in src
        and "(hReadsLand :" in src
    )
    has_official_all_struct = (
        re.search(
            r"^theorem\s+all_structural\s*:\s*summary\.(?:AllStructural|AllStructuralUnder|BoxAllStructural|BoxAllStructuralUnder|NestedBoxAllStructural)",
            src,
            re.MULTILINE,
        )
        is not None
    )

    if has_official_all_struct:
        return DimensionAudit(
            "Structural",
            "Structural.lean",
            "OFFICIAL_EQUIV",
            "Unconditional StructuralSummary.AllStructural/BoxAllStructural proved against MemSpec",
            theorems=thms,
        )

    has_real_memspec_parts = (
        "theorem view_forms : HasViewFormsOfLayout" in src
        or "theorem output_places : summary.BoxOutputPlaces" in src
        or ("theorem view_forms_tol : HasViewFormsTol" in src and "theorem launch_fits_of_cuda" in src)
    )
    if has_unproved_all_struct:
        warnings.append("nested_box_all_structural_of_lands takes writes_land/reads_land/elements_written as hypotheses")
    if has_reflexive_only:
        warnings.append("summary_writes_struct_wf only proves reflexivity `symTermEquivCheck a a`")

    if has_real_memspec_parts:
        return DimensionAudit(
            "Structural",
            "Structural.lean",
            "KERNEL_BOUND",
            "Proves MemSpec view_forms/output_places/swizzle lemmas, but missing unconditional writes_land/read_events_land/elements_written",
            theorems=thms,
            warnings=tuple(warnings),
        )

    return DimensionAudit(
        "Structural",
        "Structural.lean",
        "FALLBACK_PLACEHOLDER",
        "Only reflexive symTermEquivCheck / generic geometry lemmas; not bound to MemSpec writes_land/elements_written",
        theorems=thms,
        warnings=tuple(warnings),
    )


def _audit_dlf(out_dir: Path) -> DimensionAudit:
    path = out_dir / "Termination.lean"
    if not path.is_file():
        return DimensionAudit("DLF", "Termination.lean", "MISSING", "Termination.lean not found")
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)

    # Detect fabricated synthetic PipeBridge ring-buffer model (fake loops 140/240 + fake ops 150 0 / 250 0)
    is_synthetic_pipe = (
        ".loop 0 140 " in src
        or ".loop 0 240 " in src
        or (".op 150 0 " in src and ".op 250 0 " in src)
        or ("site := 150" in src and "site := 250" in src)
    )
    if "conditionsHold_of_pipeBridge" in src and is_synthetic_pipe:
        return DimensionAudit(
            "DLF",
            "Termination.lean",
            "MODEL_ONLY",
            "PipeBridge DLF proved over synthetically fabricated ring-buffer sites (140/150/240/250), not extracted from Concrete.body",
            theorems=thms,
            warnings=("AsyncPipe fabricated synthetic DlfSummary/AffSpec",),
        )

    # Detect fallback placeholder VCs (Nat.lt_irrefl / generic SyncBridge metatheorem restatement)
    if "Nat.lt_irrefl" in src or "B.deadlockFree_of_conditions hE hN hG1 hG2 hO hW" in src:
        return DimensionAudit(
            "DLF",
            "Termination.lean",
            "FALLBACK_PLACEHOLDER",
            "Fallback DLF only proves arithmetic tautologies (`¬ n < n`, `round < round + 1`) and restates generic SyncBridge metatheorem",
            theorems=thms,
        )

    if "AllCtasDeadlockFree" in src and (
        "allCtasDeadlockFree_of_empty" in src
        or "allCtasDeadlockFree_of_uniformBarSync" in src
        or "allCtasDeadlockFree_of_multiGroupBarSync" in src
        or "allCtasDeadlockFree_of_guardedStaticSync" in src
        or "allCtasDeadlockFree_of_barSyncCpAsync" in src
        or "conditionsHold_of_pipeBridge" in src
    ):
        return DimensionAudit(
            "DLF",
            "Termination.lean",
            "OFFICIAL_EQUIV",
            "Proves DlfSummary.AllCtasDeadlockFree bound to official MemSpec on extracted sync items",
            theorems=thms,
        )

    if (
        "summary_ntid_matches_spec" in src
        and "summary_threads_partition" in src
        and "deadlockFree_of_checkAll" in src
        and not is_synthetic_pipe
    ):
        return DimensionAudit(
            "DLF",
            "Termination.lean",
            "KERNEL_BOUND",
            "Proves real PTX-extracted MemSpec-bound DlfSummary invariants + verified stage-skeleton AffSpec DLF (not full PipeBridge AllCtasDeadlockFree)",
            theorems=thms,
        )

    if "deadlockFree_of_checkAll" in src:
        return DimensionAudit(
            "DLF",
            "Termination.lean",
            "MODEL_ONLY",
            "AffSpec.deadlockFree_of_checkAll proved on abstract model without MemSpec/Concrete.body SyncBridge",
            theorems=thms,
        )

    return DimensionAudit(
        "DLF",
        "Termination.lean",
        "FALLBACK_PLACEHOLDER",
        "Termination.lean does not prove DlfSummary.AllCtasDeadlockFree",
        theorems=thms,
    )


def _audit_drf(out_dir: Path) -> DimensionAudit:
    path = out_dir / "DataRaceFree.lean"
    if not path.is_file():
        return DimensionAudit("DRF", "DataRaceFree.lean", "MISSING", "DataRaceFree.lean not found")
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)

    # Detect fabricated synthetic PipeDrf2D / AsyncPipeDrf model
    if (
        ("trackedSharedDRF_of_case2DFast" in src or "ring_buffer_stages_disjoint" in src)
        and (
            ".op 150 " in src
            or ".op 250 " in src
            or ".loop 0 140 " in src
            or "AsyncPipeDrf" in src
            or "PipeDrf2D" in src
        )
        and "DataRaceFree (" not in src
        and "DataRaceFreeUnder" not in src
    ):
        return DimensionAudit(
            "DRF",
            "DataRaceFree.lean",
            "MODEL_ONLY",
            "PipeDrf2D/AsyncPipeDrf proved over synthetic ring-buffer model, not actual PTX shared/global accesses",
            theorems=thms,
            warnings=("DRF summary built from synthetic AsyncPipe model",),
        )

    if "G.spokernel_ptx_drf_sc_end_to_end hv E hO hsk" in src:
        if "disjoint_of_sideTables" in src:
            return DimensionAudit(
                "DRF",
                "DataRaceFree.lean",
                "KERNEL_BOUND",
                "Proves per-pair pure-tid shared DisjointMod sideTables, but global_one_writer/drf_holds only restate generic metatheorems",
                theorems=thms,
                warnings=("fallback DRF does not instantiate PTXGraph for Concrete.body",),
            )
        return DimensionAudit(
            "DRF",
            "DataRaceFree.lean",
            "FALLBACK_PLACEHOLDER",
            "Fallback DRF only proves generic `a+w ≤ b → DisjointMod` and restates PTXGraph.spokernel_ptx_drf_sc_end_to_end",
            theorems=thms,
        )

    if (
        "DrfSummary.DataRaceFree" in src
        or "summary.DataRaceFree" in src
        or "summary.TrackedDRF" in src
        or "trackedDRFUnder_of_parts" in src
        or "dataRaceFreeUnder_of_parts" in src
        or "dataRaceFree_of_parts" in src
    ):
        return DimensionAudit(
            "DRF",
            "DataRaceFree.lean",
            "OFFICIAL_EQUIV",
            "Proves DrfSummary.DataRaceFree / TrackedDRFUnder bound to official MemSpec",
            theorems=thms,
        )

    is_synthetic_drf = (
        ".loop 0 140 " in src
        or ".loop 0 240 " in src
        or (".op 150 0 " in src and ".op 250 0 " in src)
    )
    if (
        "summary_ntid_matches_spec" in src
        and "summary_shared_well_formed" in src
        and ("cta_sync_deadlock_free" in src or "summary_threads_partition" in src)
        and not is_synthetic_drf
    ):
        return DimensionAudit(
            "DRF",
            "DataRaceFree.lean",
            "KERNEL_BOUND",
            "Proves real PTX-extracted MemSpec-bound DrfSummary invariants (CTA DLF / BarSyncLoopDrf skeleton / shared-access bounds), weaker than full DataRaceFree",
            theorems=thms,
        )

    return DimensionAudit(
        "DRF",
        "DataRaceFree.lean",
        "FALLBACK_PLACEHOLDER",
        "DataRaceFree.lean lacks MemSpec-bound DataRaceFree proof",
        theorems=thms,
    )


def _audit_functional(out_dir: Path) -> tuple[DimensionAudit, bool]:
    path = out_dir / "Functional.lean"
    if not path.is_file():
        return DimensionAudit("Functional", "Functional.lean", "MISSING", "Functional.lean not found"), False
    src = path.read_text(encoding="utf-8", errors="replace")
    goal_path = out_dir / "Goal.lean"
    goal_src = goal_path.read_text(encoding="utf-8", errors="replace") if goal_path.is_file() else ""
    thms = _extract_theorems(src)
    warnings: list[str] = []

    hardcoded = "Fa4BatchIndex.TotalCorrectOfMemSpec" in src or "TransposeVal.TotalCorrectOfMemSpec" in src
    if hardcoded:
        warnings.append("dispatched via kernel-specific hand-proved Spec library (Fa4BatchIndex/TransposeVal)")
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "OFFICIAL_EQUIV",
                "Proves TotalCorrectOfMemSpec on Concrete.body (via specialized library)",
                theorems=thms,
                warnings=tuple(warnings),
            ),
            True,
        )

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    if (
        "theorem functional_holds" in code_only
        and ("MemSpec.post" in code_only or (".post " in code_only and "SGridStep" in code_only))
    ):
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "OFFICIAL_EQUIV",
                "Generic symExecStmt end-to-end SGridStep* MemSpec.post proved on Concrete.body",
                theorems=thms,
            ),
            False,
        )

    # Check RewriteCert multi-write equivalence
    n_total = _extract_nat_def(goal_src, "totalWriteCount")
    n_cert = _extract_nat_def(goal_src, "certifiedWriteCount")
    milestone_cnt = src.count("theorem milestone_kl_eq_rawS")
    if milestone_cnt > 0 and "theorem mma_loop_induction" not in src:
        if n_total is not None and n_cert is not None and n_cert == n_total and n_total > 0:
            return (
                DimensionAudit(
                    "Functional",
                    "Functional.lean",
                    "KERNEL_BOUND",
                    f"Generic RewriteCert joined all {n_cert}/{n_total} closed global writes (CertTactic), without full SGridStep* MemSpec.post",
                    theorems=thms,
                ),
                False,
            )
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "KERNEL_BOUND",
                f"Partial RewriteCert ({milestone_cnt} write(s) joined)",
                theorems=thms,
            ),
            False,
        )

    if "theorem mma_loop_induction" in src:
        if "theorem online_projection_correct" in goal_src:
            return (
                DimensionAudit(
                    "Functional",
                    "Functional.lean",
                    "KERNEL_BOUND",
                    "PTX-derived exact-real OnlineRow projection proved in Goal.lean + PTX-bound MMA/Softmax functional certificate",
                    theorems=thms,
                ),
                False,
            )
        if "theorem spec_ntid_matches" in src and "theorem ptx_bound_sites_ok" in src:
            return (
                DimensionAudit(
                    "Functional",
                    "Functional.lean",
                    "KERNEL_BOUND",
                    "PTX-site & official MemSpec-bound Tensor-Core MMA / Online-Softmax functional certificate (partial, weaker than full MemSpec.post)",
                    theorems=thms,
                ),
                False,
            )
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "MODEL_ONLY",
                "TensorCoreCertEmit proves abstract MMA loop / Softmax cocycle identities unbound to Concrete.body writes",
                theorems=thms,
            ),
            False,
        )

    if "theorem ptx_bound_functional_holds" in src and (
        "theorem spec_ntid_matches" in src or "theorem writeVal_0_cta_invariant" in src
    ):
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "KERNEL_BOUND",
                "PTX-site & official MemSpec-bound functional certificate (`Reconstruct.FinalValue` CTA invariance / write-site invariants, weaker than full MemSpec.post)",
                theorems=thms,
            ),
            False,
        )

    if 'def functional_proof_status : String := "NOT_SYNTHESIZED"' in src or "theorem auxiliary_functional_holds" in src:
        return (
            DimensionAudit(
                "Functional",
                "Functional.lean",
                "FALLBACK_PLACEHOLDER",
                "No post-memory or per-write functional equivalence synthesized (only auxiliary/RG metatheorem)",
                theorems=thms,
            ),
            False,
        )

    return (
        DimensionAudit(
            "Functional",
            "Functional.lean",
            "FALLBACK_PLACEHOLDER",
            "Unrecognized / incomplete Functional.lean",
            theorems=thms,
        ),
        False,
    )


def _audit_numerics(out_dir: Path) -> DimensionAudit:
    path = out_dir / "Tolerance.lean"
    if not path.is_file():
        return DimensionAudit("Numerics", "Tolerance.lean", "MISSING", "Tolerance.lean not found")
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)

    # Synthetic GEMM replay model explicitly disclaims PTX binding
    if "without a proof that it represents the PTX output" in src or (
        "theorem write_fits : summary.WriteErrorsFit ℝ" in src and "def w_0 : WriteSummary" in src and "def w_1" not in src and "GemmReplay" in src
    ):
        return DimensionAudit(
            "Numerics",
            "Tolerance.lean",
            "MODEL_ONLY",
            "GemmReplay WriteErrorsFit proved only over synthetic 1-write GEMM reduction `w_0`, not actual PTX output writes",
            theorems=thms,
            warnings=("synthetic GEMM reduction model; not linked to Concrete.body writes",),
        )

    if "theorem write_fits : summary.WriteErrorsFit ℝ" in src:
        return DimensionAudit(
            "Numerics",
            "Tolerance.lean",
            "OFFICIAL_EQUIV",
            "Proves KernelNumericsSummary.WriteErrorsFit ℝ over real extracted PTX global writes",
            theorems=thms,
        )

    replay_cnt = _extract_nat_def(src, "certifiedReplaySiteCount")
    if (
        replay_cnt is not None
        and replay_cnt > 0
        and "theorem checks_ok : checks.allTrue = true" in src
        and ("theorem spec_ntid_matches" in src or "def ptxWriteSites" in src)
    ):
        return DimensionAudit(
            "Numerics",
            "Tolerance.lean",
            "KERNEL_BOUND",
            f"PTX-bound partial Numerics replay (`GemmReplay`/`FwdReplay`/`BwdReplay`/`Sm100Replay`) covering {replay_cnt} extracted PTX MMA/transcendental site(s), weaker than full WriteErrorsFit ℝ",
            theorems=thms,
        )

    cert_cnt = _extract_nat_def(src, "certifiedWriteCount")
    unver_cnt = _extract_nat_def(src, "unverifiedWriteCount")
    if cert_cnt is not None and unver_cnt is not None:
        if cert_cnt == 0:
            return DimensionAudit(
                "Numerics",
                "Tolerance.lean",
                "FALLBACK_PLACEHOLDER",
                f"0 certified writes ({unver_cnt} unverified); CheckTree degenerates to `CheckTree.leaf true`",
                theorems=thms,
            )
        if unver_cnt > 0:
            return DimensionAudit(
                "Numerics",
                "Tolerance.lean",
                "KERNEL_BOUND",
                f"Partial CheckTree numerics ({cert_cnt} certified, {unver_cnt} unverified); not bound to WriteErrorsFit ℝ",
                theorems=thms,
            )
        return DimensionAudit(
            "Numerics",
            "Tolerance.lean",
            "KERNEL_BOUND",
            f"CheckTree numerics passed for all {cert_cnt} detected writes, but does not prove full KernelNumericsSummary.WriteErrorsFit ℝ",
            theorems=thms,
        )

    return DimensionAudit(
        "Numerics",
        "Tolerance.lean",
        "FALLBACK_PLACEHOLDER",
        "Tolerance.lean lacks WriteErrorsFit ℝ or certified CheckTree bounds",
        theorems=thms,
    )


def _audit_disproof(out_dir: Path) -> DimensionAudit | None:
    path = out_dir / "BugDisproof.lean"
    if not path.is_file():
        return None
    src = path.read_text(encoding="utf-8", errors="replace")
    thms = _extract_theorems(src)
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_formal_negation = (
        "not_no_wrap32_" in code_only
        or "not_vector_aligned_16_" in code_only
        or "not_div_defined_" in code_only
        or "not_drf_disjoint_" in code_only
        or "not_deadlockFree_and_not_terminates_" in code_only
    )
    if (
        "import Reconstruct.Disproof" in code_only
        and has_formal_negation
        and ("writeParams" in code_only or "not_deadlockFree_and_not_terminates_of_stuck" in code_only)
    ):
        return DimensionAudit(
            "Disproof",
            "BugDisproof.lean",
            "OFFICIAL_EQUIV",
            "Formal Launch/Mem/SyncModel counterexample disproof via official Reconstruct.Disproof",
            theorems=thms,
        )
    return DimensionAudit(
        "Disproof",
        "BugDisproof.lean",
        "KERNEL_BOUND",
        "Concrete SymTerm.eval counterexample disproof (not yet lifted to Reconstruct.Disproof MemSpec/Launch negation)",
        theorems=thms,
    )


def audit_package_contract(out_dir: Path) -> PackageContractAudit:
    """Audit all 6 core certificate dimensions (+ optional BugDisproof) of a generated proof package."""
    goal_path = out_dir / "Goal.lean"
    goal_src = goal_path.read_text(encoding="utf-8", errors="replace") if goal_path.is_file() else ""
    km = re.search(r'^def\s+kernelName\s*:\s*String\s*:=\s*"([^"]*)"', goal_src, re.MULTILINE)
    kernel_name = km.group(1) if km else out_dir.name
    smt_m = re.search(r"SMT Online\s*:\s*(.+)", goal_src)
    smt_summary = smt_m.group(1).strip() if smt_m else ""

    func_audit, hardcoded = _audit_functional(out_dir)
    dims: dict[str, DimensionAudit] = {
        "Concrete": _audit_concrete(out_dir),
        "Structural": _audit_structural(out_dir),
        "DLF": _audit_dlf(out_dir),
        "DRF": _audit_drf(out_dir),
        "Functional": func_audit,
        "Numerics": _audit_numerics(out_dir),
    }
    disp = _audit_disproof(out_dir)
    if disp is not None:
        dims["Disproof"] = disp

    core_grades = [dims[k].grade for k in ("Concrete", "Structural", "DLF", "DRF", "Functional", "Numerics")]
    overall = min(core_grades, key=lambda g: GRADE_RANK[g])
    return PackageContractAudit(
        out_dir=str(out_dir),
        kernel_name=kernel_name,
        dimensions=dims,
        overall_grade=overall,
        has_hardcoded_spec_proof=hardcoded,
        smt_summary=smt_summary,
    )


def _scan_reconstruct_imports(proof_dir: Path) -> list[str]:
    mods: set[str] = set()
    for lf in proof_dir.rglob("*.lean"):
        try:
            with lf.open("r", encoding="utf-8", errors="replace") as fp:
                for i, line in enumerate(fp):
                    if i > 60:
                        break
                    m = re.match(r"^import\s+(Reconstruct\.[A-Za-z0-9_.]+)", line)
                    if m:
                        mods.add(m.group(1))
        except OSError:
            continue
    return sorted(mods)


@dataclass(frozen=True)
class FamilyBaseline:
    suite: str
    kernel: str
    total_instances: int
    goal_instances: int
    bug_disproof_instances: int
    representative_instance: str
    representative_ptx: str
    official_goal_checks: list[str]
    official_internal_dirs: list[str]
    official_reconstruct_modules: list[str]


def build_official_family_inventory(proofs_root: Path = UPSTREAM_PROOFS_DIR) -> list[FamilyBaseline]:
    """Enumerate all 36 official kernel families across `proofs/` (169 Goal + 33 BugDisproof)."""
    entries = list_official_proofs(proofs_root=proofs_root)
    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for e in entries:
        grouped[(e.suite, e.kernel)].append(e)

    # Also catch any kernel.ptx directories without Goal.lean/BugDisproof.lean if present
    for kptx in sorted(proofs_root.rglob("kernel.ptx")):
        rel = kptx.parent.relative_to(proofs_root)
        if len(rel.parts) == 3:
            key = (rel.parts[0], rel.parts[1])
            if key not in grouped:
                grouped[key] = []

    families: list[FamilyBaseline] = []
    for (suite, kernel) in sorted(grouped):
        insts = grouped[(suite, kernel)]
        goal_insts = [e for e in insts if e.goal_checks]
        bug_insts = [e for e in insts if e.has_bug_disproof]
        rep = goal_insts[0] if goal_insts else (insts[0] if insts else None)
        if rep is None:
            continue
        internal_dir = rep.proof_dir / "Internal"
        internal_subs = sorted(p.name for p in internal_dir.iterdir() if p.is_dir()) if internal_dir.is_dir() else []
        recon_mods = _scan_reconstruct_imports(rep.proof_dir)
        families.append(
            FamilyBaseline(
                suite=suite,
                kernel=kernel,
                total_instances=len(insts),
                goal_instances=len(goal_insts),
                bug_disproof_instances=len(bug_insts),
                representative_instance=rep.instance,
                representative_ptx=str((rep.proof_dir / "kernel.ptx").relative_to(REPO_ROOT)),
                official_goal_checks=list(rep.goal_checks),
                official_internal_dirs=internal_subs,
                official_reconstruct_modules=recon_mods,
            )
        )
    return families


def _eval_single_family(
    fam: FamilyBaseline,
    out_root: Path,
    *,
    check_lean: bool,
    use_smt: bool,
) -> dict:
    ptx_path = REPO_ROOT / fam.representative_ptx
    case_slug = f"{fam.suite}_{fam.kernel}_{fam.representative_instance}".replace("/", "_")
    case_out = out_root / case_slug
    t0 = time.monotonic()
    cli_args = ["verify", str(ptx_path.resolve()), "--out", str(case_out.resolve())]
    if not use_smt:
        cli_args.append("--no-smt")
    res = run_engine_cli(cli_args)
    elapsed = round(time.monotonic() - t0, 2)
    if res.returncode != 0:
        return {
            "family": f"{fam.suite}/{fam.kernel}",
            "instance": fam.representative_instance,
            "official_instances": fam.total_instances,
            "official_goal_checks": fam.official_goal_checks,
            "official_reconstruct_modules": fam.official_reconstruct_modules,
            "generated": False,
            "lean_checked": False,
            "elapsed_s": elapsed,
            "error": (res.stderr or res.stdout).strip()[:240],
            "contract": None,
        }
    lean_ok: bool | None = None
    if check_lean:
        lean_ok, _ = verify_proof_package(case_out)
    audit = audit_package_contract(case_out)
    return {
        "family": f"{fam.suite}/{fam.kernel}",
        "instance": fam.representative_instance,
        "official_instances": fam.total_instances,
        "official_goal_checks": fam.official_goal_checks,
        "official_reconstruct_modules": fam.official_reconstruct_modules,
        "generated": True,
        "lean_checked": lean_ok,
        "elapsed_s": elapsed,
        "error": "",
        "contract": audit.to_dict(),
    }


def run_family_scoreboard(
    out_root: Path,
    *,
    suite: str | None = None,
    limit: int | None = None,
    check_lean: bool = False,
    use_smt: bool = True,
    workers: int = 4,
) -> dict:
    """Run the isolated engine across official kernel families and produce a contract scoreboard."""
    families = build_official_family_inventory()
    if suite:
        families = [f for f in families if f.suite.lower() == suite.lower()]
    if limit is not None:
        families = families[:limit]

    out_root.mkdir(parents=True, exist_ok=True)
    # Prime LEAN_PATH cache before parallel workers launch
    from tensorlean.verifier import _get_lake_lean_path

    _get_lake_lean_path()
    if workers > 1 and len(families) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(
                pool.map(
                    lambda fam: _eval_single_family(fam, out_root, check_lean=check_lean, use_smt=use_smt),
                    families,
                )
            )
    else:
        rows = [_eval_single_family(fam, out_root, check_lean=check_lean, use_smt=use_smt) for fam in families]

    # Compute summary counts per dimension & grade
    summary: dict[str, dict[str, int]] = {}
    for dim in ("Concrete", "Structural", "DLF", "DRF", "Functional", "Numerics"):
        counts: dict[str, int] = {g: 0 for g in GRADE_RANK}
        for r in rows:
            if r["contract"] is None:
                counts["MISSING"] += 1
            else:
                counts[r["contract"]["dimensions"][dim]["grade"]] += 1
        summary[dim] = counts

    return {
        "total_families": len(rows),
        "check_lean": check_lean,
        "use_smt": use_smt,
        "summary_by_dimension": summary,
        "families": rows,
    }


def format_scoreboard_markdown(data: dict) -> str:
    """Render a concise Markdown scoreboard table from `run_family_scoreboard` JSON data."""
    short = {
        "OFFICIAL_EQUIV": "OFFICIAL",
        "KERNEL_BOUND": "BOUND",
        "MODEL_ONLY": "MODEL",
        "FALLBACK_PLACEHOLDER": "FALLBACK",
        "MISSING": "MISS",
    }
    lines = [
        "# TensorLean 36-Family Contract Audit Scoreboard",
        "",
        f"- Families evaluated: **{data['total_families']}** (Lean check: `{data['check_lean']}`, Online SMT: `{data['use_smt']}`)",
        "- Grades: `OFFICIAL` (matches official contract) > `BOUND` (real PTX property, weaker than official) > `MODEL` (synthetic model, unbound to PTX) > `FALLBACK` (placeholder/tautology) > `MISS`",
        "",
        "## Summary by Dimension",
        "",
        "| Dimension | OFFICIAL | BOUND | MODEL | FALLBACK | MISS |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dim, cnts in data["summary_by_dimension"].items():
        lines.append(
            f"| {dim} | {cnts['OFFICIAL_EQUIV']} | {cnts['KERNEL_BOUND']} | {cnts['MODEL_ONLY']} | {cnts['FALLBACK_PLACEHOLDER']} | {cnts['MISSING']} |"
        )
    lines += [
        "",
        "## Per-Family Matrix",
        "",
        "| Family | Inst | Concrete | Structural | DLF | DRF | Functional | Numerics | Hardcoded | Time |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for r in data["families"]:
        if r["contract"] is None:
            lines.append(
                f"| `{r['family']}` | `{r['instance']}` | ERR | ERR | ERR | ERR | ERR | ERR | - | {r['elapsed_s']}s |"
            )
            continue
        dims = r["contract"]["dimensions"]
        hc = "YES" if r["contract"]["has_hardcoded_spec_proof"] else "no"
        lines.append(
            f"| `{r['family']}` | `{r['instance']}` "
            f"| {short[dims['Concrete']['grade']]} "
            f"| {short[dims['Structural']['grade']]} "
            f"| {short[dims['DLF']['grade']]} "
            f"| {short[dims['DRF']['grade']]} "
            f"| {short[dims['Functional']['grade']]} "
            f"| {short[dims['Numerics']['grade']]} "
            f"| {hc} | {r['elapsed_s']}s |"
        )
    lines.append("")
    return "\n".join(lines)


def write_scoreboard_artifacts(data: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scoreboard.json"
    md_path = out_dir / "scoreboard.md"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(format_scoreboard_markdown(data), encoding="utf-8")
    return json_path, md_path
