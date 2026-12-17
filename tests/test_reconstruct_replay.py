"""Replay official certificate inputs without importing the write proof."""

import json
from pathlib import Path
import re

from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import audit_axioms, run_lean_direct


_FUNCTIONAL = (
    REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/Functional"
)


def test_rewrite_emitter_replays_nondefinitional_join(tmp_path: Path) -> None:
    driver = tmp_path / "EmitJoin.lean"
    driver.write_text(
        """import TensorLean.Cert.RewriteCertEmit
open PtxSem.Symbolic TensorLean.Cert TensorLean.Rewrite

#eval show IO Unit from do
  let k := SymTerm.app2 (.zbin .add .int) (.var .tid) (.const 1)
  let s := SymTerm.app2 (.zbin .add .int) (.const 1) (.var .tid)
  let plan : RewritePlan :=
    { rawKernel := k, rawSpec := s, normKernel := k, normSpec := s
      kernelStages := [], specStages := [], obligations := []
      joined := true, joinMethod := "replay test" }
  match emitMultiWriteCertModule "Generated" "nondefinitional join" [(0, "out", false, plan)] with
  | none => throw (IO.userError "joined plan did not emit a proof")
  | some source => IO.println source
""",
        encoding="utf-8",
    )
    result = run_lean_direct([str(driver)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "recon_stage_normal" in result.stdout
    generated = tmp_path / "GeneratedJoin.lean"
    generated.write_text(result.stdout, encoding="utf-8")
    ok, log = audit_axioms(generated)
    assert ok, log


def _check_official_fa4_join(tmp_path: Path, write: str) -> None:
    reference = (_FUNCTIONAL / write).read_text(encoding="utf-8")

    # Supply only the context, normalized DAGs and reference goal type.
    # Neither compilation below imports the official write theorem.
    header, delimiter, _ = reference.partition("\ninclude H\n")
    assert delimiter
    _, term_decl, terms = reference.partition("def termNormKernel : SymTerm :=")
    terms, stop, _ = terms.partition("\n/- Note:")
    assert term_decl and stop
    _, start, goal_type = reference.partition("theorem milestone_normK_eq_normS :")
    goal_type, stop, _ = goal_type.partition(" := by")
    assert start and stop

    driver = tmp_path / "EmitJoin.lean"
    driver.write_text(
        "import TensorLean.Cert.RewriteCertEmit\n"
        "open PtxSem.Symbolic\n\n"
        + term_decl
        + terms
        + """
#eval show IO Unit from do
  match TensorLean.Cert.emitExactRealJoin .unknown termNormSpec with
  | .ok _ => throw (IO.userError "unsupported term accepted")
  | .error _ => pure ()
  match TensorLean.Cert.emitExactRealJoin termNormKernel termNormSpec with
  | .error msg => throw (IO.userError msg)
  | .ok source =>
    IO.println "BEGIN GENERATED JOIN"
    IO.println source
    IO.println "END GENERATED JOIN"
""",
        encoding="utf-8",
    )
    result = run_lean_direct([str(driver)])
    assert result.returncode == 0, result.stdout + result.stderr
    _, start, emitted = result.stdout.partition("BEGIN GENERATED JOIN\n")
    emitted, stop, _ = emitted.partition("\nEND GENERATED JOIN")
    assert start and stop

    namespace = next(line.removeprefix("namespace ") for line in header.splitlines()
                     if line.startswith("namespace "))
    generated = tmp_path / "GeneratedJoin.lean"
    generated.write_text(
        header + delimiter + "\n" + emitted
        # Lean type-checks the generated theorem against the original statement.
        + f"\n\nexample :{goal_type} := milestone_normK_eq_normS H\n"
        + f"\nend CertProof\nend {namespace}\n"
        + "#print axioms " + namespace + ".milestone_normK_eq_normS\n",
        encoding="utf-8",
    )
    ok, log = audit_axioms(generated)
    assert ok, log


def test_official_fa4_short_lse_normalized_join(tmp_path: Path) -> None:
    _check_official_fa4_join(tmp_path, "Write0_Site1701_C0.lean")


def test_official_fa4_second_short_lse_normalized_join(tmp_path: Path) -> None:
    _check_official_fa4_join(tmp_path, "Write1_Site1704_C0.lean")


def _lean_string(source: str) -> str:
    return json.dumps(source, ensure_ascii=False)


def _lean_strings(parts: list[str]) -> str:
    return "[" + ", ".join(map(_lean_string, parts)) + "]"


def _staged_replay_input(reference: str) -> tuple[list[str], list[str], list[str]]:
    """Adapt the official short-LSE plan into the emitter's replay input."""
    simple = {
        "recon_stage_normal": ".normalize",
        "recon_cert_int": ".integer",
    }
    with_facts = {
        "recon_rule_step": ".ruleStep",
        "recon_apply_rules": ".applyRules",
        "recon_apply_decides": ".applyDecides",
        "recon_apply_align": ".applyAlign",
    }
    lemmas, kernel, spec = [], [], []
    declarations = re.finditer(
        r"^private lemma (\w+)([^\n]*?) :\n((?:[ \t].*\n)+)", reference, re.MULTILINE
    )
    for match in declarations:
        name, binders, body = match.groups()
        target, delimiter, proof = body.partition(" := by\n")
        if not delimiter:
            raise ValueError(f"Missing replay boundary in {name}")
        tactic = proof.strip()
        refs = re.fullmatch(r"(\w+) \[([^\n]*)\]", tactic)
        if tactic in simple:
            recipe = simple[tactic]
        elif refs and refs[1] in with_facts:
            arguments = _lean_strings([term.strip() for term in refs[2].split(",")])
            recipe = f"{with_facts[refs[1]]} {arguments}"
        elif name == "stage_k_2":
            # Range inputs for the reusable finite-softmax finalizer.
            upper = (
                "min (128 : ℤ) (((e_sz_seqlen_k [ctaidZ]) + 128) "
                "- (((e_sz_seqlen_k [ctaidZ]) + 127) / 128 * 128))"
            )
            bounds = ["0 : ℤ", "e_sz_seqlen_k [ctaidZ]", "0 : ℤ", upper]
            recipe = ".finiteSoftmaxFinalize " + " ".join(map(_lean_string, bounds))
        elif name == "stage_s_0":
            query = re.search(r"^\s*set qIdx : ℤ := (.+)$", proof, re.MULTILINE)
            if query is None:
                raise ValueError("Missing query-index term in stage_s_0")
            batch = "Finset.mem_Ico.mpr ⟨H.h_inView_0, H.h_inView_1⟩"
            head = "Finset.mem_Ico.mpr ⟨H.h_inView_2, H.h_inView_3⟩"
            zero = (
                f"(H.h_pre_5 _ ({batch}) _ ({head}) _ hQuery j "
                f"(Finset.mem_Ico.mpr ⟨hj0, (H.h_pre_3 _ ({batch})) ▸ hj⟩)).symm"
            )
            fields = [
                query[1],
                "e_sz_seqlen_q [ctaidZ]",
                "toSigned .w32 (p_16 % 4294967296)",
                "e_input_keySplit [ctaidZ, ctaidY, qIdx, j]",
                zero,
            ]
            recipe = ".zeroPartition ⟨" + ", ".join(map(_lean_string, fields)) + ', ["H.h_pre_17"]⟩'
        else:
            raise ValueError(f"Unrecognized replay recipe in {name}")

        if name.startswith(("stage_k_", "stage_s_")):
            left, equals, right = target.strip().partition(" =\n")
            assert equals and not binders
            stages = kernel if name.startswith("stage_k_") else spec
            assert int(name.rsplit("_", 1)[1]) == len(stages)
            stages.append(f"⟨{_lean_string(left)}, {_lean_string(right.strip())}, {recipe}, none⟩")
        else:
            lemmas.append(
                f"⟨{_lean_string(name)}, {_lean_string(binders)}, {_lean_string(target.strip())}, {recipe}⟩"
            )
    assert (len(lemmas), len(kernel), len(spec)) == (23, 3, 7)
    return lemmas, kernel, spec


def _check_official_fa4_staged_replay(tmp_path: Path, write: str) -> None:
    reference = (_FUNCTIONAL / write).read_text(encoding="utf-8")
    header, delimiter, _ = reference.partition("\ninclude H\n")
    assert delimiter
    _, term_decl, terms = reference.partition("def termNormKernel : SymTerm :=")
    terms, stop, _ = terms.partition("\n/- Note:")
    assert term_decl and stop
    lemmas, kernel, spec = _staged_replay_input(reference)

    driver = tmp_path / "EmitStagedReplay.lean"
    driver.write_text(
        "import TensorLean.Cert.RewriteCertEmit\nopen PtxSem.Symbolic TensorLean.Cert\n"
        + term_decl + terms
        + "\n#eval show IO Unit from do\n"
        + "  match emitStagedExactRealReplay termNormKernel termNormSpec\n"
        + "".join("    [" + ",\n     ".join(items) + "]\n" for items in (lemmas, kernel, spec))
        + "  with\n"
        + '  | .error msg => throw (IO.userError msg)\n'
        + '  | .ok source => IO.println source\n',
        encoding="utf-8",
    )
    result = run_lean_direct([str(driver)])
    assert result.returncode == 0, result.stdout + result.stderr
    namespace = next(line.removeprefix("namespace ") for line in header.splitlines()
                     if line.startswith("namespace "))
    names = ["milestone_kl_eq_normK", "milestone_normK_eq_normS",
             "milestone_normS_eq_rawS", "milestone_kl_eq_rawS"]
    checks = []
    for name in names:
        _, start, target = reference.partition(f"theorem {name} :")
        target, stop, _ = target.partition(" :=")
        assert start and stop
        checks.append(f"\nexample :{target} := {name} H\n")
    generated = tmp_path / "GeneratedStagedReplay.lean"
    generated.write_text(
        header + delimiter + "\n" + result.stdout + "".join(checks)
        + f"\nend CertProof\nend {namespace}\n#print axioms {namespace}.milestone_kl_eq_rawS\n",
        encoding="utf-8",
    )
    ok, log = audit_axioms(generated)
    assert ok, log


def test_official_fa4_short_lse_staged_replay(tmp_path: Path) -> None:
    _check_official_fa4_staged_replay(tmp_path, "Write0_Site1701_C0.lean")


def test_official_fa4_second_short_lse_staged_replay(tmp_path: Path) -> None:
    _check_official_fa4_staged_replay(tmp_path, "Write1_Site1704_C0.lean")
