import Reconstruct.StmtElab
import Reconstruct.FootprintCert
import TensorLean.Check.Pipeline
import TensorLean.Cert.SpecBindEmit
import TensorLean.Spec.ConcreteHelpers

/-!
# Generic `fpExecB64` Concrete Multi-CTA `SGridStep*` Frame & TMA Footprint Synthesizer (`TensorLean.Cert.ConcreteB64Emit`)

Reconstructs the official `Internal/Concrete/Concrete.lean` proof synthesis pipeline using upstream
`Reconstruct.FootprintCert.fpExecB64` and `sgrid_footprint_of_fpExecB64`:
1. Runs `fpExecB64 [] stmt` offline to discover every TMA `.load`, TMA `.store`, and `.memStore`
   across ALL loops in the kernel (requires zero `loopHints`, zero `SymLoopVC`, and zero
   `stmtAsyncDsts` kernel reduction!).
2. Emits a single kernel-`rfl` certificate `fpExec_verified : checkFp (fpExecB64 [] body) = true := by rfl`
   matching the exact discovered `(tmapOffset, coordArity, flag)` tuples (and any `.memStore` site/width/count).
3. Whenever every global memory access is a constant-offset TMA op (`!hasMemStore && !hasDynamicTmap`),
   automatically emits `TmaAllowWrite`, `TmaAllowRead`, and `theorem sgrid_frame_and_footprint`
   directly instantiating upstream `sgrid_footprint_of_fpExecB64` across arbitrary multi-CTA
   `Relation.ReflTransGen (SGridStep L)` executions!

100% generic, zero kernel-name hardcoding, zero `sorryAx`, zero `native_decide`.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.FootprintCert
open TensorLean.Check

/-- Summary of all ops discovered by upstream `fpExecB64 [] stmt`. -/
structure ConcreteB64Plan where
  tmaStores      : List (Nat × Nat × Bool)        -- (tmapParamOff, coordArity, add)
  tmaLoads       : List (Nat × Nat × Bool)        -- (tmapParamOff, coordArity, gather4)
  memStores      : List (Nat × Width × Nat)       -- (site, width, count)
  hasDynamicTmap : Bool
  totalOps       : Nat
  deriving Repr

private def dedupList {α : Type} [BEq α] (xs : List α) : List α :=
  xs.foldl (init := []) fun acc x => if acc.contains x then acc else acc ++ [x]

/-- Run upstream `fpExecB64 [] stmt` and extract a `ConcreteB64Plan`. -/
def analyzeConcreteB64 (stmt : Stmt) : Option ConcreteB64Plan :=
  match fpExecB64 [] stmt with
  | none => none
  | some (_, _, ops) => Id.run do
    let mut stores : List (Nat × Nat × Bool) := []
    let mut loads : List (Nat × Nat × Bool) := []
    let mut mstores : List (Nat × Width × Nat) := []
    let mut dynTmap : Bool := false
    for op in ops do
      match op with
      | .store _ _ (.const p) cs add =>
        if p ≥ 0 then stores := stores ++ [(p.toNat, cs.length, add)]
        else dynTmap := true
      | .store .. => dynTmap := true
      | .load _ _ (.const p) cs g4 =>
        if p ≥ 0 then loads := loads ++ [(p.toNat, cs.length, g4)]
        else dynTmap := true
      | .load .. => dynTmap := true
      | .memStore site _ _ w cnt =>
        mstores := mstores ++ [(site, w, cnt)]
    pure (some {
      tmaStores := dedupList stores
      tmaLoads := dedupList loads
      memStores := dedupList mstores
      hasDynamicTmap := dynTmap
      totalOps := ops.length
    })

/-- True iff `plan` qualifies for automatic multi-CTA `sgrid_frame_and_footprint` via
    upstream `sgrid_footprint_of_fpExecB64` (pure constant-offset TMA ops). -/
def ConcreteB64Plan.supportsSgridB64 (p : ConcreteB64Plan) : Bool :=
  !p.hasDynamicTmap && p.memStores.isEmpty && (!p.tmaStores.isEmpty || !p.tmaLoads.isEmpty)

/-- True iff `plan` has constant-offset TMA ops plus direct global `.memStore` ops
    (mixed TMA + direct-store async kernels such as MQA Logits, FA3/FA4 Forward & Backward). -/
def ConcreteB64Plan.supportsMixedSgridB64 (p : ConcreteB64Plan) : Bool :=
  !p.hasDynamicTmap && !p.memStores.isEmpty && (!p.tmaStores.isEmpty || !p.tmaLoads.isEmpty)

private def emitB64Width : Width → String
  | .w8   => "Width.w8"
  | .w16  => "Width.w16"
  | .w32  => "Width.w32"
  | .w64  => "Width.w64"
  | .w128 => "Width.w128"

private def emitTupleList (xs : List (Nat × Nat × Bool)) : String :=
  "[" ++ String.intercalate ", " (xs.map fun (p, ar, f) => s!"({p}, {ar}, {f})") ++ "]"

private def emitMemStoreList (xs : List (Nat × Width × Nat)) : String :=
  "[" ++ String.intercalate ", " (xs.map fun (s, w, c) => s!"({s}, {emitB64Width w}, {c})") ++ "]"

private def emitTmapSpecBindings (lays : List TensorLean.Spec.ResolvedTmaLayout) : String :=
  let entries := lays.map fun l =>
    let dimsStr := "[" ++ String.intercalate ", " (l.boxDims.map toString) ++ "]"
    s!"({l.tmapOffset}, {reprStr l.fieldName}, {l.isOutput}, {dimsStr}, {l.swizzleBytes})"
  "[" ++ String.intercalate ", " entries ++ "]"

/-- Emit a standalone, kernel-verified `Concrete.lean` using `fpExecB64` (and `sgrid_footprint_of_fpExecB64`
    for all pure-TMA kernels). Returns `none` if `fpExecB64 [] stmt` returns `none` or finds zero TMA ops
    (in which case `FootprintEmit` uses the standard `fpExecStmt` path for non-TMA kernels). -/
def emitConcreteB64Certificate (embeddedPtx : String) (stmt : Stmt) (r : PipelineReport) (nsPrefix : String) :
    Option String := do
  let plan ← analyzeConcreteB64 stmt
  if plan.tmaStores.isEmpty && plan.tmaLoads.isEmpty then
    none

  let (specImports, specOpens, specTail) := match r.specInfo with
    | some sp => emitSpecConcreteTail stmt sp
    | none => ([], [], [])

  let storeClause : String :=
    if plan.hasDynamicTmap then "  | .store .. => true"
    else "  | .store _ _ (.const p) cs add => decide (0 ≤ p) && allowedTmaStores.contains (p.toNat, cs.length, add)"
  let loadClause : String :=
    if plan.hasDynamicTmap then "  | .load .. => true"
    else "  | .load _ _ (.const p) cs g4 => decide (0 ≤ p) && allowedTmaLoads.contains (p.toNat, cs.length, g4)"
  let memStoreClause : String :=
    if plan.memStores.isEmpty then ""
    else "  | .memStore site _ _ w cnt => allowedMemStores.contains (site, w, cnt)"

  let sgridSection : List String :=
    if plan.supportsSgridB64 then
      let memSpecFrameDecls : List String := match r.specInfo with
        | none => []
        | some sp => [
          "",
          "/-- Official `Lowered.*` `MemSpec.frame` multi-CTA `SGridStep*` theorem via `sgrid_footprint_of_fpExecB64_noPairStraddle`:",
          "    every global memory address disjoint from `OutputCell ∨ OutputBufferCell` is preserved across",
          "    arbitrary multi-CTA executions whenever TMA stores land inside `OutputCell ∨ OutputBufferCell`. -/",
          "theorem sgrid_memSpec_frame",
          "    {m n : Nat} {L : Launch ℝ} {regs : Fin m → Fin n → RegFile ℝ} {M₀ : Mem ℝ}",
          "    (hm8 : M₀.CellsLe8)",
          "    (hNoStraddle : ∀ a base d lo hi, base < a → a < base + d.bytes → M₀.rd base ≠ some ⟨d, .pair lo hi⟩)",
          s!"    (hPre : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).pre L M₀)",
          "    (hBase16 : ∀ p tm, L.tmaps p = some tm → tm.base % 16 = 0)",
          "    (hElemLe8 : ∀ p ∈ (allowedTmaStores.map (·.1)), ∀ tm, L.tmaps p = some tm → tm.elem.bytes ≤ 8)",
          "    (hTmaInOut : ∀ b w, TmaAllowWrite L b w →",
          s!"      ∀ (sz : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).Sizes) s i,",
          s!"        (LoweredSpec.of (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L).pre s i M₀ →",
          s!"        OutputCell (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L M₀ (b : ℤ) w ∨",
          s!"        OutputBufferCell (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L (b : ℤ) w)",
          "    {g : SGridConfig ℝ m n}",
          "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
          s!"    ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).frame L M₀ (CellFnMem.of g.global) ∧",
          "    (∀ c : Fin m, ∀ op ∈ (g.ctas c).sh.inflight,",
          "      AsyncOpAllowed (TmaAllowWrite L) (TmaAllowRead L) (stmtAsyncDsts body) op) := by",
          s!"  dsimp only [{sp.entryNamespace}.memSpec, MemSpec.of] at hPre",
          "  obtain ⟨sz₀, s₀, i₀, hpre₀⟩ := hPre.2.2.2.2.1",
          "  have hchk := fpExec_verified",
          "  cases hfp : fpExecB64 [] body with",
          "  | none => simp [hfp, checkFp] at hchk",
          "  | some res =>",
          "    rcases res with ⟨rOut, exOut, ops⟩",
          "    simp only [hfp, checkFp, List.all_eq_true] at hchk",
          "    have hmain := sgrid_footprint_of_fpExecB64_noPairStraddle hfp (pureTma_env_valid hchk hBase16 hElemLe8) hm8 (pureTma_far_witness L) hsteps",
          "    refine ⟨?_, hmain.2⟩",
          s!"    dsimp only [{sp.entryNamespace}.memSpec, MemSpec.of, frameOf, CellFnMem.of]",
          "    intro a ha",
          "    apply hmain.1 a",
          "    · intro b w hbw",
          "      have hdisj := ha sz₀ s₀ i₀ hpre₀ (b : ℤ) w (hTmaInOut b w hbw sz₀ s₀ i₀ hpre₀)",
          "      rcases hdisj with h1 | h2",
          "      · exact Or.inr (by exact_mod_cast h1)",
          "      · exact Or.inl (by exact_mod_cast h2)",
          "    · exact hNoStraddle a",
          "",
          "#print axioms sgrid_memSpec_frame"
        ]
      [ "",
        "/-- Exact global write footprint induced by this kernel's TMA store tensor maps. -/",
        "def TmaAllowWrite {𝕜 : Type} (L : Launch 𝕜) (a : Addr) (w : Width) : Prop :=",
        "  ∃ p ∈ (allowedTmaStores.map (·.1)), ∃ m, L.tmaps p = some m ∧",
        "    m.wellFormed ∧ m.elem = w ∧ m.elem.bytes ≤ 8 ∧ a % m.elem.bytes = 0 ∧",
        "    ∃ xs idx, xs.length = m.dims.length ∧ idx < m.boxElems ∧ (m.place xs 0 idx).1 = some a",
        "",
        "/-- Exact global read footprint induced by this kernel's TMA load tensor maps. -/",
        "def TmaAllowRead {𝕜 : Type} (L : Launch 𝕜) (a : Addr) (w : Width) : Prop :=",
        "  ∃ p ∈ (allowedTmaLoads.map (·.1)), ∃ m, L.tmaps p = some m ∧",
        "    ((m.wellFormed ∧ m.elem = w ∧ ∃ xs idx, xs.length = m.dims.length ∧ idx < m.boxElems ∧ (m.place xs 0 idx).1 = some a) ∨",
        "     (m.wellFormedGather4 ∧ m.elem = w ∧ ∃ xs idx, xs.length = 5 ∧ idx < m.gather4Elems ∧ (m.placeGather4 xs 0 idx).1 = some a))",
        "",
        "private theorem launch_cta_tmaps {𝕜 : Type} (L : Launch 𝕜) (c : Nat) :",
        "    (L.cta c).tmaps = L.tmaps := by",
        "  unfold Launch.cta; split <;> rfl",
        "",
        "private theorem fpEnvOk_none {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
        "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] (L : Launch 𝕜) (tid : Nat) :",
        "    FpEnvOk L tid (fun _ => none) :=",
        "  ⟨fun _ _ => rfl, (fun _ _ _ _ _ h => by cases h), (fun _ _ _ _ _ h => by cases h), (fun _ _ _ _ _ h => by cases h)⟩",
        "",
        "private theorem pureTma_env_valid {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
        "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] {m n : Nat} {L : Launch 𝕜} {ops : List SymTmaOp}",
        "    (hchk : ∀ op ∈ ops, isAllowedOp op = true)",
        "    (hBase16 : ∀ p tm, L.tmaps p = some tm → tm.base % 16 = 0)",
        "    (hElemLe8 : ∀ p ∈ (allowedTmaStores.map (·.1)), ∀ tm, L.tmaps p = some tm → tm.elem.bytes ≤ 8) :",
        "    ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option ℤ,",
        "      FpEnvOk (L.cta c.val) i.val env ∧ ∀ op ∈ ops, op.Valid env (L.cta c.val) (TmaAllowWrite L) (TmaAllowRead L) := by",
        "  intro c i",
        "  refine ⟨fun _ => none, fpEnvOk_none (L.cta c.val) i.val, fun op hop => ?_⟩",
        "  have hallow := hchk op hop",
        "  have hcta := launch_cta_tmaps L c.val",
        "  cases op with",
        "  | store s pc tm cs add =>",
        "    cases tm with",
        "    | const p =>",
        "      simp only [isAllowedOp, Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at hallow",
        "      have hpMem : p.toNat ∈ allowedTmaStores.map (·.1) := List.mem_map_of_mem hallow.2",
        "      simp only [SymTmaOp.Valid]",
        "      intro _",
        "      refine ⟨p, rfl, fun xs _ _ tm htm hwf hdim => ?_⟩",
        "      rw [hcta] at htm",
        "      have he8 := hElemLe8 p.toNat hpMem tm htm",
        "      refine ⟨he8, fun idx hidx a ha => ?_⟩",
        "      have hal := TensorLean.Spec.ConcreteHelpers.tma_place_aligned hwf he8 (hBase16 p.toNat tm htm) ha",
        "      exact ⟨⟨p.toNat, hpMem, tm, htm, hwf, rfl, he8, hal, xs, idx, hdim, hidx, ha⟩, hal⟩",
        "    | _ => simp [isAllowedOp] at hallow",
        "  | load s pc tm cs g4 =>",
        "    cases tm with",
        "    | const p =>",
        "      simp only [isAllowedOp, Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at hallow",
        "      have hpMem : p.toNat ∈ allowedTmaLoads.map (·.1) := List.mem_map_of_mem hallow.2",
        "      simp only [SymTmaOp.Valid]",
        "      intro _",
        "      refine ⟨p, rfl, fun xs _ _ tm htm hwf => ?_⟩",
        "      rw [hcta] at htm",
        "      cases g4 with",
        "      | false =>",
        "        simp only [Bool.false_eq_true, ↓reduceIte] at hwf ⊢",
        "        intro idx hidx a ha",
        "        exact ⟨p.toNat, hpMem, tm, htm, Or.inl ⟨hwf.1, rfl, xs, idx, hwf.2, hidx, ha⟩⟩",
        "      | true =>",
        "        simp only [↓reduceIte] at hwf ⊢",
        "        intro idx hidx a ha",
        "        exact ⟨p.toNat, hpMem, tm, htm, Or.inr ⟨hwf.1, rfl, xs, idx, hwf.2, hidx, ha⟩⟩",
        "    | _ => simp [isAllowedOp] at hallow",
        "  | memStore _ _ _ _ _ => simp [isAllowedOp] at hallow",
        "",
        "private theorem pureTma_far_witness {𝕜 : Type} (L : Launch 𝕜) :",
        "    ∃ a₀ : Addr,",
        "      (∀ b w, TmaAllowWrite L b w → b + w.bytes ≤ a₀ ∨ a₀ + 8 ≤ b) ∧",
        "      (∀ b w d, TmaAllowWrite L b w → w.double? = some d → d.bytes ≤ 8 → b % d.bytes = 0 → a₀ ≠ b + w.bytes) := by",
        "  refine ⟨TensorLean.Spec.ConcreteHelpers.tmaListUpperBound L (allowedTmaStores.map (·.1)) + 16, fun b w hbw => ?_, fun b w d hbw _ _ _ => ?_⟩",
        "  · rcases hbw with ⟨p, hp, m, hm, _, rfl, _, _, xs, idx, _, _, hpl⟩",
        "    have hle := TensorLean.Spec.ConcreteHelpers.tmaListUpperBound_ge hp hm hpl",
        "    exact Or.inl (Nat.le_trans hle (Nat.le_add_right _ 16))",
        "  · rcases hbw with ⟨p, hp, m, hm, _, rfl, _, _, xs, idx, _, _, hpl⟩",
        "    have hle := TensorLean.Spec.ConcreteHelpers.tmaListUpperBound_ge hp hm hpl",
        "    exact Nat.ne_of_gt (Nat.lt_of_le_of_lt hle (Nat.lt_add_of_pos_right (by decide)))",
        "",
        "/-- Operational multi-CTA `SGridStep*` global frame & inflight async TMA footprint soundness",
        "    proved directly from `fpExecB64 [] body` via upstream `sgrid_footprint_of_fpExecB64`",
        "    using `ConcreteHelpers.tma_place_aligned` and `tmaListUpperBound_ge` (zero `hStoreAlign`!). -/",
        "theorem sgrid_frame_and_footprint {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
        "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
        "    {m n : Nat} {L : Launch 𝕜} {regs : Fin m → Fin n → RegFile 𝕜} {M₀ : Mem 𝕜}",
        "    (hm8 : M₀.CellsLe8)",
        "    (hBase16 : ∀ p tm, L.tmaps p = some tm → tm.base % 16 = 0)",
        "    (hElemLe8 : ∀ p ∈ (allowedTmaStores.map (·.1)), ∀ tm, L.tmaps p = some tm → tm.elem.bytes ≤ 8)",
        "    {g : SGridConfig 𝕜 m n}",
        "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
        "    (∀ a,",
        "      (∀ b w, TmaAllowWrite L b w → b + w.bytes ≤ a ∨ a + 8 ≤ b) →",
        "      (∀ b w d, TmaAllowWrite L b w → w.double? = some d → d.bytes ≤ 8 → b % d.bytes = 0 → a ≠ b + w.bytes) →",
        "      g.global.rd a = M₀.rd a) ∧",
        "    (∀ c : Fin m, ∀ op ∈ (g.ctas c).sh.inflight,",
        "      AsyncOpAllowed (TmaAllowWrite L) (TmaAllowRead L) (stmtAsyncDsts body) op) := by",
        "  have hchk := fpExec_verified",
        "  cases hfp : fpExecB64 [] body with",
        "  | none => simp [hfp, checkFp] at hchk",
        "  | some res =>",
        "    rcases res with ⟨rOut, exOut, ops⟩",
        "    simp only [hfp, checkFp, List.all_eq_true] at hchk",
        "    exact sgrid_footprint_of_fpExecB64 hfp (pureTma_env_valid hchk hBase16 hElemLe8) hm8 (pureTma_far_witness L) hsteps",
        "",
        "#print axioms sgrid_frame_and_footprint"
      ] ++ memSpecFrameDecls
    else if plan.supportsMixedSgridB64 then
      let memSpecMixedDecls : List String := match r.specInfo with
        | none => []
        | some sp => [
          "",
          "/-- Official `Lowered.*` `MemSpec.frame` multi-CTA `SGridStep*` theorem for mixed TMA + direct-store",
          "    kernels via `sgrid_footprint_of_fpExecB64_noPairStraddle`: discharges all TMA loads/stores",
          "    automatically and preserves every address disjoint from `OutputCell ∨ OutputBufferCell`. -/",
          "theorem sgrid_memSpec_frame",
          "    {m n : Nat} {L : Launch ℝ} {regs : Fin m → Fin n → RegFile ℝ} {M₀ : Mem ℝ}",
          "    {MemAllowWrite : Addr → Width → Prop}",
          "    (hm8 : M₀.CellsLe8)",
          "    (hNoStraddle : ∀ a base d lo hi, base < a → a < base + d.bytes → M₀.rd base ≠ some ⟨d, .pair lo hi⟩)",
          s!"    (hPre : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).pre L M₀)",
          "    (hBase16 : ∀ p tm, L.tmaps p = some tm → tm.base % 16 = 0)",
          "    (hElemLe8 : ∀ p ∈ (allowedTmaStores.map (·.1)), ∀ tm, L.tmaps p = some tm → tm.elem.bytes ≤ 8)",
          "    (hMemBound : ∀ b w, MemAllowWrite b w → b + w.bytes ≤ 2 ^ 64)",
          "    (hMemStoreValid : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option ℤ,",
          "      FpEnvOk (L.cta c.val) i.val env ∧",
          "      ∀ op, (match fpExecB64 [] body with | some (_, _, ops) => op ∈ ops | none => False) →",
          "        match op with",
          "        | .memStore _ _ _ _ _ => op.Valid env (L.cta c.val) (MixedAllowWrite L MemAllowWrite) (TmaAllowRead L)",
          "        | _ => True)",
          "    (hWriteInOut : ∀ b w, MixedAllowWrite L MemAllowWrite b w →",
          s!"      ∀ (sz : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).Sizes) s i,",
          s!"        (LoweredSpec.of (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L).pre s i M₀ →",
          s!"        OutputCell (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L M₀ (b : ℤ) w ∨",
          s!"        OutputBufferCell (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L (b : ℤ) w)",
          "    {g : SGridConfig ℝ m n}",
          "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
          s!"    ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).frame L M₀ (CellFnMem.of g.global) ∧",
          "    (∀ c : Fin m, ∀ op ∈ (g.ctas c).sh.inflight,",
          "      AsyncOpAllowed (MixedAllowWrite L MemAllowWrite) (TmaAllowRead L) (stmtAsyncDsts body) op) := by",
          s!"  dsimp only [{sp.entryNamespace}.memSpec, MemSpec.of] at hPre",
          "  obtain ⟨sz₀, s₀, i₀, hpre₀⟩ := hPre.2.2.2.2.1",
          "  have hmain := sgrid_frame_and_footprint hm8 hBase16 hElemLe8 hMemBound hMemStoreValid hsteps",
          "  refine ⟨?_, hmain.2⟩",
          s!"  dsimp only [{sp.entryNamespace}.memSpec, MemSpec.of, frameOf, CellFnMem.of]",
          "  intro a ha",
          "  apply hmain.1 a",
          "  · intro b w hbw",
          "    have hdisj := ha sz₀ s₀ i₀ hpre₀ (b : ℤ) w (hWriteInOut b w hbw sz₀ s₀ i₀ hpre₀)",
          "    rcases hdisj with h1 | h2",
          "    · exact Or.inr (by exact_mod_cast h1)",
          "    · exact Or.inl (by exact_mod_cast h2)",
          "  · exact hNoStraddle a",
          "",
          "#print axioms sgrid_memSpec_frame"
        ]
      [ "",
        "/-- Exact global write footprint induced by this kernel's TMA store tensor maps. -/",
        "def TmaAllowWrite {𝕜 : Type} (L : Launch 𝕜) (a : Addr) (w : Width) : Prop :=",
        "  ∃ p ∈ (allowedTmaStores.map (·.1)), ∃ m, L.tmaps p = some m ∧",
        "    m.wellFormed ∧ m.elem = w ∧ m.elem.bytes ≤ 8 ∧ a % m.elem.bytes = 0 ∧",
        "    ∃ xs idx, xs.length = m.dims.length ∧ idx < m.boxElems ∧ (m.place xs 0 idx).1 = some a",
        "",
        "/-- Combined global write footprint for mixed TMA + direct `.memStore` kernels. -/",
        "def MixedAllowWrite {𝕜 : Type} (L : Launch 𝕜) (MemAllowWrite : Addr → Width → Prop) (a : Addr) (w : Width) : Prop :=",
        "  TmaAllowWrite L a w ∨ MemAllowWrite a w",
        "",
        "/-- Exact global read footprint induced by this kernel's TMA load tensor maps. -/",
        "def TmaAllowRead {𝕜 : Type} (L : Launch 𝕜) (a : Addr) (w : Width) : Prop :=",
        "  ∃ p ∈ (allowedTmaLoads.map (·.1)), ∃ m, L.tmaps p = some m ∧",
        "    ((m.wellFormed ∧ m.elem = w ∧ ∃ xs idx, xs.length = m.dims.length ∧ idx < m.boxElems ∧ (m.place xs 0 idx).1 = some a) ∨",
        "     (m.wellFormedGather4 ∧ m.elem = w ∧ ∃ xs idx, xs.length = 5 ∧ idx < m.gather4Elems ∧ (m.placeGather4 xs 0 idx).1 = some a))",
        "",
        "private theorem launch_cta_tmaps {𝕜 : Type} (L : Launch 𝕜) (c : Nat) :",
        "    (L.cta c).tmaps = L.tmaps := by",
        "  unfold Launch.cta; split <;> rfl",
        "",
        "/-- Operational multi-CTA `SGridStep*` global frame & inflight async TMA footprint soundness",
        "    for mixed TMA + direct-store kernels via upstream `sgrid_footprint_of_fpExecB64_noPairStraddle`:",
        "    all TMA loads/stores are discharged automatically from `fpExec_verified` using",
        "    `ConcreteHelpers.tma_place_aligned` and `tmaListUpperBound_ge` (zero `hStoreAlign`!). -/",
        "theorem sgrid_frame_and_footprint {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
        "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
        "    {m n : Nat} {L : Launch 𝕜} {regs : Fin m → Fin n → RegFile 𝕜} {M₀ : Mem 𝕜}",
        "    {MemAllowWrite : Addr → Width → Prop}",
        "    (hm8 : M₀.CellsLe8)",
        "    (hBase16 : ∀ p tm, L.tmaps p = some tm → tm.base % 16 = 0)",
        "    (hElemLe8 : ∀ p ∈ (allowedTmaStores.map (·.1)), ∀ tm, L.tmaps p = some tm → tm.elem.bytes ≤ 8)",
        "    (hMemBound : ∀ b w, MemAllowWrite b w → b + w.bytes ≤ 2 ^ 64)",
        "    (hMemStoreValid : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option ℤ,",
        "      FpEnvOk (L.cta c.val) i.val env ∧",
        "      ∀ op, (match fpExecB64 [] body with | some (_, _, ops) => op ∈ ops | none => False) →",
        "        match op with",
        "        | .memStore _ _ _ _ _ => op.Valid env (L.cta c.val) (MixedAllowWrite L MemAllowWrite) (TmaAllowRead L)",
        "        | _ => True)",
        "    {g : SGridConfig 𝕜 m n}",
        "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
        "    (∀ a,",
        "      (∀ b w, MixedAllowWrite L MemAllowWrite b w → b + w.bytes ≤ a ∨ a + 8 ≤ b) →",
        "      (∀ base d lo hi, base < a → a < base + d.bytes → M₀.rd base ≠ some ⟨d, .pair lo hi⟩) →",
        "      g.global.rd a = M₀.rd a) ∧",
        "    (∀ c : Fin m, ∀ op ∈ (g.ctas c).sh.inflight,",
        "      AsyncOpAllowed (MixedAllowWrite L MemAllowWrite) (TmaAllowRead L) (stmtAsyncDsts body) op) := by",
        "  have hchk := fpExec_verified",
        "  cases hfp : fpExecB64 [] body with",
        "  | none => simp [hfp, checkFp] at hchk",
        "  | some res =>",
        "    rcases res with ⟨rOut, exOut, ops⟩",
        "    simp only [hfp, checkFp, List.all_eq_true] at hchk",
        "    refine sgrid_footprint_of_fpExecB64_noPairStraddle hfp ?_ hm8 ?_ hsteps",
        "    · intro c i",
        "      obtain ⟨env, hok, hms⟩ := hMemStoreValid c i",
        "      refine ⟨env, hok, fun op hop => ?_⟩",
        "      have hallow := hchk op hop",
        "      have hcta := launch_cta_tmaps L c.val",
        "      cases op with",
        "      | store s pc tm cs add =>",
        "        cases tm with",
        "        | const p =>",
        "          simp only [isAllowedOp, Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at hallow",
        "          have hpMem : p.toNat ∈ allowedTmaStores.map (·.1) := List.mem_map_of_mem hallow.2",
        "          simp only [SymTmaOp.Valid]",
        "          intro _",
        "          refine ⟨p, rfl, fun xs _ _ tm htm hwf hdim => ?_⟩",
        "          rw [hcta] at htm",
        "          have he8 := hElemLe8 p.toNat hpMem tm htm",
        "          refine ⟨he8, fun idx hidx a ha => ?_⟩",
        "          have hal := TensorLean.Spec.ConcreteHelpers.tma_place_aligned hwf he8 (hBase16 p.toNat tm htm) ha",
        "          exact ⟨Or.inl ⟨p.toNat, hpMem, tm, htm, hwf, rfl, he8, hal, xs, idx, hdim, hidx, ha⟩, hal⟩",
        "        | _ => simp [isAllowedOp] at hallow",
        "      | load s pc tm cs g4 =>",
        "        cases tm with",
        "        | const p =>",
        "          simp only [isAllowedOp, Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at hallow",
        "          have hpMem : p.toNat ∈ allowedTmaLoads.map (·.1) := List.mem_map_of_mem hallow.2",
        "          simp only [SymTmaOp.Valid]",
        "          intro _",
        "          refine ⟨p, rfl, fun xs _ _ tm htm hwf => ?_⟩",
        "          rw [hcta] at htm",
        "          cases g4 with",
        "          | false =>",
        "            simp only [Bool.false_eq_true, ↓reduceIte] at hwf ⊢",
        "            intro idx hidx a ha",
        "            exact ⟨p.toNat, hpMem, tm, htm, Or.inl ⟨hwf.1, rfl, xs, idx, hwf.2, hidx, ha⟩⟩",
        "          | true =>",
        "            simp only [↓reduceIte] at hwf ⊢",
        "            intro idx hidx a ha",
        "            exact ⟨p.toNat, hpMem, tm, htm, Or.inr ⟨hwf.1, rfl, xs, idx, hwf.2, hidx, ha⟩⟩",
        "        | _ => simp [isAllowedOp] at hallow",
        "      | memStore s pc addr w cnt =>",
        "        have hvalid := hms (.memStore s pc addr w cnt) (by simp only [hfp]; exact hop)",
        "        exact hvalid",
        "    · refine ⟨max (2 ^ 64) (TensorLean.Spec.ConcreteHelpers.tmaListUpperBound L (allowedTmaStores.map (·.1))) + 16, fun b w hbw => ?_, fun b w d hbw _ _ _ => ?_⟩",
        "      · rcases hbw with htm | hmw",
        "        · rcases htm with ⟨p, hp, m, hm, _, rfl, _, _, xs, idx, _, _, hpl⟩",
        "          have hle := TensorLean.Spec.ConcreteHelpers.tmaListUpperBound_ge hp hm hpl",
        "          exact Or.inl (Nat.le_trans (Nat.le_trans hle (Nat.le_max_right _ _)) (Nat.le_add_right _ 16))",
        "        · exact Or.inl (Nat.le_trans (Nat.le_trans (hMemBound b w hmw) (Nat.le_max_left _ _)) (Nat.le_add_right _ 16))",
        "      · rcases hbw with htm | hmw",
        "        · rcases htm with ⟨p, hp, m, hm, _, rfl, _, _, xs, idx, _, _, hpl⟩",
        "          have hle := TensorLean.Spec.ConcreteHelpers.tmaListUpperBound_ge hp hm hpl",
        "          exact Nat.ne_of_gt (Nat.lt_of_le_of_lt (Nat.le_trans hle (Nat.le_max_right _ _)) (Nat.lt_add_of_pos_right (by decide)))",
        "        · exact Nat.ne_of_gt (Nat.lt_of_le_of_lt (Nat.le_trans (hMemBound b w hmw) (Nat.le_max_left _ _)) (Nat.lt_add_of_pos_right (by decide)))",
        "",
        "#print axioms sgrid_frame_and_footprint"
      ] ++ memSpecMixedDecls
    else []

  let allowedDefs : List String :=
    [ s!"def allowedTmaStores : List (Nat × Nat × Bool) := {emitTupleList plan.tmaStores}",
      s!"def allowedTmaLoads : List (Nat × Nat × Bool) := {emitTupleList plan.tmaLoads}",
      s!"/-- Spec-bound `CUtensorMap` parameter map: `(paramOffset, specField, isOutput, boxDims, swizzleBytes)`. -/",
      s!"def tmapSpecBindings : List (Nat × String × Bool × List Nat × Nat) := {emitTmapSpecBindings r.specMeta.tmaLayouts}" ] ++
    (if plan.memStores.isEmpty then []
     else [s!"def allowedMemStores : List (Nat × Width × Nat) := {emitMemStoreList plan.memStores}"])

  let tmaCoordSection : List String := [
    "",
    "private theorem shiftRight7_xor_low (a m : Nat) (hm : m < 128) : (a ^^^ m) >>> 7 = a >>> 7 := by",
    "  apply Nat.eq_of_testBit_eq; intro i",
    "  simp only [Nat.testBit_shiftRight, Nat.testBit_xor]",
    "  have hpow : (128 : Nat) ≤ 2 ^ (7 + i) := by",
    "    simpa [show (128 : Nat) = 2 ^ 7 by decide] using Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_right 7 i)",
    "  have hfalse : m.testBit (7 + i) = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hm hpow)",
    "  simp [hfalse]",
    "",
    "/-- Bit-level TMA/WGMMA shared-memory swizzle involution (`∀ sw a, sw.apply (sw.apply a) = a`). -/",
    "theorem swizzle_apply_involutive (sw : Swizzle) (a : Nat) :",
    "    sw.apply (sw.apply a) = a := by",
    "  cases sw with",
    "  | none => rfl",
    "  | b32 =>",
    "    simp only [Swizzle.apply]",
    "    have hlt : ((a >>> 7 &&& 1) <<< 4) < 128 := by",
    "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 1) ≤ 1 := Nat.and_le_right; omega",
    "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
    "  | b64 =>",
    "    simp only [Swizzle.apply]",
    "    have hlt : ((a >>> 7 &&& 3) <<< 4) < 128 := by",
    "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 3) ≤ 3 := Nat.and_le_right; omega",
    "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
    "  | b128 =>",
    "    simp only [Swizzle.apply]",
    "    have hlt : ((a >>> 7 &&& 7) <<< 4) < 128 := by",
    "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 7) ≤ 7 := Nat.and_le_right; omega",
    "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
    "",
    "/-- Every 2D TMA box placement lands strictly within `[0, d0) × [0, d1)` at exact `MemSpec` byte address. -/",
    "theorem tma_2d_place_in_bounds {m : TensorMap} {d0 d1 s1 b0 b1 : Nat} {x0 x1 : Int}",
    "    {src : Addr} {i : Nat} {a : Addr}",
    "    (hdims : m.dims = [d0, d1]) (hstr : m.strides = [s1]) (hbox : m.box = [b0, b1])",
    "    (hpl : (m.place [x0, x1] src i).1 = some a) :",
    "    0 ≤ x0 + (i % b0 : Nat) ∧ x0 + (i % b0 : Nat) < d0 ∧",
    "    0 ≤ x1 + (i / b0 % b1 : Nat) ∧ x1 + (i / b0 % b1 : Nat) < d1 ∧",
    "    a = m.base + (x0 + (i % b0 : Nat)).toNat * m.elem.bytes +",
    "        (x1 + (i / b0 % b1 : Nat)).toNat * s1 :=",
    "  TensorMap.place_fst_eq_2d hdims hstr hbox hpl"
  ]

  let matchArms : List String :=
    [storeClause, loadClause] ++
    (if memStoreClause.isEmpty then [] else [memStoreClause]) ++
    ["  | _ => false"]

  let lines : List String := [
    "import Reconstruct.StmtElab",
    "import Reconstruct.FootprintCert",
    "import TensorLean.Spec.ConcreteHelpers"
  ] ++ specImports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Concrete PTX `fpExecB64` Footprint certificate for `{r.kernelName}`.",
    s!"Discovered via `fpExecB64 [] body`: {plan.totalOps} total ops ({plan.tmaStores.length} distinct TMA store maps, {plan.tmaLoads.length} distinct TMA load maps, {plan.memStores.length} direct global store patterns).",
    "Directly parses compiled PTX via `stmt_of%` and verifies `fpExecB64 [] body` in Lean's kernel (`by rfl`).",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedSimpArgs false",
    "set_option linter.unusedVariables false",
    "set_option maxRecDepth 400000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Frontend",
    "open PtxSem.Symbolic.Reconstruct.PureCert",
    "open PtxSem.Symbolic.Reconstruct.FootprintCert"
  ] ++ specOpens ++ [
    "",
    s!"namespace {nsPrefix}.Concrete",
    "",
    s!"def ptx : String := {reprStr embeddedPtx}",
    "",
    s!"def body : Stmt := stmt_of% ptx {reprStr r.kernelName}",
    ""
  ] ++ allowedDefs ++ [
    "",
    "private def isAllowedOp : SymTmaOp → Bool"
  ] ++ matchArms ++ [
    "",
    "private def checkFp : Option (FpRegs × Bool × List SymTmaOp) → Bool",
    "  | some (_, _, ops) => ops.all isAllowedOp",
    "  | none => false",
    "",
    "set_option maxHeartbeats 8000000 in",
    "/-- Kernel-verified single-`rfl` B64 operational footprint check directly on compiled PTX `body`. -/",
    "theorem fpExec_verified :",
    "    checkFp (fpExecB64 [] body) = true := by",
    "  rfl",
    "",
    "#print axioms fpExec_verified"
  ] ++ tmaCoordSection ++ sgridSection ++ specTail ++ [
    "",
    s!"end {nsPrefix}.Concrete",
    ""
  ]
  some (String.intercalate "\n" lines)

end TensorLean.Cert
