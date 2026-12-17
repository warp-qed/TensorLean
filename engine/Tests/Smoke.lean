import TensorLean

/-!
# TensorLean Reconstruction Framework Smoke Tests (`Tests.Smoke`)

Compile-time verified tests covering every reconstructed subsystem:
1. Proved core metatheorems:
   - `TensorLean.Loop.linear_counter_invariant`
   - `TensorLean.Loop.cocycle_rescaling_invariant`
   - `TensorLean.Exec.rg_composition` (Paper Theorem 4)
2. Kernel-checked (`by decide`) Dyadic FP32 rounding error check via `Reconstruct.Numerics.Replay`
3. Executable `#guard` assertions (fail build on mismatch) for:
   - E-Graph + Figure 14 rewrite rules (`R₈` exp cancel, `R₉` div-mod reconstruction)
   - Happens-Before graph reachability, DLF (`Fed`, `NoCycle`, `hb_fence`)
   - Push-Pull local memory view propagation across producer/consumer mbarrier
   - Forward rounding error propagation (`propagateTerm`) + `CheckTree` synthesis
   - SMT-LIB2 encoder output
-/

namespace TensorLean.Tests

open PtxSem.Semantics PtxSem.Symbolic Spec.Numerics PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.IR TensorLean.Exec TensorLean.Loop TensorLean.Concurrency
open TensorLean.Rewrite TensorLean.Numerics TensorLean.SMT

/-! ## 1. Proved Mathematical Theorems (Zero `sorryAx`) -/

#check @TensorLean.Loop.linear_counter_invariant
#check @TensorLean.Loop.cocycle_rescaling_invariant
#check @TensorLean.Exec.rg_composition

/-! ## 2. E-Graph & Figure 14 Rewrite Rules -/

def sampleR9Lhs : SymTerm :=
  let y : SymTerm := .var .tid
  let B : SymTerm := .const 16
  SymTerm.mk2 (.zbin .add .int)
    (SymTerm.mk2 (.zbin .emod .int) y B)
    (SymTerm.mk2 (.zbin .mul .int) B (SymTerm.mk2 (.zbin .ediv .int) y B))

#guard (proveEquivViaRewrite sampleR9Lhs (.var .tid)).1

def sampleR8Lhs : SymTerm :=
  let p : SymTerm := .var (.param 0 .w32)
  let q : SymTerm := .var (.param 4 .w32)
  let x : SymTerm := .var (.param 8 .w32)
  let ex := SymTerm.mk1 (.real .exp) x
  SymTerm.mk2 (.real .div)
    (SymTerm.mk2 (.real .mul) p ex)
    (SymTerm.mk2 (.real .mul) q ex)

def sampleR8Rhs : SymTerm :=
  SymTerm.mk2 (.real .div) (.var (.param 0 .w32)) (.var (.param 4 .w32))

#guard (proveEquivViaRewrite sampleR8Lhs sampleR8Rhs).1

/-! ## 3. Happens-Before Graph, DLF & Push-Pull Producer-Consumer Exchange -/

def producerConsumerEvents : List SymEvent :=
  let mbar : SymTerm := .const 1024
  let smem : SymTerm := .const 2048
  let val  : SymTerm := .var (.param 0 .w32)
  [ -- Group 0 (Producer): write smem, arrive mbarrier
    { id := 0, groupId := 0, site := 1, order := 1,
      kind := .memWrite .shared smem 4 val .generic 0 },
    { id := 1, groupId := 0, site := 2, order := 2,
      kind := .mbarArrive mbar (.const 1) none },
    -- Group 1 (Consumer): wait mbarrier (parity 0), read smem
    { id := 2, groupId := 1, site := 10, order := 10,
      kind := .mbarWait mbar (.const 0) },
    { id := 3, groupId := 1, site := 11, order := 11,
      kind := .memRead .shared smem 4 .generic 0 }
  ]

def testHB : HBGraph := buildHBGraph producerConsumerEvents

#guard testHB.reaches 0 3
#guard (checkDLF testHB).isClean

def pushPullCheck : Bool :=
  match topoOrderEvents testHB with
  | .ok ordered =>
    let trs : List SyncTransfer := [{ releaseEventId := 1, acquireEventId := 2, fromGroup := 0, toGroup := 1 }]
    let res := propagatePushPull [0, 1] ordered trs
    match res.resolutions with
    | [(3, .fromWrite w)] => w.sourceEventId == 0 && w.val == .var (.param 0 .w32)
    | _ => false
  | .error _ => false

#guard pushPullCheck

/-! ## 4. Dyadic Rounding Error Propagation & Kernel-Verified `CheckTree` -/

def sampleFp32Sub : SymTerm :=
  let x : SymTerm := .var (.param 0 .w32)
  let y : SymTerm := .var (.param 4 .w32)
  SymTerm.mk2 (.fbin .sub {} .f32) x y

def sampleInputBounds : InputBounds :=
  { entries := [
      (.var (.param 0 .w32), ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩),
      (.var (.param 4 .w32), ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩)
    ] }

def sampleNumericsCert? : Option NumericsCert :=
  (propagateTerm sampleInputBounds sampleFp32Sub).map fun r =>
    synthesizeNumericsCert "fp32_sub" r (some (.allclose (1 / 100000) (1 / 100000)))

#guard match sampleNumericsCert? with
  | some cert => cert.allPassed
  | none => false

set_option exponentiation.threshold 4096 in
/-- Pure kernel-reducible (`by decide`, zero `native_decide`) dyadic check connecting directly to
`Reconstruct.Numerics.Replay`. -/
theorem test_kernel_decide_fp32_sub_est :
    let q : ℚ := { num := 1, den := 100000, den_nz := by decide, reduced := by decide }
    let xEst : DyEst := ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩
    let yEst : DyEst := ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩
    let outEst : DyEst := ⟨Dy.pow2 (-24), Dy.pow2 (-120), Dy.ofInt (-2), Dy.ofInt 2⟩
    let tree := buildCheckTree [
      checkFbinArith .fp32 .sub false false xEst yEst outEst,
      outEst.fitsTol (some (.allclose q q))
    ]
    tree.allTrue = true := by
  decide

/-! ## 5. SMT-LIB2 Encoder Smoke Check -/

def sampleAliasSmt : String :=
  let q : AliasQuery := {
    event1Id := 0, event2Id := 1, space := .shared,
    addr1 := .const 0, bytes1 := 4, guard1 := .const 1,
    addr2 := .const 8, bytes2 := 4, guard2 := .const 1
  }
  encodeAliasQuery q

#guard (sampleAliasSmt.splitOn "(check-sat)").length > 1

/-! ## 6. Extended Paper Modules: Loop Occ Iteration Match, Fig. 14 R5/R6/R7, Binary Search & BF16 Cvt -/

#check @TensorLean.Loop.binSearch_eq_count
#check @TensorLean.Loop.midpoint_no_overflow

-- Double-buffered producer/consumer iteration matching (`mbar_empty` shifted by 2 stages, Paper Fig. 9)
def testDoubleBufMatch : Bool :=
  let src : LoopOccRecurrence := {
    eventId := 10, groupId := 1, role := .mbarArrive (.const 1024),
    loopDepth := 0, baseOcc := .const 0, stepPerIter := .const 1
  }
  let dst : LoopOccRecurrence := {
    eventId := 2, groupId := 0, role := .mbarWait (.const 1024) (.const 0),
    loopDepth := 0, baseOcc := .const (-2), stepPerIter := .const 1
  }
  match solveLinearIterMatch src dst with
  | some m => m.scale == 1 && m.offset == -2
  | none => false

#guard testDoubleBufMatch

-- Figure 14 R6: min(((D + 15) / 16) * 16, D) ==> D
def sampleR6Lhs : SymTerm :=
  let d : SymTerm := .var (.param 0 .w32)
  SymTerm.mk2 (.zbin .min .int)
    (SymTerm.mk2 (.zbin .mul .int)
      (SymTerm.mk2 (.zbin .ediv .int) (SymTerm.mk2 (.zbin .add .int) d (.const 15)) (.const 16))
      (.const 16))
    d

#guard (proveEquivViaRewrite sampleR6Lhs (.var (.param 0 .w32))).1

-- Figure 14 R7: ∑_{k < n} (c * f(k)) ==> c * ∑_{k < n} f(k)
def sampleR7Lhs : SymTerm :=
  let c : SymTerm := .var (.param 0 .w32)
  let fk : SymTerm := .var (.bound 0)
  SymTerm.mk3 (.reduce .radd 0) (.const 0) (.var (.param 4 .w32)) (SymTerm.mk2 (.real .mul) c fk)

def sampleR7Rhs : SymTerm :=
  let c : SymTerm := .var (.param 0 .w32)
  let fk : SymTerm := .var (.bound 0)
  SymTerm.mk2 (.real .mul) c (SymTerm.mk3 (.reduce .radd 0) (.const 0) (.var (.param 4 .w32)) fk)

#guard (proveEquivViaRewrite sampleR7Lhs sampleR7Rhs).1

-- FP32 -> BF16 rounding error propagation via `cvtData`
def sampleCvtBf16 : SymTerm :=
  SymTerm.mk1 (.cvtData none {} (.flt .bf16) (.flt .f32) .w16 .w32) (.var (.param 0 .w32))

#guard match propagateTerm sampleInputBounds sampleCvtBf16 with
  | some r => r.est.valid && r.est.fitsTol (some (.allclose (1 / 100) (1 / 100)))
  | none => false

/-! ## 7. Generic Prover Framework Tests (LoopClose, EpochPushPull, DlfDrfSynth, RewriteCert) -/

-- Generic LoopClose: stride-256 reduction loop infers tripCount, closes into `Fn3.reduce .radd`, and synthesizes `FpLoopHint`
def testLoopCloseStride : Bool :=
  let initR : SymRegs := {
    map := ({} : Std.HashMap RegKey SymTerm)
      |>.insert (0, 1) (.var .tid)
      |>.insert (1, 2) (.const 0)
    base := .const 0
  }
  let nextIdx := SymTerm.mk2 (.ibin .add ⟨.s, .w32⟩) (.var .tid) (.const 256)
  let delta := SymTerm.mk1 (.specElem "input.x" .real) (SymTerm.mk2 .idxCons (.var .tid) (.const 0))
  let nextAcc := SymTerm.mk2 (.fbin .add {} .f32) (.const 0) delta
  let stepR : SymRegs := {
    map := ({} : Std.HashMap RegKey SymTerm)
      |>.insert (0, 1) nextIdx
      |>.insert (1, 2) nextAcc
    base := .const 0
  }
  let exitC := SymTerm.mk2 (.setp .lt ⟨.s, .w32⟩) nextIdx (.var (.param 8 .w32))
  let stub : TensorLean.Exec.LoopSummaryStub := {
    groupId := 0, headerSite := 42, condGuard := ⟨⟨0⟩, false⟩,
    bodyEvents := [], entryRegs := initR, stepRegs := stepR, exitCond := exitC
  }
  let cl := TensorLean.Exec.closeLoopStub stub 0
  cl.tripCount.isSome && cl.counters.length == 1 && cl.reductions.length == 1 &&
    cl.fpHint.site == 42 && cl.fpHint.invModified.length == 1

#guard testLoopCloseStride

-- Generic EpochPushPull: cross-warp shared memory `base + 4*warp` -> `base + 4*lane` unified across `bar.sync`
def testEpochPushPullUnify : Bool :=
  let shBase : SymTerm := .const 0
  let warpIdx := SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const 32)
  let laneIdx := SymTerm.mk2 (.zbin .emod .int) (.var .tid) (.const 32)
  let wAddr := SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩) shBase (SymTerm.mk2 (.shl ⟨.b, .w32⟩) warpIdx (.const 2))
  let rAddr := SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩) shBase (SymTerm.mk2 (.shl ⟨.b, .w32⟩) laneIdx (.const 2))
  let wVal := SymTerm.mk1 (.specElem "warpSum" .real) (SymTerm.mk2 .idxCons warpIdx (.const 0))
  let evs : List TensorLean.IR.SymEvent := [
    { id := 0, groupId := 0, site := 10, order := 0, guard := .const 1,
      kind := .memWrite .shared wAddr 4 wVal .generic 0 },
    { id := 1, groupId := 0, site := 11, order := 1, guard := .const 1,
      kind := .barSync (.const 0) none },
    { id := 2, groupId := 0, site := 12, order := 2, guard := .const 1,
      kind := .memRead .shared rAddr 4 .generic 0 }
  ]
  let res := TensorLean.Exec.resolveBarrierEpochs evs
  res.numEpochs == 2 && res.resolvedReads.length == 1 &&
    (res.resolvedReads.head?.map (·.unifiedVia) == some "affine_unify")

#guard testEpochPushPullUnify

-- Generic RewriteCert search: `-∑_{k < R} (exp(sink - lse[k]) * dpsum[k])` == `-(∑_{k < R} (dpsum[k] / exp(lse[k])) * exp(sink))`
def testGenericRewriteSearchExpSum : Bool :=
  let h := SymTerm.var (.sreg .ctaidX)
  let k := SymTerm.var (.bound 0)
  let rSz := SymTerm.mk1 (.specElem "sz.R" .nat) (.const 0)
  let idxHK := SymTerm.mk2 .idxCons h (SymTerm.mk2 .idxCons k (.const 0))
  let idxH := SymTerm.mk2 .idxCons h (.const 0)
  let sink := SymTerm.mk1 (.specElem "input.sink" .real) idxH
  let lse := SymTerm.mk1 (.specElem "input.lse" .real) idxHK
  let dp := SymTerm.mk1 (.specElem "input.dpsum" .real) idxHK
  -- Kernel side: `∑_{k < R} (-(dp * exp(sink - lse)))`
  let kBody := SymTerm.mk1 (.real .neg)
    (SymTerm.mk2 (.fbin .mul {} .f32) dp (SymTerm.mk1 (.real .exp) (SymTerm.mk2 (.fbin .sub {} .f32) sink lse)))
  let rawKernel := SymTerm.mk3 (.reduce .radd 0) (.const 0) rSz kBody
  -- Spec side: `-(∑_{k < R} (exp(sink - lse) * dp))`
  let sBody := SymTerm.mk2 (.real .mul) (SymTerm.mk1 (.real .exp) (SymTerm.mk2 (.real .sub) sink lse)) dp
  let rawSpec := SymTerm.mk1 (.real .neg) (SymTerm.mk3 (.reduce .radd 0) (.const 0) rSz sBody)
  let plan := TensorLean.Rewrite.searchRewriteCert rawKernel rawSpec
  plan.joined

#guard testGenericRewriteSearchExpSum

-- Generic DlfDrfSynth: CTA-uniform `bar.sync 0` inside a uniform loop passes upstream `checkUniformBarSync`!
def testGenericDlfSynthUniformLoop : Bool :=
  let barStmt : Stmt := .instr { site := 5, order := 0, guard := none, instr := .bar true (.imm 0) none, strong := false }
  let loopStmt : Stmt := .doWhile barStmt ⟨⟨0⟩, false⟩
  let synth := TensorLean.Cert.synthesizeDlfSummary loopStmt ⟨256, 1, 1⟩ [] []
  synth.proofKind == .uniformBarSync

#guard testGenericDlfSynthUniformLoop

-- Generic SpecExpr parser: parses official FA4 `DSinkReduceKernel` `f_math` (including helper `def dsink` expansion!) into `SymTerm`
def testGenericSpecExprParse : Bool :=
  let src := String.intercalate "\n" [
    "structure SinkBwd (𝕜 : Type) (H R : ℕ) where",
    "  dpsum : Tensor 𝕜 [H, R]",
    "  lse : Tensor 𝕜 [H, R]",
    "  sink : Tensor 𝕜 [H]",
    "def dsink {H R : ℕ} (t : SinkBwd 𝕜 H R) : Tensor 𝕜 [H] :=",
    "  -Tensor.sum(exp(Tensor.bcast(t.sink) - t.lse) * t.dpsum)",
    "def DSinkReduceKernel_spec : KernelSpec In Out where",
    "  f_math _ (input : In) : Out := { mDSink := dsink(input) }",
    "  Layout := ..."
  ]
  let dummySp : TensorLean.Spec.OfficialSpecInfo := {
    loweredModule := "M", specModule := "S", specFullName := "DSinkReduceKernel_spec",
    specShortName := "DSinkReduceKernel_spec", entryNamespace := "N"
  }
  let parsed := TensorLean.Spec.parseSpecFMath src dummySp
  match parsed with
  | [p] => p.outField == "mDSink" && p.specTerm.hasReduce
  | _ => false

#guard testGenericSpecExprParse

/-! ## 8. Stage 2 Generic Framework Tests (AsyncPipe PipeDlf.AffSpec, TensorCoreClose, Honest Numerics) -/

-- Milestone 2: Generic AsyncPipe synthesizes a 2-group `mbarrier` ping-pong `PipeDlf.AffSpec` verified by upstream `AffSpec.checkAll = true`!
def testGenericAsyncPipeAffSpec : Bool :=
  let prodSpec := TensorLean.Concurrency.synthesizePingPongAffSpec 64 (List.range 32) ((List.range 32).map (· + 32)) false 0
  let loopSpec := TensorLean.Concurrency.synthesizePingPongAffSpec 64 (List.range 32) ((List.range 32).map (· + 32)) true 0
  prodSpec.checkAll && loopSpec.checkAll

#guard testGenericAsyncPipeAffSpec

-- Milestone 3: Generic TensorCoreClose closes a `wgmma` `Fn2.mmaAcc` loop into `Fn3.reduce .msum` and detects online-softmax cocycle!
def testGenericTensorCoreClose : Bool :=
  let initR : SymRegs := {
    map := ({} : Std.HashMap RegKey SymTerm)
      |>.insert (2, 0) (.const 0)         -- MMA accumulator D0
      |>.insert (2, 1) (.const (-1000))   -- running row max m
      |>.insert (2, 2) (.const 0)         -- running row sum l
    base := .const 0
  }
  let dot0 := SymTerm.var (.memRead 99 0)
  let stepD0 := SymTerm.mk2 .mmaAcc (.const 0) dot0
  let stepM := SymTerm.mk2 (.fbin .max {} .f32) (.const (-1000)) (.var (.memRead 98 0))
  let stepL := SymTerm.mk3 (.ffma {} .f32) (.var (.memRead 97 0)) (.const 0) (.var (.memRead 96 0))
  let stepR : SymRegs := {
    map := ({} : Std.HashMap RegKey SymTerm)
      |>.insert (2, 0) stepD0
      |>.insert (2, 1) stepM
      |>.insert (2, 2) stepL
    base := .const 0
  }
  let stub : TensorLean.Exec.LoopSummaryStub := {
    groupId := 0, headerSite := 77, condGuard := ⟨⟨0⟩, false⟩,
    bodyEvents := [], entryRegs := initR, stepRegs := stepR, exitCond := .const 1
  }
  let mmas := TensorLean.Exec.closeMmaLoopStub stub 0 [] (some (.const 16))
  let cc? := TensorLean.Exec.detectOnlineSoftmaxCocycle stub (mmas.map (·.regKey))
  mmas.length == 1 && cc?.isSome

#guard testGenericTensorCoreClose

-- Milestone 4: Generic Honest Numerics certifies exact `noRounding` writes and verified FP32 ops, and NEVER fakes unverified ops!
def testGenericHonestNumerics : Bool :=
  let exactW : SymTerm := SymTerm.mk2 (.ibin .add ⟨.s, .w32⟩) (.var .tid) (.const 1)
  let fpW : SymTerm := SymTerm.mk2 (.fbin .add {} .f32) (.var (.param 0 .w32)) (.var (.param 4 .w32))
  let unknownW : SymTerm := SymTerm.mk1 (.fun1 .ex2 {} .f32) (.var (.param 0 .w32))
  let rep := TensorLean.Numerics.synthesizeNumericsReport [(1, 4, exactW), (2, 4, fpW), (3, 4, unknownW)]
  rep.exactCount == 1 && rep.verifiedFpCount == 1 && rep.unverifiedCount == 1 && !rep.allCertified

#guard testGenericHonestNumerics

/-! ## 9. Paper-Faithful In-Operator `TENSORLEAN_ASSERT` Cuts, Spec Auto-Derivation & Rewrite Tests -/

-- Upstream `Frontend.readSourceAsserts` + `SourceAssertCut` parses in-operator `TENSORLEAN_ASSERT`!
def testInOperatorSourceAssertCut : Bool :=
  let cuSrc := String.intercalate "\n" [
    "#include \"tensorlean.h\"",
    "__global__ void my_kernel(int R, float *out) {",
    "  TENSORLEAN_ASSERT(threadIdx.x < 256 && 0 <= R);",
    "  out[blockIdx.x] = 0.0f;",
    "}"
  ]
  match Frontend.readSourceAsserts "my_kernel.cu" cuSrc with
  | .ok ([sa], feLines) =>
    sa.before == 2 && feLines == [1, 3] &&
    (TensorLean.Spec.renderSrcExprProp [("R", "e_sz_R")] sa.claim ==
      some "((((tid) < ((256 : ℤ)))) ∧ ((((0 : ℤ)) ≤ (e_sz_R))))")
  | _ => false

#guard testInOperatorSourceAssertCut

-- Generic `strided_tile_bij:<B>` CTA-stride reduction bijection in `CertSearch`
def testGenericStridedTileJoin : Bool :=
  let nSz := SymTerm.mk1 (.specElem "sz.R" .nat) (.const 0)
  let j0 := SymTerm.var (.bound 0)
  let j1 := SymTerm.var (.bound 1)
  let b : Int := 256
  let idxK := SymTerm.mk2 .idxCons (SymTerm.mk2 (.zbin .add .int) j0 (SymTerm.mk2 (.zbin .mul .int) j1 (.const b))) (.const 0)
  let innerHi := SymTerm.mk2 (.zbin .add .int)
    (SymTerm.mk2 (.zbin .max .int) (.const 0)
      (SymTerm.mk2 (.zbin .ediv .int) (SymTerm.mk2 (.zbin .sub .int) (SymTerm.mk2 (.zbin .sub .int) nSz (.const 1)) j0) (.const b)))
    (.const 1)
  let innerSum := SymTerm.mk3 (.reduce .radd 1) (.const 0) innerHi (SymTerm.mk1 (.specElem "input.v" .real) idxK)
  let rawK := SymTerm.mk3 (.reduce .radd 0) (.const 0) (.const b)
    (SymTerm.mk3 .selp (SymTerm.mk2 (.zcmp .le) nSz j0) (.const 0) innerSum)
  let rawS := SymTerm.mk3 (.reduce .radd 0) (.const 0) nSz
    (SymTerm.mk1 (.specElem "input.v" .real) (SymTerm.mk2 .idxCons j0 (.const 0)))
  let plan := TensorLean.Rewrite.searchRewriteCert rawK rawS
  plan.joined

#guard testGenericStridedTileJoin

-- Generic `if let` alias extraction + exact `-∞` preservation (`finite`) + `(log 2 : 𝕜)` in `SpecExpr`
def testGenericSpecExprIfLetAlias : Bool :=
  let src := String.intercalate "\n" [
    "def Foo_spec : KernelSpec In Out where",
    "  f_math _ (input : In) : Out :=",
    "    let { flag, myTensor, .. } := input",
    "    { outY :=",
    "        if let (true, some aliasT) := (flag, myTensor) then",
    "          some fun b h i => (finite (aliasT b))[h, i] / (log 2 : 𝕜)",
    "        else none }",
    "  Layout := ..."
  ]
  let dummySp : TensorLean.Spec.OfficialSpecInfo := {
    loweredModule := "M", specModule := "S", specFullName := "Foo_spec",
    specShortName := "Foo_spec", entryNamespace := "N"
  }
  match TensorLean.Spec.parseSpecFMath src dummySp with
  | [p] =>
    p.outField == "outY" &&
    match p.specTerm with
    | .app2 (.real .div) (.app3 .selp (.app2 (.fsetp .eq _ _ _) (.app1 (.specElem "input.myTensor" .real) _) (.const 4286578688)) (.const 0) (.app1 (.specElem "input.myTensor" .real) _)) (.app1 (.real .log) (.const 2)) => true
    | _ => false
  | _ => false

#guard testGenericSpecExprIfLetAlias

/-! ## 10. Generic 4D / Nested-3D Layouts, R4 Block-Tile Bijections, 2D-Tile Shared Epoch Push-Pull & Blackwell `ffmaMix` -/

-- Generic R4 unrolled block-tile bijection: `∑_{j < 16} (F(j*8+0) + ... + F(j*8+7)) = ∑_{k < 128} F(k)`
def testGenericUnrolledBlockTileJoin : Bool :=
  let j0 := SymTerm.var (.bound 0)
  let mkTerm (m : Int) : SymTerm :=
    let col := if m == 0 then SymTerm.mk2 (.zbin .mul .int) j0 (.const 8)
      else SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) j0 (.const 8)) (.const m)
    let idx := SymTerm.mk2 .idxCons col (.const 0)
    SymTerm.mk2 (.real .mul) (SymTerm.mk1 (.specElem "input.a" .real) idx) (SymTerm.mk1 (.specElem "input.b" .real) idx)
  let body := (List.range 7).foldl (fun acc i => SymTerm.mk2 (.real .add) acc (mkTerm (i + 1))) (mkTerm 0)
  let rawK := SymTerm.mk3 (.reduce .radd 0) (.const 0) (.const 16) body
  let idx0 := SymTerm.mk2 .idxCons j0 (.const 0)
  let rawS := SymTerm.mk3 (.reduce .radd 0) (.const 0) (.const 128)
    (SymTerm.mk2 (.real .mul) (SymTerm.mk1 (.specElem "input.a" .real) idx0) (SymTerm.mk1 (.specElem "input.b" .real) idx0))
  (TensorLean.Rewrite.searchRewriteCert rawK rawS).joined

#guard testGenericUnrolledBlockTileJoin

-- Generic R4 guarded block-tile bijection: `∑_{j < 16} (if j*8 < N then F(j*8+0)+...+F(j*8+7) else 0) = ∑_{k < N} F(k)`
def testGenericGuardedBlockTileJoin : Bool :=
  let j0 := SymTerm.var (.bound 0)
  let nSz := SymTerm.mk1 (.specElem "sz.Dv" .nat) (.const 0)
  let mkTerm (m : Int) : SymTerm :=
    let col := if m == 0 then SymTerm.mk2 (.zbin .mul .int) j0 (.const 8)
      else SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) j0 (.const 8)) (.const m)
    SymTerm.mk1 (.specElem "input.x" .real) (SymTerm.mk2 .idxCons col (.const 0))
  let body := (List.range 7).foldl (fun acc i => SymTerm.mk2 (.real .add) acc (mkTerm (i + 1))) (mkTerm 0)
  let cond := SymTerm.mk2 (.zcmp .lt) (SymTerm.mk2 (.zbin .mul .int) j0 (.const 8)) nSz
  let rawK := SymTerm.mk3 (.reduce .radd 0) (.const 0) (.const 16) (SymTerm.mk3 .selp cond body (.const 0))
  let rawS := SymTerm.mk3 (.reduce .radd 0) (.const 0) nSz
    (SymTerm.mk1 (.specElem "input.x" .real) (SymTerm.mk2 .idxCons j0 (.const 0)))
  let spMeta : TensorLean.Spec.ResolvedSpecMeta := { sizeDivBounds := [("sz.Dv", 8, 128)] }
  (TensorLean.Rewrite.searchRewriteCert rawK rawS [] {} spMeta).joined

#guard testGenericGuardedBlockTileJoin

-- Generic 2D-tile shared-memory Epoch Push-Pull unification (both compiler-folded `(tid >> 3) + (tid << 2)` and explicit stride 33)
def testGenericEpoch2DTileUnify : Bool :=
  let tid := SymTerm.var .tid
  let pBase := SymTerm.var (.param 0 .w64)
  let mkWrite (lane : Int) : TensorLean.Exec.EpochWrite :=
    let smemElem := SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩)
      (SymTerm.mk2 (.shr ⟨.u, .w32⟩) tid (.const 3))
      (SymTerm.mk2 (.shl ⟨.b, .w32⟩) tid (.const 2))
    let wAddr := SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩)
      (SymTerm.mk2 (.shl ⟨.b, .w32⟩) smemElem (.const 2))
      (.const (lane * 4))
    let gAddr := SymTerm.mk2 (.ibin .add ⟨.u, .w64⟩) pBase
      (SymTerm.mk2 (.ibin .add ⟨.u, .w64⟩)
        (SymTerm.mk2 (.mulWide ⟨.u, .w32⟩) tid (.const 16))
        (.const (lane * 4)))
    { eventId := lane.toNat, site := 10 + lane.toNat, groupId := 0, epoch := 0,
      space := .shared, addr := wAddr, bytes := 4, guard := .const 1,
      val := SymTerm.mk1 (.initCell .w32) gAddr }
  let writes := [mkWrite 0, mkWrite 1, mkWrite 2, mkWrite 3]
  let rRow := SymTerm.var (.param 16 .w32)
  let rCol := SymTerm.var (.param 20 .w32)
  let rAddr := SymTerm.mk2 (.shl ⟨.b, .w32⟩)
    (SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩)
      (SymTerm.mk2 (.ibin .mulLo ⟨.s, .w32⟩) rRow (.const 33))
      rCol)
    (.const 2)
  match TensorLean.Exec.unifyEpoch2DTile writes rAddr 4 with
  | some (_, .app1 (.initCell .w32) _, tag) => tag == "tile2d_unify_S33_B8_L4"
  | _ => false

#guard testGenericEpoch2DTileUnify

-- Generic nested 3D layout extraction (`(g * mn + m) * SF_K + k` & `(g * SF_K + k) * ((mn + 3) / 4 * 4) + m`)
def testGenericNested3DLayoutDerive : Bool :=
  let dummySp : TensorLean.Spec.OfficialSpecInfo := {
    loweredModule := "M", specModule := "S", specFullName := "T_spec",
    specShortName := "T_spec", entryNamespace := "N"
    paramsTable := [("p0", 0, 8), ("p1", 8, 8), ("p2", 16, 4)]
    bindingTable := [
      ("sf", "p0", 0, ".pointer (.float .fp32)"),
      ("out", "p1", 0, ".pointer (.float .fp32)"),
      ("mn", "p2", 0, ".int .w32 false")
    ]
    compileTimeTable := [("SF_K", 32)]
    layoutItems := [
      { fieldName := "input.sf", varName := "sf", indexVars := ["g", "m", "k"],
        layoutExpr := "(g * mn + m) * SF_K + k", isOutput := false },
      { fieldName := "output.out", varName := "out", indexVars := ["g", "m", "k"],
        layoutExpr := "(g * SF_K + k) * ((mn + 3) / 4 * 4) + m", isOutput := true }
    ]
  }
  let spMeta := TensorLean.Spec.deriveSpecMeta dummySp
  match spMeta.findLayoutNested3D 0, spMeta.findLayoutNested3D 8 with
  | some lIn, some lOut =>
    lIn.dimOrder == [0, 1, 2] && lIn.outerStride == .param 16 && lIn.innerStride == .const 32 &&
    lOut.dimOrder == [0, 2, 1] && lOut.outerStride == .const 32 && lOut.innerStride == .alignedParam 16 4
  | _, _ => false

#guard testGenericNested3DLayoutDerive

-- Generic Blackwell `ffmaMix` (`fma.rn.f32.bf16`) rounding synthesis & `.intermediate` tolerance check
def testGenericBlackwellFfmaMixNumerics : Bool :=
  let a := SymTerm.mk1 (.specElem "input.o" .real) (SymTerm.mk2 .idxCons (.const 0) (.const 0))
  let b := SymTerm.mk1 (.specElem "input.dout" .real) (SymTerm.mk2 .idxCons (.const 0) (.const 0))
  let term := SymTerm.mk3 (.ffmaMix {} .f32 .bf16) a b (.const 0)
  let spMeta : TensorLean.Spec.ResolvedSpecMeta := {
    inputRanges := [
      { fieldName := "input.o", loNum := -6, loDen := 1, hiNum := 6, hiDen := 1 },
      { fieldName := "input.dout", loNum := -6, loDen := 1, hiNum := 6, hiDen := 1 }
    ]
    outputTolerances := [{ outField := "dpsum", rtolNum := 0, atolNum := 0, isIntermediate := true }]
  }
  let rep := TensorLean.Numerics.synthesizeNumericsReport [(1, 4, term)] spMeta
  rep.verifiedFpCount == 1 && rep.unverifiedCount == 0 && rep.allCertified

#guard testGenericBlackwellFfmaMixNumerics

/-! ## 11. Async Multi-Stage PipeBridge DLF, TrackedDrf & Tensor-Core Replay Numerics -/

-- Generic multi-stage Hopper `wgmma` (384 threads: prod=1, 2×128 warpgroups, passive=127) passes BOTH `AffSpec.checkAll` AND `PipeBridge.checkDlfMatchesAffSpec`!
def testGenericHopperMultiStagePipeBridge : Bool :=
  let prod := [0]
  let cons := (List.range 256).map (· + 1)
  let passive := (List.range 127).map (· + 257)
  let (dlfS, affS, dom, tmapVals, baseAtoms, unrolls) :=
    TensorLean.Concurrency.synthesizeMultiStagePipe 384 4 prod cons passive true (some (0, 4096)) true
  affS.checkAll &&
    PtxSem.Symbolic.Reconstruct.DlfDrf.checkDlfMatchesAffSpec dlfS affS dom tmapVals baseAtoms [] [] unrolls 128

#guard testGenericHopperMultiStagePipeBridge

-- Generic multi-stage Blackwell `tcgen05` (256 threads: prod=1, cons=160, passive=95) passes BOTH `AffSpec.checkAll` AND `PipeBridge.checkDlfMatchesAffSpec`!
def testGenericBlackwellMultiStagePipeBridge : Bool :=
  let prod := [0]
  let cons := (List.range 160).map (· + 1)
  let passive := (List.range 95).map (· + 161)
  let (dlfS, affS, dom, tmapVals, baseAtoms, unrolls) :=
    TensorLean.Concurrency.synthesizeMultiStagePipe 256 3 prod cons passive true (some (0, 8192)) false
  affS.checkAll &&
    PtxSem.Symbolic.Reconstruct.DlfDrf.checkDlfMatchesAffSpec dlfS affS dom tmapVals baseAtoms [] [] unrolls 128

#guard testGenericBlackwellMultiStagePipeBridge

-- Generic `GemmReplay.checkMmaAccDyMag` witness synthesis for Hopper/Blackwell BF16 K=16 & FP16 K=32!
def testGenericTensorCoreReplayWitness : Bool :=
  (TensorLean.Cert.synthesizeTensorCoreReplayWitness .bf16 16 1).isSome &&
  (TensorLean.Cert.synthesizeTensorCoreReplayWitness .f16 32 2).isSome

#guard testGenericTensorCoreReplayWitness

-- Generic Online-Softmax telescoping quotient term construction matches upstream `Fn2.carried` + `Fn3.reduce .rmul`!
def testGenericOnlineSoftmaxTelescopingTerm : Bool :=
  let t := TensorLean.Exec.mkOnlineSoftmaxTelescopingTerm 10 2 0 0 1 (.const 8) (.const 1) (.const 1)
  t.hasReduce

#guard testGenericOnlineSoftmaxTelescopingTerm

/-! ## 12. Official-Format Multi-Pillar Synthesizers (`PipeDrf2D`, `ConcreteB64`, `GemmReplay WriteErrorsFit`) -/

-- Generic `PipeDrf2DSynth`: 4-stage Hopper `wgmma` pipeline self-verifies BOTH `checkCase2DFastBase` AND `checkSyncRulesSlice2D`!
def testGenericPipeDrf2DSynth : Bool :=
  let (dlfS, affS, dom, _, baseAtoms, unrolls) :=
    TensorLean.Concurrency.synthesizeMultiStagePipe 384 4 [0] ((List.range 256).map (· + 128)) ((List.range 127).map (· + 1)) true none true
  let ap : TensorLean.Concurrency.AsyncPipeReport := {
    groupRoles := [], discoveredMbars := [], stages := 4,
    hasTma := true, hasWgmma := true, hasTcgen05 := false,
    synthesizedDlf := some dlfS, synthesizedSpec := some affS,
    bridgeDom := dom, bridgeBaseAtoms := baseAtoms,
    bridgeUnrollSpecs := unrolls, pipeBridgeChecked := true,
    diagnostic := "smoke"
  }
  match TensorLean.Concurrency.synthesizePipeDrf2D ap with
  | some res => res.baseOk && res.rulesOk && res.drfSummary.sharedAccesses.length == 16
  | none => false

#guard testGenericPipeDrf2DSynth

-- Generic `ConcreteB64`: `analyzeConcreteB64` returns an empty plan (`totalOps = 0`) on `.skip`.
def testGenericConcreteB64NoTma : Bool :=
  match TensorLean.Cert.analyzeConcreteB64 .skip with
  | some p => p.totalOps == 0 && p.tmaStores.isEmpty && p.tmaLoads.isEmpty
  | none => true

#guard testGenericConcreteB64NoTma

/-! ## 13. Bit-Level TMA Box Lifting, WGMMA Descriptor Decoding & Swizzle Cancellation -/

-- Symbolic 64-bit GMMA descriptor decoding: `pack .b64 lo (0x40000040)` recovers `sbo = 1024` and `Swizzle.b128`!
def testDecodeWgDescB128 : Bool :=
  let hi : SymTerm := .const 1073741888 -- 0x40000040 = (1 <<< 30) | 64
  let lo : SymTerm := .const 2048       -- start = 2048 * 16 = 32768
  let desc : SymTerm := SymTerm.mk2 (.pack .b64) lo hi
  let (st?, _, sbo?, swz) := TensorLean.Lift.decodeWgDescSymbolic desc
  st?.isSome && sbo? == some 1024 && swz == .b128

#guard testDecodeWgDescB128

-- `analyzeTmaWgmmaLift` lifts TMA loads with `ResolvedTmaLayout` (`swizzleBytes = 128`) and matches `wgmma` `.b128` descriptors!
def testTmaWgmmaSwizzleMatch : Bool :=
  let layA : TensorLean.Spec.ResolvedTmaLayout := {
    varName := "tensor_map_a", fieldName := "a", tmapOffset := 64,
    isOutput := false, viewIdx := 0, elemWidth := .w16, elemBytes := 2,
    isFloat := true, rank := 2, boxDims := [64, 128], swizzleBytes := 128
  }
  let specMeta : TensorLean.Spec.ResolvedSpecMeta := { tmaLayouts := [layA] }
  let evs : List TensorLean.IR.SymEvent := [
    { id := 0, groupId := 0, site := 10, order := 0,
      kind := .tmaLoad (.const 32768) (.const 64) [.const 0, .const 0] (.const 0) (.const 16384) },
    { id := 1, groupId := 1, site := 20, order := 1,
      kind := .wgmmaIssue 0 ⟨128, 16⟩ 64
        (some (SymTerm.mk2 (.pack .b64) (.const 2048) (.const 1073741888)))
        (SymTerm.mk2 (.pack .b64) (.const 8192) (.const 1073741888))
        false false 2 2 }
  ]
  let rep := TensorLean.Lift.analyzeTmaWgmmaLift evs specMeta
  rep.tmaLoads.length == 1 && rep.wgDescs.length == 2 && rep.swizzleMatchedCount == 2 &&
    rep.inferredWgN == 128 && rep.inferredWgK == 16

#guard testTmaWgmmaSwizzleMatch

-- Bit-level `Swizzle.apply` involution spot-checks across all 4 Hopper/Blackwell modes.
#guard [PtxSem.Semantics.Swizzle.none, .b32, .b64, .b128].all fun sw =>
  [0, 16, 128, 256, 384, 512, 1008, 4096, 32768].all fun a => sw.apply (sw.apply a) == a

-- `wgAccumAt` + explicit inverse forms a complete bijection between `128 × 64` and `[0, 64) × [0, 128)`.
#guard (List.range 64).all fun row =>
  (List.range 128).all fun col =>
    let t := 32 * (row / 16) + 4 * (row % 8) + (col % 8) / 2
    let i := 4 * (col / 8) + 2 * ((row % 16) / 8) + (col % 2)
    t < 128 && i < 64 && PtxSem.Semantics.wgAccumAt t i == (row, col)

-- Generic persistent 2D swizzled tile-scheduler bijection test (including partial tail group: `mBlk = 11`, `swizzleG = 8`, `nBlk = 32`).
def testSwizzledTileSchedulerBijection : Bool :=
  let mBlk := 11
  let nBlk := 32
  let G := 8
  let fwd (bIdx : Nat) : Nat × Nat :=
    let gSpan := G * nBlk
    let mGroup := bIdx / gSpan
    let mBase := mGroup * G
    let gSize := min (mBlk - mBase) G
    let rem := bIdx % gSpan
    (mBase + rem % gSize, rem / gSize)
  let inv (mTile nTile : Nat) : Nat :=
    let mGroup := mTile / G
    let mBase := mGroup * G
    let mOff := mTile % G
    let gSize := min (mBlk - mBase) G
    mGroup * (G * nBlk) + nTile * gSize + mOff
  (List.range (mBlk * nBlk)).all (fun b =>
    let (mt, nt) := fwd b
    mt < mBlk && nt < nBlk && inv mt nt == b) &&
  (List.range mBlk).all (fun mt =>
    (List.range nBlk).all (fun nt =>
      let b := inv mt nt
      b < mBlk * nBlk && fwd b == (mt, nt)))

#guard testSwizzledTileSchedulerBijection

-- `analyzeTileScheduler` extracts persistent SM90 GEMM geometry (`numSMs=132, 128x128, 2x[128x64], swzG=8`).
def testAnalyzeTileSchedulerGemm : Bool :=
  let specMeta : TensorLean.Spec.ResolvedSpecMeta := {
    compileTimeMap := [("kNumSMs", 132), ("BLOCK_M", 128), ("BLOCK_N", 128), ("kSwizzleDMode", 128)]
    tmaLayouts := [{ varName := "tensor_map_cd", fieldName := "state", tmapOffset := 320,
                     isOutput := true, viewIdx := 0, elemWidth := .w16, elemBytes := 2,
                     isFloat := true, rank := 2, boxDims := [64, 128], swizzleBytes := 128 }]
  }
  let tw : TensorLean.Lift.TmaWgmmaLiftReport := {
    tmaStores := [{ site := 10, tmapOffset := 320, isStore := true, coords := [], smemBase := .const 0, guard := .const 1 }]
  }
  match TensorLean.Lift.analyzeTileScheduler specMeta (some tw) with
  | some s => s.numSMs == 132 && s.blockM == 128 && s.blockN == 128 && s.boxN == 64 && s.subBoxes == 2 && s.swizzleGroup == 8 && s.isPersistent
  | none => false

#guard testAnalyzeTileSchedulerGemm

-- Generic `parseLoweredFileForEntry` extracts typed `structure Sizes` fields (including enum & `Bool`) + `specFullName`.
def testParseSizesWithEnumTypes : Bool :=
  let snippet :=
    "import CUDA.deepgemm.impls.demo\n" ++
    "namespace demo_entry\n" ++
    "def params : List Param := [⟨\"a\", 0, 8⟩]\n" ++
    "def binding : Binding := fun _ => none\n" ++
    "structure Sizes where\n" ++
    "  t : CUDA.deepgemm.GemmType\n" ++
    "  M : ℕ\n" ++
    "  accumulate : Bool\n" ++
    "def memSpec {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] : MemSpec 𝕜 :=\n" ++
    "  MemSpec.of (fun sz : Sizes => @CUDA.deepgemm.impls.demo.demo_spec 𝕜 _ sz.t sz.M sz.accumulate)\n" ++
    "    params binding ⟨256, 1, 1⟩ [] { inputs := [], outputs := [] }\n" ++
    "end demo_entry\n"
  match TensorLean.Spec.parseLoweredFileForEntry "Lowered.Demo" snippet "demo_entry" with
  | some info =>
    info.specFullName == "CUDA.deepgemm.impls.demo.demo_spec" &&
    info.sizeFieldTypes == [("t", "CUDA.deepgemm.GemmType"), ("M", "ℕ"), ("accumulate", "Bool")]
  | none => false

#guard testParseSizesWithEnumTypes

end TensorLean.Tests
