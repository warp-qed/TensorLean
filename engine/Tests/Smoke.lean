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

end TensorLean.Tests
