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

end TensorLean.Tests
