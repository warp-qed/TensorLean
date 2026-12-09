import PtxSem.Symbolic.SymTerm

/-!
# Loop Ranking Functions & Termination Obligations (`TensorLean.Loop.Ranking`)

Models loop termination obligations (Paper §3.3, Theorem 3):
- For tile loops, ranking functions are synthesized automatically from the loop induction variable
  (e.g., `N - k` or `⌈(hi - idx) / step⌉`).
- For non-tile loops (such as binary search in FA4 `CuBlocksToBatchKernel`, where `rank = hi - lo`,
  or dynamic persistent schedulers), user-provided ranking functions are accepted.
- Generates the two SMT obligations per loop:
  1. Non-negativity: `cond(n) → rank(n, args) ≥ 0`
  2. Strict decrease: `cond(n) → rank(n + 1, args) < rank(n, args)`
-/

namespace TensorLean.Loop

open PtxSem.Symbolic

/-- Source of a loop ranking function. -/
inductive RankingSource where
  | synthesizedTile
  | userProvided
  deriving Repr, DecidableEq

/-- A loop ranking function paired with its loop condition and next-iteration rank expression. -/
structure LoopRanking where
  headerSite  : Nat
  source      : RankingSource
  loopCond    : SymTerm
  rankCurr    : SymTerm
  rankNext    : SymTerm
  deriving Repr

/-- Verification obligations for a loop ranking function to be sent to SMT. -/
structure RankingObligations where
  headerSite     : Nat
  /-- Must be valid (negation UNSAT): `loopCond → rankCurr ≥ 0` -/
  nonNegCheck    : SymTerm
  /-- Must be valid (negation UNSAT): `loopCond → rankNext < rankCurr` -/
  decreaseCheck  : SymTerm
  deriving Repr

/-- Build the non-negativity and strict-decrease obligations for a `LoopRanking`. -/
def buildRankingObligations (r : LoopRanking) : RankingObligations :=
  let geZero := SymTerm.mk2 (.zcmp .ge) r.rankCurr (.const 0)
  let ltCurr := SymTerm.mk2 (.zcmp .lt) r.rankNext r.rankCurr
  let implies (p q : SymTerm) : SymTerm :=
    SymTerm.mk2 (.pbin .or) (SymTerm.mk1 .pnot p) q
  { headerSite := r.headerSite
    nonNegCheck := implies r.loopCond geZero
    decreaseCheck := implies r.loopCond ltCurr }

end TensorLean.Loop
