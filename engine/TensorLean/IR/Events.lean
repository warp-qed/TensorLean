import PtxSem.Semantics.Syntax
import PtxSem.Symbolic.SymTerm

/-!
# Symbolic Events & Program Nodes (`TensorLean.IR.Events`)

Models the dynamic execution nodes `op @ ⟨cta, tid, iters⟩` from TensorLean (Paper §3–4):
- Memory accesses (`read`, `write`, `atomic`, `tmaLoad`, `tmaStore`, `cpAsync`, `tcMma`, `wgmma`)
- Synchronization operations (`barSync`, `barArrive`, `mbarInit`, `mbarArrive`, `mbarWait`,
  `wgmmaCommit`, `wgmmaWait`, `tcCommit`, `tcWait`, `clusterArrive`, `clusterWait`, `fenceProxyAsync`)
- Proxy classification (Generic vs Asynchronous proxy for `hb_fence`, Paper §3.2)
-/

namespace TensorLean.IR

open PtxSem.Semantics PtxSem.Symbolic

/-- PTX memory proxy kind (PTX ISA §8.9.5 Mixed-Proxy Extensions). -/
inductive ProxyKind where
  | generic
  | async
  deriving Repr, DecidableEq, BEq, Hashable

/-- Synchronization object identity in the happens-before graph. -/
inductive SyncObjId where
  | namedBar (id : SymTerm)
  | mbarrier (addr : SymTerm)
  | wgmmaGroup (warpgroup : Nat)
  | cpAsyncGroup
  | bulkGroup
  | clusterBar
  | tcgen05Queue (ld : Bool)
  deriving Repr

/-- Structural event kind emitted during symbolic execution of a `ThreadGroup`. -/
inductive EventKind where
  | memRead (space : Space) (addr : SymTerm) (bytes : Nat) (proxy : ProxyKind) (part : Nat := 0)
  | memWrite (space : Space) (addr : SymTerm) (bytes : Nat) (val : SymTerm) (proxy : ProxyKind) (part : Nat := 0)
  | memAtomic (space : Space) (op : AtomOp) (addr : SymTerm) (bytes : Nat) (rhs : SymTerm)
  | mbarInit (addr : SymTerm) (count : SymTerm)
  | mbarArrive (addr : SymTerm) (count : SymTerm) (txCount : Option SymTerm)
  | mbarExpectTx (addr : SymTerm) (txCount : SymTerm)
  | mbarWait (addr : SymTerm) (parity : SymTerm)
  | tmaLoad (dstShared : SymTerm) (tmap : SymTerm) (coords : List SymTerm) (mbar : SymTerm) (txBytes : SymTerm)
  | tmaStore (tmap : SymTerm) (coords : List SymTerm) (srcShared : SymTerm) (isReduce : Bool)
  | cpAsync (dstShared : SymTerm) (srcGlobal : SymTerm) (bytes : Nat)
  | cpAsyncCommit
  | cpAsyncWait (pending : Nat)
  | barSync (id : SymTerm) (count : Option SymTerm)
  | barArrive (id : SymTerm) (count : Option SymTerm)
  | wgmmaIssue (warpgroup : Nat) (shape : WgShape) (dRegCount : Nat := 0)
      (aDesc? : Option SymTerm := none) (bDesc : SymTerm := .unknown)
      (transA : Bool := false) (transB : Bool := false)
      (elemABytes : Nat := 2) (elemBBytes : Nat := 2)
  | wgmmaCommit (warpgroup : Nat)
  | wgmmaWait (warpgroup : Nat) (pending : Nat)
  | tcMmaIssue (dTmem : SymTerm) (bDesc : SymTerm) (idesc : SymTerm) (aDesc? : Option SymTerm := none)
  | tcCommit (mbar : SymTerm)
  | tcWait (ld : Bool)
  | stmatrix (trans : Bool) (addr : SymTerm) (regCount : Nat)
  | ldmatrix (trans : Bool) (addr : SymTerm) (regCount : Nat)
  | clusterArrive (relaxed : Bool)
  | clusterWait
  | fenceProxyAsync (space : Option Space)
  deriving Repr

/-- A symbolic execution node `op @ ⟨group, site, order, iters⟩` guarded by `pathGuard`. -/
structure SymEvent where
  id        : Nat
  groupId   : Nat
  site      : Nat
  order     : Nat
  loopDepth : Nat := 0
  loopSites : List Nat := []
  guard     : SymTerm := .const 1
  kind      : EventKind
  deriving Repr

namespace SymEvent

/-- True if the event is a generic-proxy thread write (relevant for `hb_fence`). -/
def isThreadWrite (e : SymEvent) : Bool :=
  match e.kind with
  | .memWrite _ _ _ _ .generic _ => true
  | .memAtomic .. => true
  | _ => false

/-- True if the event executes on the asynchronous proxy (TMA, cp.async, WGMMA, tcgen05). -/
def isAsyncProxy (e : SymEvent) : Bool :=
  match e.kind with
  | .memRead _ _ _ .async _ => true
  | .memWrite _ _ _ _ .async _ => true
  | .tmaLoad .. | .tmaStore .. | .cpAsync .. => true
  | .wgmmaIssue .. | .tcMmaIssue .. => true
  | _ => false

/-- True if the event is a proxy fence (`fence.proxy.async`). -/
def isFenceProxyAsync (e : SymEvent) : Bool :=
  match e.kind with
  | .fenceProxyAsync _ => true
  | _ => false

/-- True if the event is a release synchronization point (pushes local writes in Push-Pull). -/
def isRelease (e : SymEvent) : Bool :=
  match e.kind with
  | .barSync .. | .barArrive .. | .mbarArrive .. | .tmaLoad .. | .tmaStore ..
  | .cpAsyncCommit | .wgmmaCommit .. | .tcCommit .. | .clusterArrive false => true
  | _ => false

/-- True if the event is an acquire synchronization point (pulls remote writes in Push-Pull). -/
def isAcquire (e : SymEvent) : Bool :=
  match e.kind with
  | .barSync .. | .mbarWait .. | .cpAsyncWait .. | .wgmmaWait .. | .tcWait .. | .clusterWait => true
  | _ => false

/-- Memory space touched by a memory access event, if any. -/
def memSpace? (e : SymEvent) : Option Space :=
  match e.kind with
  | .memRead sp .. | .memWrite sp .. | .memAtomic sp .. => some sp
  | .tmaLoad .. | .cpAsync .. => some .shared
  | .tmaStore .. => some .global
  | _ => none

end SymEvent

end TensorLean.IR
