import Spec
import Spec.Lowering.MemSpec

noncomputable section

open Spec Spec.Lowering PtxSem.Semantics Frontend

structure VecAdd_In (𝕜 : Type) (N : ℕ) where
  a : Tensor 𝕜 [N]
  b : Tensor 𝕜 [N]

structure VecAdd_Out (𝕜 : Type) (N : ℕ) where
  c : Tensor 𝕜 [N]

@[kernel "vec_add"]
def vec_add_spec {𝕜 : Type} [Field 𝕜] (N : ℕ) : KernelSpec (VecAdd_In 𝕜 N) (VecAdd_Out 𝕜 N) where
  Pre _ _ := True
  f_math _ input := { c := fun i => input.a[i] + input.b[i] }
  Layout := with (a, b, c, n)
    { inputs := [
        { tensor := input.a[i]
          var    := a
          layout := i },
        { tensor := input.b[i]
          var    := b
          layout := i },
        { tensor := N
          var    := n },
        { grid := ((n + 127) / 128, 1, 1) } ]
      outputs := [
        { tensor := output.c[i]
          var    := c
          layout := i } ] }

namespace vec_add

def params : List Param := [
  ⟨"a", 0, 8⟩,
  ⟨"b", 8, 8⟩,
  ⟨"c", 16, 8⟩,
  ⟨"n", 24, 4⟩]

def binding : Binding := fun srcName => List.lookup srcName [
  ("a", .param "a" 0 (.pointer (.float .fp32))),
  ("b", .param "b" 0 (.pointer (.float .fp32))),
  ("c", .param "c" 0 (.pointer (.float .fp32))),
  ("n", .param "n" 0 (.int .w32 true)),
  ("gridDim.x", .sreg .nctaidX),
  ("gridDim.y", .sreg .nctaidY),
  ("gridDim.z", .sreg .nctaidZ),
  ("blockDim.x", .sreg .ntidX),
  ("blockDim.y", .sreg .ntidY),
  ("blockDim.z", .sreg .ntidZ),
  ("gridid", .sreg .gridid)]

structure Sizes where
  N : ℕ

def divisibleBy : List (String × ℕ) := []

def stateViews : StateViews := { inputs := [], outputs := [] }

def memSpec {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] : MemSpec 𝕜 :=
  MemSpec.of (fun sz : Sizes => @vec_add_spec 𝕜 _ sz.N)
    params binding ⟨128, 1, 1⟩ divisibleBy stateViews

end vec_add

end
