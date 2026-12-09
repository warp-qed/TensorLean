import Spec
import Spec.Lowering.MemSpec

noncomputable section

open Spec Spec.Lowering PtxSem.Semantics Frontend

structure ScalarAxpy_In (𝕜 : Type) where
  x : Tensor 𝕜 [1]
  alpha : 𝕜
  bias : 𝕜

structure ScalarAxpy_Out (𝕜 : Type) where
  out : Tensor 𝕜 [1]

@[kernel "axpy"]
def scalar_axpy_spec {𝕜 : Type} [Field 𝕜] : KernelSpec (ScalarAxpy_In 𝕜) (ScalarAxpy_Out 𝕜) where
  Pre _ _ := True
  f_math _ input := { out := fun i => input.alpha * input.x[i] + input.bias }
  Layout := with (ptr, alpha, bias)
    { inputs := [
        { tensor := input.x[i]
          var    := ptr
          layout := i },
        { tensor := input.alpha
          var    := alpha },
        { tensor := input.bias
          var    := bias },
        { grid := (1, 1, 1) } ]
      outputs := [
        { tensor := output.out[i]
          var    := ptr
          layout := i } ] }

namespace axpy

def params : List Param := [
  ⟨"ptr", 0, 8⟩,
  ⟨"alpha", 8, 4⟩,
  ⟨"bias", 12, 4⟩]

def binding : Binding := fun srcName => List.lookup srcName [
  ("ptr", .param "ptr" 0 (.pointer (.float .fp32))),
  ("alpha", .param "alpha" 0 (.float .fp32)),
  ("bias", .param "bias" 0 (.float .fp32)),
  ("gridDim.x", .sreg .nctaidX),
  ("gridDim.y", .sreg .nctaidY),
  ("gridDim.z", .sreg .nctaidZ),
  ("blockDim.x", .sreg .ntidX),
  ("blockDim.y", .sreg .ntidY),
  ("blockDim.z", .sreg .ntidZ),
  ("gridid", .sreg .gridid)]

structure Sizes where

def divisibleBy : List (String × ℕ) := []

def stateViews : StateViews := { inputs := [], outputs := [] }

def memSpec {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] : MemSpec 𝕜 :=
  MemSpec.of (fun _ : Sizes => @scalar_axpy_spec 𝕜 _)
    params binding ⟨1, 1, 1⟩ divisibleBy stateViews

end axpy

end
