import Spec
import Spec.Lowering.MemSpec

noncomputable section

open Spec Spec.Lowering PtxSem.Semantics Frontend

structure ScaleBias_In (𝕜 : Type) (N : ℕ) where
  x : Tensor 𝕜 [N]
  alpha : 𝕜
  bias : 𝕜

structure ScaleBias_Out (𝕜 : Type) (N : ℕ) where
  y : Tensor 𝕜 [N]

@[kernel "scale_bias"]
def scale_bias_spec {𝕜 : Type} [Field 𝕜] (N : ℕ) : KernelSpec (ScaleBias_In 𝕜 N) (ScaleBias_Out 𝕜 N) where
  Pre _ _ := True
  f_math _ input := { y := fun i => input.alpha * input.x[i] + input.bias }
  Layout := with (x, y, alpha, bias, n)
    { inputs := [
        { tensor := input.x[i]
          var    := x
          layout := i },
        { tensor := input.alpha
          var    := alpha },
        { tensor := input.bias
          var    := bias },
        { tensor := N
          var    := n },
        { grid := ((n + 255) / 256, 1, 1) } ]
      outputs := [
        { tensor := output.y[i]
          var    := y
          layout := i } ] }

namespace scale_bias

def params : List Param := [
  ⟨"x", 0, 8⟩,
  ⟨"y", 8, 8⟩,
  ⟨"alpha", 16, 4⟩,
  ⟨"bias", 20, 4⟩,
  ⟨"n", 24, 4⟩]

def binding : Binding := fun srcName => List.lookup srcName [
  ("x", .param "x" 0 (.pointer (.float .fp32))),
  ("y", .param "y" 0 (.pointer (.float .fp32))),
  ("alpha", .param "alpha" 0 (.float .fp32)),
  ("bias", .param "bias" 0 (.float .fp32)),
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
  MemSpec.of (fun sz : Sizes => @scale_bias_spec 𝕜 _ sz.N)
    params binding ⟨256, 1, 1⟩ divisibleBy stateViews

end scale_bias

end
