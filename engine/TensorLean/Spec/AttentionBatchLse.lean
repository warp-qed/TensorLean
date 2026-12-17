import CuTe.flash_attention_4.src.flash_attn.cute.flash_fwd
import TensorLean.Loop.OnlineRow

namespace TensorLean.Spec.AttentionBatchLse

open _root_.Spec CuTe.flash_attention_4.src.flash_attn.cute.flash_fwd
open TensorLean.Loop.OnlineRow
noncomputable section

private theorem cat_bot_lse {n : Nat} (row : Tensor (WithBot ℝ) [n]) :
    Tensor.logsumexp (Tensor.cat row (fun _ : Fin 1 => (⊥ : WithBot ℝ))) =
      Tensor.logsumexp row := by
  rw [← AttentionRow.lse_eq _ 0, ← AttentionRow.lse_eq _ 0]
  suffices h : AttentionRow.denom (Tensor.cat row (fun _ : Fin 1 => (⊥ : WithBot ℝ))) 0 =
      AttentionRow.denom row 0 by rw [h]
  change (∑ j, if Fin.append row (fun _ : Fin 1 => ⊥) j = ⊥ then 0
    else Real.exp (WithBot.unbotD 0 (Fin.append row (fun _ : Fin 1 => ⊥) j) - 0)) =
    ∑ j, if row j = ⊥ then 0 else Real.exp (WithBot.unbotD 0 (row j) - 0)
  rw [Fin.sum_univ_add]
  simp [Fin.append_left, Fin.append_right]

variable {B Hk G D Dv NQB NKB : Nat} {nq nk : Fin B → Nat}

-- Define the specification row independently of the kernel's extracted fragment layout.
def scoreRow (x : BatchFwdIn ℝ B Hk G D Dv NQB NKB nq nk (fun _ => 1))
    (b : Fin B) (h : Fin (Hk * G)) (i : Fin (nq b)) : Tensor (WithBot ℝ) [nk b] :=
  fun j => if (visible (x.toBatchAttn.problem b)) h i j then
    ↑((scores (x.toBatchAttn.problem b)) h i j)
    else ⊥

theorem batch_lse_eq (x : BatchFwdIn ℝ B Hk G D Dv NQB NKB nq nk (fun _ => 1))
    (hsink : x.learnable_sink = none) (b : Fin B) (h : Fin (Hk * G)) (i : Fin (nq b)) :
    (batchForward x).mLSE b 0 h i = Tensor.logsumexp (scoreRow x b h i) := by
  dsimp [batchForward, scoreRow]
  generalize hAttn : x.toBatchAttn.problem b = attn
  cases attn
  dsimp [forward]
  simp only [hsink]
  change Tensor.logsumexp (Tensor.cat (_ : Tensor (WithBot ℝ) [nk b])
    (fun _ : Fin 1 => (⊥ : WithBot ℝ))) = _
  rw [cat_bot_lse]
  congr 1
  funext j
  have hj : (x.keySplit b) h i j = 0 := Subsingleton.elim _ _
  have hsplit : (fun s h i j => decide (x.keySplit b h i j = s))[0] h i j = true := by
    change decide (x.keySplit b h i j = 0) = true
    simp [hj]
  simp [Tensor.masked_fill, scoreRow, hAttn, hsplit, Tensor.Fill.fill]
  split <;> split <;> simp_all

/-- Math interface for one-split batched attention. The caller supplies the
    actual specification's LSE function. -/
abbrev LseMath := ∀ (B Hk G D Dv NQB NKB : Nat) (nq nk : Fin B → Nat),
  BatchFwdIn ℝ B Hk G D Dv NQB NKB nq nk (fun _ => 1) →
    (b : Fin B) → Fin (Hk * G) → Fin (nq b) → WithBot ℝ

def batchForwardLse : LseMath :=
  fun _ _ _ _ _ _ _ _ _ x b h i => (batchForward x).mLSE b 0 h i

def OneTileLseFor (math : LseMath) (p : Plan) : Prop :=
  ∀ {B Hk G D Dv NQB NKB : Nat} {nq nk : Fin B → Nat}
    (x : BatchFwdIn ℝ B Hk G D Dv NQB NKB nq nk (fun _ => 1)),
    x.learnable_sink = none → ∀ (b : Fin B) (h : Fin (Hk * G)) (i : Fin (nq b))
      (m : Nat → ℝ), nk b ≤ 8 * p.pairs →
    (finish (run p (scoreRow x b h i) (fun _ => 0) m 0 1)).1 =
      math B Hk G D Dv NQB NKB nq nk x b h i

abbrev OneTileLse := OneTileLseFor batchForwardLse

theorem one_tile_lse (p : Plan) (hp : p.Valid) : OneTileLse p := by
  intro B Hk G D Dv NQB NKB nq nk x hsink b h i m hn
  rw [batchForwardLse, batch_lse_eq x hsink]
  exact congrArg Prod.fst (correct_of_valid p hp (scoreRow x b h i) (fun _ => 0) m 1 (by simpa using hn))

end
end TensorLean.Spec.AttentionBatchLse
