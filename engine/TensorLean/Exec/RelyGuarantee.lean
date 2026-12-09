/-!
# Rely-Guarantee Interface & Composition (`TensorLean.Exec.RelyGuarantee`)

Formalizes TensorLean's Rely-Guarantee thread-group composition rule (Paper §5.1, Theorem 4):
- Each thread group `g` has an interface `I_g = (R_g, G_g)`:
  - `R_g (p)`: Rely assumption on external pull events `p` entering `g`.
  - `G_g (e)`: Guarantee established by `g` on its own events `e` (pushed writes / final outputs).
- **Local soundness** (`GroupSatisfies`): for each `e ∈ g`, assuming `R_g p` for all `p ≺_hb e` in `g`,
  `G_g e` holds.
- **Cross-group compatibility** (`Compat`): for every pull `p` in group `gᵢ`, the guarantees `G_{gⱼ} e`
  of all upstream events `e ≺_hb p` from other groups `gⱼ` imply `R_{gᵢ} p`.
- **Composition Theorem (Theorem 4)**: Under a transitive, well-founded (finite acyclic) happens-before
  relation `hb`, local soundness for every group plus `Compat` yields global kernel correctness
  `∀ e, (iface (groupOf e)).guarantee e` with zero external rely assumptions.
-/

namespace TensorLean.Exec

/-- Rely-Guarantee interface for a single thread group over event type `Ev`. -/
structure RGInterface (Ev : Type) where
  rely      : Ev → Prop
  guarantee : Ev → Prop

/-- A group `g` satisfies its interface `I` under happens-before relation `hb` if every event `e`
in `g` satisfies `I.guarantee e` whenever all earlier pull events `p` in `g` satisfy `I.rely p`. -/
def GroupSatisfies {Ev GroupId : Type} (groupOf : Ev → GroupId) (hb : Ev → Ev → Prop)
    (g : GroupId) (I : RGInterface Ev) : Prop :=
  ∀ e, groupOf e = g → (∀ p, groupOf p = g → hb p e → I.rely p) → I.guarantee e

/-- Compatibility of per-group Rely-Guarantee interfaces: for every event `p` in group `g`,
if every strictly earlier event `e` from any other group `g' ≠ g` satisfies its guarantee,
then `p`'s rely condition holds. -/
def Compat {Ev GroupId : Type} (groupOf : Ev → GroupId) (hb : Ev → Ev → Prop)
    (iface : GroupId → RGInterface Ev) : Prop :=
  ∀ p, (∀ e, groupOf e ≠ groupOf p → hb e p → (iface (groupOf e)).guarantee e) →
       (iface (groupOf p)).rely p

/-- **TensorLean Theorem 4 (Rely-Guarantee Composition)**:
If `hb` is well-founded (finite and acyclic) and transitive, every group locally satisfies its
Rely-Guarantee interface, and the interfaces are mutually compatible, then every event in the
whole kernel unconditionally satisfies both its rely and guarantee obligations. -/
theorem rg_composition {Ev GroupId : Type}
    (groupOf : Ev → GroupId)
    (hb : Ev → Ev → Prop)
    (hwf : WellFounded hb)
    (iface : GroupId → RGInterface Ev)
    (hlocal : ∀ g, GroupSatisfies groupOf hb g (iface g))
    (hcompat : Compat groupOf hb iface) :
    ∀ e, (iface (groupOf e)).guarantee e := by
  have hboth : ∀ x, (iface (groupOf x)).rely x ∧ (iface (groupOf x)).guarantee x := by
    intro x
    refine @WellFounded.induction Ev hb hwf
      (fun y => (iface (groupOf y)).rely y ∧ (iface (groupOf y)).guarantee y) x ?_
    intro y ih
    have hrely_y : (iface (groupOf y)).rely y :=
      hcompat y (fun e _ hey => (ih e hey).2)
    have hguar_y : (iface (groupOf y)).guarantee y :=
      hlocal (groupOf y) y rfl (fun p hp hpy => hp ▸ (ih p hpy).1)
    exact ⟨hrely_y, hguar_y⟩
  intro e
  exact (hboth e).2

end TensorLean.Exec
