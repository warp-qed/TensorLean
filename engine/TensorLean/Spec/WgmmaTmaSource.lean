import PtxSem.Semantics.Wgmma
import PtxSem.Semantics.ThreadStep
import PtxSem.Symbolic.MetaTheory.GridSoundVal

namespace TensorLean.Spec.WgmmaTmaSource

open PtxSem.Semantics

/-- Only the shared-memory geometry of a TMA copy. Global geometry and the
    lifetime of the copy are separate proof obligations. -/
structure Box where
  base : Nat
  dims : List Nat
  elem : Width
  swizzle : Swizzle
  deriving Repr, DecidableEq

def Box.count (b : Box) : Nat := b.dims.foldl (· * ·) 1

def Box.shared (b : Box) (i : Nat) : Nat :=
  b.swizzle.apply (b.base + i * b.elem.bytes)

/-- Pair one shared WGMMA operand with a candidate TMA box. -/
structure Operand where
  bits : Nat
  kMajor : Bool
  elemBytes : Nat
  rows : Nat
  depth : Nat
  deriving Repr, DecidableEq

def Operand.addr (a : Operand) (row k : Nat) : Nat :=
  (WgDesc.ofBits a.bits).addr a.kMajor a.elemBytes row k

/-- Compute the box element using the unswizzled offset, then check the
    actual byte address. This refuses size, base, and swizzle mismatches. -/
def index? (a : Operand) (b : Box) (row k : Nat) : Option Nat := do
  let d := WgDesc.ofBits a.bits
  if d.base != 0 || d.swizzle != b.swizzle || a.elemBytes != b.elem.bytes then none else
    let raw := d.start + d.offset a.kMajor a.elemBytes row k
    let delta := raw - b.base
    let i := delta / b.elem.bytes
    if b.base ≤ raw && delta % b.elem.bytes == 0 && i < b.count &&
        a.addr row k == b.shared i then some i else none

-- For a K-major 128-byte swizzled BF16 box this descriptor is affine.
-- Check the two endpoints rather than enumerating every lane.
private def affineB16 (a : Operand) (b : Box) : Bool :=
  let d := WgDesc.ofBits a.bits
  decide (d.base = 0 ∧ a.kMajor = true ∧ a.elemBytes = 2 ∧ b.elem = .w16 ∧
    d.swizzle = .b128 ∧ b.swizzle = .b128 ∧ d.sbo = 1024 ∧
    b.base ≤ d.start ∧ (d.start - b.base) % 2 = 0 ∧
    (d.start - b.base) / 2 + (a.rows - 1) * 64 + a.depth ≤ b.count)

def covers (a : Operand) (b : Box) : Bool :=
  affineB16 a b ||
    (List.range a.rows).all fun r =>
      (List.range a.depth).all fun k => (index? a b r k).isSome

theorem index_sound {a : Operand} {b : Box} {r k i : Nat} (h : index? a b r k = some i) :
    i < b.count ∧ a.addr r k = b.shared i := by
  simp only [index?] at h
  split at h
  · simp at h
  · split at h
    · rename_i hc
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
      injection h with hi
      rw [← hi]
      exact ⟨hc.1.2, hc.2⟩
    · simp at h

private theorem affine_sound {a : Operand} {b : Box} (h : affineB16 a b = true)
    {r k : Nat} (hr : r < a.rows) (hk : k < a.depth) :
    ∃ i < b.count, a.addr r k = b.shared i := by
  simp only [affineB16, decide_eq_true_eq] at h
  obtain ⟨_, hMajor, hBytes, he, hDesc, hBox, hStride, hStart, hEven, hEnd⟩ := h
  let d := WgDesc.ofBits a.bits
  let off := (d.start - b.base) / 2
  refine ⟨off + r * 64 + k, ?_, ?_⟩
  · dsimp [off, d]
    omega
  · unfold Operand.addr Box.shared WgDesc.addr WgDesc.offset
    simp only [hMajor, hBytes, he, hDesc, hBox, hStride, WgDesc.line, Swizzle.bytes, Width.bytes,
      reduceCtorEq, ite_false]
    congr 1
    dsimp [off, d]
    omega

private theorem covers_shared {a : Operand} {b : Box} (h : covers a b = true)
    {row k : Nat} (hr : row < a.rows) (hk : k < a.depth) :
    ∃ i < b.count, a.addr row k = b.shared i := by
  rcases Bool.or_eq_true_iff.mp h with hAffine | hEnum
  · exact affine_sound hAffine hr hk
  · have hit := List.all_eq_true.mp (List.all_eq_true.mp hEnum row (List.mem_range.mpr hr))
      k (List.mem_range.mpr hk)
    cases hi : index? a b row k with
    | none => simp [hi] at hit
    | some i => exact ⟨i, index_sound hi⟩

/-- The checked box accounts for the addresses read by every operand lane. -/
theorem covers_place {a : Operand} {b : Box} (h : covers a b = true)
    (m : TensorMap) (hm : m.box = b.dims) (he : m.elem = b.elem) (hs : m.swizzle = b.swizzle)
    (xs : List Int) (row k : Nat) (hr : row < a.rows) (hk : k < a.depth) :
    ∃ i < m.boxElems, a.addr row k = (m.place xs b.base i).2 := by
  obtain ⟨i, hi, ha⟩ := covers_shared h hr hk
  exact ⟨i, by simpa [TensorMap.boxElems, hm, Box.count] using hi,
    by simpa [TensorMap.place, Box.shared, he, hs] using ha⟩

section Copy
open PtxSem.Symbolic.GridSoundVal

variable {K : Type}

/-- A store from one box element cannot overwrite another element. -/
structure SeparatedCopy (m : TensorMap) (xs : List Int) (base : Nat) : Prop where
  aligned : ∀ i < m.boxElems, (m.place xs base i).2 % m.elem.bytes = 0
  separate : ∀ i < m.boxElems, ∀ j < m.boxElems, i ≠ j →
    let a := (m.place xs base i).2
    let b := (m.place xs base j).2
    a + m.elem.bytes ≤ b ∨ b + m.elem.bytes ≤ a

private theorem apply_xor_layout (a mask : Nat) (h : mask < 8) :
    (a ^^^ (((a >>> 7) &&& mask) <<< 4)) >>> 7 = a >>> 7 := by
  have hb : (((a >>> 7) &&& mask) <<< 4) < 128 := by
    rw [Nat.shiftLeft_eq]
    have hm : (a >>> 7) &&& mask ≤ mask := Nat.and_le_right
    omega
  have hz : (((a >>> 7) &&& mask) <<< 4) >>> 7 = 0 := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.div_eq_of_lt hb
  rw [Nat.shiftRight_xor_distrib, hz, Nat.xor_zero]

private theorem swizzle_div128 (sw : Swizzle) (a : Nat) :
    sw.apply a / 128 = a / 128 := by
  have h : sw.apply a >>> 7 = a >>> 7 := by
    cases sw with
    | none => rfl
    | b32 => exact apply_xor_layout a 1 (by decide)
    | b64 => exact apply_xor_layout a 3 (by decide)
    | b128 => exact apply_xor_layout a 7 (by decide)
  simpa only [Nat.shiftRight_eq_div_pow] using h

private theorem swizzle_mod16 (sw : Swizzle) (a : Nat) :
    sw.apply a % 16 = a % 16 := by
  cases sw
  · rfl
  all_goals
    unfold Swizzle.apply
    rw [show (16 : Nat) = 2 ^ 4 by decide, Nat.xor_mod_two_pow, Nat.shiftLeft_eq]
    have h (n : Nat) : (n * 2 ^ 4) % 2 ^ 4 = 0 := by omega
    rw [h, Nat.xor_zero]

def Box.endAddr (b : Box) : Nat := b.base + b.count * b.elem.bytes

/-- For aligned swizzled boxes, the byte interval includes every swizzled cell. -/
def Box.interval (b : Box) : Bool :=
  b.swizzle == .none || (b.base % 128 == 0 && b.endAddr % 128 == 0)

theorem Box.shared_in_interval {b : Box} (interval : b.interval = true) {i : Nat}
    (hi : i < b.count) :
    b.base ≤ b.shared i ∧ b.shared i + b.elem.bytes ≤ b.endAddr := by
  let a := b.base + i * b.elem.bytes
  have rawEnd : a + b.elem.bytes ≤ b.endAddr := by
    have hmul := Nat.mul_le_mul_right b.elem.bytes (show i + 1 ≤ b.count by omega)
    simp only [Nat.add_mul, Nat.one_mul] at hmul
    dsimp [a, Box.endAddr]
    omega
  rcases Bool.or_eq_true_iff.mp interval with h | h
  · have hsw : b.swizzle = .none := beq_iff_eq.mp h
    exact ⟨by simp [Box.shared, hsw, Swizzle.apply], by simpa [Box.shared, hsw, Swizzle.apply, a] using rawEnd⟩
  · obtain ⟨hStart, hEnd⟩ := Bool.and_eq_true_iff.mp h
    have hStart : b.base % 128 = 0 := beq_iff_eq.mp hStart
    have hEnd : b.endAddr % 128 = 0 := beq_iff_eq.mp hEnd
    have hBlock : b.shared i / 128 = a / 128 := swizzle_div128 b.swizzle a
    have hPos := b.elem.bytes_pos
    have ha : b.base ≤ a := Nat.le_add_right _ _
    have hBounds : b.base ≤ b.shared i ∧ b.shared i < b.endAddr := by omega
    have hLow : b.shared i % 16 = a % 16 := swizzle_mod16 b.swizzle a
    refine ⟨hBounds.1, ?_⟩
    dsimp [a] at hLow
    cases hw : b.elem <;> simp only [hw, Width.bytes] at hLow ⊢ <;> omega

def Box.disjoint (a b : Box) : Bool :=
  a.interval && b.interval && (a.endAddr ≤ b.base || b.endAddr ≤ a.base)

theorem Box.disjoint_cells {a b : Box} (check : a.disjoint b = true)
    {i j : Nat} (hi : i < a.count) (hj : j < b.count) :
    a.shared i + a.elem.bytes ≤ b.shared j ∨ b.shared j + b.elem.bytes ≤ a.shared i := by
  simp only [disjoint, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at check
  obtain ⟨alo, ahi⟩ := Box.shared_in_interval check.1.1 hi
  obtain ⟨blo, bhi⟩ := Box.shared_in_interval check.1.2 hj
  rcases check.2 with h | h <;> omega

private theorem swizzle_involutive (sw : Swizzle) (a : Nat) :
    sw.apply (sw.apply a) = a := by
  cases sw with
  | none => rfl
  | b32 => simp only [Swizzle.apply, apply_xor_layout a 1 (by decide), Nat.xor_assoc,
      Nat.xor_self, Nat.xor_zero]
  | b64 => simp only [Swizzle.apply, apply_xor_layout a 3 (by decide), Nat.xor_assoc,
      Nat.xor_self, Nat.xor_zero]
  | b128 => simp only [Swizzle.apply, apply_xor_layout a 7 (by decide), Nat.xor_assoc,
      Nat.xor_self, Nat.xor_zero]

private theorem index_of_shared {a : Operand} {b : Box} {row k i : Nat}
    (hi : i < b.count) (ha : a.addr row k = b.shared i)
    (hBase : (WgDesc.ofBits a.bits).base = 0)
    (hSw : (WgDesc.ofBits a.bits).swizzle = b.swizzle) (hWidth : a.elemBytes = b.elem.bytes) :
    index? a b row k = some i := by
  let d := WgDesc.ofBits a.bits
  have hRaw : d.start + d.offset a.kMajor b.elem.bytes row k = b.base + i * b.elem.bytes := by
    have hh := congrArg b.swizzle.apply ha
    simpa [Operand.addr, WgDesc.addr, Box.shared, hSw, hWidth, swizzle_involutive, d] using hh
  have hPos := b.elem.bytes_pos
  dsimp [d] at hRaw
  simp [index?, hBase, hSw, hWidth, hRaw, ha, hPos, hi]

/-- A covering witness provides a computable box index for every operand
    coordinate, including witnesses accepted by the affine fast path. -/
theorem covers_index {a : Operand} {b : Box} (covered : covers a b = true)
    {row k : Nat} (hr : row < a.rows) (hk : k < a.depth) :
    ∃ i, index? a b row k = some i := by
  rcases Bool.or_eq_true_iff.mp covered with affine | enumerated
  · obtain ⟨i, hi, ha⟩ := affine_sound affine hr hk
    simp only [affineB16, decide_eq_true_eq] at affine
    obtain ⟨hb, _, he, hw, hs, hbSw, _⟩ := affine
    exact ⟨i, index_of_shared hi ha hb (hs.trans hbSw.symm) (by rw [he, hw]; rfl)⟩
  · have hit := List.all_eq_true.mp (List.all_eq_true.mp enumerated row (List.mem_range.mpr hr))
      k (List.mem_range.mpr hk)
    exact Option.isSome_iff_exists.mp hit

private theorem swizzle_mod_two (sw : Swizzle) (a : Nat) : sw.apply a % 2 = a % 2 := by
  cases sw
  · rfl
  all_goals
    unfold Swizzle.apply
    rw [show (2 : Nat) = 2 ^ 1 by decide, Nat.xor_mod_two_pow, Nat.shiftLeft_eq]
    have h (n : Nat) : (n * 2 ^ 4) % 2 ^ 1 = 0 := by omega
    rw [h, Nat.xor_zero]

/-- Ordinary aligned BF16/F16 boxes have non-overlapping shared cells,
    independently of the TMA coordinates and hardware swizzle mode. -/
theorem separated_b16 (m : TensorMap) (xs : List Int) (base : Nat)
    (hw : m.elem = .w16) (hb : base % 2 = 0) : SeparatedCopy m xs base := by
  have even (i : Nat) : (m.swizzle.apply (base + i * 2)) % 2 = 0 := by
    rw [swizzle_mod_two]
    omega
  have w : m.elem.bytes = 2 := by rw [hw]; rfl
  constructor
  · intro i _
    simpa [TensorMap.place, w] using even i
  · intro i _ j _ neij
    simp only [TensorMap.place, w]
    change m.swizzle.apply (base + i * 2) + 2 ≤ m.swizzle.apply (base + j * 2) ∨
      m.swizzle.apply (base + j * 2) + 2 ≤ m.swizzle.apply (base + i * 2)
    have neq : m.swizzle.apply (base + i * 2) ≠ m.swizzle.apply (base + j * 2) := by
      intro h
      have eq := congrArg m.swizzle.apply h
      simp only [swizzle_involutive] at eq
      exact neij (by omega)
    have ei := even i
    have ej := even j
    omega

/-- Value supplied by the exact TMA load semantics. An out-of-bounds element
    is zero-filled and a missing in-bounds value clears its shared cell. -/
def copiedValue (m : TensorMap) (xs : List Int) (base : Nat) (g : Mem K) (i : Nat) :
    Option (Val K) :=
  match (m.place xs base i).1 with
  | none => some (.int 0)
  | some addr => g.load addr m.elem

private def copyElem (m : TensorMap) (xs : List Int) (base : Nat) (g sm : Mem K) (i : Nat) : Mem K :=
  let a := (m.place xs base i).2
  match copiedValue m xs base g i with
  | some v => sm.store a m.elem v
  | none => sm.clear a m.elem.bytes

private theorem load_eq_fold (m : TensorMap) (xs : List Int) (base : Nat) (g sm : Mem K) :
    m.load xs base g sm = (List.range m.boxElems).foldl (copyElem m xs base g) sm := by
  unfold TensorMap.load
  congr 1
  funext sm i
  unfold copyElem copiedValue
  cases h : (m.place xs base i).1 with
  | none => simp [h]
  | some addr => cases hv : g.load addr m.elem <;> simp [h, hv]

/-- A concrete TMA copy writes the selected value and preserves it through
    the rest of the box. This also covers its zero-fill path. -/
theorem load_element_cell {m : TensorMap} {xs : List Int} {base i : Nat} {g sm : Mem K}
    {v : Val K} (hw : m.elem.bytes ≤ 8) (h : SeparatedCopy m xs base)
    (hd : MemRead.CellsDisjoint sm) (hl : sm.CellsLe8)
    (hi : i < m.boxElems) (hv : copiedValue m xs base g i = some v) :
    (m.load xs base g sm).rd (m.place xs base i).2 = some ⟨m.elem, v⟩ := by
  let a := (m.place xs base i).2
  let c : Cell K := ⟨m.elem, v⟩
  have fold (js : List Nat) (hj : ∀ j ∈ js, j < m.boxElems) (s : Mem K)
      (hsd : MemRead.CellsDisjoint s) (hsl : s.CellsLe8) (hit : i ∈ js ∨ s.rd a = some c) :
      (js.foldl (copyElem m xs base g) s).rd a = some c := by
    induction js generalizing s with
    | nil => exact hit.resolve_left (by simp)
    | cons j js ih =>
      let b := (m.place xs base j).2
      have hj' := hj j (by simp)
      have rest : ∀ z ∈ js, z < m.boxElems := fun z hz => hj z (List.mem_cons_of_mem j hz)
      have preserved (hne : j ≠ i) : i ∈ js ∨ s.rd a = some c := by
        simpa only [List.mem_cons, Ne.symm hne, false_or] using hit
      by_cases he : j = i
      · subst j
        simp only [List.foldl_cons, copyElem, hv]
        exact ih rest _ (Mem.store_cellsDisjoint hsd hsl a m.elem v)
          (Mem.store_cellsLe8 hsl a hw v) (.inr (Mem.rd_store_self s a m.elem v))
      · have hsep := h.separate j hj' i hi he
        change b + m.elem.bytes ≤ a ∨ a + m.elem.bytes ≤ b at hsep
        cases hjv : copiedValue m xs base g j with
        | some u =>
          simp only [List.foldl_cons, copyElem, hjv]
          apply ih rest _ (Mem.store_cellsDisjoint hsd hsl b m.elem u)
            (Mem.store_cellsLe8 hsl b hw u)
          rcases preserved he with hz | hz
          · exact .inl hz
          · exact .inr (Mem.rd_store_disjoint_cell hsd hsl (h.aligned j hj') hz hsep)
        | none =>
          simp only [List.foldl_cons, copyElem, hjv]
          apply ih rest _ (Mem.clear_cellsDisjoint hsd hsl b m.elem.bytes)
            (Mem.clear_cellsLe8 hsl b m.elem.bytes)
          rcases preserved he with hz | hz
          · exact .inl hz
          · right
            rw [Mem.rd_clear hsl, hz]
            have hno : ¬ (a < b + m.elem.bytes ∧ b < a + m.elem.bytes) := by
              intro hover
              exact hsep.elim (fun hab => (Nat.not_lt_of_ge hab) hover.1)
                (fun hba => (Nat.not_lt_of_ge hba) hover.2)
            simp [Mem.overlaps, c, hno]
  rw [load_eq_fold]
  exact fold _ (fun j hj => List.mem_range.mp hj) sm hd hl (.inl (List.mem_range.mpr hi))

theorem load_element {m : TensorMap} {xs : List Int} {base i : Nat} {g sm : Mem K}
    {v : Val K} (hw : m.elem.bytes ≤ 8) (h : SeparatedCopy m xs base)
    (hd : MemRead.CellsDisjoint sm) (hl : sm.CellsLe8)
    (hi : i < m.boxElems) (hv : copiedValue m xs base g i = some v) :
    (m.load xs base g sm).load (m.place xs base i).2 m.elem = some v := by
  simp [Mem.load, MemRead.load, MemRead.cellAt?, load_element_cell hw h hd hl hi hv]

/-- A later copy may clear or store its elements. In either case it
    preserves a cell disjoint from all destination intervals. -/
theorem load_preserves_cell {m : TensorMap} {xs : List Int} {base addr : Nat}
    {g sm : Mem K} {c : Cell K}
    (hw : m.elem.bytes ≤ 8) (h : SeparatedCopy m xs base)
    (hd : MemRead.CellsDisjoint sm) (hl : sm.CellsLe8) (hc : sm.rd addr = some c)
    (separate : ∀ j < m.boxElems,
      let dst := (m.place xs base j).2
      dst + m.elem.bytes ≤ addr ∨ addr + c.w.bytes ≤ dst) :
    (m.load xs base g sm).rd addr = some c := by
  have fold (js : List Nat) (hj : ∀ j ∈ js, j < m.boxElems) (s : Mem K)
      (hsd : MemRead.CellsDisjoint s) (hsl : s.CellsLe8) (hit : s.rd addr = some c) :
      (js.foldl (copyElem m xs base g) s).rd addr = some c := by
    induction js generalizing s with
    | nil => exact hit
    | cons j js ih =>
      let dst := (m.place xs base j).2
      have hj' := hj j (by simp)
      have rest : ∀ z ∈ js, z < m.boxElems := fun z hz => hj z (List.mem_cons_of_mem j hz)
      have hsep := separate j hj'
      cases hjv : copiedValue m xs base g j with
      | some v =>
        simp only [List.foldl_cons, copyElem, hjv]
        exact ih rest _ (Mem.store_cellsDisjoint hsd hsl dst m.elem v)
          (Mem.store_cellsLe8 hsl dst hw v)
          (Mem.rd_store_disjoint_cell hsd hsl (h.aligned j hj') hit hsep)
      | none =>
        simp only [List.foldl_cons, copyElem, hjv]
        apply ih rest _ (Mem.clear_cellsDisjoint hsd hsl dst m.elem.bytes)
          (Mem.clear_cellsLe8 hsl dst m.elem.bytes)
        rw [Mem.rd_clear hsl, hit]
        have hno : ¬ (addr < dst + m.elem.bytes ∧ dst < addr + c.w.bytes) :=
          fun hov => hsep.elim (fun hab => (Nat.not_lt_of_ge hab) hov.1)
            (fun hba => (Nat.not_lt_of_ge hba) hov.2)
        simp [Mem.overlaps, hno]
  rw [load_eq_fold]
  exact fold _ (fun j hj => List.mem_range.mp hj) sm hd hl hc

/-- Read an operand element from the image of a specific concrete TMA copy.
    Applying this result to an executing warpgroup additionally requires
    identifying that image with the memory visible to its read. -/
theorem load_operand {a : Operand} {b : Box} (checked : covers a b = true)
    {m : TensorMap} {xs : List Int} {g sm : Mem K}
    (hm : m.box = b.dims) (he : m.elem = b.elem) (hs : m.swizzle = b.swizzle)
    (hw : m.elem.bytes ≤ 8) (h : SeparatedCopy m xs b.base)
    (hd : MemRead.CellsDisjoint sm) (hl : sm.CellsLe8)
    (values : ∀ i < m.boxElems, ∃ v, copiedValue m xs b.base g i = some v)
    {row k : Nat} (hr : row < a.rows) (hk : k < a.depth) :
    ∃ i < m.boxElems, ∃ v, copiedValue m xs b.base g i = some v ∧
      (m.load xs b.base g sm).load (a.addr row k) m.elem = some v := by
  obtain ⟨i, hi, ha⟩ := covers_place checked m hm he hs xs row k hr hk
  obtain ⟨v, hv⟩ := values i hi
  exact ⟨i, hi, v, hv, ha.symm ▸ load_element hw h hd hl hi hv⟩

/-- Read the BF16 operand through PTX's own value decoder after the
    matching TMA copy. Visibility of the copy at the issue remains a
    property of the executing CTA. -/
theorem bf16_operand_from_copy {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] [FloorRing K]
    {a : Operand} {b : Box} (checked : covers a b = true)
    {m : TensorMap} {xs : List Int} {g sm : Mem K}
    (hm : m.box = b.dims) (he : m.elem = b.elem) (hs : m.swizzle = b.swizzle)
    (hw : m.elem = .w16) (hb : b.base % 2 = 0)
    (hd : MemRead.CellsDisjoint sm) (hl : sm.CellsLe8)
    (values : ∀ i < m.boxElems, ∃ v, copiedValue m xs b.base g i = some v)
    {row k : Nat} (hr : row < a.rows) (hk : k < a.depth) :
    ∃ i < m.boxElems, ∃ v, copiedValue m xs b.base g i = some v ∧
      wgFloatAt (m.load xs b.base g sm) (a.addr row k) .bf16 = FP.ofVal .bf16 v := by
  obtain ⟨i, hi, v, hv, hread⟩ := load_operand checked hm he hs
    (by rw [hw]; decide) (separated_b16 m xs b.base hw hb) hd hl values hr hk
  rw [hw] at hread
  exact ⟨i, hi, v, hv, by simp [wgFloatAt, hread]⟩

section Completion

variable [Field K] [LinearOrder K] [IsStrictOrderedRing K] [FloorRing K]
  [Spec.Transcendental K]

/-- Successful completion writes the box and consumes its byte count on
    the same barrier. The memory and barrier effects belong to one step. -/
theorem tensorLoad_effect {m : TensorMap} {xs : List Int} {dst bar : Addr}
    {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
    {out : List (Nat × RegFile K)}
    (done : performAsync (.tensorLoad m xs dst bar false) regs before = .ok (out, after)) :
    after.shared = m.load xs dst before.global before.shared ∧
    ∃ mb, before.mbar bar = some mb ∧ after.mbar bar = some (mb.completeTx m.boxBytes) := by
  cases hbar : before.mbar bar with
  | none => simp [performAsync, hbar] at done
  | some mb =>
    by_cases hcap : MBar.countMax < (mb.completeTx m.boxBytes).tx.natAbs
    · simp [performAsync, hbar, hcap] at done
    · simp [performAsync, hbar, hcap] at done
      rcases done with ⟨_, heq⟩
      subst after
      exact ⟨rfl, mb, rfl, by simp [upd]⟩

/-- The successful copy's new shared memory. -/
theorem tensorLoad_shared {m : TensorMap} {xs : List Int} {dst bar : Addr}
    {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
    {out : List (Nat × RegFile K)}
    (done : performAsync (.tensorLoad m xs dst bar false) regs before = .ok (out, after)) :
    after.shared = m.load xs dst before.global before.shared :=
  (tensorLoad_effect done).1

/-- With all arrivals recorded, a copy that leaves bytes outstanding
    cannot release a waiter for this phase. A copy that clears the byte
    count can. The waiter still needs a proof that it is in this generation. -/
theorem completeTx_wait (mb : MBar) (bytes : Nat) (hArrived : mb.pending = 0) :
    (mb.completeTx bytes).parityComplete mb.phase = decide (mb.tx = (bytes : Int)) := by
  by_cases hDone : mb.tx = (bytes : Int)
  · have parity : (mb.phase + 1) % 2 ≠ mb.phase % 2 := by omega
    simp [MBar.completeTx, MBar.tryComplete, MBar.parityComplete, hArrived, hDone, parity]
  · have nonzero : mb.tx - (bytes : Int) ≠ 0 := by omega
    simp [MBar.completeTx, MBar.tryComplete, MBar.parityComplete, hArrived, nonzero, hDone]

/-- Any prefix whose byte count is smaller than the phase budget preserves
    the generation and leaves exactly the remaining bytes outstanding. -/
theorem completeTx_prefix (mb : MBar) (copies : List Nat)
    (hRemaining : (copies.sum : Int) < mb.tx) :
    copies.foldl MBar.completeTx mb = { mb with tx := mb.tx - copies.sum } := by
  induction copies generalizing mb with
  | nil => simp
  | cons bytes rest ih =>
    simp only [List.sum_cons, Nat.cast_add] at hRemaining
    have hNonzero : mb.tx - (bytes : Int) ≠ 0 := by omega
    have hStep : mb.completeTx bytes = { mb with tx := mb.tx - bytes } := by
      simp [MBar.completeTx, MBar.tryComplete, hNonzero]
    simp only [List.foldl_cons, hStep]
    rw [ih _ (by dsimp; omega)]
    simp only [List.sum_cons, Nat.cast_add]
    congr 1
    omega

/-- With all arrivals recorded, the final positive completion releases
    the phase after consuming its full byte budget. Preceding completions
    may occur in any order. -/
theorem completeTx_batch (mb : MBar) (prior : List Nat) (last : Nat)
    (hArrived : mb.pending = 0) (hLast : 0 < last)
    (hBudget : mb.tx = (prior.sum : Int) + last) :
    (prior.foldl MBar.completeTx mb).parityComplete mb.phase = false ∧
    ((prior ++ [last]).foldl MBar.completeTx mb).parityComplete mb.phase = true := by
  rw [List.foldl_append, completeTx_prefix mb prior (by omega)]
  constructor
  · simp [MBar.parityComplete]
  · simp only [List.foldl_cons, List.foldl_nil]
    let residual : MBar := { mb with tx := mb.tx - (prior.sum : Int) }
    change (residual.completeTx last).parityComplete residual.phase = true
    rw [completeTx_wait residual last hArrived]
    apply decide_eq_true
    change mb.tx - (prior.sum : Int) = (last : Int)
    omega

/-- A sequence of actual ordinary TMA completions on the named barrier.
    Other steps can be omitted only after proving they preserve that barrier. -/
inductive TmaCompletions (bar : Addr) : List Nat → CTAShared K → CTAShared K → Prop where
  | nil (state) : TmaCompletions bar [] state state
  | frame {before middle after} {sizes}
      (sameBarrier : before.mbar bar = middle.mbar bar)
      (tail : TmaCompletions bar sizes middle after) :
      TmaCompletions bar sizes before after
  | cons {m : TensorMap} {xs : List Int} {dst : Addr}
      {regs : Nat → Option (RegFile K)} {out : List (Nat × RegFile K)}
      {before middle after} {sizes}
      (done : performAsync (.tensorLoad m xs dst bar false) regs before = .ok (out, middle))
      (tail : TmaCompletions bar sizes middle after) :
      TmaCompletions bar (m.boxBytes :: sizes) before after

theorem TmaCompletions.barrier {bar : Addr} {sizes : List Nat}
    {before after : CTAShared K} {mb : MBar}
    (trace : TmaCompletions bar sizes before after) (start : before.mbar bar = some mb) :
    after.mbar bar = some (sizes.foldl MBar.completeTx mb) := by
  induction trace generalizing mb with
  | nil => exact start
  | frame sameBarrier _ ih => exact ih (sameBarrier ▸ start)
  | cons done _ ih =>
    obtain ⟨_, tx, hTx, applied⟩ := tensorLoad_effect done
    rw [start] at hTx
    have hEq : mb = tx := Option.some.inj hTx
    subst tx
    exact ih applied

/-- Within one known phase a successful parity test is equivalent to
    consuming the entire positive byte budget. -/
theorem TmaCompletions.wait_eq {bar : Addr} {sizes remaining : List Nat}
    {before after : CTAShared K} {mb : MBar}
    (trace : TmaCompletions bar sizes before after) (start : before.mbar bar = some mb)
    (arrived : mb.pending = 0) (budget : mb.tx = ((sizes ++ remaining).sum : Int))
    (positive : ∀ x ∈ sizes ++ remaining, 0 < x) (nonempty : sizes ++ remaining ≠ []) :
    (after.mbar bar).map (·.parityComplete mb.phase) = some (decide (remaining = [])) := by
  rw [trace.barrier start]
  cases remaining with
  | cons head tail =>
    have hh : 0 < head := positive head (by simp)
    rw [completeTx_prefix mb sizes (by
      simp only [List.sum_append, List.sum_cons, Nat.cast_add] at budget
      omega)]
    simp [MBar.parityComplete]
  | nil =>
    simp only [List.append_nil] at budget positive nonempty
    induction sizes using List.reverseRecOn with
    | nil => exact (nonempty rfl).elim
    | append_singleton xs x _ =>
      simp only [List.sum_append, List.sum_cons, List.sum_nil, Nat.add_zero, Nat.cast_add] at budget
      have hx := positive x (by simp)
      simpa using (completeTx_batch mb xs x arrived hx budget).2

/-- This is the concrete instruction result, before the surrounding spin
    loop tests its predicate. The decoded address and parity are explicit. -/
theorem exec_wait_eq {L : Launch K} {tid : Nat} {thread : Thread K} {state : CTAShared K}
    {w : Reg .pred} {addr : Address B32} {parity : PtxSem.Semantics.Operand B32}
    {raw bar : Addr} {q : Int} {ready : Bool}
    (address : thread.addr? addr = some raw) (cell : L.sharedCell tid false raw = some bar)
    (par : (thread.eval parity).bits? .w32 = some q)
    (test : (state.mbar bar).map (·.parityComplete q.toNat) = some ready) :
    exec L tid (.mbarTryWaitParity w addr parity) thread state =
      .next (thread.set w ready).next state := by
  cases h : state.mbar bar with
  | none => simp [h] at test
  | some mb =>
    simp [h] at test
    simp [exec, withAddr, withCell, withInt, withSome, address, cell, par, h, test]

/-- Consecutive shared-memory updates certified to leave a selected cell
    intact. The copy constructor accounts for the actual async completion.
    Same-memory steps allow computation and synchronization between copies. -/
inductive PreservesCell (addr : Addr) (c : Cell K) : Mem K → Mem K → Prop where
  | same (s : Mem K) : PreservesCell addr c s s
  | tensorLoad {m : TensorMap} {xs : List Int} {dst bar : Addr}
      {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
      {out : List (Nat × RegFile K)}
      (done : performAsync (.tensorLoad m xs dst bar false) regs before = .ok (out, after))
      (hw : m.elem.bytes ≤ 8) (h : SeparatedCopy m xs dst)
      (hd : MemRead.CellsDisjoint before.shared) (hl : before.shared.CellsLe8)
      (separate : ∀ j < m.boxElems,
        let b := (m.place xs dst j).2
        b + m.elem.bytes ≤ addr ∨ addr + c.w.bytes ≤ b) :
      PreservesCell addr c before.shared after.shared
  | trans {a b d : Mem K} : PreservesCell addr c a b → PreservesCell addr c b d →
      PreservesCell addr c a d

theorem PreservesCell.read {addr : Addr} {c : Cell K} {a b : Mem K}
    (h : PreservesCell addr c a b) (read : a.rd addr = some c) :
    b.rd addr = some c := by
  induction h with
  | same => exact read
  | tensorLoad done hw h hd hl sep =>
    rw [tensorLoad_shared done]
    exact load_preserves_cell hw h hd hl read sep
  | trans _ _ first second => exact second (first read)

/-- Any completed ordinary BF16 sibling copy with a disjoint destination
    preserves every checked operand cell of the producer. -/
theorem preserves_operand_of_disjoint_copy
    {a : Operand} {producer sibling : Box} (covered : covers a producer = true)
    (disjoint : producer.disjoint sibling = true) (producerWidth : producer.elem = .w16)
    {m : TensorMap} {xs : List Int} {bar : Addr}
    {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
    {out : List (Nat × RegFile K)}
    (done : performAsync (.tensorLoad m xs sibling.base bar false) regs before = .ok (out, after))
    (dims : m.box = sibling.dims) (width : m.elem = sibling.elem)
    (swizzle : m.swizzle = sibling.swizzle) (half : m.elem = .w16)
    (aligned : sibling.base % 2 = 0)
    (hd : MemRead.CellsDisjoint before.shared) (hl : before.shared.CellsLe8)
    {row k : Nat} (hr : row < a.rows) (hk : k < a.depth) (v : Val K) :
    PreservesCell (a.addr row k) ⟨.w16, v⟩ before.shared after.shared := by
  obtain ⟨i, hi, ha⟩ := covers_shared covered hr hk
  apply PreservesCell.tensorLoad done (by rw [half]; decide)
    (separated_b16 m xs sibling.base half aligned) hd hl
  intro j hj
  have hj' : j < sibling.count := by simpa [TensorMap.boxElems, dims, Box.count] using hj
  have hsep := Box.disjoint_cells disjoint hi hj'
  rw [ha]
  simpa [TensorMap.place, Box.shared, width, swizzle, producerWidth, or_comm] using hsep

/-- A BF16 operand reads the value of a completed producer whenever the
    selected cell survives to the memory passed to the consumer. -/
def CompletedBf16Source (a : Operand) (b : Box) : Prop :=
  ∀ {m : TensorMap} {xs : List Int} {bar : Addr}
    {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
    {out : List (Nat × RegFile K)} {consumer : Mem K},
    performAsync (.tensorLoad m xs b.base bar false) regs before = .ok (out, after) →
    m.box = b.dims → m.elem = b.elem → m.swizzle = b.swizzle →
    m.elem = .w16 → b.base % 2 = 0 →
    MemRead.CellsDisjoint before.shared → before.shared.CellsLe8 →
    ∀ {row k : Nat}, row < a.rows → k < a.depth →
    (∀ i < m.boxElems, ∃ v, copiedValue m xs b.base before.global i = some v) →
    (∀ v, PreservesCell (a.addr row k) ⟨.w16, v⟩ after.shared consumer) →
    ∃ i < m.boxElems, ∃ v, copiedValue m xs b.base before.global i = some v ∧
      wgFloatAt consumer (a.addr row k) .bf16 = FP.ofVal .bf16 v

theorem bf16_operand_from_completion {a : Operand} {b : Box} (checked : covers a b = true) :
    CompletedBf16Source (K := K) a b := by
  intro m xs bar regs before after out consumer done hm he hs hw hb hd hl row k hr hk values untilRead
  obtain ⟨i, hi, ha⟩ := covers_place checked m hm he hs xs row k hr hk
  obtain ⟨v, hv⟩ := values i hi
  have hcell := load_element_cell (by rw [hw]; decide) (separated_b16 m xs b.base hw hb) hd hl hi hv
  rw [hw, ← ha, ← tensorLoad_shared done] at hcell
  have hread := (untilRead v).read hcell
  exact ⟨i, hi, v, hv, by simp [wgFloatAt, Mem.load, MemRead.load, MemRead.cellAt?, hread]⟩

/-- Resolved operand value as a function of the tensor map and the global
    memory before its completion. This expression has no shared read. -/
def readCopiedBf16 (a : Operand) (b : Box) (m : TensorMap) (xs : List Int)
    (global : Mem K) (row k : Nat) : Option (ExtReal K) := do
  let i ← index? a b row k
  (copiedValue m xs b.base global i).bind (FP.ofVal .bf16)

def Bf16CopyReplay (a : Operand) (b : Box) : Prop :=
  ∀ {m : TensorMap} {xs : List Int} {bar : Addr}
    {regs : Nat → Option (RegFile K)} {before after : CTAShared K}
    {out : List (Nat × RegFile K)} {consumer : Mem K},
    performAsync (.tensorLoad m xs b.base bar false) regs before = .ok (out, after) →
    m.box = b.dims → m.elem = b.elem → m.swizzle = b.swizzle →
    m.elem = .w16 → b.base % 2 = 0 →
    MemRead.CellsDisjoint before.shared → before.shared.CellsLe8 →
    ∀ {row k : Nat}, row < a.rows → k < a.depth →
    (∀ i < m.boxElems, ∃ v, copiedValue m xs b.base before.global i = some v) →
    (∀ v, PreservesCell (a.addr row k) ⟨.w16, v⟩ after.shared consumer) →
    wgFloatAt consumer (a.addr row k) .bf16 = readCopiedBf16 a b m xs before.global row k

theorem bf16_operand_eq_readCopied {a : Operand} {b : Box} (checked : covers a b = true) :
    Bf16CopyReplay (K := K) a b := by
  intro m xs bar regs before after out consumer done dims width swizzle half aligned hd hl row k hr hk
    values preserves
  obtain ⟨i, hi⟩ := covers_index checked hr hk
  obtain ⟨hBound, hAddr⟩ := index_sound hi
  have hElem : i < m.boxElems := by simpa [TensorMap.boxElems, dims, Box.count] using hBound
  obtain ⟨v, hv⟩ := values i hElem
  have hCell := load_element_cell (by rw [half]; decide) (separated_b16 m xs b.base half aligned)
    hd hl hElem hv
  have hPlace : (m.place xs b.base i).2 = a.addr row k := by
    simpa [TensorMap.place, Box.shared, width, swizzle] using hAddr.symm
  rw [half, hPlace, ← tensorLoad_shared done] at hCell
  simp [readCopiedBf16, hi, hv, wgFloatAt, Mem.load, MemRead.load, MemRead.cellAt?, (preserves v).read hCell]

/-- Matrix expression with the same indexing as `performWgmma`, evaluated
    entirely from the producer's global-memory snapshot. -/
def copiedBf16Matrix (a : Operand) (b : Box) (m : TensorMap) (xs : List Int)
    (global : Mem K) : Option (Array (Array (ExtReal K))) :=
  (List.range a.rows).toArray.mapM fun row =>
    (List.range a.depth).toArray.mapM (readCopiedBf16 a b m xs global row)

private theorem option_mapM_congr {α β : Type} {l : List α} {f g : α → Option β}
    (same : ∀ x ∈ l, f x = g x) : l.mapM f = l.mapM g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [List.mapM_cons, List.mapM_cons, same x (by simp), ih (fun x h => same x (by simp [h]))]

theorem copiedBf16Matrix_eq_wgMatrix {a : Operand} {b : Box} {m : TensorMap}
    {xs : List Int} {global consumer : Mem K}
    (values : ∀ row < a.rows, ∀ k < a.depth,
      wgFloatAt consumer (a.addr row k) .bf16 = readCopiedBf16 a b m xs global row k) :
    wgMatrix (wgFloatAt consumer · .bf16) (WgDesc.ofBits a.bits) a.kMajor a.elemBytes a.rows a.depth =
      copiedBf16Matrix a b m xs global := by
  simp only [wgMatrix, copiedBf16Matrix, List.mapM_toArray]
  congr 1
  apply option_mapM_congr
  intro row hr
  congr 1
  apply option_mapM_congr
  intro k hk
  exact values row (List.mem_range.mp hr) k (List.mem_range.mp hk)

end Completion

end Copy

end TensorLean.Spec.WgmmaTmaSource
