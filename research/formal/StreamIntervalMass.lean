import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-!
A visible answer is a complete sequence of rectangles. The same sequence
may occur at multiple starts, including overlapping starts. A retained seed
has to cover the entire winning sequence under a frequency bound. The
summation itself must include all occurrences. No probabilistic assumption
on occurrence, script, independence or shape is required.
-/

namespace EquiSymbol.IntervalMass
open Finset
open scoped Classical
noncomputable section

abbrev A := ℕ × ℕ
variable {G : Type} (g : ℕ → G) (s : Finset A) (n : ℕ) (w : A → ℝ)

/-- Indexing is zero-based. The second coordinate is the actual positive length.
    Positions beyond the word are filled with one fixed value. -/
def surface (a : A) : ℕ × (ℕ → G) :=
  (a.2, fun k => if k < a.2 then g (a.1 + k) else g 0)

def fibre (a : A) := s.filter fun b => surface g b = surface g a
def total (a : A) := ∑ b ∈ fibre g s a, w b
def places (c : G) := (range n).filter fun i => g i = c
def legal := ∀ a ∈ s, 0 < a.2 ∧ a.1 + a.2 ≤ n

/-- A threshold on every glyph frequency takes the minimum over the interval. -/
def admitted (b : ℝ) (a : A) : Prop :=
  ∀ k < a.2, b ≤ ((places g n (g (a.1+k))).card : ℝ) * w a

theorem self_mem {a : A} (ha : a ∈ s) : a ∈ fibre g s a :=
  mem_filter.mpr ⟨ha, rfl⟩

theorem same_surface {a b : A} (hb : b ∈ fibre g s a) :
    b.2 = a.2 ∧ ∀ k < a.2, g (b.1+k) = g (a.1+k) := by
  have h := (mem_filter.mp hb).2
  have same : b.2 = a.2 := congrArg Prod.fst h
  refine ⟨same, fun k hk => ?_⟩
  have heq := congrFun (congrArg Prod.snd h) k
  simpa [surface, same, hk] using heq

/-- Taking position k is injective inside a fibre, even when intervals overlap. -/
theorem count_bound (ok : legal s n) (a : A) {k : ℕ} (hk : k < a.2) :
    (fibre g s a).card ≤ (places g n (g (a.1+k))).card := by
  apply card_le_card_of_injOn (fun b : A => b.1 + k)
  · intro b hb
    obtain ⟨hl, hv⟩ := same_surface g s hb
    have bound := (ok b (mem_filter.mp hb).1).2
    rw [hl] at bound
    exact mem_filter.mpr ⟨mem_range.mpr ((Nat.add_lt_add_left hk _).trans_le bound), hv k hk⟩
  · intro b hb c hc eq
    exact Prod.ext (Nat.add_right_cancel eq)
      ((same_surface g s hb).1.trans (same_surface g s hc).1.symm)

theorem invariant {a b : A} (h : surface g b = surface g a) :
    total g s w b = total g s w a := by
  simp only [total, fibre, h]

theorem component_le (pos : ∀ i ∈ s, 0 ≤ w i) {a : A} (ha : a ∈ s) :
    w a ≤ total g s w a := by
  exact single_le_sum (fun i hi => pos i (mem_filter.mp hi).1) (self_mem g s ha)

/-- Discarded seeds of a visible class do not have to be tested if a maximal
    member also fails. All ties must remain eligible at the boundary. -/
theorem contains_maximum (ok : legal s n) (pos : ∀ i ∈ s, 0 ≤ w i)
    {a : A} (ha : a ∈ s) {cut : ℝ} (h : cut ≤ total g s w a) :
    ∃ j ∈ fibre g s a, admitted g n w cut j ∧ ∀ k ∈ fibre g s a, w k ≤ w j := by
  obtain ⟨j, hj, hm⟩ := (fibre g s a).exists_max_image w ⟨a,self_mem g s ha⟩
  have hj' := (mem_filter.mp hj).1
  have e : fibre g s j = fibre g s a := by simp only [fibre, (mem_filter.mp hj).2]
  refine ⟨j,hj,?_,hm⟩
  intro k hk
  have cardinal := count_bound g s n ok j hk
  rw [e] at cardinal
  have upper : total g s w a ≤ ((fibre g s a).card : ℝ) * w j := by
    unfold total
    simpa [nsmul_eq_mul] using (sum_le_card_nsmul (fibre g s a) w (w j) hm)
  exact (h.trans upper).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr cardinal) (pos _ hj'))

/-- No surface co-winner can be lost if the threshold is the mass of any
    one actual address. A seed still identifies the entire winning fibre. -/
theorem all_winners (ok : legal s n) (pos : ∀ i ∈ s, 0 ≤ w i)
    {a p : A} (ha : a ∈ s) (hp : p ∈ s)
    (win : ∀ j ∈ s, total g s w j ≤ total g s w a) :
    ∃ j ∈ s, admitted g n w (w p) j ∧ surface g j = surface g a := by
  obtain ⟨j,hj,hseed,_⟩ := contains_maximum g s n w ok pos ha
    ((component_le g s w pos hp).trans (win _ hp))
  exact ⟨j, (mem_filter.mp hj).1, hseed, (mem_filter.mp hj).2⟩

/-- The converse gives a certificate of global optimality from a restricted search.
    It suffices to beat the one incumbent address and all admitted surface sums. -/
theorem certify (ok : legal s n) (pos : ∀ i ∈ s, 0 ≤ w i)
    {a : A} {cut : ℝ} (bound : cut ≤ total g s w a)
    (win : ∀ j ∈ s, admitted g n w cut j → total g s w j ≤ total g s w a) :
    ∀ b ∈ s, total g s w b ≤ total g s w a := by
  intro b hb
  by_cases h : cut ≤ total g s w b
  · obtain ⟨j,hj,hseed,_⟩ := contains_maximum g s n w ok pos hb h
    exact le_trans (invariant g s w (mem_filter.mp hj).2).ge
      (win j (mem_filter.mp hj).1 hseed)
  exact (le_of_not_ge h).trans bound

end
end EquiSymbol.IntervalMass
