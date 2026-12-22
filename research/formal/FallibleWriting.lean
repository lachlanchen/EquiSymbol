import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
A visual reply may describe a place on the page or be unrelated to it.
Two unnormalised fields represent these possibilities. The reader chooses a
place, optionally with a second reading of the marks. Calibration uses
certificates on intervals of an integer lattice. No probability calibration,
semantic correctness or floating point realisation is assumed in this file.
-/
open Finset
noncomputable section
namespace EquiSymbol.FallibleWriting

variable {I W Q : Type}

def mix (A B : I → ℝ) (t : ℝ) (i : I) := (1-t)*A i + t*B i

def trust (a b t : ℝ) := (1-t)*a/((1-t)*a+t*b)

section
variable [Fintype I] (A B : I → ℝ)
theorem total (t : ℝ) :
    ∑ i, mix A B t i = (1-t)*(∑ i, A i)+t*(∑ i, B i) := by
  simp only [mix, Finset.sum_add_distrib, Finset.mul_sum]

theorem total_pos {t a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (ht : 0 ≤ t) (ht' : t ≤ 1) : 0 < (1-t)*a+t*b := by
  rcases lt_or_eq_of_le ht with h|h
  · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr ht') ha.le)
      (mul_pos h hb)
  · subst t
    simpa using ha

/-- Conditioning the latent cause on the actual query changes its mixture weight. -/
theorem posterior {t : ℝ} (i : I) (ha : 0 < ∑ j, A j) (hb : 0 < ∑ j, B j)
    (ht : 0 ≤ t) (ht' : t ≤ 1) :
    let r := trust (∑ j, A j) (∑ j, B j) t
    mix A B t i / (∑ j, mix A B t j) =
      r * (A i / (∑ j, A j)) + (1-r) * (B i / (∑ j, B j)) := by
  dsimp only
  rw [total]
  have h := total_pos ha hb ht ht'
  unfold mix trust
  field_simp
  ring

theorem trust_strict {a b a' t : ℝ} (ha : 0 < a) (hb : 0 < b)
    (h : a < a') (ht : 0 < t) (ht' : t < 1) :
    trust a b t < trust a' b t := by
  have u := total_pos ha hb ht.le ht'.le
  have v := total_pos (ha.trans h) hb ht.le ht'.le
  rw [trust,trust,div_lt_div_iff u v]
  have m := mul_pos (mul_pos (sub_pos.mpr ht') (sub_pos.mpr h)) (mul_pos ht hb)
  apply sub_pos.mp
  convert m using 1
  ring
end

/-- A more sceptical decision cannot go down in its map score or up in its
raw matching mass. This also applies to ties at either endpoint. -/
theorem monotone_path {A B : I → ℝ} {i j : I} {t u : ℝ}
    (h : t < u) (ht : 0 ≤ t) (hu : u ≤ 1)
    (hi : mix A B t j ≤ mix A B t i) (hj : mix A B u i ≤ mix A B u j) :
    B i ≤ B j ∧ A j ≤ A i := by
  unfold mix at hi hj
  constructor
  · apply le_of_mul_le_mul_left _ (sub_pos.mpr h)
    have m := mul_le_mul_of_nonneg_left hi (sub_nonneg.mpr hu)
    have n := mul_le_mul_of_nonneg_left hj (sub_nonneg.mpr (h.le.trans hu))
    apply sub_nonneg.mp
    convert add_nonneg (sub_nonneg.mpr m) (sub_nonneg.mpr n) using 1
    ring
  · apply le_of_mul_le_mul_left _ (sub_pos.mpr h)
    have m := mul_le_mul_of_nonneg_left hi (ht.trans h.le)
    have n := mul_le_mul_of_nonneg_left hj ht
    apply sub_nonneg.mp
    convert add_nonneg (sub_nonneg.mpr m) (sub_nonneg.mpr n) using 1
    ring

/-- Specify an entire box of admissible optical multipliers. The map alone
can sometimes certify the winner for every optical response in that box. -/
theorem robust_iff {B l u : I → ℝ} {t : ℝ} (w : I)
    (hB : ∀ i, 0 ≤ B i) (hlu : ∀ i, l i ≤ u i) (ht : t ≤ 1) :
    (∀ r : I → ℝ, (∀ i, l i ≤ r i ∧ r i ≤ u i) →
      ∀ j, j ≠ w → mix (fun i => B i * r i) B t j < mix (fun i => B i * r i) B t w)
    ↔ ∀ j, j ≠ w → B j*((1-t)*u j+t) < B w*((1-t)*l w+t) := by
  classical
  constructor
  · intro h j hj
    have e := h (fun i => if i = w then l i else u i) (by
      intro i
      by_cases eq : i = w
      · simpa only [eq, if_true] using (show l w ≤ l w ∧ l w ≤ u w from ⟨le_rfl,hlu w⟩)
      · simpa only [eq, if_false] using (show l i ≤ u i ∧ u i ≤ u i from ⟨hlu i,le_rfl⟩)) j hj
    simp only [mix, hj, if_false, if_true] at e
    convert e using 1 <;> ring
  · intro h r hr j hj
    unfold mix
    have m := sub_nonneg.mpr ht
    have b := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (hr j).2 (hB j)) m
    have a := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (hr w).1 (hB w)) m
    have z := h j hj
    apply sub_pos.mp
    convert add_pos_of_nonneg_of_pos (add_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr b)) (sub_pos.mpr z) using 1
    ring

section
variable [LinearOrder I]

/-- The deterministic first index with maximal mass. -/
def first (v : I → ℤ) (i : I) :=
  ∀ j, v j ≤ v i ∧ (j < i → v j < v i)

theorem first_unique {v : I → ℤ} {i j : I} (hi : first v i) (hj : first v j) :
    i = j := by
  apply le_antisymm
  · exact le_of_not_gt fun h => ((hi j).2 h).not_le (hj i).1
  · exact le_of_not_gt fun h => ((hj i).2 h).not_le (hi j).1

def line (D : ℤ) (A B : I → ℤ) (k : ℤ) (j : I) := (D-k)*A j + k*B j

omit [LinearOrder I] in
theorem segment (D : ℤ) (A B : I → ℤ) (l k h : ℤ) (j : I) :
    (h-l)*line D A B k j =
      (h-k)*line D A B l j+(k-l)*line D A B h j := by
  unfold line
  ring

/-- Endpoint checking certifies all interior integers, including exact ties.
There is no length restriction on the interval. -/
theorem certify {D l k h : ℤ} {A B : I → ℤ} {i : I}
    (hl : first (line D A B l) i) (hh : first (line D A B h) i)
    (a : l ≤ k) (b : k ≤ h) : first (line D A B k) i := by
  rcases lt_or_eq_of_le a with lt|eq
  · have m := sub_pos.mpr (lt.trans_le b)
    intro j
    have p := mul_le_mul_of_nonneg_left (hl j).1 (sub_nonneg.mpr b)
    constructor
    · apply le_of_mul_le_mul_left _ m
      rw [segment D A B l k h j,segment D A B l k h i]
      exact add_le_add p (mul_le_mul_of_nonneg_left (hh j).1 (sub_nonneg.mpr a))
    · intro hj
      apply lt_of_mul_lt_mul_left _ m.le
      rw [segment D A B l k h j,segment D A B l k h i]
      exact add_lt_add_of_le_of_lt p
        (mul_lt_mul_of_pos_left ((hh j).2 hj) (sub_pos.mpr lt))
  · exact eq ▸ hl

variable {D : ℤ} (A B : Q → I → ℤ) (pred : ℤ → Q → I)

def Certified (D : ℤ) (A B : Q → I → ℤ) (pred : ℤ → Q → I) (l h : ℤ) :=
  ∀ q, first (line D (A q) (B q) l) (pred l q) ∧
       first (line D (A q) (B q) h) (pred l q)

/-- Sorting the boundaries of all rows gives common cells. A certificate for
each row at the endpoints suffices, with no regularity on the reward. -/
theorem constant_on_cell {l h k : ℤ} (a : l ≤ k) (b : k ≤ h)
    (issued : ∀ q, first (line D (A q) (B q) k) (pred k q))
    (cell : Certified D A B pred l h) : pred k = pred l := by
  funext q
  exact first_unique (issued q) (certify (cell q).1 (cell q).2 a b)

/-- The first best representative is the first global optimum. The objective
may couple questions, so this covers joint success on multiple requests. -/
theorem exact_fit (R : (Q → I) → ℤ) (start : ℤ → Prop) (best : ℤ)
    (valid : 0 ≤ best ∧ best ≤ D)
    (issued : ∀ k, 0 ≤ k → k ≤ D → ∀ q, first (line D (A q) (B q) k) (pred k q))
    (cover : ∀ k, 0 ≤ k → k ≤ D → ∃ l h, start l ∧ l ≤ k ∧ k ≤ h ∧ Certified D A B pred l h)
    (checked : ∀ l, start l → R (pred l) ≤ R (pred best) ∧
      (R (pred l) = R (pred best) → best ≤ l)) :
    (0 ≤ best ∧ best ≤ D) ∧ ∀ k, 0 ≤ k → k ≤ D → R (pred k) ≤ R (pred best) ∧
      (R (pred k) = R (pred best) → best ≤ k) := by
  refine ⟨valid, ?_⟩
  intro k hk hk'
  obtain ⟨l,h,s,a,b,c⟩ := cover k hk hk'
  rw [constant_on_cell A B pred a b (issued k hk hk') c]
  exact ⟨(checked l s).1, fun eq => ((checked l s).2 eq).trans a⟩
end

section
variable [DecidableEq W]

/-- The two possible readings of site i are y (the answer) and z (the
local reading). Sites without a competing reading have z = y. Each
hypothesis earns the site credit plus one for the selected wording. -/
def credit (a b : ℝ) (y z w : W) :=
  (a+b)+((if y=w then a else 0)+(if z=w then b else 0))

def value (a b : ℝ) (y z : W) :=
  a+b+(if y=z then a+b else max a b)

def issue (a b : ℝ) (y z : W) := if a < b then z else y

theorem upper {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (y z w : W) :
    credit a b y z w ≤ value a b y z := by
  unfold credit value
  apply add_le_add_left
  by_cases e : y=z
  · subst z
    by_cases f : y=w
    · simp [f]
    · simpa [f] using add_nonneg ha hb
  · rw [if_neg e]
    by_cases f : y=w
    · subst w
      simp only [Ne.symm e, if_false, if_true, add_zero]
      exact le_max_left _ _
    · rw [if_neg f, zero_add]
      split
      · exact le_max_right _ _
      · exact ha.trans (le_max_left _ _)

theorem attained (a b : ℝ) (y z : W) :
    credit a b y z (issue a b y z) = value a b y z := by
  by_cases h : y=z
  · subst z
    simp [issue,credit,value]
  · by_cases e : a < b
    · simp [issue,credit,value,h,e,max_eq_right e.le]
    · simp [issue,credit,value,h,Ne.symm h,e,max_eq_left (le_of_not_gt e)]

/-- Optimising the pooled score over sites finds a best joint action against
every possible spelling, even a spelling outside both proposals. -/
theorem optimal_reply (a b : I → ℝ) (y : W) (z : I → W)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) (i : I)
    (hi : ∀ j, value (a j) (b j) y (z j) ≤ value (a i) (b i) y (z i)) :
    ∀ j w, credit (a j) (b j) y (z j) w ≤
      credit (a i) (b i) y (z i) (issue (a i) (b i) y (z i)) := by
  intro j w
  rw [attained]
  exact (upper (ha j) (hb j) y (z j) w).trans (hi j)
end

end EquiSymbol.FallibleWriting
