import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Partition starts even when contexts overlap, then condition independent
local decisions on at most one active view. The interval score is a mass
relative to the unique empty answer. All probabilities below are real.
-/

noncomputable section
namespace EquiSymbol.WindowReading
open Finset

def cut (left right width : ℕ) : ℕ := (left + width - 95 + right) / 2

/-- A 191-mark overlap leaves at least 48 marks of redundant context
on both sides after accounting for all possible 96-mark endings. -/
theorem safe_cut (l r w : ℕ) (gap : r + 191 ≤ l + w) :
    r + 48 ≤ cut l r w ∧ cut l r w + 95 + 48 ≤ l + w := by
  unfold cut
  omega

theorem no_seam_loss (l r w a b : ℕ) (gap : r + 191 ≤ l + w)
    (start : l ≤ a) (len : b ≤ a + 96) (stop : b ≤ r + w) :
    (l ≤ a ∧ a < cut l r w ∧ b ≤ l + w) ∨
    (cut l r w ≤ a ∧ r ≤ a ∧ b ≤ r + w) := by
  obtain ⟨h,h'⟩ := safe_cut l r w gap
  omega

/-- The first marked start after a cut belongs to the right block.
No inclusivity convention at the last glyph changes this. -/
theorem start_partition (l r w a : ℕ) :
    a < cut l r w ↔ ¬ cut l r w ≤ a := by omega

variable {I J : Type*}

/-- A global coverage certificate uses two checks per block, regardless
of how many legal intervals the block contains. -/
theorem unique_address (s : Finset I) (lo hi beginAt endAt : I → ℕ) (n : ℕ)
    (disjoint : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → hi i ≤ lo j ∨ hi j ≤ lo i)
    (cover : ∀ a < n, ∃ i ∈ s, lo i ≤ a ∧ a < hi i)
    (bounds : ∀ i ∈ s, beginAt i ≤ lo i ∧ (hi i + 95 ≤ endAt i ∨ n ≤ endAt i))
    (a b : ℕ) (p : a < b) (e : b ≤ n) (len : b ≤ a + 96) :
    ∃! i, i ∈ s ∧ lo i ≤ a ∧ a < hi i ∧ beginAt i ≤ a ∧ b ≤ endAt i := by
  obtain ⟨i,hs,h1,h2⟩ := cover a (by omega)
  obtain ⟨h3,h4⟩ := bounds i hs
  refine ⟨i,⟨hs,h1,h2,by omega,by omega⟩,?_⟩
  rintro j ⟨hj,h5,h6,_,_⟩
  by_contra h
  have h7 := disjoint j hj i hs h
  omega

def multiple (s : Finset I) (b : I → ℝ) : ℝ := ∏ i ∈ s, (1+b i)

def single (s : Finset I) (b : I → ℝ) : ℝ := 1+∑ i ∈ s, b i

theorem denominators (s : Finset I) (b : I → ℝ) (h : ∀ i ∈ s, 0 ≤ b i) :
    0 < single s b ∧ single s b ≤ multiple s b := by
  classical
  have pos : ∀ t : Finset I, (∀ i ∈ t, 0 ≤ b i) → 0 < single t b := by
    intro t ht
    unfold single
    exact add_pos_of_pos_of_nonneg (by norm_num) (sum_nonneg ht)
  refine ⟨pos s h, ?_⟩
  induction s using Finset.induction_on with
  | empty => simp [single,multiple]
  | @insert a s ha ih =>
    have p := h a (mem_insert_self a s)
    have q : ∀ i ∈ s, 0 ≤ b i := fun i hi => h i (mem_insert_of_mem hi)
    have bound := mul_le_mul_of_nonneg_left (ih q) (show 0 ≤ 1 + b a by linarith)
    have rest := mul_nonneg p (sum_nonneg q)
    unfold single multiple at *
    rw [sum_insert ha, prod_insert ha]
    linarith

/-- For two windows the gap is exactly the weight of a double answer. -/
theorem two_views (a b : ℝ) : (1+a)*(1+b) - (1+(a+b)) = a*b := by ring

theorem one_view (b : I → ℝ) (i : I) : single {i} b = multiple {i} b := by
  simp [single,multiple]

theorem zero_fires (s : Finset I) (b : I → ℝ) :
    (∏ i ∈ s, 1 / (1 + b i)) = 1 / multiple s b := by
  simp [multiple, one_div]

theorem exactly_one [DecidableEq I] (s : Finset I) (b : I → ℝ) (k : I)
    (hk : k ∈ s) (p : ℝ) :
    b k / (1 + b k) * p * (∏ i ∈ s.erase k, 1 / (1 + b i)) =
      b k * p / multiple s b := by
  rw [zero_fires]
  have eq : multiple s b = (1 + b k) * multiple (s.erase k) b :=
    (mul_prod_erase s (fun i => 1+b i) hk).symm
  rw [eq]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

/-- The local action for an interval need not sum over every candidate
from the other windows. Only one scalar per view enters the denominator. -/
theorem normalized (s : Finset I) (t : I → Finset J)
    (b : I → ℝ) (p : I → J → ℝ) (h : ∀ i ∈ s, 0 ≤ b i)
    (hp : ∀ i ∈ s, ∑ j ∈ t i, p i j = 1) :
    1 / single s b + (∑ i ∈ s, ∑ j ∈ t i, b i * p i j / single s b) = 1 := by
  have z := (denominators s b h).1.ne'
  have hi : ∀ i ∈ s, (∑ j ∈ t i, b i * p i j / single s b) = b i / single s b := by
    intro i hin
    rw [← sum_div, ← mul_sum, hp i hin, mul_one]
  rw [sum_congr rfl hi, ← sum_div, ← add_div]
  exact div_self z

theorem condition_on_at_most_one (s : Finset I) (b : I → ℝ)
    (h : ∀ i ∈ s, 0 ≤ b i) (gold : ℝ) :
    (gold / multiple s b) / (single s b / multiple s b) = gold / single s b := by
  obtain ⟨p,q⟩ := denominators s b h
  have e := (p.trans_le q).ne'
  field_simp

/-- Same score table, same ordering. Conditioning changes the training
gradient because of the excluded event, even if no proposal changes now. -/
theorem loss_gap (s : Finset I) (b : I → ℝ) (h : ∀ i ∈ s, 0 ≤ b i)
    (gold : ℝ) (g : 0 < gold) :
    -Real.log (gold / multiple s b) - -Real.log (gold / single s b) =
      Real.log (multiple s b / single s b) ∧
    0 ≤ Real.log (multiple s b / single s b) := by
  obtain ⟨p,q⟩ := denominators s b h
  have e := (p.trans_le q).ne'
  constructor
  · rw [Real.log_div g.ne' e,Real.log_div g.ne' p.ne',Real.log_div e p.ne']
    ring
  exact Real.log_nonneg ((one_le_div p).mpr q)

/-- With other mass R and local mass b, this difference is exactly the
extra gradient in the independent log normalizer, with respect to log b. -/
theorem competition_penalty (b r : ℝ) (hb : 0 < b) (hr : 0 < r) :
    b / (1+b) - b / (1+b+r) = b*r / ((1+b)*(1+b+r)) ∧
    0 < b / (1+b) - b / (1+b+r) := by
  constructor
  · field_simp
    ring
  rw [sub_pos]
  exact div_lt_div_of_pos_left hb (by positivity) (by linarith)

/-- Differentiate the actual log partition gap, holding all the
other views fixed. Their independent log normalizers sum to C. -/
theorem gap_derivative (z r C : ℝ) (hr : 0 < r) :
    HasDerivAt (fun u => Real.log (1+Real.exp u)+C-Real.log (1+Real.exp u+r))
      (Real.exp z*r/((1+Real.exp z)*(1+Real.exp z+r))) z := by
  have left : HasDerivAt (fun u : ℝ => 1+Real.exp u) (Real.exp z) z := by
    simpa using (hasDerivAt_const z (1:ℝ)).add (Real.hasDerivAt_exp z)
  have right := left.add_const r
  rw [← (competition_penalty _ _ (Real.exp_pos z) hr).1]
  exact ((left.log (by positivity)).add_const C).sub (right.log (by positivity))

theorem efficient_winner (s : Finset I) (t : I → Finset J) (b : I → ℝ)
    (p : I → J → ℝ) (h : ∀ i ∈ s, 0 ≤ b i) (k : I) (f : I → J)
    (wins : ∀ i ∈ s, b i * p i (f i) ≤ b k * p k (f k))
    (localWins : ∀ i ∈ s, ∀ j ∈ t i, p i j ≤ p i (f i)) :
    ∀ i ∈ s, ∀ j ∈ t i, b i*p i j / single s b ≤ b k*p k (f k) / single s b := by
  intro i hi j hj
  exact div_le_div_of_nonneg_right
    ((mul_le_mul_of_nonneg_left (localWins i hi j hj) (h i hi)).trans (wins i hi))
    (denominators s b h).1.le

end EquiSymbol.WindowReading
