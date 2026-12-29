import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A whole-document search for two pages in one visual budget. A row of the
matrix contains two query dot products added together and the squared length
of the corresponding sum of pages. The signed square permits exact comparison
without taking any square root. The bin test is valid even on negative scores.
-/

noncomputable section
namespace EquiSymbol.ReadingSpreads
open Finset

variable {ι : Type*}

theorem gram (s : Finset ι) (p r : ι → ℝ) :
    (∑ i ∈ s, (p i+r i)^2) = (∑ i ∈ s, p i^2) + (∑ i ∈ s, r i^2) +
        2*(∑ i ∈ s, p i*r i) := by
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intros
  ring

/-- With a fixed query, maximizing the joint projection minimizes the squared
distance to a unit vector along the sum. The query need not be normalized. -/
theorem distance (s : Finset ι) (q z : ι → ℝ) {u : ℝ} (h : u ≠ 0)
    (hz : (∑ i ∈ s, z i^2) = u^2) :
    (∑ i ∈ s, (q i-z i/u)^2) = (∑ i ∈ s, q i^2) + 1 -
        2*(∑ i ∈ s, q i*z i)/u := by
  have e : (1 : ℝ) = (∑ i ∈ s, z i^2)/u^2 := by
    rw [hz, div_self (pow_ne_zero 2 h)]
  rw [e, mul_sum, sum_div, sum_div, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intros
  ring

def signSquare (x : ℝ) := x * |x|

theorem increasing : StrictMono signSquare := by
  intro x y h
  unfold signSquare
  rcases le_total y 0 with hy | hy
  · rw [abs_of_nonpos hy, abs_of_nonpos (h.le.trans hy)]
    nlinarith [sq_pos_of_pos (sub_pos.mpr h)]
  · rcases le_total 0 x with hx | hx
    · rw [abs_of_nonneg hx, abs_of_nonneg hy]
      nlinarith [sq_pos_of_pos (sub_pos.mpr h)]
    · rw [abs_of_nonpos hx, abs_of_nonneg hy]
      nlinarith [sq_pos_of_pos (sub_pos.mpr h), sq_nonneg (y+x)]

theorem scale (a : ℝ) {d : ℝ} (hd : 0 < d) :
    signSquare (a / Real.sqrt d) = signSquare a / d := by
  unfold signSquare
  rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _), div_mul_div_comm,
    Real.mul_self_sqrt hd.le]

def direction (dot sq : ℤ) := (dot : ℝ) / Real.sqrt sq
def num (a : ℤ) := a * |a|
def bin (a d : ℤ) := num a / d

theorem score (a : ℤ) {d : ℤ} (hd : 0 < d) :
    signSquare (direction a d) = (num a : ℝ)/d := by
  have pos : 0 < (d : ℝ) := by exact_mod_cast hd
  unfold direction
  rw [scale _ pos]
  simp [num,signSquare]

theorem order {a b d e : ℤ} (hd : 0 < d) (he : 0 < e) :
    direction a d < direction b e ↔ num a * e < num b * d := by
  have d' : 0 < (d : ℝ) := by exact_mod_cast hd
  have e' : 0 < (e : ℝ) := by exact_mod_cast he
  rw [← increasing.lt_iff_lt,score _ hd,score _ he,div_lt_div_iff d' e']
  exact_mod_cast Iff.rfl

/-- Every pair discarded by the integer floor has strictly lower score. -/
theorem screen {a b d e : ℤ} (hd : 0 < d) (he : 0 < e) (h : bin a d < bin b e) :
    direction a d < direction b e := by
  rw [order hd he]
  have upper := (Int.ediv_lt_iff_lt_mul hd).mp h
  have lower := Int.ediv_mul_le (num b) he.ne'
  calc
    num a * e < (num b / e * d) * e := mul_lt_mul_of_pos_right upper he
    _ = (num b / e * e) * d := by ring
    _ ≤ num b * d := mul_le_mul_of_nonneg_right lower hd.le

/-- After finding the top bin it suffices to compare the cross products in it.
The criterion describes every winner, not just one representative. -/
theorem all_winners (s : Finset ι) (a d : ι → ℤ) (hd : ∀ i ∈ s, 0 < d i)
    {i : ι} (hi : i ∈ s) :
    (∀ j ∈ s, direction (a j) (d j) ≤ direction (a i) (d i)) ↔
    (∀ j ∈ s, bin (a j) (d j) ≤ bin (a i) (d i)) ∧
    (∀ j ∈ s, bin (a j) (d j) = bin (a i) (d i) →
      num (a j) * d i ≤ num (a i) * d j) := by
  constructor
  · intro h
    constructor
    · intro j hj
      exact le_of_not_gt (fun bad => (h j hj).not_lt (screen (hd i hi) (hd j hj) bad))
    · intro j hj _
      exact le_of_not_gt (fun bad => (h j hj).not_lt ((order (hd i hi) (hd j hj)).mpr bad))
  · rintro ⟨h1,h2⟩ j hj
    rcases (h1 j hj).eq_or_lt with eq | lt
    · exact le_of_not_gt (fun bad => (h2 j hj eq).not_lt ((order (hd i hi) (hd j hj)).mp bad))
    · exact (screen (hd j hj) (hd i hi) lt).le

/-- Two independently leading pages may both cover the same part of the
question. Against the first page, a weaker neighbor can make a better pair. -/
theorem reversal :
    (8 : ℤ) > 6 ∧ direction (8+8) 400 < direction (8+6) 200 := by
  constructor
  · norm_num
  · rw [order (by norm_num) (by norm_num)]
    norm_num [num]

/-- The absolute error in projection from a score perturbation and a length
perturbation. A small length of the rounded pair amplifies both. -/
theorem perturb {s t a b q da db : ℝ} (hb : 0 < b)
    (h : |s| ≤ q) (hd : |a*s - b*t| ≤ da) (hn : |a-b| ≤ db) :
    |s-t| ≤ (da+db*q)/b := by
  rw [le_div_iff₀ hb, ← abs_of_pos hb, ← abs_mul]
  calc
    |(s-t)*b| = |(a*s-b*t) - (a-b)*s| := by ring_nf
    _ ≤ |a*s-b*t| + |(a-b)*s| := abs_sub _ _
    _ ≤ da + db*q := by
      rw [abs_mul]
      exact add_le_add hd (mul_le_mul hn h (abs_nonneg _) (le_trans (abs_nonneg _) hn))

end EquiSymbol.ReadingSpreads
