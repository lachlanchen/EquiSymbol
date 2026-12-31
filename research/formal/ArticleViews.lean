import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Scores for a single answerable page. Each allowed interval has one owner.
L i enumerates exactly the intervals owned by view i, even when two view
images overlap. The local prediction is r and the view prediction is b.
Expected losses use natural logarithms. A view mass p may be zero.
-/
noncomputable section
open Finset Real
namespace EquiSymbol.ArticleViews

variable {A B : Type} (V : Finset A) (L : A → Finset B)
variable (p b : A → ℝ) (q r : A → B → ℝ)

theorem normalized (hb : ∑ i ∈ V, b i = 1)
    (hr : ∀ i ∈ V, ∑ j ∈ L i, r i j = 1) :
    ∑ i ∈ V, ∑ j ∈ L i, b i * r i j = 1 := by
  refine Eq.trans (sum_congr rfl ?_) hb
  intro i hi
  rw [← mul_sum, hr i hi, mul_one]

def inside := ∑ i ∈ V, ∑ j ∈ L i, p i * q i j * (-log (r i j))
def across := ∑ i ∈ V, ∑ j ∈ L i, p i * q i j * (-log (b i * r i j))
def viewCost := ∑ i ∈ V, -p i * log (b i)

theorem loss_split (hn : ∀ i ∈ V, ∑ j ∈ L i, q i j = 1)
    (hb : ∀ i ∈ V, 0 < b i) (hr : ∀ i ∈ V, ∀ j ∈ L i, 0 < r i j) :
    across V L p b q r = inside V L p q r + viewCost V p b := by
  unfold across inside viewCost
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro i hi
  have extra : ∑ j ∈ L i, (-p i * log (b i)) * q i j = -p i * log (b i) := by
    rw [← mul_sum, hn i hi, mul_one]
  exact Eq.trans (sum_congr rfl (fun j hj => show
    p i * q i j * (-log (b i * r i j)) =
      p i * q i j * (-log (r i j)) + (-p i * log (b i)) * q i j by
        rw [log_mul (hb i hi).ne' (hr i hi j hj).ne']
        ring)) (by rw [sum_add_distrib, extra])

def gap (x y : ℝ) := -x * log y - -x * log x + (y-x)

theorem gap_strict {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) (h : y ≠ x) :
    0 < gap x y := by
  rcases hx.eq_or_lt with e|e
  · simpa [gap, ← e] using hy
  have t := mul_lt_mul_of_pos_left
    (log_lt_sub_one_of_pos (div_pos hy e) (fun he => h ((div_eq_one_iff_eq e.ne').mp he))) e
  rw [mul_sub, mul_div_cancel₀ _ e.ne', mul_one, log_div hy.ne' e.ne'] at t
  unfold gap
  linarith

theorem view_identified (hp : ∀ i ∈ V, 0 ≤ p i)
    (hb : ∀ i ∈ V, 0 < b i) (pn : ∑ i ∈ V, p i = 1) (bn : ∑ i ∈ V, b i = 1)
    {k : A} (hk : k ∈ V) (h : b k ≠ p k) :
    viewCost V p p < viewCost V p b := by
  have nonneg : ∀ i ∈ V, 0 ≤ gap (p i) (b i) := by
    intro i hi
    by_cases he : b i = p i
    · simp [gap, he]
    exact (gap_strict (hp i hi) (hb i hi) he).le
  have t := lt_of_lt_of_le (gap_strict (hp k hk) (hb k hk) h) (single_le_sum nonneg hk)
  unfold gap at t
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, bn, pn, sub_self, add_zero] at t
  exact sub_pos.mp t

/-- Identical local scores need not give the same answer. Two disjoint
   regions, one possible mark in each, are already sufficient. -/
theorem reversal :
    let a : ℝ := 1
    let d : ℝ := 1
    a * (3/4) > d * (1/4) ∧ a * (1/4) < d * (3/4) ∧
      -log a = -log d := by norm_num

end EquiSymbol.ArticleViews
