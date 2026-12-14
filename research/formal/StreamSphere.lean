import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
A normalized four-row direction admits a scalar contraction. The storage
bound uses actual row counts. The second part gives a posterior and ranking
certificate for any two finite score vectors, independent of floating format.
-/
namespace EquiSymbol.Sphere

variable {I K : Type}

def dot (s : Finset I) (x y : I → ℝ) := ∑ j ∈ s, x j * y j

/-- The factor may depend on the candidate. In the reader it is the reciprocal
of the clamped length of the row sum. Normalizing each row would be a different rule. -/
theorem contract (s : Finset I) (z a b c d : I → ℝ) (scale r : ℝ) :
    scale * dot s z (fun i => (a i + b i + c i + d i) * r) =
      (dot s z a + dot s z b + dot s z c + dot s z d) * (r * scale) := by
  simp only [dot, ← mul_assoc, mul_add, ← Finset.sum_mul, Finset.sum_add_distrib]
  ring

theorem readout_cost :
    24 * ((4 * 193 * 160 + 34840) * 4 + 4 * 34840 * 2) < 34840 * 160 * 4 ∧
    5 * (1165059 + 4 * 193 * 160) < 1165059 + 34840 * 160 := by decide

variable [DecidableEq K]
noncomputable def tail (s : Finset K) (x : K → ℝ) (w : K) :=
  ∑ i ∈ s.erase w, Real.exp (x i - x w)

noncomputable def mass (s : Finset K) (x : K → ℝ) (w : K) :=
  Real.exp (x w) / (∑ i ∈ s, Real.exp (x i))

theorem odds (s : Finset K) (x : K → ℝ) (w : K) (hw : w ∈ s) :
    mass s x w = 1 / (1 + tail s x w) := by
  have h : (1 + tail s x w) * Real.exp (x w) = ∑ i ∈ s, Real.exp (x i) := by
    unfold tail
    rw [add_mul, one_mul, Finset.sum_mul, add_comm]
    simp_rw [← Real.exp_add, sub_add_cancel]
    exact
      (show (∑ i ∈ s.erase w, Real.exp (x i)) + Real.exp (x w) = ∑ i ∈ s, Real.exp (x i) from
        Finset.sum_erase_add _ _ hw)
  unfold mass
  rw [← h]
  have hq : 0 < 1 + tail s x w := by unfold tail; positivity
  field_simp
  exact mul_comm _ _

theorem accepts (s : Finset K) (x : K → ℝ) (w : K) (hw : w ∈ s) :
    1/2 ≤ mass s x w ↔ tail s x w ≤ 1 := by
  rw [odds s x w hw]
  have h : 0 < 1 + tail s x w := by
    unfold tail
    positivity
  rw [div_le_div_iff (by norm_num : (0:ℝ) < 2) h]
  constructor <;> intro ht <;> linarith

/-- Bound a *relative* perturbation. Common shifts disappear. -/
theorem upper (s : Finset K) (x y : K → ℝ) (w : K) (ε : ℝ)
    (bounded : ∀ i ∈ s.erase w, y i - x i - (y w - x w) ≤ ε) :
    tail s y w ≤ Real.exp ε * tail s x w := by
  unfold tail
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  rw [← Real.exp_add, Real.exp_le_exp]
  linarith [bounded i hi]

theorem stable_accept (s : Finset K) (x y : K → ℝ) (w : K) (hw : w ∈ s) (ε : ℝ)
    (bounded : ∀ i ∈ s.erase w, y i - x i - (y w - x w) ≤ ε)
    (ht : Real.exp ε * tail s x w ≤ 1) : 1/2 ≤ mass s y w :=
  (accepts s y w hw).2 ((upper s x y w ε bounded).trans ht)

theorem stable_reject (s : Finset K) (x y : K → ℝ) (w : K) (hw : w ∈ s) (ε : ℝ)
    (bounded : ∀ i ∈ s.erase w, x i - y i - (x w - y w) ≤ ε)
    (ht : Real.exp ε < tail s x w) : mass s y w < 1/2 := by
  by_contra! hn
  have small := (accepts s y w hw).1 hn
  have h := upper s y x w ε bounded
  have e := mul_le_mul_of_nonneg_left small (Real.exp_pos ε).le
  linarith

theorem stable_rank (s : Finset K) (x y : K → ℝ) (w : K) (ε : ℝ)
    (bounded : ∀ i ∈ s.erase w, y i - x i - (y w - x w) ≤ ε)
    (gap : ∀ i ∈ s.erase w, x i + ε < x w) :
    ∀ i ∈ s.erase w, y i < y w := by
  intro i hi
  linarith [bounded i hi, gap i hi]

theorem from_coordinates (s : Finset K) (x y : K → ℝ) (w : K) (hw : w ∈ s)
    (δ : ℝ) (h : ∀ i ∈ s, |y i - x i| ≤ δ) :
    ∀ i ∈ s.erase w, y i - x i - (y w - x w) ≤ 2*δ := by
  intro i hi
  have h₁ := (abs_le.mp (h w hw)).1
  have h₂ := (abs_le.mp (h i (Finset.mem_erase.mp hi).2)).2
  linarith

end EquiSymbol.Sphere
