import Mathlib

/-!
Finite algebraic components of Radial-ILM.
These theorem scripts are supplied for Lean 4.19.0 / mathlib v4.19.0.
They have not been compiled in the current environment. They are not a
formalization of the Shannon information, analytic or statistical proofs.
-/
open scoped BigOperators
noncomputable section
namespace MinimalSufficient

section Grouped
variable {G R : Type*} [Fintype G] [Fintype R]

def factored (a : G → ℝ) (b : G → R → ℝ) (g : G) (r : R) : ℝ :=
  a g * b g r

theorem factor_normalized (a : G → ℝ) (b : G → R → ℝ)
    (ha : ∑ g, a g = 1) (hb : ∀ g, ∑ r, b g r = 1) :
    ∑ g, ∑ r, factored a b g r = 1 := by
  classical
  calc
    (∑ g, ∑ r, factored a b g r) = ∑ g, a g := by
      apply Finset.sum_congr rfl
      intro g hg
      simp only [factored, ← Finset.mul_sum, hb g, mul_one]
    _ = 1 := ha

theorem factor_nonnegative (a : G → ℝ) (b : G → R → ℝ)
    (ha : ∀ g, 0 ≤ a g) (hb : ∀ g r, 0 ≤ b g r) (g : G) (r : R) :
    0 ≤ factored a b g r := mul_nonneg (ha g) (hb g r)

theorem size_corrected_uniform (n m : ℝ) (hn : n ≠ 0) (hm : m ≠ 0) :
    (m / n) * (1 / m) = 1 / n := by
  field_simp <;> ring

theorem rectangle_identity (a a' b b' : ℝ) :
    (a+b) - (a+b') - (a'+b) + (a'+b') = 0 := by ring

end Grouped

section Mixture
variable {A : Type*} [Fintype A]

def mix (w : ℝ) (p q : A → ℝ) (i : A) : ℝ :=
  w*p i+(1-w)*q i

theorem mixture_normalized (w : ℝ) (p q : A → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i, mix w p q i = 1 := by
  classical
  unfold mix
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hp, hq]
  ring

theorem mixture_nonnegative (w : ℝ) (p q : A → ℝ)
    (hw : 0 ≤ w) (hw' : w ≤ 1) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (i : A) : 0 ≤ mix w p q i := by
  unfold mix
  exact add_nonneg (mul_nonneg hw (hp i)) (mul_nonneg (sub_nonneg.mpr hw') (hq i))

theorem exploration_floor (eps n q : ℝ) (he : eps ≤ 1) (hq : 0 ≤ q) :
    eps / n ≤ (1-eps)*q + eps / n := by
  have h := mul_nonneg (sub_nonneg.mpr he) hq
  linarith

theorem baseline_floor (eps w omega p q : ℝ) (he : eps ≤ 1)
    (hw : omega ≤ w) (hp : 0 ≤ p) (hq : 0 ≤ q) :
    (1-eps)*omega*p ≤ (1-eps)*(w*p+q) := by
  have h1 : omega*p ≤ w*p := mul_le_mul_of_nonneg_right hw hp
  have h2 : omega*p ≤ w*p+q := by linarith
  have h3 := mul_le_mul_of_nonneg_left h2 (sub_nonneg.mpr he)
  simpa [mul_assoc] using h3
end Mixture

section Counts
variable {A : Type*} [Fintype A]

def posterior (n p : A → ℝ) (tau total : ℝ) (i : A) : ℝ :=
  (n i + tau*p i)/(total+tau)

theorem posterior_zero (p : A → ℝ) (tau : ℝ) (ht : tau ≠ 0) (i : A) :
    posterior (fun _ => 0) p tau 0 i = p i := by
  unfold posterior
  simp only [zero_add]
  field_simp

theorem posterior_normalized (n p : A → ℝ) (tau total : ℝ)
    (hn : ∑ i, n i = total) (hp : ∑ i, p i = 1)
    (hden : total+tau ≠ 0) : ∑ i, posterior n p tau total i = 1 := by
  classical
  unfold posterior
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hn, hp, mul_one]
  exact div_self hden
end Counts

section Resource

theorem break_even (b0 b1 t ell0 ell1 : ℝ) :
    b1 + t*ell1 < b0 + t*ell0 ↔ b1-b0 < t*(ell0-ell1) := by
  constructor <;> intro h <;> nlinarith [h]

theorem entropy_gap_decomposition (loss hz hc fit : ℝ)
    (h : loss = hz+fit) : loss-hc = (hz-hc)+fit := by rw [h]; ring

theorem refinement_gain (iyc igc igc' : ℝ) :
    (iyc-igc)-(iyc-igc') = igc'-igc := by ring

end Resource
end MinimalSufficient
