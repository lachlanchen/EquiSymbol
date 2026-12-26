import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Codes on an image patch and stability of a page along the entire
transition from soft to discrete addresses.  A path chooses one patch
of the page for each patch of the question. It need not be injective.
Scores may be the actual integers delivered by the reader. -/

namespace EquiSymbol.PageSearch
noncomputable section

variable {I J K : Type*}

/-- The same relabelling is applied on both sides of each local alphabet.
Every group may use its own permutation. -/
theorem rename_address (s : Finset I) (x : I → K → ℝ) (z : I → K)
    (e : I → K ≃ K) :
    (∑ i ∈ s, x i ((e i).symm (e i (z i)))) = ∑ i ∈ s, x i (z i) := by
  simp

theorem rename_soft (s : Finset I) (x y : I → K → ℝ) (e : I → K ≃ K)
    [Fintype K] :
    (∑ i ∈ s, ∑ k : K, x i (e i k) * y i (e i k)) =
      ∑ i ∈ s, ∑ k : K, x i k * y i k := by
  apply Finset.sum_congr rfl
  intro i _
  exact Equiv.sum_comp (e i) (fun k => x i k * y i k)

def path (s : Finset I) (x : I → J → ℝ) (pick : I → J) :=
  ∑ i ∈ s, x i (pick i)

theorem patchwise (s : Finset I) (x : I → J → ℝ) (pick : I → J)
    (best : ∀ i ∈ s, ∀ j, x i j ≤ x i (pick i)) (alt : I → J) :
    path s x alt ≤ path s x pick := by
  exact Finset.sum_le_sum fun i hi => best i hi (alt i)

def mix (t d h : ℝ) := (1 - t) * d + t * h

theorem mix_path (s : Finset I) (x y : I → J → ℝ) (pick : I → J) (t : ℝ) :
    path s (fun i j => mix t (x i j) (y i j)) pick =
      mix t (path s x pick) (path s y pick) := by
  unfold path mix
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

theorem chord {t a b d h : ℝ} (lo : 0 ≤ t) (hi : t ≤ 1) (ha : a ≤ d) (hb : b ≤ h) :
    mix t a b ≤ mix t d h :=
  add_le_add (mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr hi))
    (mul_le_mul_of_nonneg_left hb lo)

/-- a,b are strict margins at the two endpoints. c,e are clamped
cross-endpoint deficits, computed using the *same* two paths. -/
theorem two_paths {a b c e : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hc : 0 ≤ c) :
    c * e < a * b ↔ ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      t * c < (1 - t) * a ∨ (1 - t) * e < t * b := by
  constructor
  · intro margin t _lo hi
    by_cases edge : 1 - t = 0
    · right
      have ht : t = 1 := by linarith
      simpa [ht] using hb
    have pos : 0 < 1 - t := lt_of_le_of_ne (sub_nonneg.mpr hi) (Ne.symm edge)
    by_cases good : t * c < (1 - t) * a
    · exact Or.inl good
    right
    apply lt_of_not_ge
    intro bad
    have h₁ := mul_le_mul_of_nonneg_right (le_of_not_gt good) (le_of_lt hb)
    have h₂ := mul_le_mul_of_nonneg_right bad hc
    have h₃ := mul_lt_mul_of_pos_left margin pos
    linarith only [h₁, h₂, h₃]
  · intro all
    have pos : 0 < a + c := add_pos_of_pos_of_nonneg ha hc
    have nonneg : 0 ≤ a / (a + c) := div_nonneg ha.le pos.le
    have bound : a / (a + c) ≤ 1 := (div_le_one pos).mpr (le_add_of_nonneg_right hc)
    have eq : a / (a + c) * (a + c) = a := div_mul_cancel₀ _ pos.ne'
    rcases all _ nonneg bound with left | right
    · exfalso
      linarith only [left, eq]
    · have h := mul_lt_mul_of_pos_right right pos
      have x := congrArg (fun r : ℝ => r * b) eq
      have y := congrArg (fun r : ℝ => r * e) eq
      dsimp at x y
      linarith only [h,x,y]

/-- d,h need only upper-bound *every* competing page path. The rivals,
the best patches of the incumbent and even the number of possible paths
on the two pages may differ. No regularity of argmax is assumed. -/
theorem stable_page {D H u v d h : ℝ}
    (hd : d < D) (hh : h < H)
    (test : max (h-u) 0 * max (d-v) 0 < (D-d) * (H-h))
    (t : ℝ) (lo : 0 ≤ t) (hi : t ≤ 1)
    {x y z : ℝ} (dense : x ≤ d) (hard : y ≤ h)
    (first : mix t D u ≤ z) (second : mix t v H ≤ z) :
    mix t x y < z := by
  apply lt_of_le_of_lt (chord lo hi dense hard)
  have bound := (two_paths (sub_pos.mpr hd) (sub_pos.mpr hh)
    (le_max_right (h-u) 0)).mp test t lo hi
  unfold mix at *
  rcases bound with a | b
  · have h₁ := mul_le_mul_of_nonneg_left (le_max_left (h-u) 0) lo
    linarith only [h₁,first,a]
  · have h₁ := mul_le_mul_of_nonneg_left (le_max_left (d-v) 0) (sub_nonneg.mpr hi)
    linarith only [h₁,second,b]

/-- A tie between paths on the winner is harmless. Agreement of strict
page winners at the endpoints alone can hide a loss halfway. -/
theorem endpoint_failure :
    (4 : ℝ) > 3 ∧ max (mix (1/2) 4 0) (mix (1/2) 0 4) < mix (1/2) 3 3 := by
  constructor
  · norm_num
  rw [max_lt_iff]
  unfold mix
  constructor <;> norm_num

end
end EquiSymbol.PageSearch
