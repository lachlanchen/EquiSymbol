import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
A compressed prototype is scored by cosine. After matching the signs of
the inputs, the all-ones direction has dot b and squared norm d.
Index the possible increases in magnitude by an arbitrary finite type.
Each increase adds g to the dot product and c to the squared norm.
Every candidate, including every valid three-bit vector, is dominated
by a threshold on the ratio of these two increments. Ties may be skipped
as a block. This argument concerns the best code for one prototype, not
agreement of the resulting classifier with the uncompressed classifier.
-/

namespace EquiSymbol.OpenSign
open scoped BigOperators
noncomputable section

variable {ι : Type} [Fintype ι]

def total (b : ℝ) (g : ι → ℝ) (s : Finset ι) : ℝ := b + ∑ i ∈ s, g i

def cut (g c : ι → ℝ) (t : ℝ) : Finset ι :=
  Finset.univ.filter fun i => c i * t < 2 * g i

def value (b d : ℝ) (g c : ι → ℝ) (s : Finset ι) : ℝ :=
  (total b g s)^2 / total d c s

omit [Fintype ι] in
theorem positive_total (d : ℝ) (c : ι → ℝ) (s : Finset ι) (hd : 0 < d)
    (hc : ∀ i, 0 < c i) : 0 < total d c s :=
  add_pos_of_pos_of_nonneg hd (Finset.sum_nonneg fun i _ => (hc i).le)

/-- Membership is monotone in gain per unit cost. This is a prefix of
    every decreasing ordering, regardless of how exact ties are sorted. -/
theorem cut_prefix (g c : ι → ℝ) (t : ℝ) (i j : ι)
    (hi : 0 < c i) (hj : 0 < c j) (h : g j / c j ≤ g i / c i)
    (member : j ∈ cut g c t) : i ∈ cut g c t := by
  simp [cut] at member ⊢
  have he : t < 2 * g j / c j := (lt_div_iff hj).mpr (by linarith)
  have hk : t < 2 * g i / c i := by
    rw [mul_div_assoc] at he ⊢
    exact lt_of_lt_of_le he (mul_le_mul_of_nonneg_left h (by linarith))
  linarith [(lt_div_iff hi).mp hk]

theorem cut_best (b d t : ℝ) (g c : ι → ℝ) (s : Finset ι) :
    2 * total b g s - total d c s * t ≤
    2 * total b g (cut g c t) - total d c (cut g c t) * t := by
  classical
  let f := fun i => 2 * g i - c i * t
  have ht : (∑ i ∈ s, f i) ≤ ∑ i ∈ cut g c t, f i := by
    have det : (∑ i ∈ s, f i) = ∑ i : ι, (if i ∈ s then f i else 0) := by
      rw [← Finset.sum_filter]
      simp
    rw [det]
    unfold cut
    rw [Finset.sum_filter]
    refine Finset.sum_le_sum ?_
    intro i _
    dsimp [f]
    split <;> split <;> linarith
  dsimp [f] at ht
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul] at ht
  unfold total
  linarith

/-- At fixed t, maximizing the linear expression needs only a prefix.
    Evaluate it at the optimal scale of any competitor and complete the square. -/
theorem sweep (b d : ℝ) (g c : ι → ℝ) (s : Finset ι)
    (hb : 0 ≤ b) (hd : 0 < d) (hg : ∀ i, 0 ≤ g i) (hc : ∀ i, 0 < c i) :
    ∃ t : ℝ, 0 ≤ t ∧ value b d g c s ≤ value b d g c (cut g c t) := by
  let a := total b g s
  let m := total d c s
  have ha : 0 ≤ a := add_nonneg hb (Finset.sum_nonneg fun i _ => hg i)
  have hm : 0 < m := positive_total d c s hd hc
  let t := a / m
  have ht : 0 ≤ t := div_nonneg ha hm.le
  refine ⟨t, ht, ?_⟩
  let z := cut g c t
  let v := total b g z
  let w := total d c z
  have hw : 0 < w := positive_total d c z hd hc
  have hlin : (2*a-m*t)*t ≤ (2*v-w*t)*t :=
    mul_le_mul_of_nonneg_right (cut_best b d t g c s) ht
  change a^2 / m ≤ v^2 / w
  calc
    a^2 / m = (2*a-m*t)*t := by
      dsimp [t]
      field_simp
      ring
    _ ≤ (2*v-w*t)*t := hlin
    _ ≤ v^2 / w := by
      rw [le_div_iff₀ hw]
      nlinarith [sq_nonneg (v-w*t)]

/-- For three bits the allowed magnitudes are 1, 3, 5, 7. Each
    increment gains 2 times the absolute coordinate and costs 8j. -/
theorem step (x j : ℝ) :
    (2*j+1)*|x| - (2*j-1)*|x| = 2*|x| ∧
    (2*j+1)^2 - (2*j-1)^2 = 8*j := by
  constructor <;> ring

theorem direction_sign (x q : ℝ) : x*q ≤ |x| * |q| := by
  rw [← abs_mul]
  exact le_abs.mpr (Or.inl le_rfl)

/-- A cut always gives legal magnitudes, including zeros of x.
    An expensive increment can never appear before a cheaper one. -/
theorem legal (x t j k : ℝ) (ht : 0 ≤ t) (h : j ≤ k)
    (hk : 8*k*t < 2*(2*|x|)) : 8*j*t < 2*(2*|x|) :=
  lt_of_le_of_lt (mul_le_mul_of_nonneg_right (by linarith) ht) hk

/-- A classifier can disagree even with a perfect compressor for each
    prototype. When the margin covers both errors a tie cannot occur. -/
theorem strict_rank (a b aq bq e f : ℝ) (ha : |a-aq| ≤ e) (hb : |b-bq| ≤ f)
    (h : e+f < a-b) : bq < aq := by
  linarith [(abs_le.mp ha).2, (abs_le.mp hb).1]

end
end EquiSymbol.OpenSign
