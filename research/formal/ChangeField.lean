import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Learn the expected location of a visual exchange without seeing the
paired reading at inference. A window is represented by its row indicators.
The predicted score can be the actual quantised score. -/
namespace EquiSymbol.ChangeField
noncomputable section
variable {ι κ : Type*}

def seen (s : Finset ι) (a p : ι → ℝ) := ∑ i ∈ s, a i * p i
def dist (s : Finset ι) (a b : ι → ℝ) := ∑ i ∈ s, (a i - b i)^2
def change (t : Finset κ) (p : κ → ℝ) (Y : κ → ι → ℝ) (i : ι) :=
  ∑ k ∈ t, p k * Y k i

/-- Linearity of expected coverage. No independence between rows. -/
theorem partner_free (s : Finset ι) (t : Finset κ) (w : ι → ℝ) (p : κ → ℝ)
    (Y : κ → ι → ℝ) :
    seen s w (change t p Y) = ∑ k ∈ t, p k * seen s w (Y k) := by
  simp only [seen, change, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

/-- Training against one random exchange measures forecast error plus
irreducible partner variation for the square-loss diagnostic. -/
theorem residual (t : Finset κ) (p y : κ → ℝ) (z m : ℝ)
    (total : ∑ k ∈ t, p k = 1) (target : ∑ k ∈ t, p k * y k = m) :
    ∑ k ∈ t, p k * (z-y k)^2 =
    (∑ k ∈ t, p k * (m-y k)^2) + (z-m)^2 := by
  have h : (∑ k ∈ t, p k * (z-y k)^2) =
      ∑ k ∈ t, (p k * (m-y k)^2 + p k * (z^2-m^2) - p k*y k*(2*(z-m))) :=
    Finset.sum_congr rfl (fun _ _ => by ring)
  rw [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
      ← Finset.sum_mul, total, target]
  ring

/-- The relevant forecast error is the projection on the row difference. -/
theorem identity (s : Finset ι) (a b y z : ι → ℝ) :
    (seen s a y - seen s b y) + (seen s b z - seen s a z) =
    ∑ i ∈ s, (a i-b i)*(y i-z i) := by
  unfold seen
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

theorem comparison (s : Finset ι) (a b y z : ι → ℝ) :
    ((seen s a y - seen s b y) + (seen s b z - seen s a z))^2 ≤
    dist s a b * dist s y z := by
  rw [identity]
  exact Finset.sum_mul_sq_le_sq_mul_sq s (fun i => a i-b i) (fun i => y i-z i)

/-- Sharp loss bound against any better window when b maximises predicted
coverage. Overlap cancels before introducing a norm. -/
theorem regret (s : Finset ι) (a b y z : ι → ℝ)
    (best : seen s a z ≤ seen s b z) (better : seen s b y ≤ seen s a y) :
    (seen s a y - seen s b y)^2 ≤ dist s a b * dist s y z := by
  have hb := sub_nonneg.mpr best
  have ha := sub_nonneg.mpr better
  apply le_trans _ (comparison s a b y z)
  nlinarith [mul_nonneg ha hb, sq_nonneg (seen s b z - seen s a z)]

/-- The runner-up can be ruled out with a strict squared-margin test,
including when the predictions have already been rounded. -/
theorem safe (s : Finset ι) (a b y z : ι → ℝ)
    (best : seen s a z ≤ seen s b z)
    (margin : dist s a b * dist s y z < (seen s b z - seen s a z)^2) :
    seen s a y < seen s b y := by
  by_contra! h
  have ha := sub_nonneg.mpr h
  have hb := sub_nonneg.mpr best
  have c := lt_of_le_of_lt (comparison s a b y z) margin
  nlinarith [mul_nonneg ha hb, sq_nonneg (seen s a y - seen s b y)]

theorem overlap (s : Finset ι) (a b : ι → ℝ) (n : ℝ)
    (binary : ∀ i ∈ s, a i ^ 2 = a i ∧ b i ^ 2 = b i)
    (left : s.sum a = n) (right : s.sum b = n) :
    dist s a b = 2*(n-seen s a b) := by
  have h : dist s a b = ∑ i ∈ s, (a i + b i - 2 * (a i*b i)) := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    obtain ⟨u,v⟩ := binary i hi
    linarith
  unfold seen
  rw [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, left, right]
  ring

/-- Two distinct length-one windows. On a tie the earlier one may lose
exactly as much as the norm allows. -/
theorem sharp :
    let a : Bool → ℝ := fun i => if i then 1 else 0
    let b : Bool → ℝ := fun i => if i then 0 else 1
    let z : Bool → ℝ := fun _ => 1/2
    let s : Finset Bool := {true,false}
    seen s a z = seen s b z ∧
      (seen s a a - seen s b a)^2 = dist s a b * dist s a z ∧
      seen s b a < seen s a a := by
  norm_num [seen, dist]

end
end EquiSymbol.ChangeField
