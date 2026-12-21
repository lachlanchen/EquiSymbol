import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Which information about a page survives an arbitrary shared bias per site?
The two observations are logits read inside one page prefix. Both row offsets
and a common vector of visual preferences are unknown. The output selection
can use signed coefficients and an optional local surround. -/

noncomputable section
namespace EquiSymbol.ReadingField

variable {I H : Type}

/-- The change in log odds for two physical positions. -/
def change (a b : I → ℝ) (i j : I) : ℝ := (b i - a i) - (b j - a j)

def amount (z : I → ℝ) (k : ℝ) (i : I) := Real.exp (z i - k)

/-- For softmax let k,l be log partitions. A competitive binding law can
    include an unoccupied state or other ligands in either partition. -/
theorem occupancy (a b : I → ℝ) (k l : ℝ) (i j : I) :
    Real.exp (change a b i j) =
    amount b l i * amount a k j / (amount a k i * amount b l j) := by
  unfold amount change
  rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_sub]
  congr 1
  ring

/-- A contrast measures all information left by arbitrary common site effects
    and arbitrary additive offsets on the two observations. -/
theorem complete (a b a' b' : I → ℝ) (pivot : I) :
    (∀ i, change a b i pivot = change a' b' i pivot) ↔
      ∃ (site : I → ℝ) (u v : ℝ),
        (∀ i, a' i = a i + site i + u) ∧ (∀ i, b' i = b i + site i + v) := by
  constructor
  · intro h
    refine ⟨(fun i => a' i - a i), 0, (b' pivot - a' pivot) - (b pivot - a pivot), ?_, ?_⟩
    · intro i
      ring
    · intro i
      have p := h i
      unfold change at p
      dsimp only
      linarith
  · rintro ⟨s,u,v,ha,hb⟩ i
    unfold change
    rw [ha,ha,hb,hb]
    ring

/-- Without a reference row, full invariance to this effect is vacuous. -/
theorem single_row {Y : Type} (f : (I → ℝ) → Y)
    (h : ∀ x s : I → ℝ, f (fun i => x i + s i) = f x) (a b : I → ℝ) : f a = f b := by
  have g := h b (fun i => a i - b i)
  have q : (fun i => b i + (a i - b i)) = a := by
    funext i
    ring
  rwa [q] at g

variable [Fintype I] [Fintype H]

def response (K : I → I → ℝ) (direct surround : H → ℝ)
    (x : H → I → ℝ) (i : I) :=
  ∑ h, (direct h * x h i +
    surround h * (∑ j, K i j * (x h i - x h j)))

def signal (a b : H → I → ℝ) := fun h i => b h i - a h i

/-- An arbitrary common site effect disappears for each head. The remaining
    common intercept cannot affect any comparison of sites or normalised mass. -/
theorem common (K : I → I → ℝ) (w v u t : H → ℝ)
    (a b s : H → I → ℝ) (i : I) :
    response K w v (signal (fun h j => a h j + s h j + u h)
      (fun h j => b h j + s h j + t h)) i =
      response K w v (signal a b) i + ∑ h, w h * (t h-u h) := by
  unfold response signal
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro h _
  have he : ∀ j, b h j + s h j + t h - (a h j + s h j + u h) =
      b h j - a h j + (t h-u h) := by
    intro j
    ring
  simp_rw [he, add_sub_add_right_eq_sub]
  ring

omit [Fintype I] in
theorem constant_free (x : I → ℝ) (z k : ℝ) (i : I) :
    amount (fun j => x j + z) (k + z) i = amount x k i := by
  unfold amount
  rw [add_sub_add_right_eq_sub]

/-- A pointwise error budget for each head. The bound needs no assumption
    of independence between locations or between heads. -/
theorem near (K : I → I → ℝ) (w v eps : H → ℝ) (x y : H → I → ℝ)
    (nonneg : ∀ i j, 0 ≤ K i j) (rows : ∀ i, ∑ j, K i j = 1)
    (close : ∀ h i, |x h i - y h i| ≤ eps h) (i : I) :
    |response K w v x i - response K w v y i| ≤
       ∑ h, ((|w h| + 2 * |v h|) * eps h) := by
  unfold response
  rw [← Finset.sum_sub_distrib]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
  apply Finset.sum_le_sum
  intro h _
  have local_error :
      |(∑ j, K i j * (x h i - x h j)) - (∑ j, K i j * (y h i - y h j))| ≤
      eps h + eps h := by
    rw [← Finset.sum_sub_distrib]
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    calc
      _ ≤ ∑ j, K i j * (eps h + eps h) := by
        apply Finset.sum_le_sum
        intro j _
        rw [← mul_sub, abs_mul, abs_of_nonneg (nonneg i j)]
        apply mul_le_mul_of_nonneg_left _ (nonneg i j)
        rw [show x h i - x h j - (y h i - y h j) =
             x h i - y h i - (x h j - y h j) by ring]
        exact (abs_sub _ _).trans (add_le_add (close h i) (close h j))
      _ = _ := by rw [← Finset.sum_mul, rows, one_mul]
  rw [add_sub_add_comm, ← mul_sub, ← mul_sub]
  refine le_trans (abs_add _ _) ?_
  rw [abs_mul,abs_mul]
  calc
    _ ≤ |w h| * eps h + |v h| * (eps h + eps h) :=
       add_le_add (mul_le_mul_of_nonneg_left (close h i) (abs_nonneg _))
                  (mul_le_mul_of_nonneg_left local_error (abs_nonneg _))
    _ = _ := by ring

/-- A label-free sufficient certificate for one exact winning location.
    The support, region order and source images have to stay fixed. -/
theorem stable (K : I → I → ℝ) (w v eps : H → ℝ) (x y : H → I → ℝ)
    (nonneg : ∀ i j, 0 ≤ K i j) (rows : ∀ i, ∑ j, K i j = 1)
    (close : ∀ h i, |x h i - y h i| ≤ eps h) (i : I)
    (gap : ∀ j, j ≠ i → 2 * (∑ h, ((|w h| + 2 * |v h|) * eps h))
      < response K w v x i - response K w v x j) :
    ∀ j, j ≠ i → response K w v y j < response K w v y i := by
  intro j hj
  have hi := (abs_le.mp (near K w v eps x y nonneg rows close i)).2
  have hz := (abs_le.mp (near K w v eps x y nonneg rows close j)).1
  linarith [gap j hj]

variable {C : Type}
def region (R : C → Finset I) (u : I → ℝ) (c : C) :=
   ∑ i ∈ R c, Real.exp (u i)

omit [Fintype I] in
theorem region_shift (R : C → Finset I) (x y : I → ℝ)
    (d : ℝ) (h : ∀ i, x i - y i ≤ d) (c : C) :
    region R x c ≤ Real.exp d * region R y c := by
  unfold region
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [← Real.exp_add,Real.exp_le_exp]
  exact sub_le_iff_le_add.mp (h i)

/- A multiplicative gap suffices for an arbitrary bank of regions, including
    overlapping, unequal rectangles. The normalising partition is irrelevant. -/
omit [Fintype I] in
theorem stable_region (R : C → Finset I) (x y : I → ℝ)
    (d : ℝ) (h : ∀ i, |x i - y i| ≤ d)
    (c : C) (gap : ∀ z, z ≠ c → Real.exp (d+d) * region R x z < region R x c) :
    ∀ z, z ≠ c → region R y z < region R y c := by
  intro z hz
  have p : ∀ i, y i - x i ≤ d := by
    intro i
    linarith [(abs_le.mp (h i)).1]
  have top := region_shift R x y d (fun i => (abs_le.mp (h i)).2) c
  have other := mul_le_mul_of_nonneg_left (region_shift R y x d p z) (Real.exp_pos d).le
  have g := gap z hz
  rw [Real.exp_add,mul_assoc] at g
  exact lt_of_mul_lt_mul_left (lt_of_le_of_lt other (lt_of_lt_of_le g top)) (Real.exp_pos d).le

/-- Actual region rule after a local surround and learned head mixing. -/
theorem window_certified (K : I → I → ℝ) (w v eps : H → ℝ)
    (x y : H → I → ℝ) (R : C → Finset I)
    (nonneg : ∀ i j, 0 ≤ K i j) (rows : ∀ i, ∑ j, K i j = 1)
    (close : ∀ h i, |x h i - y h i| ≤ eps h) (c : C)
    (gap : ∀ z, z ≠ c →
      Real.exp (2 * ∑ h, ((|w h| + 2 * |v h|) * eps h)) *
      region R (response K w v x) z < region R (response K w v x) c) :
    ∀ z, z ≠ c → region R (response K w v y) z < region R (response K w v y) c := by
  refine stable_region R _ _ _ (near K w v eps x y nonneg rows close) c ?_
  intro z hz
  have g := gap z hz
  rw [two_mul] at g
  exact g

end EquiSymbol.ReadingField
