import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.BigOperators

/-!
Visible strip composition. A rectangle includes its size and all displayed
pixels. The real arithmetic here is independent of the optical sensor.
-/

namespace EquiSymbol.Composition
open Finset
open scoped Classical
noncomputable section

def after (n i : ℕ) := (range n).filter (fun j => i < j)
def tailMass (n : ℕ) (b : ℕ → ℝ) (i : ℕ) := ∑ j ∈ after n i, b j

def normalizer (n : ℕ) (a b : ℕ → ℝ) :=
  ∑ i ∈ range n, a i * tailMass n b i

/-- A single backward scan suffices for the strict suffix masses. -/
theorem scan (n i : ℕ) (b : ℕ → ℝ) (hi : i + 1 < n) :
    tailMass n b i = tailMass n b (i + 1) + b (i + 1) := by
  have h : i+1 ∈ after n i :=
    mem_filter.mpr ⟨mem_range.mpr hi, Nat.lt_succ_self i⟩
  have e : (after n i).erase (i+1) = after n (i+1) := by
    ext k
    simp only [after, mem_erase, mem_filter, mem_range]
    omega
  unfold tailMass
  rw [← sum_erase_add _ _ h, e]

theorem positive (n : ℕ) (a b : ℕ → ℝ) (hn : 2 ≤ n)
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) : 0 < normalizer n a b := by
  apply sum_pos'
  · exact fun i _ => mul_nonneg (ha i).le (sum_nonneg (fun j _ => (hb j).le))
  · refine ⟨0, mem_range.mpr (by omega), mul_pos (ha 0) ?_⟩
    exact sum_pos (fun j _ => hb j) ⟨1, mem_filter.mpr ⟨mem_range.mpr hn, by decide⟩⟩

theorem normalized (n : ℕ) (a b : ℕ → ℝ) (hn : 2 ≤ n)
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) :
    (∑ i ∈ range n, ∑ j ∈ after n i, a i * b j / normalizer n a b) = 1 := by
  simp_rw [← sum_div, ← mul_sum]
  exact div_self (positive n a b hn ha hb).ne'

/-- Given the maximum of each strict prefix, only one product per end
    is needed to obtain a global maximizing address. -/
theorem prefix_best (n : ℕ) (a b : ℕ → ℝ) (p : ℕ → ℕ)
    (pref : ∀ i j, i < j → j < n → a i ≤ a (p j))
    (valid : ∀ j, 0 < j → j < n → p j < j)
    (hb : ∀ j, 0 ≤ b j)
    (k : ℕ) (hk : 0 < k) (kn : k < n)
    (best : ∀ j, 0 < j → j < n → a (p j) * b j ≤ a (p k) * b k) :
    p k < k ∧ ∀ i j, i < j → j < n → a i * b j ≤ a (p k) * b k :=
  ⟨valid k hk kn, fun i j h r =>
    (mul_le_mul_of_nonneg_right (pref i j h r) (hb j)).trans
      (best j (Nat.zero_le i |>.trans_lt h) r)⟩

variable {G A : Type}

def twins (ink : ℕ → G) (i j w : ℕ) :=
  ∀ k, k < w → ink (i+k) = ink (j+k)

/-- Extension from exactly the previous repeated classes. Overlap is legal. -/
theorem extend (ink : ℕ → G) (i j w : ℕ) :
    twins ink i j (w+1) ↔ twins ink i j w ∧ ink (i+w) = ink (j+w) := by
  constructor
  · exact fun h => ⟨fun k hk => h k (by omega), h w (Nat.lt_succ_self _)⟩
  · intro h k hk
    rcases eq_or_ne k w with e | e
    · exact e.symm ▸ h.2
    · exact h.1 k (by omega)

def copies (s : Finset A) (ink : A → G) (x : A) :=
  s.filter fun y => ink y = ink x

def mass (s : Finset A) (ink : A → G) (weight : A → ℝ) (x : A) :=
  ∑ y ∈ copies s ink x, weight y

theorem one (s : Finset A) (ink : A → G) (weight : A → ℝ) (x : A)
    (hx : x ∈ s) (alone : ¬ 1 < (copies s ink x).card) :
    mass s ink weight x = weight x := by
  have self : x ∈ copies s ink x := mem_filter.mpr ⟨hx, rfl⟩
  have eq := eq_of_subset_of_card_le (singleton_subset_iff.mpr self)
    (by simpa only [card_singleton] using le_of_not_gt alone)
  unfold mass
  rw [← eq, sum_singleton]

/-- To retain the maximum value it suffices to keep one best individual
    address and every repeated class. This is per action, not beam search. -/
theorem retain (s : Finset A) (ink : A → G) (weight : A → ℝ)
    (pos : ∀ y ∈ s, 0 ≤ weight y)
    (m : A) (hm : m ∈ s) (best : ∀ y ∈ s, weight y ≤ weight m)
    (x : A) (hx : x ∈ s) :
    ∃ y ∈ s, (y = m ∨ 1 < (copies s ink y).card) ∧
      mass s ink weight x ≤ mass s ink weight y := by
  by_cases h : 1 < (copies s ink x).card
  · exact ⟨x,hx,Or.inr h,le_rfl⟩
  · refine ⟨m,hm,Or.inl rfl,?_⟩
    rw [one s ink weight x hx h]
    exact (best x hx).trans (single_le_sum
      (fun y hy => pos y (mem_filter.mp hy).1) (mem_filter.mpr ⟨hm,rfl⟩))

/-- A nonrepeated joint mode must itself be an individual mode. -/
theorem exact_set (s : Finset A) (ink : A → G) (weight : A → ℝ)
    (pos : ∀ y ∈ s, 0 ≤ weight y)
    (x : A) (hx : x ∈ s)
    (best : ∀ y ∈ s, mass s ink weight y ≤ mass s ink weight x) :
    1 < (copies s ink x).card ∨ ∀ y ∈ s, weight y ≤ weight x := by
  by_cases h : 1 < (copies s ink x).card
  · exact Or.inl h
  · right
    intro y hy
    have d : weight y ≤ mass s ink weight y := single_le_sum
      (fun a ha => pos a (mem_filter.mp ha).1) (mem_filter.mpr ⟨hy,rfl⟩)
    rw [← one s ink weight x hx h]
    exact d.trans (best y hy)

/-- The visible prefix, including action boundaries, fixes each transition.
    The actual probabilities may be evaluated after a latent route history.
    Summing every compatible path is then exactly a product of local sums. -/
theorem history {T H : Type} [Fintype T]
    (fibre : T → Finset A) (seen : T → H) (predict : H → A → ℝ)
    (actual : (T → A) → T → ℝ)
    (feedback : ∀ x ∈ Fintype.piFinset fibre, ∀ i, actual x i = predict (seen i) (x i)) :
    (∑ x ∈ Fintype.piFinset fibre, ∏ i, actual x i) =
    ∏ i, ∑ a ∈ fibre i, predict (seen i) a := by
  rw [prod_univ_sum]
  refine sum_congr rfl (fun x hx => prod_congr rfl ?_)
  exact fun i _ => feedback x hx i

end
end EquiSymbol.Composition
