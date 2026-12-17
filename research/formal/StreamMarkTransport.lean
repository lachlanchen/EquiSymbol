import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Changing the glyph grid without guessing a representative position.
The first results concern inclusive diagonal bands. The probability
and score results apply to arbitrary finite spaces, including the legal
intervals on the two grids. The new support need not be full.
-/

noncomputable section
namespace EquiSymbol.MarkTransport
open Finset

def legal (n w i j : ℕ) := i ≤ j ∧ j < n ∧ j - i < w

/-- Monotone and unable to skip over a new address at any step. -/
theorem growth (f : ℕ → ℕ) (h : ∀ k, f (k+1) ≤ f k + 1)
    (i j : ℕ) (ij : i ≤ j) : f j ≤ f i + (j-i) := by
  induction j, ij using Nat.le_induction with
  | base => simp
  | succ j hj ih =>
    have := h j
    omega

theorem band_image (f : ℕ → ℕ) (mono : Monotone f)
    (step : ∀ k, f (k+1) ≤ f k + 1) (n m w a b : ℕ)
    (size : f (n-1) < m) (valid : legal n w a b) :
    legal m w (f a) (f b) := by
  obtain ⟨ab, bn, short⟩ := valid
  have h := growth f step a b ab
  have v := mono (show b ≤ n-1 by omega)
  exact ⟨mono ab, lt_of_le_of_lt v size, by omega⟩

/-- The exact arithmetic of the runtime scatter address. -/
theorem scatter_index (w a b : ℕ) (hw : 0 < w) (h : a ≤ b) :
    a * (w-1) + b = a * w + (b-a) := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hw)
  simp only [Nat.succ_sub_one, Nat.mul_succ]
  omega

def supported (f : ℕ → ℕ) (n w u v : ℕ) :=
  ∃ i j, legal n w i j ∧ f i = u ∧ f j = v

def reach (f : ℕ → ℕ) (n w r : ℕ) := f (min (r + w - 1) (n - 1))

/-- Exact limit at one new start. r is the final old occurrence of u.
    The sufficiency proof needs coverage only at the desired endpoint. -/
theorem reachable_iff (f : ℕ → ℕ) (mono : Monotone f)
    (n w u v r : ℕ) (hw : 0 < w) (hr : r < n) (hu : f r = u)
    (last : ∀ k, k < n → f k = u → k ≤ r)
    (exists_v : ∃ j, j < n ∧ f j = v) :
    supported f n w u v ↔ u ≤ v ∧ v ≤ reach f n w r := by
  constructor
  · rintro ⟨i,j,⟨ij,jn,short⟩,hi,hj⟩
    have ir := last i (ij.trans_lt jn) hi
    exact ⟨hi ▸ hj ▸ mono ij, hj ▸ mono (show j ≤ min (r+w-1) (n-1) by omega)⟩
  · rintro ⟨uv, upper⟩
    let t := min (r+w-1) (n-1)
    have valid : legal n w r t := by unfold legal; dsimp [t]; omega
    rcases uv.eq_or_lt with eq|lt
    · exact ⟨r,r,by unfold legal; omega,hu,hu.trans eq⟩
    rcases upper.eq_or_lt with eq|lt'
    · exact ⟨r,t,valid,hu,eq.symm⟩
    obtain ⟨j,jn,hj⟩ := exists_v
    have rj : r < j := by
      by_contra! contrary
      have := mono contrary
      omega
    have jt : j < t := by
      by_contra! contrary
      have := mono contrary
      change v < f t at lt'
      omega
    exact ⟨r,j,⟨rj.le,jn,by have := valid.2.2; omega⟩,hu,hj⟩

/-- A later representative can only enlarge the accessible range of ends. -/
theorem representative_bound (f : ℕ → ℕ) (mono : Monotone f)
    (n w first last : ℕ) (h : first ≤ last) :
    reach f n w first ≤ reach f n w last := mono (by omega)

variable {A B C : Type} [Fintype A] [Fintype B] [Fintype C]
  [DecidableEq B] [DecidableEq C]

def move (F : A → B) (p : A → ℝ) (b : B) : ℝ :=
  ∑ a, if F a = b then p a else 0

omit [Fintype B] in
theorem move_nonneg (F : A → B) (p : A → ℝ) (hp : ∀ a, 0 ≤ p a) (b : B) :
    0 ≤ move F p b := by
  apply sum_nonneg
  intro a _
  split
  · exact hp a
  · exact le_rfl

theorem image_mean (F : A → B) (p : A → ℝ) (z : B → ℝ) :
    ∑ b, move F p b * z b = ∑ a, p a * z (F a) := by
  simp only [move, sum_mul]
  rw [sum_comm]
  simp

theorem preserves_probability (F : A → B) (p : A → ℝ) (h : ∑ a, p a = 1) :
    ∑ b, move F p b = 1 := by
  simpa [h] using image_mean F p (fun _ => 1)

omit [Fintype C] in
theorem compose (F : A → B) (G : B → C) (p : A → ℝ) :
    move G (move F p) = move (G ∘ F) p := by
  funext z
  simpa [move, Function.comp_def] using image_mean F p (fun y => if G y = z then 1 else 0)

omit [Fintype B] in
theorem positive_iff (F : A → B) (p : A → ℝ) (hp : ∀ a, 0 < p a) (b : B) :
    0 < move F p b ↔ ∃ a, F a = b := by
  constructor
  · intro h
    by_contra! no
    simp [move,no] at h
  · rintro ⟨a, rfl⟩
    have bound : p a ≤ move F p (F a) := by
      unfold move
      apply le_trans (b := if F a = F a then p a else 0) (by simp)
      exact single_le_sum (f := fun x => if F x = F a then p x else 0)
        (fun x _ => by dsimp; split; exact (hp x).le; exact le_rfl) (mem_univ a)
    exact (hp a).trans_le bound


lemma term_strict (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (support : 0 < p → 0 < q) (h : q ≠ p) :
    p * (Real.log q - Real.log p) < q-p := by
  rcases hp.eq_or_lt with rfl|pos
  · simpa using lt_of_le_of_ne hq (Ne.symm h)
  have a := support pos
  rw [← Real.log_div a.ne' pos.ne']
  have bound := Real.log_lt_sub_one_of_pos (div_pos a pos)
    (fun he => h ((div_eq_one_iff_eq pos.ne').mp he))
  have result := mul_lt_mul_of_pos_left bound pos
  rwa [mul_sub, mul_div_cancel₀ _ pos.ne', mul_one] at result

omit [DecidableEq B] in
/-- The student may put positive mass at new intervals with empty inverse
    images. Such mass is counted in the normalization but has zero teacher
    weight. Strict preference covers that boundary of the simplex. -/
theorem strict_projection (p q : B → ℝ)
    (hp : ∀ b, 0 ≤ p b) (hq : ∀ b, 0 ≤ q b)
    (np : ∑ b, p b = 1) (nq : ∑ b, q b = 1)
    (sp : ∀ b, 0 < p b → 0 < q b) (h : q ≠ p) :
    ∑ b, p b * Real.log (q b) < ∑ b, p b * Real.log (p b) := by
  have different : ∃ b, q b ≠ p b := by
    by_contra! equal
    exact h (funext equal)
  obtain ⟨i, hi⟩ := different
  have gap : ∑ b, p b * (Real.log (q b) - Real.log (p b)) < ∑ b, (q b - p b) := by
    apply sum_lt_sum
    · intro b _
      by_cases eq : q b = p b
      · simp [eq]
      exact (term_strict _ _ (hp b) (hq b) (sp b) eq).le
    exact ⟨i, mem_univ i, term_strict _ _ (hp i) (hq i) (sp i) hi⟩
  simp only [mul_sub, sum_sub_distrib, np, nq, sub_self] at gap
  exact sub_neg.mp gap

/-- The expected conditional log score on the old page has a unique optimum
    on the changed grid, including genuinely many-to-one changes. -/
theorem best_law (F : A → B) (p : A → ℝ) (q : B → ℝ)
    (hp : ∀ a, 0 ≤ p a) (hq : ∀ b, 0 ≤ q b)
    (np : ∑ a, p a = 1) (nq : ∑ b, q b = 1)
    (sp : ∀ b, 0 < move F p b → 0 < q b) (h : q ≠ move F p) :
    ∑ a, p a * Real.log (q (F a)) < ∑ a, p a * Real.log (move F p (F a)) := by
  rw [← image_mean F p (fun b => Real.log (q b)),
      ← image_mean F p (fun b => Real.log (move F p b))]
  exact strict_projection _ _ (move_nonneg F p hp) hq (preserves_probability F p np) nq sp h

/-- A check for the returned glyph in the presence of a mass perturbation.
    Total absolute error bounds the combined error on any two candidates. -/
theorem stable_max (F : A → B) (p : A → ℝ) (q : B → ℝ) (winner : B)
    (margin : ∀ b, winner ≠ b →
       (∑ x, |q x - move F p x|) < move F p winner - move F p b) :
    ∀ b, winner ≠ b → q b < q winner := by
  intro b ne
  let f : B → ℝ := fun x => |q x - move F p x|
  have compare : ∑ x ∈ ({winner,b} : Finset B), f x ≤ ∑ x, f x := by
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => abs_nonneg _)
  rw [sum_pair ne] at compare
  dsimp [f] at compare
  have gap := lt_of_le_of_lt compare (margin b ne)
  linarith [neg_le_abs (q winner - move F p winner), le_abs_self (q b - move F p b)]

end EquiSymbol.MarkTransport
