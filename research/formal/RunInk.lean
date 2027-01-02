import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
A terminal run and all its siblings share one distribution. At each node a
branch is a set of leaves, including the separate run-end alternative.
-/
namespace EquiSymbol.RunInk
noncomputable section

open Finset
variable {ι : Type} [DecidableEq ι]

def mass (p : ι → ℝ) (s : Finset ι) : ℝ := ∑ i ∈ s, p i

omit [DecidableEq ι] in
theorem mono (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    {a b : Finset ι} (h : a ⊆ b) : mass p a ≤ mass p b :=
  sum_le_sum_of_subset_of_nonneg h (fun i _ _ => hp i)

/-- A split accounts for a complete run ending here, even when some
longer runs have the same spelling up to this point. -/
theorem partition (p : ι → ℝ) {a b : Finset ι} (h : b ⊆ a) :
    mass p (a \ b) + mass p b = mass p a :=
  sum_sdiff h

/-- The next visible mark obtains its whole fibre of actions. -/
theorem next_risk (p : ι → ℝ) {s a b : Finset ι} (ha : a ⊆ s) (hb : b ⊆ s) :
    mass p (s \ a) ≤ mass p (s \ b) ↔ mass p b ≤ mass p a := by
  have x := partition p ha
  have y := partition p hb
  constructor <;> intro h <;> linarith only [x,y,h]

/-- A strict majority for one run makes every branch on its path
strictly better than every disjoint branch in the original choice set. -/
theorem dominant (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    {s a b : Finset ι} {i : ι} (hi : i ∈ a)
    (ha : a ⊆ s) (hb : b ⊆ s) (hd : Disjoint a b)
    (win : mass p s < 2 * p i) : mass p b < mass p a := by
  have member : p i ≤ mass p a := by
    simpa [mass] using mono p hp (singleton_subset_iff.mpr hi)
  have both : mass p a + mass p b ≤ mass p s := by
    have h := mono p hp (union_subset ha hb)
    unfold mass at *
    rw [sum_union hd] at h
    exact h
  linarith only [win, member, both]

/-- Reading just a subset gives simultaneous bounds for all branches at
all depths. Keep the residual relative to the same source distribution. -/
theorem range_of_read (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    {s b : Finset ι} (hb : b ⊆ s) (k : Finset ι) :
    mass p (b ∩ k) ≤ mass p b ∧
    mass p b ≤ mass p (b ∩ k) + mass p (s \ k) := by
  constructor
  · exact mono p hp inter_subset_left
  · have sub : b \ (b ∩ k) ⊆ s \ k := by
      intro i hi
      obtain ⟨h1,h2⟩ := mem_sdiff.mp hi
      exact mem_sdiff.mpr ⟨hb h1, fun hin => h2 (mem_inter.mpr ⟨h1,hin⟩)⟩
    have eq := partition p (show b ∩ k ⊆ b from inter_subset_left)
    have bound := mono p hp sub
    linarith only [eq,bound]

/-- If every competing branch trails by more than the unread mass, no
assignment of that mass can alter the winner. This includes unseen branches. -/
theorem certified (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    {s a b k : Finset ι} (ha : a ⊆ s) (hb : b ⊆ s)
    (margin : mass p (b ∩ k) + mass p (s \ k) < mass p (a ∩ k)) :
    mass p b < mass p a :=
  lt_of_le_of_lt (range_of_read p hp hb k).2
    (lt_of_lt_of_le margin (range_of_read p hp ha k).1)

/-- When exact totals are expensive, one upper bound for each unread
leaf gives a second conservative certificate. -/
theorem unread (p : ι → ℝ) {s k : Finset ι} {u : ℝ}
    (h : ∀ i ∈ s \ k, p i ≤ u) :
    mass p (s \ k) ≤ ((s \ k).card : ℝ) * u := by
  calc
    _ ≤ ∑ _ ∈ s \ k, u := sum_le_sum h
    _ = _ := by simp

/-- Telescoping the probability ratios of the chosen child sets gives
the original leaf probability, under a common fixed run law. -/
theorem telescope (w : ℕ → ℝ) (positive : ∀ n, 0 < w n) (n : ℕ) :
    w 0 * ∏ j ∈ range n, (w (j+1) / w j) = w n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [prod_range_succ, ← mul_assoc, ih, mul_comm (w n), div_mul_cancel₀ _ (positive n).ne']

/-- Winning the first visible mark can lose the best complete run.
The two actions under the first glyph have masses 6 and 5. -/
theorem separation : (8:ℝ) > 6 ∧ (6:ℝ) > 5 ∧ (6:ℝ) + 5 > 8 := by
  constructor
  · linarith
  constructor <;> linarith

end
end EquiSymbol.RunInk
