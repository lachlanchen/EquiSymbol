import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# How many pages can change a reading?

Fix the observation boundaries and the optical and neural states within each field.
Use the unnormalized weight (field size times exponentiated local log score).
A page carries a vector of votes. A quotation has a different coordinate at each
location, while votes for the same inventory address add on different pages.
Grouping all fields of a physical page first makes deletion respect those addresses.

The first two results concern the scan, independently of this representation.
The next results concern the winning coordinate. They apply to exact masses.
-/
namespace WithoutPage

section
variable {M : Type*} [AddMonoid M]

/-- Reverse reduction. First component is the full sum and the list contains
the exclusive suffix of each entry in forward order. -/
def reverseScan : List M → M × List M
  | [] => (0, [])
  | x :: xs =>
    let r := reverseScan xs
    (x + r.1, r.1 :: r.2)

theorem reverse_total (xs : List M) : (reverseScan xs).1 = xs.sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [reverseScan, ih]

/-- Forward reduction. Consume the suffix list in parallel. -/
def combine (p : M) : List M → List M → List M
  | x :: xs, y :: ys => (p+y) :: combine (p+x) xs ys
  | _, _ => []

theorem delete_at (p : M) (before : List M) (x : M) (after : List M) :
    let xs := before ++ x :: after
    (combine p xs (reverseScan xs).2)[before.length]? =
      some (p + before.sum + after.sum) := by
  induction before generalizing p with
  | nil => simp [reverseScan, combine, reverse_total]
  | cons y ys ih =>
    simpa [reverseScan, combine, add_assoc] using ih (p+y)

theorem all_outputs (p : M) (xs : List M) :
    (combine p xs (reverseScan xs).2).length = xs.length := by
  induction xs generalizing p with
  | nil => rfl
  | cons x xs ih => simp [reverseScan, combine, ih]

end

variable {P A : Type*}

/-- A comparison including deterministic ties, with earlier addresses preferred. -/
def ahead (rank : A → ℕ) (m : A → ℝ) (a b : A) : Prop :=
  m b < m a ∨ (m b = m a ∧ rank a < rank b)

theorem scale (rank : A → ℕ) (m : A → ℝ) (a b : A) (z : ℝ) (h : 0 < z) :
    ahead rank (fun x => m x / z) a b ↔ ahead rank m a b := by
  simp [ahead, div_lt_div_right h,
    div_left_inj' (ne_of_gt h)]

/-- Removing a different page cannot change the winning quotation, even
if its nearest rival was a pooled inventory reply or a tied span. -/
theorem survivor (rank : A → ℕ) (m removed : A → ℝ) (a b : A)
    (wins : ahead rank m a b) (untouched : removed a = 0)
    (nonnegative : 0 ≤ removed b) :
    ahead rank (fun x => m x - removed x) a b := by
  unfold ahead at *
  simp only [untouched, sub_zero]
  rcases wins with h | ⟨h, r⟩
  · left
    linarith
  · rcases nonnegative.eq_or_lt with z | pos
    · right
      exact ⟨by linarith, r⟩
    · left
      linarith

theorem surviving_probability (m z lost : ℝ)
    (hm : 0 ≤ m) (nonnegative : 0 ≤ lost) (someLeft : lost < z) :
    m / z ≤ m / (z - lost) := by
  exact div_le_div_of_nonneg_left hm (by linarith) (by linarith)

/-- The two competitors have their own votes on the removed page. -/
theorem reversal_iff (m removed : A → ℝ) (a b : A) :
    m a - removed a ≤ m b - removed b ↔
    m a - m b ≤ removed a - removed b := by
  constructor <;> intro h <;> linarith

/-- An inventory decision with gap g can be overturned by relatively few
individual pages. Charges for distinct pages draw from the same budget. -/
theorem influential_pages (m : A → ℝ) (votes : P → A → ℝ)
    (pages change : Finset P) (a : A) (g : ℝ)
    (nn : ∀ p b, 0 ≤ votes p b)
    (account : ∑ p ∈ pages, votes p a = m a)
    (sub : change ⊆ pages)
    (margin : ∀ b, b ≠ a → g ≤ m a - m b)
    (flip : ∀ p ∈ change, ∃ b, b ≠ a ∧ m a - votes p a ≤ m b - votes p b) :
    (change.card : ℝ) * g ≤ m a := by
  calc
    _ = ∑ _p ∈ change, g := by simp
    _ ≤ ∑ p ∈ change, votes p a := by
      apply Finset.sum_le_sum
      intro p hp
      obtain ⟨b, hne, h⟩ := flip p hp
      have diff := (reversal_iff m (votes p) a b).mp h
      linarith only [diff, margin b hne, nn p b]
    _ ≤ ∑ p ∈ pages, votes p a :=
      Finset.sum_le_sum_of_subset_of_nonneg sub (fun i _ _ => nn i a)
    _ = m a := account

end WithoutPage
