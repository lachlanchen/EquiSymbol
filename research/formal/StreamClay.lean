import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Data.Fintype.BigOperators

/-!
A wedge impression at a fixed position has a local likelihood e. The
lists on either side point outwards from that position. An edge consumes
the eye of its far endpoint, never the eye at the root. An edge on the
left uses the transposed pair weight. All statements concern exact
finite sums. They do not assume that an eye or the geometry is correct.
-/

noncomputable section
namespace EquiSymbol.Clay
open scoped BigOperators

abbrev Edge (A : Type) := A → A → ℝ
variable {A : Type}

def Word : List (Edge A) → Type
  | [] => Unit
  | _ :: fs => A × Word fs

def population [Fintype A] : (fs : List (Edge A)) → Fintype (Word fs)
  | [] => inferInstanceAs (Fintype Unit)
  | _ :: fs =>
    letI := population fs
    inferInstanceAs (Fintype (A × Word fs))

def weight : (fs : List (Edge A)) → A → Word fs → ℝ
  | [], _, _ => 1
  | f :: fs, a, w =>
    let uv : A × Word fs := w
    f a uv.1 * weight fs uv.1 uv.2

variable [Fintype A]

def message : List (Edge A) → A → ℝ
  | [], _ => 1
  | f :: fs, a => ∑ b, f a b * message fs b

def total (fs : List (Edge A)) (a : A) :=
  letI := population fs
  ∑ w, weight fs a w

/-- The message sent from an arbitrary side equals the sum over every
    weighted trajectory on that side. This does not enumerate in service. -/
theorem side (fs : List (Edge A)) (a : A) : total fs a = message fs a := by
  induction fs generalizing a with
  | nil =>
    change (∑ _ : Unit, (1:ℝ)) = 1
    simp
  | cons f fs ih =>
    letI := population fs
    change (∑ w : A × Word fs, f a w.1 * weight fs w.1 w.2) =
      ∑ b, f a b * message fs b
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro b _
    rw [← ih b, total]
    rw [Finset.mul_sum]

def entire (l r : List (Edge A)) (e : A → ℝ) (a : A) :=
  letI := population l
  letI := population r
  ∑ x, ∑ y, weight l a x * e a * weight r a y

/-- Conditioning on the centre separates two path sums. -/
theorem at_site (l r : List (Edge A)) (e : A → ℝ) (a : A) :
    entire l r e a = e a * (message l a * message r a) := by
  rw [← side l, ← side r]
  unfold entire total
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem propagate_scale (f : Edge A) (v : A → ℝ) (c : ℝ) (a : A) :
    (∑ b, f a b * (c * v b)) = c * (∑ b, f a b * v b) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- Any two side normalizers cancel in the posterior, under the usual
    positivity of both normalizers and the whole partition function. -/
theorem normalize (l r : List (Edge A)) (e : A → ℝ) (a : A)
    (c d : ℝ) (hc : 0 < c) (hd : 0 < d) (hz : 0 < ∑ i, entire l r e i) :
    e a * ((c * message l a) * (d * message r a)) /
      (∑ i, e i * ((c * message l i) * (d * message r i))) =
    entire l r e a / (∑ i, entire l r e i) := by
  have hs (i : A) : e i * ((c * message l i) * (d * message r i)) =
      (c * d) * entire l r e i := by rw [at_site]; ring
  simp only [hs, ← Finset.mul_sum]
  field_simp
  ring

theorem reset (m : A → ℝ) (l : List (Edge A)) (a b : A) :
    message ((fun _ i => m i) :: l) a = message ((fun _ i => m i) :: l) b := by
  simp only [message]

theorem independent (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    p * q / (p * q) = 1 := div_self (mul_pos hp hq).ne'

theorem transpose (p q x : ℝ) :
    x / (p*q) = x / (q*p) := by rw [mul_comm p q]

omit [Fintype A] in
/-- Expected number correct is maximized by pointwise modes even when
    the physical sites are statistically dependent. -/
theorem best_per_sign {I Ω : Type} [Fintype I] [Fintype Ω] [DecidableEq A]
    (p : Ω → ℝ) (meaning : Ω → I → A) (answer guess : I → A)
    (best : ∀ (i : I) (a : A),
      (∑ w, if meaning w i = a then p w else 0) ≤
      (∑ w, if meaning w i = answer i then p w else 0)) :
    (∑ w, ∑ i, if meaning w i = guess i then p w else 0) ≤
    (∑ w, ∑ i, if meaning w i = answer i then p w else 0) := by
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.univ (α := Ω))]
  exact Finset.sum_le_sum fun i _ => best i (guess i)

/-- Two binary sites with normalized masses 35, 34, 1, 30 per hundred.
    Both marginal decisions are strict. They do not form the best path. -/
theorem strict_path_gap :
    (35 + 34 : ℝ) > 1+30 ∧ (34+30 : ℝ) > 35+1 ∧
    (35 : ℝ) > 34 ∧ (35 : ℝ) > 30 ∧ (35 : ℝ) > 1 := by
  norm_num

end EquiSymbol.Clay
