import Mathlib.Data.Real.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Separation of the eight-symbol output directions used by the full visual reader.
We work with the unscaled cosine scores, before temperature and softmax.
The geometric lemmas separate the exact simplex implementation from errors
in the learned direction and in evaluating its dot products.
-/

noncomputable section
namespace EquiSymbol.PageVision
open Polynomial Finset
open scoped BigOperators

local instance : Fact (Nat.Prime 13) := ⟨by decide⟩
abbrev Digit := ZMod 13
abbrev Message := Polynomial Digit

def same (T : Finset Digit) (p q : Message) : Finset Digit :=
  T.filter (fun k => p.eval k = q.eval k)

theorem agreement (T : Finset Digit) (p q : Message) (h : p ≠ q)
    (a : p.natDegree ≤ 3) (b : q.natDegree ≤ 3) :
    (same T p q).card ≤ 3 := by
  have subs : (same T p q).val ⊆ (p - q).roots := by
    intro x hx
    have h' : x ∈ same T p q := hx
    have e := (mem_filter.mp h').2
    apply (mem_roots (sub_ne_zero.mpr h)).mpr
    change eval x (p - q) = 0
    rw [eval_sub,e,sub_self]
  exact le_trans (card_le_degree_of_subset_roots subs)
    (le_trans (natDegree_sub_le p q) (max_le a b))

/-- The contribution of one of the eight equal-energy simplex blocks. -/
def vertex (x y : Digit) : ℝ := if x = y then 12/96 else -1/96

def gram (T : Finset Digit) (p q : Message) : ℝ :=
  ∑ k ∈ T, vertex (p.eval k) (q.eval k)

theorem joint_similarity (T : Finset Digit) (p q : Message) :
    96 * gram T p q = 13 * ((same T p q).card : ℝ) - T.card := by
  have piece (i : Digit) :
      96 * vertex (p.eval i) (q.eval i) =
      (if p.eval i = q.eval i then (13:ℝ) else 0) - 1 := by
    unfold vertex
    split <;> norm_num
  unfold gram
  rw [mul_sum]
  simp_rw [piece]
  rw [sum_sub_distrib, ← sum_filter]
  simp [same,mul_comm]

theorem unit (T : Finset Digit) (ht : T.card = 8) (p : Message) :
    gram T p p = 1 := by
  unfold gram vertex
  simp [ht]
  norm_num

theorem separation (T : Finset Digit) (ht : T.card = 8)
    (p q : Message) (h : p ≠ q) (a : p.natDegree ≤ 3) (b : q.natDegree ≤ 3) :
    2 - 2 * gram T p q ≥ 65/48 := by
  have v : ((same T p q).card : ℝ) ≤ 3 := by
    exact_mod_cast agreement T p q h a b
  have e := joint_similarity T p q
  rw [ht] at e
  norm_num at e
  linarith

variable {I : Type} [Fintype I]
def score (x y : I → ℝ) : ℝ := ∑ i, x i * y i
def err (x y : I → ℝ) : ℝ := ∑ i, (x i - y i)^2

theorem distance_formula (x y : I → ℝ) :
    err x y = score x x + score y y - 2 * score x y := by
  unfold err score
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl (fun i _ => by ring)

theorem midpoint (x y z : I → ℝ) :
    err x y + (∑ i, (2*z i-x i-y i)^2) = 2 * (err z x + err z y) := by
  unfold err
  rw [← sum_add_distrib, ← sum_add_distrib, mul_sum]
  exact sum_congr rfl (fun i _ => by ring)

/-- A dot-product comparison may err by ε on each side, including a tie. -/
theorem stable (x y z : I → ℝ) (a b ε : ℝ)
    (hx : score x x = 1) (hy : score y y = 1)
    (apart : 2 - 2 * score x y ≥ 65/48)
    (e₁ : score z x - ε ≤ a) (e₂ : b ≤ score z y + ε)
    (near : err z x + 2 * ε < 65/192) : b < a := by
  have nn : 0 ≤ ∑ i, (2*z i-x i-y i)^2 := sum_nonneg (fun i _ => sq_nonneg _)
  have m := midpoint x y z
  rw [distance_formula x y,hx,hy] at m
  have gap : err z x - err z y = 2*(score z y - score z x) := by
    rw [distance_formula,distance_formula,hx,hy]
    ring
  linarith

theorem nearest_digit_word (T : Finset Digit) (ht : T.card = 8)
    (code : Message → I → ℝ) (dot : ∀ p q, score (code p) (code q) = gram T p q)
    (z : I → ℝ) (p : Message) (hp : p.natDegree ≤ 3)
    (good : err z (code p) < 65/192) (q : Message) (hq : q.natDegree ≤ 3)
    (h : p ≠ q) :
    score z (code q) < score z (code p) := by
  apply stable (code p) (code q) z _ _ 0
  · rw [dot,unit T ht]
  · rw [dot,unit T ht]
  · rw [dot]; exact separation T ht p q h hp hq
  · simp
  · simp
  · simpa using good

/-- Exact midpoint ties show why the radius is strict. -/
theorem tie_at_radius (x y : I → ℝ)
    (hx : score x x = 1) (hy : score y y = 1) (apart : err x y = 65/48) :
    let z := fun i => (x i + y i)/2
    err z x = 65/192 ∧ score z x = score z y := by
  let z := fun i => (x i + y i)/2
  have l : err z x * 4 = err x y := by
    unfold err
    rw [sum_mul]
    exact sum_congr rfl (fun i _ => by dsimp [z]; ring)
  have r : err z y * 4 = err x y := by
    unfold err
    rw [sum_mul]
    exact sum_congr rfl (fun i _ => by dsimp [z]; ring)
  change err z x = _ ∧ score z x = score z y
  constructor
  · linarith
  · linarith [distance_formula z x,distance_formula z y]

/-- A sharper cone certificate for normalized image predictions. It applies
to a computed winner even if the true label is unknown. -/
theorem cone (x y z : I → ℝ)
    (hx : score x x = 1) (hy : score y y = 1) (hz : score z z = 1)
    (apart : 2 - 2 * score x y ≥ 65/48)
    (pos : 0 < score z x) (high : 127/192 < (score z x)^2) :
    score z y < score z x := by
  let s := score z x
  have sq : 0 ≤ (4*s^2) * score z z - (4*s) * (score z x + score z y) +
      score x x + score y y + 2*score x y := by
    have r : 0 ≤ ∑ i, (2*s*z i - x i - y i)^2 := sum_nonneg (fun i _ => sq_nonneg _)
    refine le_trans r (le_of_eq ?_)
    unfold score
    rw [← sum_add_distrib, mul_sum, mul_sum, mul_sum, ← sum_sub_distrib,
        ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl (fun i _ => by ring)
  by_contra bad
  have t := mul_le_mul_of_nonneg_left (le_of_not_gt bad) pos.le
  rw [hx,hy,hz] at sq
  dsimp [s] at sq
  nlinarith

end EquiSymbol.PageVision
