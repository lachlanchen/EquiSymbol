import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
Orthogonal changes of reading coordinates. The formula for the thin
factors is verified without dividing by the length of the second axis,
including the zero update. Tile composition permits unrelated matchings.
The final two tests concern a specified downstream row and its margin.
Nothing requires the *rest* of a neural network to be an isometry.
-/

noncomputable section
open Finset
namespace EquiSymbol.ReadingRotation

variable {I J : Type}

def dot (s : Finset I) (x y : I → ℝ) := ∑ i ∈ s, x i * y i
def Preserves (s : Finset I) (f : (I → ℝ) → I → ℝ) :=
  ∀ x y, dot s (f x) (f y) = dot s x y

theorem flip (s : Finset I) (x y : I → ℝ) :
    dot s x y = dot s y x := by
  exact sum_congr rfl fun i _ => mul_comm _ _

theorem nonneg (s : Finset I) (x : I → ℝ) : 0 ≤ dot s x x :=
  sum_nonneg fun _ _ => mul_self_nonneg _

theorem axis (s : Finset I) (a : I → ℝ) (k : ℝ)
    (h : k ^ 2 = dot s a a) (hk : k ≠ 0) :
    dot s (fun i => a i / k) (fun i => a i / k) = 1 := by
  have eqn : dot s (fun i => a i / k) (fun i => a i / k) =
      dot s a a / k ^ 2 := by
    unfold dot
    rw [sum_div]
    refine sum_congr rfl fun i _ => ?_
    ring
  rw [eqn, ← h, div_self (pow_ne_zero _ hk)]

theorem perpendicular (s : Finset I) (u w : I → ℝ) (k : ℝ)
    (hu : dot s u u = 1) :
    dot s u (fun i => k * (w i - dot s u w * u i)) = 0 := by
  calc
    _ = k * (dot s u w - dot s u w * dot s u u) := by
      unfold dot
      simp only [mul_sub, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      ring
    _ = 0 := by rw [hu]; ring

def add2 (x u v : I → ℝ) (a b : ℝ) := fun i => x i + a * u i + b * v i

theorem expand (s : Finset I) (x u v y : I → ℝ) (a b : ℝ) :
    dot s (add2 x u v a b) y = dot s x y + a * dot s u y + b * dot s v y := by
  unfold dot add2
  simp only [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

def A (t p q : ℝ) := 2 * (-t * p - q) / (1 + t)
def B (t p q : ℝ) := 2 * (p - q) / (1 + t)

def plane (s : Finset I) (u v x : I → ℝ) :=
  add2 x u v (A (dot s v v) (dot s u x) (dot s v x))
    (B (dot s v v) (dot s u x) (dot s v x))

theorem balance (t p q r d : ℝ) (ht : 0 ≤ t) :
    A t r d * p + B t r d * q +
    A t p q * (r + A t r d) + B t p q * (d + B t r d * t) = 0 := by
  have hn : 1 + t ≠ 0 := by positivity
  unfold A B
  field_simp
  ring

theorem plane_preserves (s : Finset I) (u v : I → ℝ)
    (hu : dot s u u = 1) (huv : dot s u v = 0) : Preserves s (plane s u v) := by
  intro x y
  unfold plane
  rw [expand, flip s x, flip s u (add2 _ _ _ _ _), flip s v (add2 _ _ _ _ _)]
  rw [expand, expand, expand, flip s y x, flip s y u, flip s y v, flip s v u, huv, hu]
  simp only [mul_zero, zero_mul, mul_one, add_zero]
  linarith only [balance (dot s v v) (dot s u x) (dot s v x)
    (dot s u y) (dot s v y) (nonneg s v)]

theorem plane_zero (s : Finset I) (u x : I → ℝ) :
    plane s u (fun _ => 0) x = x := by
  funext i
  simp [plane, add2, A, B, dot]

def low (h a b : ℝ) := ((1 - h^2) * a - 2 * h * b) / (1 + h^2)
def high (h a b : ℝ) := (2 * h * a + (1 - h^2) * b) / (1 + h^2)

theorem pair (h a b c d : ℝ) :
    low h a b * low h c d + high h a b * high h c d = a*c + b*d := by
  have hn : 1 + h ^ 2 ≠ 0 := by positivity
  unfold low high
  field_simp
  ring

theorem stage (s : Finset I) (r : Finset J) (lo hi : J → I) (z : J → ℝ)
    (cover : ∀ x y, dot s x y = ∑ j ∈ r,
      (x (lo j) * y (lo j) + x (hi j) * y (hi j)))
    (f : (I → ℝ) → I → ℝ)
    (hl : ∀ x j, f x (lo j) = low (z j / 2) (x (lo j)) (x (hi j)))
    (hh : ∀ x j, f x (hi j) = high (z j / 2) (x (lo j)) (x (hi j))) :
    Preserves s f := by
  intro x y
  rw [cover, cover x y]
  refine sum_congr rfl fun j _ => ?_
  rw [hl, hh, hl, hh, pair]

theorem compose (s : Finset I) (f g : (I → ℝ) → I → ℝ)
    (hf : Preserves s f) (hg : Preserves s g) :
    Preserves s (fun x => g (f x)) := fun x y => (hg _ _).trans (hf x y)

def dist2 (s : Finset I) (x y : I → ℝ) := ∑ i ∈ s, (x i - y i) ^ 2

theorem polar (s : Finset I) (x y : I → ℝ) :
    dist2 s x y = dot s x x + dot s y y - 2 * dot s x y := by
  unfold dist2 dot
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

theorem preserves_distances (s : Finset I) (f : (I → ℝ) → I → ℝ)
    (hf : Preserves s f) (x y : I → ℝ) :
    dist2 s (f x) (f y) = dist2 s x y := by
  rw [polar, polar, hf, hf, hf]

theorem displacement (s : Finset I) (u v x : I → ℝ)
    (hu : dot s u u = 1) (huv : dot s u v = 0) :
    dist2 s (plane s u v x) x =
    4 * (dot s v v * dot s u x ^ 2 + dot s v x ^ 2) / (1 + dot s v v) := by
  rw [polar, plane_preserves s u v hu huv]
  unfold plane
  rw [expand]
  have h := nonneg s v
  have hn : 1 + dot s v v ≠ 0 := by positivity
  unfold A B
  field_simp
  ring

theorem row_drift (s : Finset I) (b x y : I → ℝ) :
    (dot s b x - dot s b y)^2 ≤ dot s b b * dist2 s x y := by
  have h := sum_mul_sq_le_sq_mul_sq s b (fun i => x i - y i)
  simpa only [dot, dist2, mul_sub, sum_sub_distrib, sq] using h

theorem preserves_preference (s : Finset I) (b x y : I → ℝ)
    (old : 0 < dot s b x)
    (gap : dot s b b * dist2 s x y < (dot s b x)^2) :
    0 < dot s b y := by
  by_contra! h
  have small := (row_drift s b x y).trans_lt gap
  nlinarith [mul_nonpos_of_nonneg_of_nonpos old.le h, sq_nonneg (dot s b y)]

-- In a known update plane the ambient bound discards useful information.
-- The residual slack is one square. No division by the second axis is needed.
theorem plane_slack (t a b p q : ℝ) :
    (a^2 + t*b^2) * (t*p^2 + q^2) - t * (a*p + b*q)^2 =
    (a*q - t*b*p)^2 := by ring

theorem projected_preference (s : Finset I) (x u v row : I → ℝ) (a b : ℝ)
    (old : 0 < dot s x row)
    (h : (a^2 + dot s v v * b^2) *
      (dot s v v * (dot s u row)^2 + (dot s v row)^2) <
      dot s v v * (dot s x row)^2) :
    0 < dot s (add2 x u v a b) row := by
  rw [expand]
  have he := plane_slack (dot s v v) a b (dot s u row) (dot s v row)
  have hn := sq_nonneg (a * dot s v row - dot s v v * b * dot s u row)
  by_contra! bad
  have hm : (dot s x row)^2 ≤ (a*dot s u row + b*dot s v row)^2 := by
    have hb : dot s x row ≤ -(a*dot s u row + b*dot s v row) := by linarith
    have := mul_self_le_mul_self old.le hb
    simpa only [sq, neg_mul_neg] using this
  linarith only [he, hn, h, mul_le_mul_of_nonneg_left hm (nonneg s v)]

end EquiSymbol.ReadingRotation
