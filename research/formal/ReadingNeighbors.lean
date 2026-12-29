import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
A frozen row is the input unit. This does not imply that two crops have
disjoint pixels. A proposal list is indexed by occurrences, even when two
draws for the contrastive loss have the same symbol.
-/
noncomputable section
namespace EquiSymbol.ReadingNeighbors
open Finset

variable {V H I D C : Type*}

/-- One directed computation, starting at a neighbor. The operator may
also implement masking at the hard page boundary. -/
def tower (f : ℕ → ℕ → V → V → V) (x : ℕ → V) (j : ℕ) : ℕ → V
  | 0 => x j
  | n+1 => f n j (tower f x j n) (tower f x (j+2^n) n)

theorem uses_window (f : ℕ → ℕ → V → V → V) (x y : ℕ → V) (n j : ℕ)
    (h : ∀ k, j ≤ k → k < j+2^n → x k = y k) :
    tower f x j n = tower f y j n := by
  induction n generalizing j with
  | zero => exact h j (le_refl _) (by simp)
  | succ n ih =>
    rw [pow_succ] at h
    rw [tower, tower]
    rw [ih j (by intro k l u; exact h k l (by omega))]
    rw [ih (j+2^n) (by intro k l u; exact h k (by omega) (by omega))]

def around (l r : ℕ → ℕ → V → V → V) (join : V → V → H) (x : ℤ → V) (i : ℤ) :=
  join (tower l (fun n => x (i-1-n)) 0 6)
       (tower r (fun n => x (i+1+n)) 0 6)

theorem punctured (l r : ℕ → ℕ → V → V → V) (join : V → V → H)
    (x y : ℤ → V) (i : ℤ)
    (h : ∀ j, i-64 ≤ j → j ≤ i+64 → j ≠ i → x j = y j) :
    around l r join x i = around l r join y i := by
  unfold around
  refine congrArg₂ join (uses_window l _ _ _ _ ?_) (uses_window r _ _ _ _ ?_)
  · intro k _ hu
    change k < 64 at hu
    exact h _ (by omega) (by omega) (by omega)
  · intro k _ hu
    change k < 64 at hu
    exact h _ (by omega) (by omega) (by omega)

/-- Joint score when optical and flank evidence are conditionally independent.
The positive denominators need not be known at serving time. -/
theorem posterior_weight (p o a u v : ℝ) (hp : 0 < p) (hu : 0 < u) (hv : 0 < v) :
    (p * o / u) * ((p * a / v) / p) = (p * o * a) / (u * v) := by
  field_simp
  ring

def conditionOn (S : Finset D) (w : D → ℝ) (d : D) := w d / ∑ j ∈ S, w j

theorem cancel_scale (S : Finset D) (w : D → ℝ) (d : D) {k : ℝ} (hk : k ≠ 0) :
    conditionOn S (fun j => w j / k) d = conditionOn S w d := by
  unfold conditionOn
  rw [← sum_div,div_div_div_cancel_right₀ hk]

/-- Renormalize once on any nonempty list with mass. The mass outside
that list cannot be recovered from the resulting restricted posterior. -/
theorem reweight_list (S : Finset D) (p o a : D → ℝ) (d : D) (u v : ℝ)
    (hp : ∀ j, 0 < p j) (hu : 0 < u) (hv : 0 < v) :
    conditionOn S (fun j => (p j * o j / u) * ((p j * a j / v) / p j)) d =
      conditionOn S (fun j => p j * o j * a j) d := by
  have e : (fun j => (p j * o j / u) * ((p j * a j / v) / p j)) =
      fun j => p j * o j * a j / (u * v) := by
    funext j
    exact posterior_weight _ _ _ _ _ (hp j) hu hv
  rw [e]
  exact cancel_scale _ _ _ (mul_pos hu hv).ne'

/-- Posterior weight for a possible location of the positive sample. -/
theorem one_signal [DecidableEq I] (S : Finset I) (pos base : D → ℝ) (draw : I → D)
    (i : I) (hi : i ∈ S) (h : base (draw i) ≠ 0) :
    pos (draw i) * (∏ j ∈ S.erase i, base (draw j)) =
      (pos (draw i) / base (draw i)) * (∏ j ∈ S, base (draw j)) := by
  rw [← mul_prod_erase S (fun j => base (draw j)) hi]
  rw [← mul_assoc, div_mul_cancel₀ _ h]

theorem draw_tie [DecidableEq I] (S : Finset I) (pos base : D → ℝ) (draw : I → D)
    (i j : I) (hi : i ∈ S) (hj : j ∈ S) (h : base (draw i) ≠ 0)
    (equal : draw i = draw j) :
    pos (draw i) * (∏ k ∈ S.erase i, base (draw k)) =
    pos (draw j) * (∏ k ∈ S.erase j, base (draw k)) := by
  rw [one_signal S pos base draw i hi h,one_signal S pos base draw j hj (by rwa [← equal])]
  rw [equal]

/-- The best direction at a fixed optical observation may change with the
context. Compare to any fixed direction, for example the optical mode. -/
theorem extra_information (T : Finset C) (mass : C → D → ℝ)
    (fixed : D) (pick : C → D)
    (best : ∀ c ∈ T, mass c fixed ≤ mass c (pick c)) :
    ∑ c ∈ T, mass c fixed ≤ ∑ c ∈ T, mass c (pick c) :=
  sum_le_sum best

theorem strict_gain (T : Finset C) (mass : C → D → ℝ)
    (fixed : D) (pick : C → D)
    (best : ∀ c ∈ T, mass c fixed ≤ mass c (pick c))
    (one : ∃ c ∈ T, mass c fixed < mass c (pick c)) :
    ∑ c ∈ T, mass c fixed < ∑ c ∈ T, mass c (pick c) :=
  sum_lt_sum best one

/-- Allow approximation, miscalibration and dependent inputs. Only the two
competing directions' joint masses enter this regret bound. -/
theorem decision_regret (m w : D → ℝ) (a b : D) (u v : ℝ)
    (pred : w a ≤ w b)
    (ha : m a - w a ≤ u) (hb : w b - m b ≤ v) :
    m a - m b ≤ u + v := by
  linarith

theorem stable_direction (m w : D → ℝ) (a b : D) (u v : ℝ)
    (margin : u + v < m a - m b)
    (ha : m a - w a ≤ u) (hb : w b - m b ≤ v) :
    w b < w a := by
  exact lt_of_not_ge (fun h => (not_le.mpr margin) (decision_regret m w a b u v h ha hb))

end EquiSymbol.ReadingNeighbors
