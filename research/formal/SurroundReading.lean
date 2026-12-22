import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
One coordinate of the contextual field of a word. The physical support
of the observation is given. A nuisance background may be any real number.
The lower bound allows every estimator, including nonlinear ones.
-/
noncomputable section
open Finset
namespace EquiSymbol.SurroundReading

variable {P : Type} [Fintype P]

def average (x : P → ℝ) := (∑ i, x i) / (Fintype.card P : ℝ)
def centred (h : P → ℝ) (i : P) := h i - average h
def scale (h : P → ℝ) := 1 + ∑ i, (centred h i)^2
def read (h x : P → ℝ) := (∑ i, centred h i * x i) / scale h
def ground (h x : P → ℝ) := average x - average h * read h x

def mixture (h : P → ℝ) (b d : ℝ) (e : P → ℝ) (i : P) : ℝ :=
  b + h i * d + e i

def budget (d : ℝ) (e : P → ℝ) := d^2 + ∑ i, (e i)^2

def loss (h x : P → ℝ) (b d : ℝ) :=
  d^2 + ∑ i, (x i - b - h i * d)^2

theorem scale_pos (h : P → ℝ) : 0 < scale h :=
  add_pos_of_pos_of_nonneg one_pos (sum_nonneg (fun _ _ => sq_nonneg _))

variable [Nonempty P]

theorem avg_mul (x : P → ℝ) :
    average x * (Fintype.card P : ℝ) = ∑ i, x i := by
  have h : (0 : ℝ) < Fintype.card P := by exact_mod_cast Fintype.card_pos
  exact div_mul_cancel₀ _ h.ne'

theorem balance (h : P → ℝ) : ∑ i, centred h i = 0 := by
  simp only [centred, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  rw [mul_comm, avg_mul, sub_self]

theorem uniform_irrelevant (h x : P → ℝ) (c : ℝ) :
    read h (fun i => x i + c) = read h x := by
  simp only [read, mul_add, sum_add_distrib, ← sum_mul, balance, zero_mul, add_zero]

theorem cross (h : P → ℝ) :
    ∑ i, centred h i * h i = scale h - 1 := by
  have ex : ∀ i, centred h i * h i = (centred h i)^2 + centred h i * average h :=
    fun i => by unfold centred; ring
  simp_rw [ex]
  rw [sum_add_distrib, ← sum_mul, balance]
  unfold scale
  ring

omit [Nonempty P] in
theorem normal (h x : P → ℝ) :
    (∑ i, centred h i * x i) = scale h * read h x :=
  (mul_div_cancel₀ _ (scale_pos h).ne').symm

theorem background_equation (h x : P → ℝ) :
    ∑ i, (x i - ground h x - h i * read h x) = 0 := by
  rw [sum_sub_distrib, sum_sub_distrib, ← sum_mul, sum_const, card_univ, nsmul_eq_mul]
  rw [← avg_mul x, ← avg_mul h]
  unfold ground
  ring

theorem contrast_equation (h x : P → ℝ) :
    ∑ i, (x i - ground h x - h i * read h x) * h i = read h x := by
  let r := fun i => x i - ground h x - h i * read h x
  have a : ∑ i, r i = 0 := background_equation _ _
  have b : ∀ i, r i * h i = centred h i * x i - centred h i * ground h x -
      (centred h i * h i) * read h x + r i * average h :=
    fun i => by dsimp [r, centred]; ring
  change ∑ i, r i * h i = _
  simp_rw [b]
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul,
    ← sum_mul, a, balance, cross, normal]
  ring

theorem exact_excess (h x : P → ℝ) (b d : ℝ) :
    loss h x b d = loss h x (ground h x) (read h x) + (d - read h x)^2 +
      ∑ i, ((b - ground h x) + h i * (d - read h x))^2 := by
  let r := fun i => x i - ground h x - h i * read h x
  have a : ∑ i, r i = 0 := background_equation _ _
  have c : ∑ i, r i * h i = read h x := contrast_equation _ _
  have ex : ∀ i, (x i - b - h i * d)^2 =
      (r i)^2 + ((b - ground h x) + h i * (d - read h x))^2 -
      r i * (2 * (b - ground h x)) - (r i * h i) * (2 * (d - read h x)) :=
    fun i => by dsimp [r]; ring
  unfold loss
  have e := sum_congr (rfl : (univ : Finset P) = univ) (fun i _ => ex i)
  rw [e, sum_sub_distrib, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, a, c]
  change _ = (read h x)^2 + (∑ i, (r i)^2) + _ + _
  ring

theorem minimises (h x : P → ℝ) (b d : ℝ) :
    loss h x (ground h x) (read h x) ≤ loss h x b d := by
  rw [exact_excess h x b d]
  exact le_trans (le_add_of_nonneg_right (sq_nonneg _))
    (le_add_of_nonneg_right (sum_nonneg (fun _ _ => sq_nonneg _)))

theorem error_identity (h : P → ℝ) (b d : ℝ) (e : P → ℝ) :
    scale h * (read h (mixture h b d e) - d) =
      (∑ i, centred h i * e i) - d := by
  rw [mul_sub, ← normal]
  simp only [mixture, mul_add, sum_add_distrib, ← mul_assoc]
  rw [← sum_mul, ← sum_mul, balance, cross]
  ring

omit [Nonempty P] in
theorem orthogonal_remnant (h : P → ℝ) (d t : ℝ) (e : P → ℝ) :
    0 ≤ budget d e + scale h * t^2 - 2*t*((∑ i, centred h i * e i) - d) := by
  have h0 : 0 ≤ (d+t)^2 + ∑ i, (e i - centred h i * t)^2 :=
    add_nonneg (sq_nonneg _) (sum_nonneg (fun _ _ => sq_nonneg _))
  have ex : ∀ i, (e i - centred h i * t)^2 =
    (e i)^2 + (centred h i)^2 * t^2 - centred h i * e i * (2*t) :=
    fun i => by ring
  simp_rw [ex] at h0
  rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul] at h0
  unfold budget scale
  linarith

theorem guarantee (h : P → ℝ) (b d : ℝ) (e : P → ℝ) (ok : budget d e ≤ 1) :
    (read h (mixture h b d e) - d)^2 ≤ 1 / scale h := by
  have pos := scale_pos h
  have a := orthogonal_remnant h d (read h (mixture h b d e) - d) e
  rw [← error_identity h b d e] at a
  rw [le_div_iff₀ pos]
  linarith

omit [Nonempty P] in
theorem ambiguity (h : P → ℝ) (t : ℝ) :
    mixture h (-(average h * t)) t (fun i => -(centred h i * t)) = (fun _ => 0) ∧
    budget t (fun i => -(centred h i * t)) = t^2 * scale h := by
  constructor
  · funext i
    unfold mixture centred
    ring
  · simp only [budget, neg_sq, mul_pow, ← sum_mul, scale]
    ring

omit [Nonempty P] in
theorem no_estimator_improves (h : P → ℝ) (f : (P → ℝ) → ℝ) :
    ∃ (b d : ℝ) (e : P → ℝ), budget d e = 1 ∧
      1 / scale h ≤ (f (mixture h b d e) - d)^2 := by
  let t := Real.sqrt (1 / scale h)
  have ht : t^2 = 1 / scale h :=
    Real.sq_sqrt (div_nonneg zero_le_one (scale_pos h).le)
  have hp : t^2 * scale h = 1 := by rw [ht, div_mul_cancel₀ _ (scale_pos h).ne']
  let y := f (fun _ => 0)
  have alt : t^2 ≤ (y - t)^2 ∨ t^2 ≤ (y - -t)^2 := by
    by_cases a : t^2 ≤ (y - t)^2
    · exact Or.inl a
    · exact Or.inr (by nlinarith [sq_nonneg y])
  have pick (s : ℝ) (size : s^2 = t^2) (bad : t^2 ≤ (y - s)^2) :
      ∃ (b d : ℝ) (e : P → ℝ), budget d e = 1 ∧
        1 / scale h ≤ (f (mixture h b d e) - d)^2 := by
    refine ⟨-(average h * s), s, fun i => -(centred h i * s), ?_, ?_⟩
    · rw [(ambiguity h s).2, size, hp]
    · rw [(ambiguity h s).1, ← ht]
      exact bad
  exact alt.elim (pick t rfl) (pick (-t) (neg_sq _))

end EquiSymbol.SurroundReading
