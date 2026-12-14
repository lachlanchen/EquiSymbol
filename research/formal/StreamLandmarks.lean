import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
For one physical string, I and J index all its occurrences on either side.
No positions, drawings or character sets are fixed in advance.
-/
namespace EquiSymbol.Landmarks

variable {I J : Type} [Fintype I] [Fintype J]

noncomputable def joint (I J : Type) [Fintype I] [Fintype J] :=
  (1 : ℝ) / ((Fintype.card I : ℝ) * (Fintype.card J : ℝ))

def mass (w : I → J → ℝ) := ∑ i, ∑ j, w i j

def energy (w : I → J → ℝ) := ∑ i, ∑ j, (w i j)^2

theorem firstMargin (I J : Type) [Fintype I] [Fintype J]
    (hi : (Fintype.card I : ℝ) ≠ 0) (hj : (Fintype.card J : ℝ) ≠ 0) :
    (∑ _ : J, joint I J) = 1 / (Fintype.card I : ℝ) := by
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, joint]
  field_simp
  exact mul_comm _ _

theorem normalized (I J : Type) [Fintype I] [Fintype J]
    (hi : (Fintype.card I : ℝ) ≠ 0) (hj : (Fintype.card J : ℝ) ≠ 0) :
    mass (fun (_ : I) (_ : J) => joint I J) = 1 := by
  simp only [mass, firstMargin I J hi hj, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

theorem firstMoment (z : J → ℝ)
    (hi : (Fintype.card I : ℝ) ≠ 0) (hj : (Fintype.card J : ℝ) ≠ 0) :
    (∑ j : J, joint I J * z j) =
    ((∑ j, z j) / (Fintype.card J : ℝ)) / (Fintype.card I : ℝ) := by
  rw [← Finset.mul_sum]
  unfold joint
  field_simp
  exact Or.inl (mul_comm _ _)

lemma deviation (w : I → J → ℝ) (u : ℝ) :
    energy (fun i j => w i j - u) =
    energy w - 2*u*mass w + u*mass (fun (_ : I) (_ : J) => u) := by
  simp only [energy, mass, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem minConcentration (w : I → J → ℝ) (unit : mass w = 1)
    (hi : (Fintype.card I : ℝ) ≠ 0) (hj : (Fintype.card J : ℝ) ≠ 0) :
    energy w = joint I J + energy (fun i j => w i j - joint I J) ∧ joint I J ≤ energy w := by
  have r := deviation w (joint I J)
  rw [unit, normalized I J hi hj] at r
  have p : 0 ≤ energy (fun i j => w i j - joint I J) :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  constructor <;> linarith

theorem uniqueMinimum (w : I → J → ℝ) (unit : mass w = 1)
    (hi : (Fintype.card I : ℝ) ≠ 0) (hj : (Fintype.card J : ℝ) ≠ 0)
    (optimal : energy w = joint I J) (i : I) (j : J) :
    w i j = joint I J := by
  have eq := (minConcentration w unit hi hj).1
  have row : (w i j - joint I J)^2 ≤ ∑ y : J, (w i y - joint I J)^2 :=
    Finset.single_le_sum (f := fun y => (w i y - joint I J)^2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
  have all : (∑ y : J, (w i y - joint I J)^2) ≤
      energy (fun x y => w x y - joint I J) :=
    Finset.single_le_sum (f := fun x => ∑ y : J, (w x y - joint I J)^2)
      (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  have z : (w i j - joint I J)^2 = 0 :=
    le_antisymm ((row.trans all).trans (by linarith)) (sq_nonneg _)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp z)

def hit (start stop a b : ℕ) (w : ℝ) := if a ≤ stop ∧ start ≤ b then w else 0

lemma carve (start stop a b : ℕ) (w : ℝ) (span : start ≤ stop) (cut : a ≤ b) :
    hit start stop a b w =
      w - (if stop < a then w else 0) - (if b < start then w else 0) := by
  unfold hit
  by_cases left : stop < a
  · have above := span.trans ((Nat.le_of_lt left).trans cut)
    simp [left, not_le.mpr left, not_lt.mpr above]
  · have a0 := le_of_not_gt left
    by_cases right : b < start
    · simp [left, right, not_le.mpr right]
    · simp [left, right, a0, le_of_not_gt right]

theorem twoCuts (s t : I → ℕ) (w : I → ℝ) (a b : ℕ) (ordered : ∀ i, s i ≤ t i) (cut : a ≤ b) :
    (∑ i, hit (s i) (t i) a b (w i)) =
    (∑ i, w i) - (∑ i, if t i < a then w i else 0) - (∑ i, if b < s i then w i else 0) := by
  simp only [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  exact carve _ _ _ _ _ (ordered i) cut

theorem rounding (w approx : I → ℝ) (eps : ℝ) (bound : ∀ i, |approx i - w i| ≤ eps) :
    |(∑ i, approx i) - (∑ i, w i)| ≤ Fintype.card I * eps := by
  rw [← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  have h := Finset.sum_le_sum (s:=Finset.univ) (fun i _ => bound i)
  simpa using h

lemma denominator (m : ℝ) (pos : 0 ≤ m) : 0 < 1 + m := by linarith

theorem recover (m u : ℝ) (pos : 0 ≤ m) :
    let x := m / (1 + m)
    let y := u / (1 + m)
    x < 1 ∧ x / (1-x) = m ∧ y / (1-x) = u := by
  have d := denominator m pos
  have unit : m/(1+m) < 1 := by
    rw [div_lt_iff d]
    linarith
  have nz := sub_pos.mpr unit
  dsimp
  refine ⟨unit,?_,?_⟩ <;> rw [div_eq_iff nz.ne'] <;> field_simp

theorem capacity :
    381666 + 5*2*(3+2*4)*(32+64) = 392226 ∧
    392226 * 103 ≤ (40566178 : ℕ) ∧ (40566178 : ℕ) < 392226 * 104 ∧
    960*2^19 < (2:ℕ)^31 := by decide

end EquiSymbol.Landmarks
