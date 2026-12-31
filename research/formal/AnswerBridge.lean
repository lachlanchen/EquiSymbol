import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
The information in a visible hand-off. An atom may be a whole drawing. The
finite channel includes a separate failed-read state if a refusal is possible.
-/

noncomputable section
namespace EquiSymbol.AnswerBridge

def splice {G : Type} (before part after : List G) : List G :=
  before ++ (part ++ after)

theorem keep_marks {G : Type} (left x right : List G) :
    ((splice left x right).drop left.length).take x.length = x := by
  unfold splice
  rw [List.drop_left' rfl, List.take_left' rfl]

theorem fixed_context {G : Type} (left right : List G) :
    Function.Injective (fun x => splice left x right) := by
  intro a b h
  exact List.append_cancel_right (List.append_cancel_left h)

variable {I : Type} (s : Finset I) (p q k : I → ℝ)

def effect : ℝ := (∑ i ∈ s, p i * k i) - ∑ i ∈ s, q i * k i

theorem local_bound {a b u : ℝ} (lo : 0 ≤ u) (hi : u ≤ 1) :
    2 * (a*u - b*u) ≤ |a-b| + (a-b) := by
  by_cases h : b ≤ a
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith [mul_le_mul_of_nonneg_left hi (sub_nonneg.mpr h)]
  · have t : a ≤ b := le_of_not_ge h
    rw [abs_of_nonpos (sub_nonpos.mpr t)]
    linarith [mul_le_mul_of_nonneg_right t lo]

theorem one_direction (tot : ∑ i ∈ s, p i = ∑ i ∈ s, q i)
    (h : ∀ i ∈ s, 0 ≤ k i ∧ k i ≤ 1) :
    2 * effect s p q k ≤ ∑ i ∈ s, |p i - q i| := by
  have r := Finset.sum_le_sum (s := s)
    (fun i hi => local_bound (a := p i) (b := q i) (h i hi).1 (h i hi).2)
  rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_add_distrib,
      Finset.sum_sub_distrib, tot, sub_self, add_zero] at r
  exact r

theorem effect_bound (tot : ∑ i ∈ s, p i = ∑ i ∈ s, q i)
    (h : ∀ i ∈ s, 0 ≤ k i ∧ k i ≤ 1) :
    |effect s p q k| ≤ (∑ i ∈ s, |p i - q i|) / 2 := by
  have a := one_direction s p q k tot h
  have b := one_direction s q p k tot.symm h
  have same : (∑ i ∈ s, |q i - p i|) = ∑ i ∈ s, |p i - q i| :=
    Finset.sum_congr rfl fun _ _ => abs_sub_comm _ _
  rw [same] at b
  unfold effect at *
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem sharp (tot : ∑ i ∈ s, p i = ∑ i ∈ s, q i) :
    effect s p q (fun i => if q i < p i then 1 else 0) =
    (∑ i ∈ s, |p i - q i|) / 2 := by
  let f : I → ℝ := fun i => if q i < p i then 1 else 0
  have eq : (∑ i ∈ s, 2 * (p i * f i - q i * f i)) =
            ∑ i ∈ s, (|p i - q i| + (p i - q i)) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : q i < p i
    · rw [abs_of_nonneg (sub_nonneg.mpr h.le)]
      simp only [f, if_pos h]
      ring
    · rw [abs_of_nonpos (sub_nonpos.mpr (le_of_not_gt h))]
      simp only [f, if_neg h]
      ring
  rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_add_distrib,
      Finset.sum_sub_distrib, tot, sub_self, add_zero] at eq
  change effect s p q f = _
  unfold effect
  linarith

theorem downstream (tot : ∑ i ∈ s, p i = ∑ i ∈ s, q i) (base : ℝ)
    {swing : ℝ} (positive : 0 < swing)
    (h : ∀ i ∈ s, base ≤ k i ∧ k i ≤ base + swing) :
    |effect s p q k| ≤ swing * ((∑ i ∈ s, |p i - q i|) / 2) := by
  let f : I → ℝ := fun i => (k i - base) / swing
  have ok : ∀ i ∈ s, 0 ≤ f i ∧ f i ≤ 1 := by
    intro i hi
    change 0 ≤ (k i - base) / swing ∧ (k i - base) / swing ≤ 1
    exact ⟨div_nonneg (sub_nonneg.mpr (h i hi).1) positive.le,
      (div_le_iff₀ positive).mpr (by linarith [(h i hi).2])⟩
  have eq (u : I → ℝ) : swing * (∑ i ∈ s, u i * f i) =
      (∑ i ∈ s, u i * k i) - (∑ i ∈ s, u i) * base := by
    rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    change swing * (u i * ((k i - base) / swing)) = _
    rw [mul_left_comm, mul_div_cancel₀ _ positive.ne', mul_sub]
  have transport : effect s p q k = swing * effect s p q f := by
    unfold effect
    rw [mul_sub, eq, eq, tot]
    ring
  rw [transport,abs_mul,abs_of_pos positive]
  exact mul_le_mul_of_nonneg_left (effect_bound s p q f tot ok) positive.le

def contrast (a b c d : ℝ) := a+d-(b+c)

theorem nuisance (a b c d u v x y : ℝ) :
    contrast (a+u+x) (b+u+y) (c+v+x) (d+v+y) = contrast a b c d := by
  unfold contrast
  ring

theorem paired_choice {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    (1/2 : ℝ) < (a*d) / (a*d + b*c) ↔ b*c < a*d := by
  rw [← not_le, div_le_iff₀ (add_pos (mul_pos ha hd) (mul_pos hb hc)), not_le]
  constructor <;> intro h <;> linarith

/-- On each row put mass 1/4 on the matched answer and ε/16 on the crossed
answer. A third answer gets the remainder. Both free decisions prefer the third
answer, yet conditioned on a permutation the correct odds can be arbitrarily high. -/
theorem supplied_does_not_force_free {ε : ℝ} (lo : 0 < ε) (hi : ε ≤ 1) :
    let a : ℝ := 1/4
    let b : ℝ := ε/16
    0 < b ∧ b < a ∧ a < 1-a-b ∧ 1-ε < a*a / (a*a+b*b) := by
  dsimp
  refine ⟨by linarith, by linarith, by linarith, ?_⟩
  have den : (0 : ℝ) < 1/4 * (1/4) + ε/16 * (ε/16) := by
    nlinarith [sq_nonneg (ε/16)]
  rw [← not_le, div_le_iff₀ den, not_le]
  nlinarith [mul_le_mul_of_nonneg_left hi lo.le,
    mul_nonneg (sq_nonneg ε) lo.le]

end EquiSymbol.AnswerBridge
