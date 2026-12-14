import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith

/-!
The no-gallery reader has three heads of sizes 181, 96, 64. The scalar range
excludes surrogate codepoints. An image is always retained. An optional
character claim competes with the action of leaving the physical mark unnamed.
-/

namespace EquiSymbol.Scalar
open Finset

abbrev Valid := { n : ℕ // n < 1114112 ∧ (n < 55296 ∨ 57344 ≤ n) }
abbrev Digits := Fin 181 × Fin 96 × Fin 64

def compact (x : Valid) := if x.val < 55296 then x.val else x.val - 2048

theorem size (x : Valid) : compact x < 1112064 := by
  unfold compact
  split <;> omega

def split (x : Valid) : Digits :=
  (⟨compact x / 6144, by have := size x; omega⟩,
   ⟨compact x / 64 % 96, by omega⟩, ⟨compact x % 64, by omega⟩)

def ordinal (d : Digits) := d.1.val * 6144 + d.2.1.val * 64 + d.2.2.val

theorem range (d : Digits) : ordinal d < 1112064 := by
  unfold ordinal
  omega

def join (d : Digits) : Valid :=
  ⟨if ordinal d < 55296 then ordinal d else ordinal d + 2048, by
    have := range d
    split <;> omega⟩

theorem roundtrip (x : Valid) : join (split x) = x := by
  apply Subtype.ext
  have h := x.property
  have e : ordinal (split x) = compact x := by
    simp only [ordinal, split]
    omega
  simp only [join, e, compact]
  split_ifs <;> omega

theorem right_inverse (d : Digits) : split (join d) = d := by
  have e : compact (join d) = ordinal d := by
    simp only [compact, join]
    split_ifs <;> omega
  apply Prod.ext
  · apply Fin.ext
    simp only [split, e, ordinal]
    omega
  · apply Prod.ext <;> apply Fin.ext <;> simp only [split, e, ordinal] <;> omega

def address : Valid ≃ Digits := ⟨split,join,roundtrip,right_inverse⟩

noncomputable section
variable (a : Fin 181 → ℝ) (b : Fin 96 → ℝ) (c : Fin 64 → ℝ)

def law (d : Digits) : ℝ := a d.1 * b d.2.1 * c d.2.2

theorem total (ha : ∑ i, a i = 1) (hb : ∑ i, b i = 1) (hc : ∑ i, c i = 1) :
    ∑ d, law a b c d = 1 := by
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_prod_type, law, ← Finset.mul_sum, hc, mul_one, hb, ha]

theorem joint_mode (ha : ∀ i, 0 ≤ a i) (hb : ∀ j, 0 ≤ b j) (hc : ∀ k, 0 ≤ c k)
    (d : Digits) (ma : ∀ i, a i ≤ a d.1) (mb : ∀ j, b j ≤ b d.2.1)
    (mc : ∀ k, c k ≤ c d.2.2) (x : Valid) :
    law a b c (split x) ≤ law a b c (split (join d)) := by
  rw [right_inverse]
  exact mul_le_mul (mul_le_mul (ma _) (mb _) (hb _) (ha _)) (mc _) (hc _)
    (mul_nonneg (ha _) (hb _))

/-- A mistaken label costs one, an image-only answer costs k.
    Use masses normalized conditional on the modeled population. An omitted set (including unknown
    symbols) may carry mass u. -/
def risk {A : Type} (p : A → ℝ) (k u : ℝ) : Option A → ℝ
  | none => k
  | some i => 1 - (1 - u) * p i

variable {A : Type} {p : A → ℝ} {k u : ℝ}

theorem write_if_safe {d : A} (win : ∀ x, p x ≤ p d) (hu : u ≤ 1)
    (margin : 1 - k ≤ (1-u)*p d) (alt : Option A) :
    risk p k u (some d) ≤ risk p k u alt := by
  cases alt with
  | none => simp only [risk]; linarith
  | some x =>
      simp only [risk]
      exact sub_le_sub_left (mul_le_mul_of_nonneg_left (win x) (sub_nonneg.mpr hu)) _

theorem retain_if_uncertain {d : A} (win : ∀ x, p x ≤ p d) (hu : u ≤ 1)
    (margin : (1-u)*p d ≤ 1 - k) (alt : Option A) :
    risk p k u none ≤ risk p k u alt := by
  cases alt with
  | none => exact le_rfl
  | some x =>
      simp only [risk]
      have h := mul_le_mul_of_nonneg_left (win x) (sub_nonneg.mpr hu)
      linarith

/-- Under a coordinate error bound the retained-label policy has excess
    loss at most twice that bound, even when the identity of the winner changes. -/
theorem regret {r s : Option A → ℝ} {d : Option A} {ε : ℝ}
    (bound : ∀ i, |r i - s i| ≤ ε) (chosen : ∀ i, s d ≤ s i) (alt : Option A) :
    r d ≤ r alt + 2 * ε := by
  have h := (abs_le.mp (bound d)).2
  have g := (abs_le.mp (bound alt)).1
  linarith [chosen alt]

end
end EquiSymbol.Scalar
