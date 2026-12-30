import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A benchmark is a finite mixture of page workloads. The gap d i can be
signed. Transfers may move arbitrary probability mass between workloads,
with no support restriction. The certificate does not require sorting in Lean.
-/

namespace EquiSymbol.ReadingSwitch
noncomputable section
open Finset
variable {I : Type} [Fintype I]

def share (w : I → ℝ) : Prop := (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1
def mean (w d : I → ℝ) : ℝ := ∑ i, w i * d i
def change (w v : I → ℝ) : ℝ := ∑ i, max (w i - v i) 0
def clip (d : I → ℝ) (m a : ℝ) (i : I) : ℝ := min (d i) (m + a)
def bound (w d : I → ℝ) (m a e : ℝ) : ℝ := mean w (clip d m a) - a * e

theorem moved {w v : I → ℝ} (hw : share w) (hv : share v) :
    change w v = change v w := by
  have h : change w v - change v w = ∑ i, (w i - v i) := by
    unfold change
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    rcases le_total (w i) (v i) with z|z
    · rw [max_eq_right (sub_nonpos.mpr z), max_eq_left (sub_nonneg.mpr z)]
      ring
    · rw [max_eq_left (sub_nonneg.mpr z), max_eq_right (sub_nonpos.mpr z)]
      ring
  rw [sum_sub_distrib, hw.2, hv.2] at h
  linarith

theorem one_slot {x y d m a : ℝ} (hy : 0 ≤ y) (hd : m ≤ d) (ha : 0 ≤ a) :
    x * min d (m + a) - y * d - (x - y) * m ≤ max (x - y) 0 * a := by
  have h : 0 ≤ min d (m+a) - m := sub_nonneg.mpr (le_min hd (by linarith))
  have j : min d (m+a) - m ≤ a := by linarith [min_le_right d (m+a)]
  have g : y * min d (m+a) ≤ y * d := mul_le_mul_of_nonneg_left (min_le_left _ _) hy
  have k := mul_le_mul (le_max_left (x-y) 0) j h (le_max_right (x-y) 0)
  linarith

theorem all_mixtures {w v d : I → ℝ} {m a e : ℝ}
    (hw : share w) (hv : share v) (hd : ∀ i, m ≤ d i)
    (ha : 0 ≤ a) (he : change w v ≤ e) :
    bound w d m a e ≤ mean v d := by
  have l : (∑ i, (w i * clip d m a i - v i * d i - (w i - v i) * m))
      ≤ ∑ i, max (w i - v i) 0 * a := by
    apply sum_le_sum
    intro i _
    exact one_slot (hv.1 i) (hd i) ha
  simp only [sum_sub_distrib, ← sum_mul, hw.2, hv.2, sub_self, zero_mul, sub_zero] at l
  change mean w (clip d m a) - mean v d ≤ change w v * a at l
  unfold bound
  linarith [mul_le_mul_of_nonneg_right he ha]

theorem exact_witness {w v d : I → ℝ} {m a e : ℝ}
    (hw : share w) (hv : share v) (hd : ∀ i, m ≤ d i)
    (ha : 0 ≤ a) (he : change w v ≤ e)
    (hit : mean v d = bound w d m a e) :
    share v ∧ change w v ≤ e ∧ ∀ u, share u → change w u ≤ e → mean v d ≤ mean u d := by
  refine ⟨hv, he, ?_⟩
  intro u hu hu'
  rw [hit]
  exact all_mixtures hw hu hd ha hu'

theorem safe_radius {w d : I → ℝ} {m a e : ℝ}
    (hw : share w) (hd : ∀ i, m ≤ d i) (ha : 0 < a)
    (root : bound w d m a e = 0)
    (u : I → ℝ) (hu : share u) (inside : change w u < e) : 0 < mean u d := by
  have H := all_mixtures hw hu hd ha.le (le_refl (change w u))
  unfold bound at root H
  linarith [mul_lt_mul_of_pos_left inside ha]

theorem first_loss {w v d : I → ℝ} {m a e : ℝ}
    (hw : share w) (hv : share v) (hd : ∀ i, m ≤ d i) (ha : 0 < a)
    (root : bound w d m a e = 0)
    (hit : mean v d = 0) (he : change w v = e) :
    share v ∧ mean v d ≤ 0 ∧ ∀ u, share u → mean u d ≤ 0 → change w v ≤ change w u := by
  refine ⟨hv, hit.le, ?_⟩
  intro u hu bad
  rw [he]
  exact le_of_not_gt (fun h => not_lt.mpr bad (safe_radius hw hd ha root u hu h))

end
end EquiSymbol.ReadingSwitch
