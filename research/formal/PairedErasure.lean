import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Two questions, two masks. Rows are questions and the own masks are diagonal.
These facts concern the contrast on the recorded responses, not internal causality. -/
namespace EquiSymbol.PairedErasure

open Finset
noncomputable section

def effect (a b c d : ℝ) := (b+c-a-d)/2

theorem additive_invariance (a b c d r s x y : ℝ) :
    effect (a+r+x) (b+r+y) (c+s+x) (d+s+y) = effect a b c d := by
  unfold effect
  ring

theorem no_interaction_iff (a b c d : ℝ) :
    effect a b c d = 0 ↔ ∃ r s x y : ℝ, a=r+x ∧ b=r+y ∧ c=s+x ∧ d=s+y := by
  constructor
  · intro h
    unfold effect at h
    exact ⟨0,c-a,a,b,by ring,by ring,by ring,by linarith⟩
  · rintro ⟨r,s,x,y,rfl,rfl,rfl,rfl⟩
    unfold effect
    ring

/-- A linear contrast vanishing on all additive tables, scaled to give +1 on
    fully reciprocal losses, is determined on every real response table. -/
theorem unique (u v w z : ℝ)
    (h : ∀ r s x y : ℝ, u*(r+x)+v*(r+y)+w*(s+x)+z*(s+y)=0)
    (hscale : v+w=1) (a b c d : ℝ) :
    u*a+v*b+w*c+z*d = effect a b c d := by
  have h1 := h 1 0 0 0
  have h2 := h 0 1 0 0
  have h3 := h 0 0 1 0
  have hu : u = -1/2 := by linarith
  have hv : v = 1/2 := by linarith
  have hw : w = 1/2 := by linarith
  have hz : z = -1/2 := by linarith
  rw [hu,hv,hw,hz]
  unfold effect
  ring

def bit (x : ℝ) := x=0 ∨ x=1

/-- Multiplication of the four binary conditions is an indicator of reciprocity. -/
def both (a b c d : ℝ) := (1-a)*b*c*(1-d)

theorem single (a b c d : ℝ) (ha : bit a) (hb : bit b) (hc : bit c) (hd : bit d) :
    2*effect a b c d - 1 ≤ both a b c d := by
  rcases ha with rfl|rfl <;> rcases hb with rfl|rfl <;>
    rcases hc with rfl|rfl <;> rcases hd with rfl|rfl <;>
    unfold effect both <;> linarith

/-- A mean contrast above 1/2 forces some fully reciprocal receipts.
    The bound is sharp for any mixture of the two tables below. -/
theorem necessary {I : Type} [Fintype I] (a b c d : I → ℝ)
    (h : ∀ i, bit (a i) ∧ bit (b i) ∧ bit (c i) ∧ bit (d i)) :
    2*(∑ i, effect (a i) (b i) (c i) (d i)) - (Fintype.card I : ℝ) ≤
    ∑ i, both (a i) (b i) (c i) (d i) := by
  have t := sum_le_sum (s:=univ) (fun i _ =>
    single _ _ _ _ (h i).1 (h i).2.1 (h i).2.2.1 (h i).2.2.2)
  simpa [sum_sub_distrib, ← mul_sum] using t

theorem sharp (p : ℝ) :
    2*(p*effect 0 1 1 0 + (1-p)*effect 0 1 0 0)-1 =
    p*both 0 1 1 0 + (1-p)*both 0 1 0 0 := by
  unfold effect both
  ring

end
end EquiSymbol.PairedErasure
