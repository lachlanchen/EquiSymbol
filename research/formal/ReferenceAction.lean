import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A visible A and B stand for actions in opposite orders. The observations are
always A minus B. The nuisance b need only be shared on this one question.
The action difference t is never observed. This file proves an identification
interval and its minimax interpretation, conditional on two error budgets.
-/

namespace EquiSymbol.ReferenceAction

noncomputable section

def margin (x y : ℝ) := (x-y)/2
def radius (a c : ℝ) := (a+c)/2

def fits (x y a c t : ℝ) : Prop :=
  ∃ b u v : ℝ, x = t+b+u ∧ y = -t+b+v ∧
    -a ≤ u ∧ u ≤ a ∧ -c ≤ v ∧ v ≤ c

theorem one_order_unidentified (x t : ℝ) : ∃ b : ℝ, x = t+b := by
  exact ⟨x-t,by ring⟩

theorem same_bias (x y b : ℝ) :
    margin (x+b) (y+b) = margin x y := by
  unfold margin
  ring

theorem recovers (t b : ℝ) : margin (t+b) (-t+b) = t := by
  unfold margin
  ring

theorem error_range {x y a c t : ℝ} (h : fits x y a c t) :
    margin x y - radius a c ≤ t ∧ t ≤ margin x y + radius a c := by
  obtain ⟨b,u,v,hx,hy,ua,au,vc,cv⟩ := h
  unfold margin radius
  constructor <;> linarith

/-- The full uncertainty interval is attainable, even for different error budgets. -/
theorem identified {x y a c t : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c) :
    fits x y a c t ↔
    margin x y - radius a c ≤ t ∧ t ≤ margin x y + radius a c := by
  refine ⟨error_range,?_⟩
  intro h
  unfold margin radius at h
  obtain ⟨l,r⟩ := h
  -- Need u - v = x - y - 2*t. Saturate at a if v cannot take all the error.
  by_cases z : x-y-2*t+c ≤ a
  · exact ⟨y+t-c, x-y-2*t+c, c, by ring, by ring, by linarith, z,
        by linarith, le_rfl⟩
  · exact ⟨x-t-a, a, a-x+y+2*t, by ring, by ring, by linarith, le_rfl,
        by linarith, by linarith⟩

theorem always_book {x y a c : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c) :
    (∀ t, fits x y a c t → 0 < t) ↔ radius a c < margin x y := by
  constructor
  · intro h
    have p : 0 ≤ radius a c := by unfold radius; linarith
    have z := h (margin x y - radius a c)
      ((identified ha hc).2 ⟨le_rfl, by linarith⟩)
    linarith
  · intro h t ht
    exact lt_of_lt_of_le (by linarith) (error_range ht).1

theorem always_ordinary {x y a c : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c) :
    (∀ t, fits x y a c t → t ≤ 0) ↔ margin x y ≤ -radius a c := by
  constructor
  · intro h
    have p : 0 ≤ radius a c := by unfold radius; linarith
    have z := h (margin x y + radius a c)
      ((identified ha hc).2 ⟨by linarith, le_rfl⟩)
    linarith
  · intro h t ht
    exact le_trans (error_range ht).2 (by linarith)

def protects (x y a c z r : ℝ) :=
  ∀ t, fits x y a c t → z-r ≤ t ∧ t ≤ z+r

theorem attainable (x y a c : ℝ) :
    protects x y a c (margin x y) (radius a c) := by
  exact fun _ h => error_range h

theorem minimax {x y a c z r : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c)
    (h : protects x y a c z r) : radius a c ≤ r ∧
    (r = radius a c → z = margin x y) := by
  have p : 0 ≤ radius a c := by unfold radius; linarith
  have l := (h (margin x y - radius a c)
    ((identified ha hc).2 ⟨le_rfl, by linarith⟩)).1
  have u := (h (margin x y + radius a c)
    ((identified ha hc).2 ⟨by linarith, le_rfl⟩)).2
  exact ⟨by linarith,fun _ => by linarith⟩

/-- An action can have either sign under the same two observations if the order
dependence is unrestricted. The nuisance alone cannot account for that ambiguity. -/
theorem unbounded_errors (x y t : ℝ) :
    ∃ a c : ℝ, 0 ≤ a ∧ 0 ≤ c ∧ fits x y a c t := by
  refine ⟨|x-t|,|y+t|,abs_nonneg _,abs_nonneg _,0,x-t,y+t,by ring,by ring,?_⟩
  exact ⟨neg_abs_le _,le_abs_self _,neg_abs_le _,le_abs_self _⟩

end
end EquiSymbol.ReferenceAction
