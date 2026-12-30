import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
E indexes successive occurrences of the same unfamiliar picture.
T indexes cuts in the stream. In the wire format A e t is 1 precisely when e
crosses t. The dual bound works for nonuniform capacities and demands too.
No assumption about the cut optimiser enters this proof.
-/
namespace EquiSymbol.SignRegister
open Finset
variable {E T : Type} [Fintype E] [Fintype T]

def load (A : E → T → ℤ) (x : E → ℤ) (t : T) := ∑ e, A e t * x e
def rent (A : E → T → ℤ) (p : T → ℤ) (e : E) := ∑ t, A e t * p t
def saved (w x : E → ℤ) := ∑ e, w e * x e
def budget (C p : T → ℤ) (z : E → ℤ) := (∑ t, C t * p t) + ∑ e, z e

def feasible (A : E → T → ℤ) (C : T → ℤ) (x : E → ℤ) : Prop :=
  (∀ e, 0 ≤ x e ∧ x e ≤ 1) ∧ ∀ t, load A x t ≤ C t

theorem rent_sum (A : E → T → ℤ) (p : T → ℤ) (x : E → ℤ) :
    (∑ e, rent A p e * x e) = ∑ t, load A x t * p t := by
  simp only [rent, load, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun t _ => sum_congr rfl fun e _ => by ring

theorem gap (A : E → T → ℤ) (C p : T → ℤ) (z w x : E → ℤ) :
    budget C p z - saved w x =
      (∑ t, (C t - load A x t) * p t) +
      (∑ e, (z e * (1 - x e) + (rent A p e + z e - w e) * x e)) := by
  simp only [budget, saved, sub_mul, add_mul, mul_sub, mul_one,
    sum_add_distrib, sum_sub_distrib]
  rw [rent_sum]
  ring

theorem weak_dual (A : E → T → ℤ) (C p : T → ℤ) (z w x : E → ℤ)
    (hp : ∀ t, 0 ≤ p t) (hz : ∀ e, 0 ≤ z e)
    (hw : ∀ e, w e ≤ rent A p e + z e) (hx : feasible A C x) :
    saved w x ≤ budget C p z := by
  apply sub_nonneg.mp
  rw [gap A]
  apply add_nonneg
  · exact sum_nonneg fun t _ => mul_nonneg (sub_nonneg.mpr (hx.2 t)) (hp t)
  · exact sum_nonneg fun e _ => add_nonneg
      (mul_nonneg (hz e) (sub_nonneg.mpr (hx.1 e).2))
      (mul_nonneg (sub_nonneg.mpr (hw e)) (hx.1 e).1)

def premium (A : E → T → ℤ) (w : E → ℤ) (p : T → ℤ) (e : E) :=
  max 0 (w e - rent A p e)

theorem upper_certificate (A : E → T → ℤ) (C p : T → ℤ) (w x : E → ℤ)
    (hp : ∀ t, 0 ≤ p t) (hx : feasible A C x) :
    saved w x ≤ budget C p (premium A w p) := by
  apply weak_dual A C p _ w x hp _ _ hx
  · exact fun _ => le_max_left _ _
  · intro e
    exact sub_le_iff_le_add'.mp (le_max_right 0 (w e - rent A p e))

theorem certified_optimum (A : E → T → ℤ) (C p : T → ℤ) (w x : E → ℤ)
    (hp : ∀ t, 0 ≤ p t) (hx : feasible A C x)
    (exactPrice : saved w x = budget C p (premium A w p)) :
    feasible A C x ∧ ∀ y : E → ℤ, feasible A C y → saved w y ≤ saved w x := by
  exact ⟨hx, fun y hy => (upper_certificate A C p w y hp hy).trans_eq exactPrice.symm⟩

theorem actual_bytes (A : E → T → ℤ) (C p : T → ℤ) (w x : E → ℤ)
    (hp : ∀ t, 0 ≤ p t) (hx : feasible A C x)
    (cert : saved w x = budget C p (premium A w p)) (header literals : ℤ)
    (y : E → ℤ) (hy : feasible A C y) :
    header + (literals - saved w x) ≤ header + (literals - saved w y) := by
  exact add_le_add_left (sub_le_sub_left
    ((certified_optimum A C p w x hp hx cert).2 y hy) _) _

end EquiSymbol.SignRegister
