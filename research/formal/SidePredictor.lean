import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Two axes of one optical mark. The Walsh matrices are evaluated numerically
in the camera. The statements here hold for any two orthonormal frames.
-/

noncomputable section
namespace EquiSymbol.SidePredictor

variable {I J : Type} [Fintype I] [Fintype J]

theorem tensorInner (a b : I → ℝ) (u v : J → ℝ) :
    (∑ i, ∑ j, (a i * u j) * (b i * v j)) =
    (∑ i, a i * b i) * (∑ j, u j * v j) := by
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem pairOrthogonal [DecidableEq I] [DecidableEq J]
    (a : I → I → ℝ) (b : J → J → ℝ)
    (h : ∀ r s, (∑ i, a r i * a s i) = if r = s then 1 else 0)
    (g : ∀ r s, (∑ i, b r i * b s i) = if r = s then 1 else 0)
    (r s : I) (u v : J) :
    (∑ i, ∑ j, (a r i * b u j) * (a s i * b v j)) =
      if (r,u) = (s,v) then 1 else 0 := by
  rw [tensorInner, h, g]
  by_cases x : r = s <;> by_cases y : u = v <;> simp [x, y]

theorem channel (a w : I → ℝ) (b z : J → ℝ) :
    (∑ i, ∑ j, (a i * b j) * (w i * z j)) =
    (∑ i, a i * w i) * (∑ j, b j * z j) := tensorInner a w b z

theorem rankOne (x y u v : ℝ) :
    (x*u)*(y*v) = (x*v)*(y*u) := by ring

theorem strictRestriction {a b c d : ℝ}
    (rank : a*d=b*c) (ha : 1/2<a) (hd : 1/2<d)
    (hb : |b|<1/2) (hc : |c|<1/2) : False := by
  have h1 : ((1:ℝ)/2)*(1/2)<a*d :=
    by nlinarith [mul_pos (sub_pos.mpr ha) (sub_pos.mpr hd)]
  have h2 : |b| * |c| ≤ ((1:ℝ)/2)*(1/2) :=
    mul_le_mul hb.le hc.le (abs_nonneg _) (by linarith [abs_nonneg b])
  rw [rank] at h1
  rw [← abs_mul] at h2
  exact (not_lt_of_ge ((le_abs_self _).trans h2)) h1

def context {n : ℕ} (k : Fin n) {S A B : Type}
    (left : ((i : Fin n) → i < k → S) → A)
    (right : ((i : Fin n) → k < i → S) → B) (x : Fin n → S) :=
  (left (fun i _ => x i), right (fun i _ => x i))

theorem noSelf {n : ℕ} (k : Fin n) {S A B Z : Type}
    (left : ((i : Fin n) → i < k → S) → A)
    (right : ((i : Fin n) → k < i → S) → B)
    (bridge : A × B → Z) (x y : Fin n → S) (h : ∀ i, i ≠ k → x i = y i) :
    bridge (context k left right x) = bridge (context k left right y) := by
  have e : (fun i (_ : i < k) => x i) = (fun i (_ : i < k) => y i) :=
    funext fun i => funext fun hi => h i (ne_of_lt hi)
  have f : (fun i (_ : k < i) => x i) = (fun i (_ : k < i) => y i) :=
    funext fun i => funext fun hi => h i (ne_of_gt hi)
  unfold context
  rw [e, f]

theorem safeRemoval {a b c limit : ℤ}
    (gap : limit < a) (nonneg : 0 ≤ b) (cap : c ≤ limit) :
    c < a + b := by linarith

theorem allMinima {S : Type} (a b : S → ℤ) (base : S) (limit : ℤ)
    (zero : a base = 0) (nonneg : ∀ j, 0 ≤ b j) (bound : b base ≤ limit)
    (x : S) :
    (∀ j, a x+b x ≤ a j+b j) ↔
    a x ≤ limit ∧ (∀ j, a j ≤ limit → a x+b x ≤ a j+b j) := by
  constructor
  · intro h
    exact ⟨by linarith [h base,nonneg x], fun j _ => h j⟩
  · rintro ⟨_,h⟩ j
    by_cases le : a j ≤ limit
    · exact h j le
    · exact (h base (by linarith [nonneg base])).trans
        (by linarith [safeRemoval (lt_of_not_ge le) (nonneg j) bound])

theorem stableOrder {a b x y e : ℝ} (gap : a+2*e<b)
    (lo : x-a ≤ e) (hi : b-y ≤ e) : x < y := by linarith

end EquiSymbol.SidePredictor
