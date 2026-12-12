import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! A limit on exact geometric compression, and an equality usable at inference. -/
noncomputable section
namespace EquiSymbol.Dimension

open scoped BigOperators
variable {A D K : Type} [Fintype A] [Fintype D] [Fintype K]

def sq (x y : D → ℝ) : ℝ := ∑ t, (x t - y t)^2

def dot (x y : D → ℝ) : ℝ := ∑ t, x t * y t

def liftPoint (x : D → ℝ) : Option D → ℝ
  | none => 1
  | some t => x t

theorem polarization (x y : D → ℝ) :
    sq x y = dot x x + dot y y - 2*dot x y := by
  unfold sq dot
  rw [← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro t _
  ring

theorem flat_sum (v : A → D → ℝ) (c : A → ℝ)
    (hc : ∑ j, c j = 0) (hv : ∀ t, ∑ j, c j * v j t = 0) (x : D → ℝ) :
    ∑ j, c j * sq x (v j) = ∑ j, c j * dot (v j) (v j) := by
  have h : ∑ j, c j * dot x (v j) = 0 := by
    simp only [dot,Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero ?_
    intro t _
    simp_rw [mul_left_comm (c _) (x t)]
    rw [← Finset.mul_sum,hv,mul_zero]
  simp_rw [polarization,mul_sub,mul_add,mul_left_comm (c _) (2:ℝ)]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum,h,hc]
  ring

theorem equal_sum [DecidableEq A] (v : A → D → ℝ) (c : A → ℝ) (r : ℝ)
    (hc : ∑ j, c j = 0) (heq : ∀ i j, i ≠ j → sq (v i) (v j) = r) (i : A) :
    ∑ j, c j * sq (v i) (v j) = -(c i*r) := by
  have t (j : A) : c j * sq (v i) (v j) = c j*r - if i = j then c j*r else 0 := by
    by_cases e : i = j
    · subst j
      simp [sq]
    · rw [heq i j e, if_neg e, sub_zero]
  simp_rw [t]
  rw [Finset.sum_sub_distrib,← Finset.sum_mul,hc,Fintype.sum_ite_eq,zero_mul,zero_sub]

/-- One more homogeneous coordinate suffices to certify linear independence,
    even without equal norms or a prescribed centre. -/
theorem independent (v : A → D → ℝ) (r : ℝ) (positive : 0 < r)
    (heq : ∀ i j, i ≠ j → sq (v i) (v j) = r) :
    LinearIndependent ℝ (fun i => liftPoint (v i)) := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c zero i
  have hc : ∑ j, c j = 0 := by
    simpa [Finset.sum_apply,liftPoint] using congrFun zero none
  have hv (t : D) : ∑ j, c j * v j t = 0 := by
    simpa [Finset.sum_apply,liftPoint] using congrFun zero (some t)
  have constant (j : A) : c j = c i := by
    have comp (k : A) : -(c k*r) = ∑ j, c j * dot (v j) (v j) :=
      (equal_sum v c r hc heq k).symm.trans (flat_sum v c hc hv (v k))
    exact mul_right_cancel₀ positive.ne' (neg_inj.mp ((comp j).trans (comp i).symm))
  have same : ∑ j, c j = ∑ _ : A, c i :=
    Finset.sum_congr rfl fun j _ => constant j
  haveI : Nonempty A := ⟨i⟩
  rw [same, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hc
  exact (mul_eq_zero.mp hc).resolve_left (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)

/-- A strict pairwise equidistant code dictionary with N entries needs
    at least N − 1 real coordinates. The decoder embeddings need not have
    the physical alphabet's geometry. -/
theorem cardinal_bound (v : A → D → ℝ) (r : ℝ) (h : 0 < r)
    (heq : ∀ i j, i ≠ j → sq (v i) (v j) = r) :
    Fintype.card A ≤ Fintype.card D + 1 := by
  simpa only [FiniteDimensional.finrank_pi,Fintype.card_option]
    using (independent v r h heq).fintype_card_le_finrank

theorem no_flat_realization (v : Fin 16384 → Fin 640 → ℝ) (r : ℝ) (h : 0 < r) :
    ¬ (∀ i j, i ≠ j → sq (v i) (v j) = r) := by
  intro heq
  have no := cardinal_bound v r h heq
  rw [Fintype.card_fin,Fintype.card_fin] at no
  omega

omit [Fintype A] in
/-- The low-rank readout can contract the context vector first. This
    computes the same real logits for all symbols, including ties. -/
theorem score_without_materializing (a : A → K → ℝ) (u : K → D → ℝ)
    (h : D → ℝ) (i : A) :
    dot (fun d => ∑ k, a i k * u k d) h = dot (a i) (fun k => dot (u k) h) := by
  simp only [dot,Finset.sum_mul,Finset.mul_sum,mul_assoc]
  rw [Finset.sum_comm]

theorem tail_saves (rare width rank : ℕ) (hr : rank < width)
    (h : width*rank < rare*(width-rank)) :
    rare*rank+width*rank < rare*width := by
  have hsub : rare*rank ≤ rare*width := Nat.mul_le_mul_left rare hr.le
  rw [Nat.mul_sub] at h
  omega

theorem actual_saving :
    16384 * 640 - (4096 * 640 + 12288 * 320 + 320 * 640) = 3727360 := by decide

end EquiSymbol.Dimension
