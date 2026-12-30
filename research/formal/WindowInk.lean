import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Reassembling a line with overlapping windows. Include the state for a
literal alongside the addresses. The collapse map retains that state.
The kernels below may already be restricted to the observed next mark. -/
noncomputable section
open Finset
namespace EquiSymbol.WindowInk

variable {V H : Type} [Fintype V] [Fintype H] [DecidableEq H]

def pool (f : V → H) (p : V → ℝ) (h : H) : ℝ :=
  ∑ i, if f i = h then p i else 0

def update {I : Type} [Fintype I] (p : I → ℝ) (k : I → I → ℝ) (j : I) :=
  ∑ i, p i * k i j

def aligned (f : V → H) (u : V → V → ℝ) (k : H → H → ℝ) : Prop :=
  ∀ i, pool f (u i) = k (f i)

theorem volume (f : V → H) (p : V → ℝ) :
    ∑ j, pool f p j = ∑ i, p i := by
  unfold pool
  rw [sum_comm]
  simp

theorem integrate (f : V → H) (p : V → ℝ) (a : H → ℝ) :
    ∑ j, pool f p j * a j = ∑ i, p i * a (f i) := by
  unfold pool
  simp only [sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  simp

theorem filter (f : V → H) (p : V → ℝ) (u : V → V → ℝ) (k : H → H → ℝ)
    (h : aligned f u k) :
    pool f (update p u) = update (pool f p) k := by
  funext j
  change (∑ z, if f z = j then ∑ i, p i * u i z else 0) =
    ∑ t, pool f p t * k t j
  rw [integrate f p (fun t => k t j)]
  have one (z : V) : (if f z = j then ∑ i, p i * u i z else 0) =
      ∑ i, p i * (if f z = j then u i z else 0) := by
    split <;> simp_all only [ite_true, ite_false, mul_zero, sum_const_zero]
  simp_rw [one]
  rw [sum_comm]
  refine sum_congr rfl ?_
  intro i _
  rw [← mul_sum]
  exact congrArg (fun a : ℝ => p i * a) (congrFun (h i) j)

theorem same_likelihood (f : V → H) (p : V → ℝ) (u : V → V → ℝ) (k : H → H → ℝ)
    (h : aligned f u k) :
    ∑ i, update p u i = ∑ j, update (pool f p) k j := by
  rw [← filter f p u k h, volume]

theorem same_posterior (f : V → H) (p : V → ℝ) (u : V → V → ℝ) (k : H → H → ℝ)
    (h : aligned f u k) (z : ℝ) :
    pool f (fun i => update p u i / z) =
      fun j => update (pool f p) k j / z := by
  rw [← filter f p u k h]
  funext j
  simp only [pool, sum_div]
  refine sum_congr rfl ?_
  intro i _
  by_cases a : f i = j <;> simp [a]

/-- A literal or a forced reset is covered by a zero continuation rate. -/
def advance {I : Type} [DecidableEq I] (a : I → ℝ) (next : I → I)
    (fresh showInk : I → ℝ) (i j : I) :=
  ((if next i = j then a i else 0) + (1 - a i) * fresh j) * showInk j

omit [Fintype H] in
theorem seam [DecidableEq V] (f : V → H) (a : H → ℝ) (nv : V → V)
    (nh : H → H) (fresh : V → ℝ) (visible : H → ℝ)
    (step : ∀ i, f (nv i) = nh (f i)) :
    aligned f (advance (a ∘ f) nv fresh (visible ∘ f))
      (advance a nh (pool f fresh) visible) := by
  intro i
  funext j
  unfold pool advance
  have one (v : V) :
      (if f v = j then
        ((if nv i = v then (a ∘ f) i else 0) + (1 - (a ∘ f) i) * fresh v) *
          (visible ∘ f) v else 0) =
      (if nv i = v then (if f (nv i) = j then a (f i) else 0) * visible j else 0) +
        ((1 - a (f i)) * (if f v = j then fresh v else 0)) * visible j := by
    by_cases t : nv i = v
    · subst v
      by_cases e : f (nv i) = j <;> simp [e, add_mul]
    · by_cases e : f v = j <;> simp [t, e]
  simp_rw [one, sum_add_distrib]
  simp only [sum_ite_eq, mem_univ, if_true, step]
  rw [← sum_mul, ← mul_sum, add_mul]

/-- Choosing one representative view per position preserves its mass. -/
theorem owned (f : V → H) (select : H → V) (a : H → ℝ)
    (h : ∀ j, f (select j) = j) [DecidableEq V] :
    pool f (fun i => ∑ j, if select j = i then a j else 0) = a := by
  funext j
  unfold pool
  rw [show (fun i => if f i = j then ∑ r, if select r = i then a r else 0 else 0)
     = (fun i => ∑ r, if select r = i then if r = j then a r else 0 else 0) by
        funext i
        by_cases e : f i = j
        · rw [if_pos e]
          refine sum_congr rfl ?_
          intro r _
          by_cases b : select r = i
          · have u := h r
            rw [b, e] at u
            simp [b, u.symm]
          · simp [b]
        · rw [if_neg e, eq_comm]
          refine sum_eq_zero ?_
          intro r _
          by_cases b : select r = i
          · have u := h r
            rw [b] at u
            have v : r ≠ j := by rw [← u]; exact e
            simp [v]
          · simp [b]]
  rw [sum_comm]
  simp

/-- Equality of the total score for every finite response, including stop.
Kernels may differ at every observed prefix. -/
theorem all_steps (f : V → H) (p : V → ℝ)
    (ks : List ((V → V → ℝ) × (H → H → ℝ)))
    (h : ∀ pair ∈ ks, aligned f pair.1 pair.2) :
    pool f (ks.foldl (fun q pair => update q pair.1) p) =
      ks.foldl (fun q pair => update q pair.2) (pool f p) := by
  induction ks generalizing p with
  | nil => rfl
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun b hb => h b (List.mem_cons_of_mem a hb))]
    rw [filter f p a.1 a.2 (h a (List.mem_cons_self ..))]

end EquiSymbol.WindowInk
