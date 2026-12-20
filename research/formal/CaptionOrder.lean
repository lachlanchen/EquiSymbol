import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Linear integration of order over unobserved mentions, and joint copying. -/
noncomputable section
namespace EquiSymbol.CaptionOrder

structure Mark where
  d : ℝ
  c : ℝ

def D : List Mark → ℝ
  | [] => 0
  | x :: tail => x.d + D tail

def C : List Mark → ℝ
  | [] => 0
  | x :: tail => x.c + C tail

/-- Sum the full first-by-second table of outer products. In each
row, include the entries to its right and half the diagonal. -/
def table : List Mark → ℝ
  | [] => 0
  | x :: tail => x.d * (C tail + x.c/2) + table tail

def swap (x : Mark) : Mark := ⟨x.c,x.d⟩

def running (p : ℝ) : List Mark → ℝ
  | [] => 0
  | x :: tail => (p + x.d/2)*x.c + running (p + x.d) tail

theorem linear (p : ℝ) (xs : List Mark) :
    running p xs = p*C xs + table xs := by
  induction xs generalizing p with
  | nil => simp [running,C,table]
  | cons x xs ih =>
    rw [running, ih, C, table]
    ring

theorem exact (xs : List Mark) : running 0 xs = table xs := by
  rw [linear, zero_mul, zero_add]

theorem reversed_total (xs : List Mark) : C (xs.map swap) = D xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons, C, ih, D]
    rfl

theorem complement (xs : List Mark) :
    table xs + table (xs.map swap) = D xs * C xs := by
  induction xs with
  | nil => simp [table,D,C]
  | cons x xs ih =>
    rw [List.map_cons, table, table, reversed_total, D, C]
    have eq : (swap x).d=x.c := rfl
    have eq' : (swap x).c=x.d := rfl
    rw [eq, eq']
    linarith

def positive (xs : List Mark) := ∀ x ∈ xs, 0 ≤ x.d ∧ 0 ≤ x.c

theorem nonneg (xs : List Mark) (h : positive xs) :
    0 ≤ table xs ∧ 0 ≤ C xs := by
  induction xs with
  | nil => exact ⟨le_rfl, le_rfl⟩
  | cons x xs ih =>
    have x0 := h x (List.mem_cons_self _ _)
    have t0 := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    rw [table, C]
    exact ⟨add_nonneg (mul_nonneg x0.1 (add_nonneg t0.2 (div_nonneg x0.2 (by linarith)))) t0.1,
           add_nonneg x0.2 t0.2⟩

theorem probability (xs : List Mark) (h : positive xs) (hd : D xs=1) (hc : C xs=1) :
    0 ≤ running 0 xs ∧ running 0 xs ≤ 1 := by
  have good : positive (xs.map swap) := by
    intro y hy
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hy
    exact ⟨(h x hx).2,(h x hx).1⟩
  have eq := complement xs
  rw [hd,hc] at eq
  rw [exact]
  exact ⟨(nonneg xs h).1, by linarith [(nonneg _ good).1]⟩

def first (f r : ℝ) := (1-r)*f + r*(1-f)

theorem normalized (xs : List Mark) (hd : D xs=1) (hc : C xs=1) (p r : ℝ) :
    p*first (running 0 xs) r + p*first (running 0 (xs.map swap)) r = p := by
  have eq := complement xs
  rw [hd,hc] at eq
  rw [exact, exact, show table (xs.map swap)=1-table xs by linarith]
  unfold first
  ring

theorem contrast (f r : ℝ) :
    first f r - (1 - first f r) = (1 - 2*r)*(2*f - 1) := by
  unfold first
  ring

theorem reverse (f r : ℝ) :
    first f (1-r)=1-first f r := by unfold first; ring

theorem ambiguous (f r : ℝ) :
    first (1-f) (1-r)=first f r := by unfold first; ring

/-- Ordering the two mentions and ordering the replies are distinct.
Evidence for which mention comes first has no effect at r = 1/2. -/
theorem uncertain (f : ℝ) : first f (1/2)=1/2 := by unfold first; ring

variable {I : Type} [Fintype I]

/-- Two draws with the same marginal address distribution can disagree.
Returning both units from one draw instead couples the two addresses. -/
theorem disagreement (p : I → ℝ) (h : ∑ i, p i=1) :
    1-(∑ i, p i*p i) = ∑ i, p i*(1-p i) := by
  simp_rw [mul_sub, mul_one]
  rw [Finset.sum_sub_distrib, h]

theorem advantage (p : I → ℝ) (h : ∑ i, p i=1)
    (valid : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (j : I) (hit : 0 < p j ∧ p j < 1) :
    (∑ i, p i*p i) < 1 := by
  apply sub_pos.mp
  rw [disagreement p h]
  exact Finset.sum_pos' (fun i _ => mul_nonneg (valid i).1 (sub_nonneg.mpr (valid i).2))
          ⟨j, Finset.mem_univ j, mul_pos hit.1 (sub_pos.mpr hit.2)⟩

end EquiSymbol.CaptionOrder
