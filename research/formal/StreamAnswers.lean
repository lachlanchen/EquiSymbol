import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
A page supplies the finite set K of physical addresses. At one named
prefix ending in a, x and y are the blank and active masses. Its children
receive disjoint arrivals, one for each possible next address. Staying at a
without passing through blank is a continuation, never a second arrival.
This accounts for the upper bounds in radial/stream_answers.py.
-/

noncomputable section
namespace EquiSymbol.Answers
open scoped BigOperators
variable {K : Type} [Fintype K] [DecidableEq K]

def child (p : K → ℝ) (last : K) (x y : ℝ) (k : K) :=
  (x + if k = last then 0 else y) * p k

theorem outgoing (p : K → ℝ) (a : K) (x y : ℝ) :
    ∑ k, child p a x y k = (x+y)*(∑ k, p k) - y*p a := by
  have h (k : K) : child p a x y k =
      (x+y)*p k - if k = a then y*p a else 0 := by
    by_cases eq : k = a
    · subst k; simp [child]; ring
    · simp [child,eq]
  simp [h, Finset.sum_sub_distrib, Finset.mul_sum]

theorem balance (p : K → ℝ) (a : K) (x y d enter : ℝ)
    (unit : d + ∑ k, p k = 1) :
    (x+y)*d + (enter+y*p a) + ∑ k, child p a x y k = x+y+enter := by
  rw [outgoing]
  linear_combination (x+y) * unit

def arrived (x y enter : ℕ → ℝ) (T : ℕ) :=
  x 0 + y 0 + ∑ t ∈ Finset.range T, enter t

theorem partition (x y d enter : ℕ → ℝ) (p : ℕ → K → ℝ) (a : K)
    (unit : ∀ t, d t + ∑ k, p t k = 1)
    (quiet : ∀ t, x (t+1) = (x t + y t) * d t)
    (live : ∀ t, y (t+1) = enter t + y t * p t a)
    (T : ℕ) :
    x T + y T + ∑ k, ∑ t ∈ Finset.range T, child (p t) a (x t) (y t) k =
      arrived x y enter T := by
  unfold arrived
  rw [Finset.sum_comm]
  induction T with
  | zero => simp
  | succ t ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, quiet,live]
    linarith [balance (p t) a (x t) (y t) (d t) (enter t) (unit t)]

theorem child_bound (x y d enter : ℕ → ℝ) (p : ℕ → K → ℝ) (a u : K)
    (unit : ∀ t, d t + ∑ k, p t k = 1)
    (quiet : ∀ t, x (t+1) = (x t + y t) * d t)
    (live : ∀ t, y (t+1) = enter t + y t * p t a)
    (hx : ∀ t, 0 ≤ x t) (hy : ∀ t, 0 ≤ y t) (hp : ∀ t k, 0 ≤ p t k) (T : ℕ) :
    x T + y T + ∑ t ∈ Finset.range T, child (p t) a (x t) (y t) u ≤
      arrived x y enter T := by
  rw [← partition x y d enter p a unit quiet live T]
  apply add_le_add_left
  refine Finset.single_le_sum (f := fun k => ∑ t ∈ Finset.range T, child (p t) a (x t) (y t) k)
    (fun k _ => ?_) (Finset.mem_univ u)
  refine Finset.sum_nonneg fun t _ => ?_
  unfold child
  refine mul_nonneg (add_nonneg (hx t) ?_) (hp t k)
  split <;> first | exact le_rfl | exact hy t

/-- Split the root's null mass into no reply and entire-column reply. -/
theorem silent_split (b w empty col : ℕ → ℝ) (eb : empty 0 = 1) (cw : col 0 = 0)
    (hb : ∀ t, empty (t+1) = empty t * b t)
    (hw : ∀ t, col (t+1) = col t * (b t + w t) + empty t * w t) (T : ℕ) :
    empty T + col T = ∏ t ∈ Finset.range T, (b t + w t) := by
  induction T with
  | zero => simp [eb,cw]
  | succ t ih =>
    rw [Finset.prod_range_succ, ← ih,hb,hw]
    ring

/-- Prefix mass consists of exact mass and disjoint child subtrees. -/
def cone (term : List K → ℝ) : ℕ → List K → ℝ
 | 0, a => term a
 | t+1, a => term a + ∑ k : K, cone term t (a ++ [k])

omit [DecidableEq K] in
theorem cone_nonneg (term : List K → ℝ) (h : ∀ a, 0 ≤ term a) (t : ℕ) (a : List K) :
    0 ≤ cone term t a := by
  induction t generalizing a with
  | zero => exact h a
  | succ n ih =>
    rw [cone]
    exact add_nonneg (h a) (Finset.sum_nonneg fun _ _ => ih _)

omit [DecidableEq K] in
theorem completed_bound (term : List K → ℝ) (h : ∀ a, 0 ≤ term a)
    (t : ℕ) (pre rest : List K) (length : rest.length ≤ t) :
    term (pre ++ rest) ≤ cone term t pre := by
  induction t generalizing pre rest with
  | zero =>
    have : rest = [] := List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero length)
    simp [this,cone]
  | succ t ih =>
    rw [cone]
    cases rest with
    | nil =>
      simp only [List.append_nil]
      exact le_add_of_nonneg_right
        (Finset.sum_nonneg fun k _ => cone_nonneg term h _ _)
    | cons a tail =>
      have le := ih (pre ++ [a]) tail (Nat.le_of_succ_le_succ length)
      simp only [List.append_assoc,List.singleton_append] at le
      exact le_trans le (le_trans
        (Finset.single_le_sum (f := fun k : K => cone term t (pre ++ [k]))
          (fun k _ => cone_nonneg term h _ _) (Finset.mem_univ a))
        (le_add_of_nonneg_left (h pre)))

/- Local conservation suffices to recover the whole prefix mass.
The depth n is the largest number of possible additional events. -/
omit [DecidableEq K] in
theorem tree_from_local (term enter : List K → ℝ) (T : ℕ)
    (boundary : ∀ a, List.length a = T → enter a = term a)
    (localStep : ∀ a, List.length a < T →
      enter a = term a + ∑ k : K, enter (a ++ [k]))
    (a : List K) (n : ℕ) (len : a.length + n = T) :
    enter a = cone term n a := by
  induction n generalizing a with
  | zero =>
    rw [cone]
    exact boundary a (by simpa using len)
  | succ n ih =>
    have lt : a.length < T := by omega
    rw [localStep a lt, cone]
    apply congrArg (term a + ·)
    refine Finset.sum_congr rfl fun k _ => ?_
    apply ih
    simp only [List.length_append,List.length_singleton]
    omega

variable {L : Type} [Fintype L]

def output (a column : List K) (w : Bool) :=
  if a = [] ∧ w = true then column else a

def mass (q : L → ℝ) (read : L → List K) (a : List K) :=
  ∑ p, if read p = a then q p else 0

def answer (fold : L → List K) (whole : L → Bool) (column : List K) (p : L) :=
  output (fold p) column (whole p)

omit [Fintype K] in
theorem mass_total (q : L → ℝ) (read : L → List K) (hq : ∑ p, q p = 1) :
    ∑ a ∈ Finset.univ.image read, mass q read a = 1 := by
  unfold mass
  rw [Finset.sum_comm]
  have row (p : L) :
      (∑ a ∈ Finset.univ.image read, if read p = a then q p else 0) = q p := by
    simp [Finset.mem_image_of_mem read (Finset.mem_univ p)]
  simp only [row,hq]

omit [Fintype K] in
theorem absent (q : L → ℝ) (fold : L → List K) (whole : L → Bool)
    (column : List K) (hn : column ≠ []) :
    mass q (answer fold whole column) [] =
    ∑ p, if fold p = [] ∧ whole p = false then q p else 0 := by
  refine Finset.sum_congr rfl fun p _ => ?_
  cases hh : whole p <;> by_cases h : fold p = [] <;> simp [answer,output,h,hh,hn]

omit [Fintype K] in
theorem pooled (q : L → ℝ) (fold : L → List K) (whole : L → Bool)
    (column a : List K) (hn : a ≠ []) :
    mass q (answer fold whole column) a =
      mass q fold a +
      if column = a then ∑ p, if fold p = [] ∧ whole p = true then q p else 0 else 0 := by
  unfold mass
  have ne : ([] : List K) ≠ a := Ne.symm hn
  by_cases ca : column = a
  · rw [if_pos ca, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    cases hh : whole p <;> by_cases h : fold p = [] <;> simp [answer,output,h,hh,ca,ne]
  · rw [if_neg ca,add_zero]
    refine Finset.sum_congr rfl fun p _ => ?_
    cases hh : whole p <;> by_cases h : fold p = [] <;> simp [answer,output,h,hh,ca,ne]

/-- The special two responses have been scored fully before search.
Every other unvisited response lies under some unexpanded named prefix.
Only the sum of the two routes to the column can be used as its score. -/
theorem pruning (q : L → ℝ) (fold : L → List K) (whole : L → Bool)
    (column best : List K) (nonneg : ∀ p, 0 ≤ q p)
    (covered : ∀ a : List K,
      mass q (answer fold whole column) a ≤ mass q (answer fold whole column) best ∨
      (a ≠ [] ∧ a ≠ column ∧ ∃ pre rest n, a = pre ++ rest ∧ rest.length ≤ n ∧
        cone (mass q fold) n pre < mass q (answer fold whole column) best))
    (a : List K) :
    mass q (answer fold whole column) a ≤ mass q (answer fold whole column) best := by
  rcases covered a with le | ⟨hn,ne,pre,rest,n,eq,len,bound⟩
  · exact le
  · rw [pooled q fold whole column a hn,if_neg (Ne.symm ne),add_zero,eq]
    have pos (b : List K) : 0 ≤ mass q fold b :=
      Finset.sum_nonneg fun p _ => by split <;> first | exact nonneg p | exact le_rfl
    exact (completed_bound _ pos n pre rest len).trans bound.le

/- Identifiability warning. Whenever a named answer is neither special
response, training on that observation cannot tell two laws apart if their
folded masses agree there. The division between blank and whole can vary. -/
omit [Fintype K] in
theorem ambiguity (q r : L → ℝ) (fold : L → List K) (whole : L → Bool)
    (column a : List K) (nonempty : a ≠ []) (different : a ≠ column)
    (same : mass q fold a = mass r fold a) :
    mass q (answer fold whole column) a = mass r (answer fold whole column) a := by
  rw [pooled q fold whole column a nonempty,pooled r fold whole column a nonempty,
      if_neg (Ne.symm different), if_neg (Ne.symm different),same]

end EquiSymbol.Answers
