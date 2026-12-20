import Mathlib.Data.Real.Basic
import Mathlib.Data.List.Sort
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Inclusion and ordered copying without replacement. The atoms of a page
are its distinct original glyphs. Positive weights can be repeated. -/

noncomputable section
namespace EquiSymbol.IllustratedOrder

variable {J : Type} [DecidableEq J]

def included (p : J → ℝ) (S T : Finset J) : ℝ :=
  (∏ i ∈ T, p i) * ∏ i ∈ S \ T, (1 - p i)

def walk (w : J → ℝ) : ℕ → Finset J → ℝ
| 0, S => if S = ∅ then 1 else 0
| n+1, S => if S = ∅ then 1 else
    ∑ i ∈ S, w i / (∑ j ∈ S, w j) * walk w n (S.erase i)

theorem walk_complete (w : J → ℝ) (pos : ∀ i, 0 < w i)
    (n : ℕ) (S : Finset J) (h : S.card ≤ n) : walk w n S = 1 := by
  induction n generalizing S with
  | zero =>
    have hs : S = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero h)
    simp [walk, hs]
  | succ n ih =>
    rw [walk]
    split
    · rfl
    next hs =>
      have total : 0 < ∑ i ∈ S, w i :=
        Finset.sum_pos (fun i _ => pos i) (Finset.nonempty_iff_ne_empty.mpr hs)
      calc
        _ = ∑ i ∈ S, w i / (∑ j ∈ S, w j) := by
          refine Finset.sum_congr rfl ?_
          intro i hi
          have a : (S.erase i).card ≤ n := by
            rw [Finset.card_erase_of_mem hi]
            exact Nat.sub_le_iff_le_add.mpr h
          rw [ih _ a, mul_one]
        _ = 1 := by rw [← Finset.sum_div, div_self total.ne']

theorem joint_complete (w p : J → ℝ) (pos : ∀ i, 0 < w i) (S : Finset J) :
    (∑ T ∈ S.powerset, included p S T * walk w S.card T) = 1 := by
  calc
    _ = ∑ T ∈ S.powerset, included p S T := by
      refine Finset.sum_congr rfl ?_
      intro T ht
      rw [walk_complete w pos _ T (Finset.card_le_card (Finset.mem_powerset.mp ht)), mul_one]
    _ = ∏ i ∈ S, (p i + (1-p i)) := (Finset.prod_add p (fun i => 1-p i) S).symm
    _ = 1 := by simp

def risk (p : J → ℝ) (S : Finset J) (use : J → Bool) : ℝ :=
  ∑ i ∈ S, if use i then 1-p i else p i

omit [DecidableEq J] in
theorem best_membership (p : J → ℝ) (S : Finset J) (other : J → Bool) :
    risk p S (fun i => decide (1/2 < p i)) ≤ risk p S other := by
  unfold risk
  refine Finset.sum_le_sum ?_
  intro i _
  simp only [decide_eq_true_eq]
  split <;> split <;> linarith

/-! Given the selected multiset, let the list record its (strictly positive)
choice weights in the order of emission. The full path includes the empty
product after the last observed row. -/

def path : List ℝ → ℝ
| [] => 1
| a :: s => a / (a + s.sum) * path s

def positive (s : List ℝ) : Prop := ∀ x ∈ s, 0 < x

theorem positive_tail {a : ℝ} {s} (h : positive (a::s)) : positive s :=
  fun x hx => h x (List.mem_cons_of_mem a hx)

theorem total_nonnegative (s) (h : positive s) : 0 ≤ s.sum := by
  induction s with
  | nil => simp
  | cons a s ih =>
    rw [List.sum_cons]
    exact add_nonneg (h a (List.mem_cons_self _ _)).le (ih (positive_tail h))

theorem path_positive (s) (h : positive s) : 0 < path s := by
  induction s with
  | nil => simp [path]
  | cons a s ih =>
    have hp := h a (List.mem_cons_self _ _)
    have ht := positive_tail h
    rw [path]
    exact mul_pos (div_pos hp (add_pos_of_pos_of_nonneg hp (total_nonnegative s ht))) (ih ht)

theorem strict_exchange (a b : ℝ) (s) (ha : 0 < a) (hb : a < b)
    (h : positive s) : path (a::b::s) < path (b::a::s) := by
  have hp := ha.trans hb
  have hs := total_nonnegative _ h
  have left : 0 < a + s.sum := by linarith
  have whole : 0 < a + (b + s.sum) := by linarith
  have factor : 0 < (a*b*path s) / (a + (b+s.sum)) :=
    div_pos (mul_pos (mul_pos ha hp) (path_positive _ h)) whole
  calc
    _ = (a*b*path s) / (a + (b+s.sum)) / (b+s.sum) := by
      rw [path, path, List.sum_cons]
      ring
    _ < (a*b*path s) / (a + (b+s.sum)) / (a+s.sum) :=
      div_lt_div_of_pos_left factor left (by linarith)
    _ = _ := by
      rw [path, path, List.sum_cons, add_left_comm b a s.sum]
      ring

theorem push_right (a : ℝ) (s) (h : positive (a::s)) :
    path (a::s) ≤ path (List.orderedInsert (· ≥ ·) a s) := by
  induction s with
  | nil => exact le_rfl
  | cons b s ih =>
    have ha := h a (List.mem_cons_self _ _)
    have ht := positive_tail h
    have hs := positive_tail ht
    have h' : positive (a::s) := by
      intro x hx
      rcases List.mem_cons.mp hx with he|he
      · exact he.symm ▸ ha
      · exact hs x he
    rw [List.orderedInsert]
    split
    · exact le_rfl
    next hba =>
      have hab : a < b := lt_of_not_ge hba
      refine (strict_exchange a b s ha hab hs).le.trans ?_
      rw [path]
      conv_rhs => rw [path]
      rw [(List.perm_orderedInsert (· ≥ ·) a s).sum_eq]
      exact mul_le_mul_of_nonneg_left (ih h')
        (div_nonneg (ha.trans hab).le (add_nonneg (ha.trans hab).le (total_nonnegative _ h')))

theorem sorting_helps (s) (h : positive s) :
    path s ≤ path (List.insertionSort (· ≥ ·) s) := by
  induction s with
  | nil => exact le_rfl
  | cons a s ih =>
    have ha := h a (List.mem_cons_self _ _)
    have ht := positive_tail h
    have hp : positive (a::List.insertionSort (· ≥ ·) s) := by
      intro x hx
      apply h
      exact ((List.perm_insertionSort (· ≥ ·) s).cons a).mem_iff.mp hx
    have sub := push_right a _ hp
    rw [List.insertionSort]
    refine le_trans ?_ sub
    rw [path]
    conv_rhs => rw [path]
    rw [(List.perm_insertionSort (· ≥ ·) s).sum_eq]
    exact mul_le_mul_of_nonneg_left (ih ht)
      (div_nonneg ha.le (add_nonneg ha.le (total_nonnegative _ ht)))

theorem conditional_mode {s t : List ℝ} (h : positive s)
    (same : s.Perm t) (ordered : t.Sorted (· ≥ ·)) : path s ≤ path t := by
  have q := List.eq_of_perm_of_sorted ((List.perm_insertionSort (· ≥ ·) s).trans same)
    (List.sorted_insertionSort (· ≥ ·) s) ordered
  rw [← q]
  exact sorting_helps s h

end EquiSymbol.IllustratedOrder
