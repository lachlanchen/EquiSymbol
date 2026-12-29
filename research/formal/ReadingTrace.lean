import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! A probability law on possible readings of an already written answer.
The number of sites is a bound on the indices, not a fitted model parameter.
Invalid edges get weight zero. Products over paths are real, not rounded.
-/
namespace EquiSymbol.ReadingTrace

open Finset
abbrev Row := ℕ → ℝ
abbrev Edge := ℕ → ℕ → ℝ

noncomputable def link (loose : ℝ) (i j : ℕ) : ℝ :=
  if i < j then
    if i+1 = j then 1 else if i+2 = j then 1/8 else
    if i+3 = j then 1/64 else loose
  else 0

/-- All but the three closest earlier sites contribute one prefix sum. -/
theorem reduce_sum (p : Row) (loose : ℝ) (k : ℕ) :
    (∑ i ∈ range (k+3), p i * link loose i (k+3)) =
      (∑ i ∈ range k, p i) * loose + p k/64 + p (k+1)/8 + p (k+2) := by
  have h : (∑ i ∈ range k, p i * link loose i (k+3)) =
      (∑ i ∈ range k, p i) * loose := by
    rw [Finset.sum_mul]
    refine sum_congr rfl ?_
    intro i hi
    have he : i < k := mem_range.mp hi
    simp [link,show i < k+3 by omega,show i+1 ≠ k+3 by omega,
      show i+2 ≠ k+3 by omega,show i+3 ≠ k+3 by omega]
  rw [sum_range_succ,sum_range_succ,sum_range_succ,h]
  have a : link loose k (k+3) = 1/64 := by unfold link; split_ifs <;> first | rfl | omega
  have b : link loose (k+1) (k+3) = 1/8 := by unfold link; split_ifs <;> first | rfl | omega
  have c : link loose (k+2) (k+3) = 1 := by unfold link; split_ifs <;> first | rfl | omega
  rw [a,b,c]
  ring

/-- Among distant candidates, any prefix maximum still wins after weighting. -/
theorem reduce_max (p : Row) {k a : ℕ} (ha : a < k)
    (win : ∀ i < k, p i ≤ p a) {loose : ℝ} (hp : 0 ≤ loose) :
    ∀ i < k, p i * link loose i (k+3) ≤ p a * link loose a (k+3) := by
  have same : ∀ j < k, link loose j (k+3) = loose := by
    intro j hj
    unfold link
    split_ifs <;> first | rfl | omega
  intro i hi
  rw [same i hi,same a ha]
  exact mul_le_mul_of_nonneg_right (win i hi) hp

def inner (n : ℕ) (a b : Row) := ∑ i ∈ range n, a i * b i

def step (n : ℕ) (g : Edge) (a v : Row) : Row :=
  fun j => (∑ i ∈ range n, a i * g i j) * v j

def forward (n : ℕ) (g : Edge) (a : Row) : List Row → Row
  | [] => a
  | v::vs => forward n g (step n g a v) vs

/-- Each branch of this sum chooses the next site and all its successors. -/
def tree (n : ℕ) (g : Edge) (b : Row) : List Row → Row
  | [] => b
  | v::vs => fun i => ∑ j ∈ range n, g i j * (v j * tree n g b vs j)

theorem step_dual (n : ℕ) (g : Edge) (a v b : Row) :
    inner n (step n g a v) b =
      inner n a (fun i => ∑ j ∈ range n, g i j * (v j * b j)) := by
  unfold inner step
  simp only [Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  exact sum_congr rfl (fun _ _ => sum_congr rfl (fun _ _ => by ring))

theorem sum_of_all_paths (n : ℕ) (g : Edge) (a b : Row) (xs : List Row) :
    inner n (forward n g a xs) b = inner n a (tree n g b xs) := by
  induction xs generalizing a with
  | nil => rfl
  | cons v vs ih => rw [forward,ih,tree,step_dual]

theorem split_at_site (n : ℕ) (g : Edge) (a b : Row) (xs ys : List Row) :
    inner n (forward n g a (xs++ys)) b =
      ∑ i ∈ range n, forward n g a xs i * tree n g b ys i := by
  induction xs generalizing a with
  | nil => exact sum_of_all_paths n g a b ys
  | cons v vs ih => rw [List.cons_append,forward]; exact ih (step n g a v)

/-- Summing out the next character leaves its site weight. -/
theorem eliminate (n alphabet : ℕ) (g : Edge) (a b w : Row) (q : Edge)
    (law : ∀ i < n, ∑ x ∈ range alphabet, q i x = 1) :
    (∑ x ∈ range alphabet, inner n (step n g a (fun i => w i * q i x)) b) =
      inner n (step n g a w) b := by
  unfold inner step
  rw [Finset.sum_comm]
  refine sum_congr rfl ?_
  intro i hi
  rw [← Finset.sum_mul,← Finset.mul_sum,← Finset.mul_sum,law i (mem_range.mp hi),mul_one]

/-- Sum over all possible sequences of a given length, one symbol at a time. -/
def emitted (n alphabet : ℕ) (g : Edge) (q : Edge) (b a : Row) : List Row → ℝ
  | [] => inner n a b
  | w::ws => ∑ x ∈ range alphabet,
      emitted n alphabet g q b (step n g a (fun i => w i * q i x)) ws

theorem total_mass (n alphabet : ℕ) (g : Edge) (a b : Row) (q : Edge)
    (law : ∀ i < n, ∑ x ∈ range alphabet, q i x = 1) (xs : List Row) :
    emitted n alphabet g q b a xs = inner n a (tree n g b xs) := by
  induction xs generalizing a with
  | nil => rfl
  | cons v vs ih =>
    rw [emitted]
    simp_rw [ih]
    rw [eliminate n alphabet g a _ v q law,step_dual,tree]

theorem normalized (n alphabet : ℕ) (g : Edge) (a b : Row) (q : Edge)
    (law : ∀ i < n, ∑ x ∈ range alphabet, q i x = 1) (xs : List Row)
    (existsPath : 0 < inner n (forward n g a xs) b) :
    emitted n alphabet g q b a xs / inner n (forward n g a xs) b = 1 := by
  rw [total_mass n alphabet g a b q law,← sum_of_all_paths]
  exact div_self (ne_of_gt existsPath)

/-- Joint probability of one address and the non-noise emission at that address. -/
theorem visible_mass (left visual smooth right z : ℝ)
    (positive : 0 < visual + smooth) (nz : 0 < z) :
    (left * (visual + smooth) * right / z) * (visual / (visual + smooth)) =
      left * visual * right / z := by
  field_simp [ne_of_gt positive,ne_of_gt nz]
  ring

/-- Two equally plausible copies with positive smoothing cannot clear the half rule. -/
theorem ambiguous (v noise : ℝ) (hv : 0 ≤ v) (hn : 0 < noise) :
    v / ((v + noise) + (v + noise)) < 1/2 := by
  rw [div_lt_iff (by linarith : (0:ℝ) < (v + noise) + (v + noise))]
  linarith

end EquiSymbol.ReadingTrace
