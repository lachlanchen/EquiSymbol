import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.List
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

/-!
A path reading exactly one symbol under CTC has zero or more leading blanks,
one nonempty contiguous run of that symbol and zero or more trailing blanks.
The temporal lists below have the most recent frame at their head. "running"
enumerates paths ending in the symbol. "complete" enumerates both possible
endings, including a run at the last frame. Multiplicities must be retained.
-/
noncomputable section
namespace EquiSymbol.OneRun

variable {ι : Type} (b p q : ι → ℝ)

def blank : List ι → ℝ
  | [] => 1
  | i :: is => blank is * b i

def running : List ι → List ℝ
  | [] => []
  | i :: is => (blank b is :: running is).map (· * p i)

def complete : List ι → List ℝ
  | [] => []
  | i :: is => (complete is).map (· * b i) ++ running b p (i :: is)

structure State where
  live : ℝ
  total : ℝ

def forward : List ι → State
  | [] => ⟨0,0⟩
  | i :: is =>
    let s := forward is
    let a := (s.live + blank b is) * p i
    ⟨a, s.total * b i + a⟩

theorem scale_sum (xs : List ℝ) (w : ℝ) :
    (xs.map (· * w)).sum = xs.sum * w := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons,List.sum_cons,ih,add_mul]

theorem expansion (is : List ι) :
    (forward b p is).live = (running b p is).sum ∧
    (forward b p is).total = (complete b p is).sum := by
  induction is with
  | nil => simp [forward,running,complete]
  | cons i is ih =>
    simp only [forward,complete,running,List.sum_append,scale_sum,List.sum_cons,ih.1,ih.2]
    constructor <;> ring

theorem blank_nonneg (hb : ∀ i, 0 ≤ b i) (is : List ι) : 0 ≤ blank b is := by
  induction is with
  | nil => simp [blank]
  | cons i is ih => exact mul_nonneg ih (hb i)

theorem nonneg (hb : ∀ i, 0 ≤ b i) (hp : ∀ i, 0 ≤ p i) (is : List ι) :
    0 ≤ (forward b p is).live ∧ 0 ≤ (forward b p is).total := by
  induction is with
  | nil => exact ⟨le_rfl,le_rfl⟩
  | cons i is ih =>
    have a := mul_nonneg (add_nonneg ih.1 (blank_nonneg b hb is)) (hp i)
    exact ⟨a,add_nonneg (mul_nonneg ih.2 (hb i)) a⟩

theorem group_bound (hb : ∀ i, 0 ≤ b i) (hp : ∀ i, 0 ≤ p i)
    (h : ∀ i, p i ≤ q i) (is : List ι) :
    (forward b p is).live ≤ (forward b q is).live ∧
    (forward b p is).total ≤ (forward b q is).total := by
  induction is with
  | nil => exact ⟨le_rfl,le_rfl⟩
  | cons i is ih =>
    have z := blank_nonneg b hb is
    have a := mul_le_mul (add_le_add_right ih.1 (blank b is)) (h i) (hp i) (add_nonneg
        ((nonneg b p hb hp is).1.trans ih.1) z)
    exact ⟨a,add_le_add (mul_le_mul_of_nonneg_right ih.2 (hb i)) a⟩

theorem hierarchy (r u : ι → ℝ) (hb : ∀ i, 0 ≤ b i) (hr : ∀ i, 0 ≤ r i)
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ 1) (is : List ι) :
    (complete b (fun i => r i * u i) is).sum ≤ (forward b r is).total := by
  rw [← (expansion b _ is).2]
  exact (group_bound b _ r hb (fun i => mul_nonneg (hr i) (hu i).1)
    (fun i => mul_le_of_le_one_right (hr i) (hu i).2) is).2

open scoped BigOperators
variable {V A : Type}
theorem across_views (s : Finset V) (w m u : V → ℝ)
    (hw : ∀ v, 0 ≤ w v) (hu : ∀ v, m v ≤ u v) :
    (∑ v ∈ s, w v * m v) ≤ ∑ v ∈ s, w v * u v := by
  exact Finset.sum_le_sum (fun v _ => mul_le_mul_of_nonneg_left (hu v) (hw v))

theorem preserve_all_ties (mass upper : A → ℝ) (opened : Set A)
    (a : A) (ha : a ∈ opened) (h : ∀ k, k ∉ opened → mass k ≤ upper k)
    (cut : ∀ k, k ∉ opened → upper k < mass a) (j : A) :
    (∀ k, mass k ≤ mass j) ↔ j ∈ opened ∧ ∀ k ∈ opened, mass k ≤ mass j := by
  constructor
  · intro win
    refine ⟨?_,fun k _ => win k⟩
    by_contra no
    exact (not_lt_of_ge (win a)) (lt_of_le_of_lt (h j no) (cut j no))
  · rintro ⟨_,win⟩ k
    by_cases hk : k ∈ opened
    · exact win k hk
    · exact le_trans (h k hk) (le_trans (cut k hk).le (win a ha))

end EquiSymbol.OneRun
