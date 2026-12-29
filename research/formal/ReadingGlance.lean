import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A finite viewing problem. The cost of a band is its height in camera slots.
The photograph may be wide. A slot cannot pay for an overlapping source row.
A plan is listed bottom to top, the reverse of its display order. -/
namespace EquiSymbol.ReadingGlance

structure Band where
  lo : ℕ
  hi : ℕ
  fee : ℕ
  profit : ℕ
  height : lo < hi

def Fits (pool : List Band) : ℕ → ℕ → List Band → Prop
  | _, _, [] => True
  | k, y, b :: xs => b ∈ pool ∧ b.hi ≤ y ∧ b.fee ≤ k ∧ Fits pool (k-b.fee) b.lo xs

def gain : List Band → ℕ
  | [] => 0
  | b :: xs => b.profit + gain xs

def ordered : List Band → Prop
  | [] => True
  | b :: xs => (∀ a ∈ xs, a.hi ≤ b.hi) ∧ ordered xs

-- A query of the preceding prefix can drop every band crossing the frontier.
def best : List Band → ℕ → ℕ → ℕ
  | [], _, _ => 0
  | b :: xs, k, y =>
    if b.hi ≤ y ∧ b.fee ≤ k then
      max (best xs k y) (b.profit + best xs (k-b.fee) b.lo)
    else best xs k y

theorem expand_pool (a : Band) (pool : List Band) (xs : List Band)
    (k y : ℕ) (h : Fits pool k y xs) : Fits (a :: pool) k y xs := by
  induction xs generalizing k y with
  | nil => trivial
  | cons b xs ih =>
    rw [Fits] at h ⊢
    exact ⟨List.mem_cons_of_mem _ h.1,h.2.1,h.2.2.1,ih _ _ h.2.2.2⟩

theorem drop_high (a : Band) (pool : List Band) (xs : List Band)
    (k y : ℕ) (h : Fits (a :: pool) k y xs) (high : y < a.hi) :
    Fits pool k y xs := by
  induction xs generalizing k y with
  | nil => trivial
  | cons b xs ih =>
    rw [Fits] at h ⊢
    have smaller : b.hi < a.hi := lt_of_le_of_lt h.2.1 high
    have ne : b ≠ a := by
      intro eq
      exact (ne_of_lt smaller) (congrArg Band.hi eq)
    exact ⟨(List.mem_cons.mp h.1).resolve_left ne,h.2.1,h.2.2.1,
      ih _ _ h.2.2.2 (lt_trans b.height smaller)⟩

theorem attained (pool : List Band) (k y : ℕ) :
    ∃ xs, Fits pool k y xs ∧ gain xs = best pool k y := by
  induction pool generalizing k y with
  | nil => exact ⟨[], trivial,rfl⟩
  | cons b tail ih =>
    obtain ⟨xs,hx,ex⟩ := ih k y
    rw [best]
    split
    · rename_i ok
      rcases le_total (best tail k y) (b.profit + best tail (k-b.fee) b.lo) with h|h
      · obtain ⟨ys,hy,ey⟩ := ih (k-b.fee) b.lo
        refine ⟨b::ys, ?_, ?_⟩
        · rw [Fits]
          exact ⟨List.mem_cons_self b tail,ok.1,ok.2,expand_pool _ _ _ _ _ hy⟩
        · rw [gain,ey,max_eq_right h]
      · exact ⟨xs,expand_pool b _ _ _ _ hx,by rw [ex,max_eq_left h]⟩
    · exact ⟨xs,expand_pool b _ _ _ _ hx,ex⟩

theorem optimal (pool : List Band) (sorted : ordered pool) (xs : List Band)
    (k y : ℕ) (ok : Fits pool k y xs) : gain xs ≤ best pool k y := by
  induction pool generalizing xs k y with
  | nil =>
    cases xs with
    | nil => exact le_rfl
    | cons b xs => simp [Fits] at ok
  | cons a pool ih =>
    rw [ordered] at sorted
    have skip : best pool k y ≤ best (a::pool) k y := by
      rw [best]
      split
      · exact le_max_left _ _
      · exact le_rfl
    cases xs with
    | nil => exact Nat.zero_le _
    | cons b xs =>
      rw [Fits] at ok
      rcases List.mem_cons.mp ok.1 with eq|mem
      · subst b
        have lower := drop_high a pool xs _ _ ok.2.2.2 a.height
        rw [gain,best,if_pos ⟨ok.2.1,ok.2.2.1⟩]
        exact le_trans (Nat.add_le_add_left (ih sorted.2 _ _ _ lower) _) (le_max_right _ _)
      · have lower := drop_high a pool xs _ _ ok.2.2.2
          (lt_of_lt_of_le b.height (sorted.1 b mem))
        apply le_trans _ skip
        apply ih sorted.2
        rw [Fits]
        exact ⟨mem,ok.2.1,ok.2.2.1,lower⟩

-- The area tie-break cannot change the primary optimum. All legal sets have
-- total covered area bounded by the size of the original photograph.
theorem area_tie (w h a b m n : ℕ) (ha : a ≤ w*h) (less : m < n) :
    m*(w*h+1)+a < n*(w*h+1)+b := by
  calc
    _ < (m+1)*(w*h+1) := by rw [Nat.add_mul,one_mul]; omega
    _ ≤ _ := le_trans (Nat.mul_le_mul_right _ less) (Nat.le_add_right _ _)

-- Inclusion and exclusion on the grid of *origins*. A vote is a box
-- in this second grid, irrespective of how large the physical crop is.
def step (a i : ℕ) : ℤ := if a ≤ i then 1 else 0

theorem window (a b i : ℕ) (hab : a ≤ b) :
    step a i - step (b+1) i = if a ≤ i ∧ i ≤ b then (1 : ℤ) else 0 := by
  unfold step
  split_ifs <;> omega

theorem corner_updates (a b c d x y : ℕ) (v : ℤ) (hx : a ≤ b) (hy : c ≤ d) :
    v * (step a x * step c y + step (b+1) x * step (d+1) y -
         step a x * step (d+1) y - step (b+1) x * step c y) =
    if (a ≤ x ∧ x ≤ b) ∧ (c ≤ y ∧ y ≤ d) then v else 0 := by
  calc
    _ = v * ((step a x - step (b+1) x) * (step c y - step (d+1) y)) := by ring
    _ = _ := by
      rw [window a b x hx,window c d y hy]
      by_cases X : a ≤ x ∧ x ≤ b <;> by_cases Y : c ≤ y ∧ y ≤ d <;> simp [X,Y]

open Finset

-- No independence of glyphs is used, including marks of one multi-line answer.
theorem visible_mean {X I : Type} (population : Finset X) (sites : Finset I)
    (mass : X → ℝ) (isAnswer : X → I → ℝ) (view : I → ℝ) :
    (∑ x ∈ population, mass x * ∑ i ∈ sites, isAnswer x i * view i) =
      ∑ i ∈ sites, (∑ x ∈ population, mass x * isAnswer x i) * view i := by
  simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

theorem local_regret (p q x y r s ε : ℝ)
    (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1)
    (hr : q*x-ε ≤ r) (hs : s ≤ q*y+ε) :
    p*x-p*y ≤ (r-s) + |p-q| + 2*ε := by
  have d : (p-q)*(x-y) ≤ |p-q| := by
    calc
      _ ≤ |(p-q)*(x-y)| := le_abs_self _
      _ ≤ |p-q| := by
        rw [abs_mul]
        exact mul_le_of_le_one_right (abs_nonneg _) (abs_le.mpr ⟨by linarith,by linarith⟩)
  linarith

-- Uniform regret of a plan maximizing the rounded surrogate. The calibration
-- error is charged once, not once per crop or twice for comparing two views.
theorem visible_regret {I : Type} (sites : Finset I)
    (p q x y r s : I → ℝ) (ε : ℝ)
    (hx : ∀ i ∈ sites, 0 ≤ x i ∧ x i ≤ 1)
    (hy : ∀ i ∈ sites, 0 ≤ y i ∧ y i ≤ 1)
    (hr : ∀ i ∈ sites, q i*x i-ε ≤ r i)
    (hs : ∀ i ∈ sites, s i ≤ q i*y i+ε)
    (win : ∑ i ∈ sites, r i ≤ ∑ i ∈ sites, s i) :
    (∑ i ∈ sites, p i*x i) - (∑ i ∈ sites, p i*y i) ≤
      (∑ i ∈ sites, |p i-q i|) + sites.card*(2*ε) := by
  have h := Finset.sum_le_sum (s:=sites) (fun i hi =>
    local_regret (p i) (q i) (x i) (y i) (r i) (s i) ε (hx i hi) (hy i hi) (hr i hi) (hs i hi))
  simp only [Finset.sum_add_distrib,Finset.sum_sub_distrib,Finset.sum_const,nsmul_eq_mul] at h
  linarith

end EquiSymbol.ReadingGlance
