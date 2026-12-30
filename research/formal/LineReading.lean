import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Contrast coordinates preserve every alignment probability. For hard decisions
a second, combinatorial argument controls the number of transcript edits caused
by changing a set of frame winners. It needs no independence of the changes.
-/

namespace EquiSymbol.LineReading

open Finset
variable {A D E T : Type} [Fintype A] [Fintype D] [Fintype E] [Fintype T]
    [DecidableEq A]

def dot (x y : D → ℝ) : ℝ := ∑ k, x k * y k

def project (v : A → D → ℝ) (z : A → ℝ) (k : D) : ℝ := ∑ b, z b * v b k

noncomputable def prob (z : A → ℝ) (a : A) : ℝ := Real.exp (z a) / ∑ b, Real.exp (z b)

theorem contrast (v : A → D → ℝ) (c : ℝ)
    (gram : ∀ a b, dot (v a) (v b) = (if a = b then 1 else 0) - c)
    (z : A → ℝ) (a : A) :
    dot (v a) (project v z) = z a - c * ∑ b, z b := by
  calc
    _ = ∑ b, z b * dot (v a) (v b) := by
      simp only [dot, project, mul_sum]
      rw [sum_comm]
      apply sum_congr rfl
      intro b _
      apply sum_congr rfl
      intro k _
      ring
    _ = _ := by simp [gram, mul_sub, sum_sub_distrib, mul_sum, mul_comm]

omit [Fintype A] in
theorem distance (v : A → D → ℝ) (c : ℝ)
    (gram : ∀ a b, dot (v a) (v b) = (if a = b then 1 else 0) - c)
    (a b : A) (ne : a ≠ b) : (∑ k, (v a k - v b k)^2) = 2 := by
  calc
    _ = dot (v a) (v a) - 2 * dot (v a) (v b) + dot (v b) (v b) := by
      unfold dot
      rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      apply sum_congr rfl
      intros
      ring
    _ = _ := by
      simp [gram, ne]
      ring

omit [Fintype D] [DecidableEq A] in
theorem affine (v : A → D → ℝ) (w : E → A → ℝ) (bias : A → ℝ)
    (x : E → ℝ) (k : D) :
    project v (fun a => bias a + ∑ j, x j * w j a) k =
      project v bias k + ∑ j, x j * project v (w j) k := by
  simp only [project, add_mul, sum_add_distrib, sum_mul, mul_sum]
  congr 1
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro a _
  ring

omit [DecidableEq A] in
theorem shift_invariance (z : A → ℝ) (a : A) (d : ℝ) :
    prob (fun b => z b - d) a = prob z a := by
  simp only [prob, sub_eq_add_neg, Real.exp_add, ← sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

theorem same_law (v : A → D → ℝ) (c : ℝ)
    (gram : ∀ a b, dot (v a) (v b) = (if a = b then 1 else 0) - c)
    (z : A → ℝ) (a : A) :
    prob (fun b => dot (v b) (project v z)) a = prob z a := by
  simp_rw [contrast v c gram z]
  exact shift_invariance _ _ _

/-- Use the complete fiber of a CTC transcription for paths. Any subset of it
works too. The output probabilities are equal, including at a repetition. -/
theorem same_transcription (v : A → D → ℝ) (c : ℝ)
    (gram : ∀ a b, dot (v a) (v b) = (if a = b then 1 else 0) - c)
    (z : T → A → ℝ) (paths : Finset (T → A)) :
    (∑ x ∈ paths, ∏ t, prob (fun b => dot (v b) (project v (z t))) (x t)) =
      ∑ x ∈ paths, ∏ t, prob (z t) (x t) := by
  apply sum_congr rfl
  intro x _
  apply prod_congr rfl
  intro t _
  exact same_law _ _ gram _ _

omit [Fintype A]

def head (prev a blank : A) : List A :=
  if a = blank ∨ a = prev then [] else [a]

def collapse (blank prev : A) : List A → List A
  | [] => []
  | a :: as => head prev a blank ++ collapse blank a as

def cost (a b : A) : ℕ := if a = b then 0 else 1

def changes : List A → List A → ℕ
  | a :: as, b :: bs => cost a b + changes as bs
  | [], _ => 0
  | _, [] => 0

/-- A constructive witness of an insertion, deletion and substitution script
whose edit cost is at most n. -/
inductive Script (A : Type) : List A → List A → ℕ → Prop
  | done (n) : Script A [] [] n
  | same {x y n} (a : A) : Script A x y n → Script A (a :: x) (a :: y) n
  | sub {x y n} (a b : A) : Script A x y n → Script A (a :: x) (b :: y) (n+1)
  | drop {x y n} (a : A) : Script A x y n → Script A (a :: x) y (n+1)
  | push {x y n} (b : A) : Script A x y n → Script A x (b :: y) (n+1)

theorem frame_step {x y : List A} {m n : ℕ} (p q a b blank : A)
    (h : Script A x y n) (bound : n + cost p q + cost a b ≤ m) :
    Script A (head p a blank ++ x) (head q b blank ++ y) m := by
  have weaken : ∀ {u w : List A} {s : ℕ}, Script A u w s →
      ∀ k, s ≤ k → Script A u w k := by
    intro u w s e
    induction e with
    | done => exact fun k _ => .done k
    | same a _ ih => exact fun k le => .same a (ih k le)
    | sub a b _ ih =>
      intro k le
      cases k with
      | zero => omega
      | succ k => exact .sub a b (ih k (by omega))
    | drop a _ ih =>
      intro k le
      cases k with
      | zero => omega
      | succ k => exact .drop a (ih k (by omega))
    | push b _ ih =>
      intro k le
      cases k with
      | zero => omega
      | succ k => exact .push b (ih k (by omega))
  have le : n ≤ m := by omega
  by_cases z : p = q ∧ a = b
  · rcases z with ⟨rfl,rfl⟩
    unfold head
    split
    · exact weaken h m le
    · exact Script.same a (weaken h m le)
  have gap : n + 1 ≤ m := by
    unfold cost at bound
    split_ifs at bound <;> first | omega | exact False.elim (z (by constructor <;> assumption))
  unfold head
  split <;> split
  · exact weaken h m le
  · exact weaken (Script.push b h) m gap
  · exact weaken (Script.drop a h) m gap
  · exact weaken (Script.sub a b h) m gap

theorem edit_with_boundary (blank : A) (xs ys : List A)
    (eq : xs.length = ys.length) (p q : A) :
    Script A (collapse blank p xs) (collapse blank q ys)
      (2 * changes xs ys + cost p q) := by
  induction xs generalizing ys p q with
  | nil =>
    cases ys with
    | nil => exact .done _
    | cons => simp at eq
  | cons a xs ih =>
    cases ys with
    | nil => simp at eq
    | cons b ys =>
      simp only [List.length_cons, Nat.succ.injEq] at eq
      rw [collapse,collapse,changes]
      exact frame_step _ _ _ _ _ (ih ys eq a b) (by omega)

theorem two_edits (blank : A) (xs ys : List A) (eq : xs.length = ys.length) :
    Script A (collapse blank blank xs) (collapse blank blank ys) (2 * changes xs ys) := by
  simpa only [cost, if_pos rfl, Nat.add_zero] using edit_with_boundary blank xs ys eq blank blank

end EquiSymbol.LineReading
