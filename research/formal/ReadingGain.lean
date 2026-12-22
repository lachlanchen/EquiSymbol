import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
A gain vector preserves its component along the original, within a small
energy allowance. A certificate measured from a local *operator* shows
when even an ideal low-rank approximation has a large residual. No assertion
about nonlinear functions of the operators or the probability of an answer.
-/
noncomputable section
open Finset
namespace EquiSymbol.ReadingGain

variable {I J K : Type}

def size (s : Finset I) (g : I → ℝ) := ∑ i ∈ s, g i ^ 2
def mid (s : Finset I) (g u : I → ℝ) :=
  (∑ i ∈ s, g i ^ 2 * u i) / size s g
def motion (s : Finset I) (g u : I → ℝ) (i : I) :=
  g i * (u i - mid s g u) / 10

theorem mid_eq (s : Finset I) (g u : I → ℝ) (h : 0 < size s g) :
    mid s g u * size s g = ∑ i ∈ s, g i ^ 2 * u i := by
  exact div_mul_cancel₀ _ h.ne'

theorem mid_bounds (s : Finset I) (g u : I → ℝ) (h : 0 < size s g)
    (hu : ∀ i ∈ s, -1 ≤ u i ∧ u i ≤ 1) :
    -1 ≤ mid s g u ∧ mid s g u ≤ 1 := by
  constructor
  · apply (mul_le_mul_right h).mp
    rw [mid_eq s g u h]
    unfold size
    rw [mul_sum]
    refine sum_le_sum fun i hi => ?_
    simpa [mul_comm] using mul_le_mul_of_nonneg_left (hu i hi).1 (sq_nonneg (g i))
  · apply (mul_le_mul_right h).mp
    rw [mid_eq s g u h]
    unfold size
    rw [one_mul]
    refine sum_le_sum fun i hi => ?_
    simpa using mul_le_mul_of_nonneg_left (hu i hi).2 (sq_nonneg (g i))

theorem bearing (s : Finset I) (g u : I → ℝ) (h : 0 < size s g) :
    (∑ i ∈ s, g i * motion s g u i) = 0 := by
  have eq : ∀ i, g i * motion s g u i =
      (g i ^ 2 * u i - mid s g u * g i ^ 2) / 10 := by
    intro i
    unfold motion
    ring
  simp_rw [eq]
  rw [← sum_div, sum_sub_distrib, ← mul_sum]
  have c := mid_eq s g u h
  unfold size at c
  rw [c, sub_self, zero_div]

theorem variance (s : Finset I) (g u : I → ℝ) (h : 0 < size s g) :
    100 * size s (motion s g u) + mid s g u ^ 2 * size s g =
      ∑ i ∈ s, g i ^ 2 * u i ^ 2 := by
  have eq : ∀ i, 100 * motion s g u i ^ 2 =
      g i ^ 2 * u i ^ 2 - (2 * mid s g u) * (g i ^ 2 * u i) +
      mid s g u ^ 2 * g i ^ 2 := by
    intro i
    unfold motion
    ring
  unfold size
  rw [mul_sum]
  simp_rw [eq]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum]
  have c := mid_eq s g u h
  unfold size at c
  rw [← c]
  ring

theorem energy (s : Finset I) (g u : I → ℝ) (h : 0 < size s g) :
    size s (fun i => g i + motion s g u i) =
      size s g + size s (motion s g u) := by
  have eq : ∀ i, (g i + motion s g u i) ^ 2 =
      g i ^ 2 + 2 * (g i * motion s g u i) + motion s g u i ^ 2 := by
    intro i
    ring
  unfold size
  simp_rw [eq]
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, bearing s g u h]
  ring

theorem allowance (s : Finset I) (g u : I → ℝ) (h : 0 < size s g)
    (hu : ∀ i ∈ s, -1 ≤ u i ∧ u i ≤ 1) :
    100 * size s (fun i => g i + motion s g u i) ≤ 101 * size s g := by
  have h1 : (∑ i ∈ s, g i ^ 2 * u i ^ 2) ≤ size s g := by
    refine sum_le_sum fun i hi => ?_
    have ub : u i ^ 2 ≤ 1 := by
      nlinarith [(hu i hi).1, (hu i hi).2]
    simpa using mul_le_mul_of_nonneg_left ub (sq_nonneg (g i))
  rw [energy s g u h]
  linarith [variance s g u h, mul_nonneg (sq_nonneg (mid s g u)) h.le]

theorem factors (s : Finset I) (g u : I → ℝ) (h : 0 < size s g)
    (hu : ∀ i ∈ s, -1 ≤ u i ∧ u i ≤ 1) (i : I) (hi : i ∈ s) :
    ∃ q : ℝ, 4/5 ≤ q ∧ q ≤ 6/5 ∧ g i + motion s g u i = q * g i := by
  obtain ⟨a,b⟩ := mid_bounds s g u h hu
  obtain ⟨c,d⟩ := hu i hi
  refine ⟨1 + (u i - mid s g u) / 10, ?_, ?_, ?_⟩
  · linarith
  · linarith
  · unfold motion
    ring

/- The projection certificate is expressed on arbitrary finite index sets.
B is a matrix, with output rows J and input columns I. For each row of A,
require the proposed approximation to belong to the specified subspace. -/

def dot (s : Finset I) (v w : I → ℝ) := ∑ i ∈ s, v i * w i
def proj (s : Finset I) (P : I → I → ℝ) (v : I → ℝ) :=
  fun i => dot s (P i) v

def pairing (r : Finset J) (s : Finset I) (B C : J → I → ℝ) :=
  ∑ j ∈ r, dot s (B j) (C j)

def gram (r : Finset J) (B : J → I → ℝ) :=
  fun i k => ∑ j ∈ r, B j i * B j k

theorem paired_sq (r : Finset J) (s : Finset I) (B C : J → I → ℝ) :
    pairing r s B C ^ 2 ≤ pairing r s B B * pairing r s C C := by
  have hh := sum_mul_sq_le_sq_mul_sq (r ×ˢ s)
    (fun z => B z.1 z.2) (fun z => C z.1 z.2)
  simpa only [pairing, dot, sum_product, sq] using hh

theorem gather (r : Finset J) (s : Finset I)
    (B : J → I → ℝ) (P : I → I → ℝ) :
    pairing s s P (gram r B) = ∑ j ∈ r, dot s (B j) (proj s P (B j)) := by
  unfold pairing dot gram proj
  simp only [dot, mul_sum]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
  ring

theorem project_row (s : Finset I) (a b t : I → ℝ)
    (ha : dot s a b = dot s a t)
    (ht : dot s t b = dot s t t) :
    dot s b b - dot s b t ≤ dot s (fun i => b i - a i) (fun i => b i - a i) := by
  have eq : dot s (fun i => b i - a i) (fun i => b i - a i) -
      (dot s b b - dot s b t) + 2 * (dot s a b - dot s a t) +
        (dot s t b - dot s t t) * (-1) = size s (fun i => t i - a i) := by
    unfold dot size
    simp only [← sum_sub_distrib, mul_sum, sum_mul, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    ring
  rw [ha, ht] at eq
  have h : 0 ≤ size s (fun i => t i - a i) := sum_nonneg fun i _ => sq_nonneg _
  linarith

def Sym (s : Finset I) (P : I → I → ℝ) :=
  ∀ i ∈ s, ∀ j ∈ s, P i j = P j i

def Square (s : Finset I) (P : I → I → ℝ) :=
  ∀ i ∈ s, ∀ k ∈ s, ∑ j ∈ s, P i j * P j k = P i k

theorem adjoint (s : Finset I) (P : I → I → ℝ) (hs : Sym s P)
    (a b : I → ℝ) :
    dot s a (proj s P b) = dot s (proj s P a) b := by
  simp only [proj, dot, mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun i hi => sum_congr rfl fun j hj => ?_
  rw [hs j hj i hi]
  ring

theorem twice (s : Finset I) (P : I → I → ℝ) (hp : Square s P)
    (v : I → ℝ) (i : I) (hi : i ∈ s) :
    proj s P (proj s P v) i = proj s P v i := by
  simp only [proj, dot, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun k hk => ?_
  rw [← hp i hi k hk, sum_mul]
  refine sum_congr rfl fun j _ => ?_
  ring

theorem trace_eq (s : Finset I) (P : I → I → ℝ)
    (hs : Sym s P) (hp : Square s P) :
    pairing s s P P = ∑ i ∈ s, P i i := by
  refine sum_congr rfl fun i hi => ?_
  rw [← hp i hi i hi]
  refine sum_congr rfl fun j hj => ?_
  rw [hs j hj i hi]

theorem absorbed (s : Finset I) (P : I → I → ℝ) (hs : Sym s P)
    (a b : I → ℝ) (ha : ∀ i ∈ s, proj s P a i = a i) :
    dot s a b = dot s a (proj s P b) := by
  rw [adjoint s P hs]
  refine sum_congr rfl fun i hi => ?_
  rw [ha i hi]

theorem residual (r : Finset J) (s : Finset I) (B A : J → I → ℝ)
    (P : I → I → ℝ) (hs : Sym s P) (hp : Square s P)
    (ha : ∀ j ∈ r, ∀ i ∈ s, proj s P (A j) i = A j i) :
    pairing r s B B - pairing s s P (gram r B) ≤
      pairing r s (fun j i => B j i - A j i) (fun j i => B j i - A j i) := by
  rw [gather]
  unfold pairing
  rw [← sum_sub_distrib]
  refine sum_le_sum fun j hj => ?_
  exact project_row s (A j) (B j) (proj s P (B j))
    (absorbed s P hs _ _ (ha j hj))
    (absorbed s P hs _ _ (twice s P hp (B j)))

def loss (r : Finset J) (s : Finset I) (B A : J → I → ℝ) :=
  ∑ j ∈ r, size s (fun i => B j i - A j i)

theorem cost_eq (r : Finset J) (s : Finset I) (B A : J → I → ℝ) :
    loss r s B A = pairing r s (fun j i => B j i - A j i)
                                 (fun j i => B j i - A j i) := by
  simp only [loss, pairing, size, dot, sq]

/-- With H the squared norm of the Gram matrix, the fraction of operator
energy recoverable in any r-dimensional row space is at most sqrt(r H)/E.
Use the squared statement, including zero, poor and tied approximations. -/
theorem compression (r : Finset J) (s : Finset I) (B A : J → I → ℝ)
    (P : I → I → ℝ) (hs : Sym s P) (hp : Square s P)
    (ha : ∀ j ∈ r, ∀ i ∈ s, proj s P (A j) i = A j i) :
    (max 0 (pairing r s B B - loss r s B A)) ^ 2 ≤
      (∑ i ∈ s, P i i) * pairing s s (gram r B) (gram r B) := by
  have lim := paired_sq s s P (gram r B)
  rw [trace_eq s P hs hp] at lim
  have first := residual r s B A P hs hp ha
  rw [← cost_eq r s B A] at first
  rcases le_total (pairing r s B B - loss r s B A) 0 with h|h
  · rw [max_eq_left h]
    exact le_trans (by simpa using sq_nonneg (pairing s s P (gram r B))) lim
  · rw [max_eq_right h]
    have v : pairing r s B B - loss r s B A ≤ pairing s s P (gram r B) := by
      linarith
    rw [sq] at lim ⊢
    exact le_trans (mul_self_le_mul_self h v) lim

def Orthonormal [DecidableEq K] (z : Finset K) (s : Finset I) (u : K → I → ℝ) :=
  ∀ i ∈ z, ∀ j ∈ z, dot s (u i) (u j) = if i = j then 1 else 0

theorem basis_trace [DecidableEq K] (z : Finset K) (s : Finset I)
    (u : K → I → ℝ) (h : Orthonormal z s u) :
    (∑ i ∈ s, gram z u i i) = (z.card : ℝ) := by
  unfold gram
  rw [sum_comm]
  have ht (k : K) (hk : k ∈ z) : ∑ i ∈ s, u k i * u k i = 1 := by
    change dot s (u k) (u k) = 1
    rw [h k hk k hk, if_pos rfl]
  rw [sum_congr rfl ht]
  simp

theorem basis_sym (z : Finset K) (s : Finset I) (u : K → I → ℝ) :
    Sym s (gram z u) := by
  intro i _ k _
  refine sum_congr rfl fun j _ => ?_
  rw [mul_comm]

theorem basis_proj (z : Finset K) (s : Finset I) (u : K → I → ℝ) (v : I → ℝ)
    (i : I) :
    proj s (gram z u) v i = ∑ j ∈ z, u j i * dot s (u j) v := by
  simp only [proj, dot, gram, sum_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
  ring

theorem basis_fixed [DecidableEq K] (z : Finset K) (s : Finset I)
    (u : K → I → ℝ) (h : Orthonormal z s u)
    (v : I → ℝ) (c : K → ℝ) (hv : ∀ i ∈ s, v i = ∑ j ∈ z, c j * u j i)
    (i : I) (hi : i ∈ s) :
    proj s (gram z u) v i = v i := by
  have ec (k : K) (hk : k ∈ z) : dot s (u k) v = c k := by
    calc
      dot s (u k) v = ∑ x ∈ s, u k x * ∑ j ∈ z, c j * u j x :=
        sum_congr rfl fun x hx => by rw [hv x hx]
      _ = ∑ j ∈ z, c j * dot s (u k) (u j) := by
        simp only [mul_sum, dot]
        rw [sum_comm]
        refine sum_congr rfl fun j _ => sum_congr rfl fun x _ => ?_
        ring
      _ = c k := by
        rw [sum_eq_single_of_mem k hk]
        · rw [h k hk k hk, if_pos rfl, mul_one]
        · intro j hj hn
          rw [h k hk j hj, if_neg (Ne.symm hn), mul_zero]
  rw [basis_proj, hv i hi]
  refine sum_congr rfl fun k hk => ?_
  rw [ec k hk, mul_comm]

theorem basis_square [DecidableEq K] (z : Finset K) (s : Finset I)
    (u : K → I → ℝ) (h : Orthonormal z s u) :
    Square s (gram z u) := by
  intro i hi k _
  let v := fun j => gram z u j k
  have hv : ∀ j ∈ s, v j = ∑ n ∈ z, u n k * u n j := by
    intro j _
    refine sum_congr rfl fun n _ => ?_
    rw [mul_comm]
  exact basis_fixed z s u h v (fun n => u n k) hv i hi

theorem rank_bound [DecidableEq K] (r : Finset J) (s : Finset I)
    (B A : J → I → ℝ) (z : Finset K) (u : K → I → ℝ)
    (h : Orthonormal z s u)
    (ha : ∀ j ∈ r, ∃ c : K → ℝ, ∀ i ∈ s, A j i = ∑ k ∈ z, c k * u k i) :
    (max 0 (pairing r s B B - loss r s B A)) ^ 2 ≤
       (z.card : ℝ) * pairing s s (gram r B) (gram r B) := by
  rw [← basis_trace z s u h]
  refine compression r s B A (gram z u) (basis_sym z s u) (basis_square z s u h) ?_
  intro j hj
  obtain ⟨c, hc⟩ := ha j hj
  exact basis_fixed z s u h (A j) c hc

end EquiSymbol.ReadingGain
