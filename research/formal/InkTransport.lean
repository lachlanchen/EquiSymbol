import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
An output metric for a fixed physical spelling tree, and the optimal rank
budget after ridge whitening. Work in singular coordinates. No partial
sentence is assumed to determine the success of a complete answer.
-/
noncomputable section
namespace EquiSymbol.InkTransport
open Finset

variable {I J : Type}

def energy (u : Finset I) (p e : I → ℝ) : ℝ :=
  (∑ i ∈ u, ∑ j ∈ u, p i * p j * (e i - e j)^2) / 2

theorem energy_eq (u : Finset I) (p e : I → ℝ) (hp : ∑ i ∈ u, p i = 1) :
    energy u p e = ∑ i ∈ u, p i * e i ^ 2 - (∑ i ∈ u, p i * e i) ^ 2 := by
  have aux (i : I) : (∑ j ∈ u, p i * p j * (e i - e j)^2) =
      p i * e i^2 - (p i * e i) * (2 * ∑ j ∈ u, p j * e j)
        + p i * (∑ j ∈ u, p j * e j ^ 2) := by
    conv_rhs =>
      lhs
      lhs
      rw [← mul_one (p i * e i ^ 2), ← hp]
    simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  unfold energy
  simp_rw [aux]
  rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, hp]
  ring

theorem positive_ratio (u : Finset I) (p e : I → ℝ) (hp : ∀ k ∈ u, 0 < p k)
    {i j : I} (hi : i ∈ u) (hj : j ∈ u) (hne : e i ≠ e j) :
    0 < energy u p e := by
  have h (k l : I) (hk : k ∈ u) (hl : l ∈ u) :
      0 ≤ p k * p l * (e k - e l)^2 :=
    mul_nonneg (mul_nonneg (hp k hk).le (hp l hl).le) (sq_nonneg _)
  apply half_pos
  refine sum_pos' (fun k hk => sum_nonneg fun l hl => h k l hk hl) ⟨i, hi, ?_⟩
  refine sum_pos' (fun l hl => h i l hi hl) ⟨j, hj, ?_⟩
  exact mul_pos (mul_pos (hp i hi) (hp j hj)) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))

theorem energy_zero_iff (u : Finset I) (p e : I → ℝ) (hp : ∀ k ∈ u, 0 < p k) :
    energy u p e = 0 ↔ ∀ i ∈ u, ∀ j ∈ u, e i = e j := by
  constructor
  · intro hz i hi j hj
    by_contra h
    exact (positive_ratio u p e hp hi hj h).ne' hz
  · intro h
    unfold energy
    rw [sum_eq_zero]
    · simp
    · exact fun i hi => sum_eq_zero fun j hj => by simp [h i hi j hj]

/- Diagonal target rows in whitened singular coordinates. -/
variable [DecidableEq J]

def row (v : Finset J) (q : J → I → ℝ) (a : J → ℝ) (i : I) :=
  ∑ j ∈ v, a j * q j i

def orth (u : Finset I) (v : Finset J) (q : J → I → ℝ) : Prop :=
  ∀ j ∈ v, ∀ k ∈ v, (∑ i ∈ u, q j i * q k i) = if j = k then 1 else 0

theorem row_dot (u : Finset I) (v : Finset J) (q : J → I → ℝ)
    (ho : orth u v q) (a : J → ℝ) (j : J) (hj : j ∈ v) :
    (∑ i ∈ u, q j i * row v q a i) = a j := by
  unfold row
  simp_rw [mul_sum]
  rw [sum_comm, sum_eq_single_of_mem j hj]
  · calc
      _ = a j * ∑ i ∈ u, q j i * q j i := by
        rw [mul_sum]
        exact sum_congr rfl fun i _ => by ring
      _ = _ := by simp [ho j hj j hj]
  · intro k hk h
    calc
      _ = a k * ∑ i ∈ u, q j i * q k i := by
        rw [mul_sum]
        exact sum_congr rfl fun i _ => by ring
      _ = _ := by simp [ho j hj k hk, Ne.symm h]

theorem row_sq (u : Finset I) (v : Finset J) (q : J → I → ℝ)
    (ho : orth u v q) (a : J → ℝ) :
    (∑ i ∈ u, (row v q a i)^2) = ∑ j ∈ v, a j^2 := by
  calc
    _ = ∑ i ∈ u, ∑ j ∈ v, a j * (q j i * row v q a i) := by
      apply sum_congr rfl
      intro i _
      simp_rw [← mul_assoc, ← sum_mul]
      rw [sq]
      rfl
    _ = _ := by
      rw [sum_comm]
      exact sum_congr rfl fun j hj => by rw [← mul_sum, row_dot u v q ho a j hj, sq]

variable [DecidableEq I]

def diagonal (i : I) (s : ℝ) (k : I) := if k = i then s else 0

def rowError (u : Finset I) (i : I) (s : ℝ) (x : I → ℝ) :=
  ∑ k ∈ u, (diagonal i s k - x k)^2

def capture (v : Finset J) (q : J → I → ℝ) (i : I) :=
  ∑ j ∈ v, (q j i)^2

theorem expand_diagonal (u : Finset I) (i : I) (hi : i ∈ u)
    (s : ℝ) (x : I → ℝ) :
    rowError u i s x = s^2 - 2 * s * x i + ∑ k ∈ u, (x k)^2 := by
  have a : (∑ k ∈ u, if k = i then s^2 - 2 * s * x i else 0) =
      s^2 - 2 * s * x i := by simp [hi]
  unfold rowError
  conv_rhs => lhs; rw [← a]
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro k _
  by_cases h : k = i
  · subst k
    simp [diagonal]
    ring
  · simp [diagonal, h]

theorem row_pythagoras (u : Finset I) (v : Finset J) (q : J → I → ℝ)
    (ho : orth u v q) (i : I) (hi : i ∈ u) (s : ℝ) (a : J → ℝ) :
    rowError u i s (row v q a) =
      s^2 * (1 - capture v q i) + ∑ j ∈ v, (a j - s * q j i)^2 := by
  rw [expand_diagonal u i hi, row_sq u v q ho]
  unfold row capture
  have b : (∑ j ∈ v, (a j - s * q j i)^2) =
      (∑ j ∈ v, (a j)^2) - 2 * s * (∑ j ∈ v, a j * q j i)
      + s^2 * (∑ j ∈ v, (q j i)^2) := by
    simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  rw [b]
  ring

theorem capture_le (u : Finset I) (v : Finset J) (q : J → I → ℝ)
    (ho : orth u v q) (i : I) (hi : i ∈ u) :
    capture v q i ≤ 1 := by
  have a : 0 ≤ rowError u i 1 (row v q (fun j => q j i)) :=
    sum_nonneg fun k _ => sq_nonneg _
  rw [row_pythagoras u v q ho i hi] at a
  simp at a
  exact a

omit [DecidableEq I] in
theorem capture_budget (u : Finset I) (v : Finset J) (q : J → I → ℝ)
    (ho : orth u v q) :
    (∑ i ∈ u, capture v q i) = (v.card : ℝ) := by
  unfold capture
  rw [sum_comm]
  have b (j) (hj : j ∈ v) : (∑ i ∈ u, (q j i)^2) = 1 := by
    simp_rw [sq]
    simpa using ho j hj j hj
  rw [sum_congr rfl b]
  simp

def kept (w : Finset I) (i : I) : ℝ := if i ∈ w then 1 else 0

theorem kept_count (u w : Finset I) (h : w ⊆ u) :
    (∑ i ∈ u, kept w i) = (w.card : ℝ) := by
  have a : u.filter (fun i => i ∈ w) = w := by
    ext i
    simp only [mem_filter]
    exact ⟨fun b => b.2, fun b => ⟨h b,b⟩⟩
  unfold kept
  rw [← sum_filter, a]
  simp

/-- Compare at a threshold between the last kept and the first discarded
    squared singular values. Ties are allowed on either side. -/
def leading (u w : Finset I) (s : I → ℝ) (t : ℝ) :=
  ∀ i ∈ u, if i ∈ w then t ≤ (s i)^2 else (s i)^2 ≤ t

theorem optimal_budget (u w : Finset I) (s a : I → ℝ) (t : ℝ)
    (hw : w ⊆ u) (ht : 0 ≤ t) (hs : leading u w s t)
    (lo : ∀ i ∈ u, 0 ≤ a i) (hi : ∀ i ∈ u, a i ≤ 1)
    (budget : ∑ i ∈ u, a i ≤ w.card) :
    (∑ i ∈ u, s i ^ 2 * a i) ≤ ∑ i ∈ u, s i ^ 2 * kept w i := by
  have one (i : I) (h : i ∈ u) :
      s i ^ 2 * a i ≤ s i ^ 2 * kept w i + t * (a i - kept w i) := by
    have p := hs i h
    unfold kept
    by_cases h' : i ∈ w
    · rw [if_pos h'] at p ⊢
      nlinarith [mul_nonneg (sub_nonneg.mpr p) (sub_nonneg.mpr (hi i h))]
    · rw [if_neg h'] at p ⊢
      nlinarith [mul_nonneg (sub_nonneg.mpr p) (lo i h)]
  apply (sum_le_sum one).trans
  rw [sum_add_distrib, ← mul_sum, sum_sub_distrib, kept_count u w hw]
  exact add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos ht (sub_nonpos.mpr budget))

def tail (u w : Finset I) (s : I → ℝ) :=
  ∑ i ∈ u, (s i)^2 * (1 - kept w i)

/-- Any matrix written in an orthonormal basis of at most |w| row directions
    leaves at least the omitted singular energy, even with arbitrary mixing.
    The bound is over all such bases, not just a fixed subspace. -/
theorem tail_lower (u w : Finset I) (v : Finset J) (q : J → I → ℝ)
    (a : I → J → ℝ) (s : I → ℝ) (t : ℝ)
    (hw : w ⊆ u) (ht : 0 ≤ t) (hs : leading u w s t)
    (ho : orth u v q) (hsize : v.card ≤ w.card) :
    tail u w s ≤ ∑ i ∈ u, rowError u i (s i) (row v q (a i)) := by
  have budget : ∑ i ∈ u, capture v q i ≤ w.card := by
    rw [capture_budget u v q ho]
    exact Nat.cast_le.mpr hsize
  have half := optimal_budget u w s (capture v q) t hw ht hs
    (fun i _ => sum_nonneg fun j _ => sq_nonneg _) (capture_le u v q ho) budget
  calc
    _ ≤ ∑ i ∈ u, (s i)^2 * (1 - capture v q i) := by
      unfold tail
      simp only [mul_sub, sum_sub_distrib, mul_one]
      exact sub_le_sub_left half _
    _ ≤ _ := by
      apply sum_le_sum
      intro i hi
      rw [row_pythagoras u v q ho i hi]
      exact le_add_of_nonneg_right (sum_nonneg fun j _ => sq_nonneg _)

def axis (j i : I) : ℝ := if i = j then 1 else 0

theorem axis_orth (u w : Finset I) (hw : w ⊆ u) : orth u w axis := by
  intro j hj k hk
  unfold axis
  simp [ite_mul, hw hj, hw hk, eq_comm]

theorem tail_attained (u w : Finset I) (s : I → ℝ) (hw : w ⊆ u) :
    (∑ i ∈ u, rowError u i (s i)
      (row w axis (fun j => s i * axis j i))) = tail u w s := by
  apply sum_congr rfl
  intro i hi
  rw [row_pythagoras u w axis (axis_orth u w hw) i hi]
  have eq : capture w axis i = kept w i := by
    unfold capture axis kept
    simp [ite_pow]
  simp [eq]

/- A direct certificate for weighted least squares. A centred design with
   extra ridge rows can be rotated and whitened to give the hypotheses.
   F is stored as features × observations. θ and P are in singular coordinates. -/
variable {N : Type}

/-- Features are weighted-centred and weighted-orthonormal, targets are
    weighted-centred, and the cross moment is diagonal. Extra ridge rows can
    be zero on the intercept and target. -/
structure Frame (u : Finset I) (o : Finset N) (p c : N → ℝ)
    (F Y : I → N → ℝ) (s : I → ℝ) : Prop where
  pos : ∀ n ∈ o, 0 ≤ p n
  fc : ∀ i ∈ u, ∑ n ∈ o, p n * c n * F i n = 0
  yc : ∀ j ∈ u, ∑ n ∈ o, p n * c n * Y j n = 0
  gram : ∀ i ∈ u, ∀ j ∈ u, ∑ n ∈ o, p n * F i n * F j n =
      if i = j then 1 else 0
  cross : ∀ i ∈ u, ∀ j ∈ u, ∑ n ∈ o, p n * F i n * Y j n =
      diagonal i (s i) j

def pred (u : Finset I) (F : I → N → ℝ) (P : I → I → ℝ) (j : I) (n : N) :=
  ∑ i ∈ u, P i j * F i n

def objective (u : Finset I) (o : Finset N) (p c : N → ℝ)
    (F Y : I → N → ℝ) (P : I → I → ℝ) (b : I → ℝ) :=
  ∑ j ∈ u, ∑ n ∈ o, p n * (Y j n - pred u F P j n - b j * c n)^2

variable {u : Finset I} {o : Finset N} {p c : N → ℝ}
    {F Y : I → N → ℝ} {s : I → ℝ}

omit [DecidableEq I] in
theorem exchange (u : Finset I) (o : Finset N) (p : N → ℝ)
    (F : I → N → ℝ) (P : I → I → ℝ) (j : I) (z : N → ℝ) :
    ∑ n ∈ o, p n * z n * pred u F P j n =
    ∑ i ∈ u, P i j * (∑ n ∈ o, p n * z n * F i n) := by
  unfold pred
  simp_rw [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun n _ => by ring

theorem lookup (h : Frame u o p c F Y s) (P : I → I → ℝ) (j i : I) (hi : i ∈ u) :
    ∑ n ∈ o, p n * F i n * pred u F P j n = P i j := by
  rw [exchange]
  rw [sum_eq_single_of_mem i hi]
  · simp [h.gram i hi i hi]
  · intro k hk hki
    simp [h.gram i hi k hk, Ne.symm hki]

theorem centred (h : Frame u o p c F Y s) (P : I → I → ℝ) (j : I) :
    ∑ n ∈ o, p n * c n * pred u F P j n = 0 := by
  rw [exchange]
  exact sum_eq_zero fun i hi => by rw [h.fc i hi, mul_zero]

theorem normal (h : Frame u o p c F Y s) (P : I → I → ℝ) (j : I) (hj : j ∈ u) :
    ∑ n ∈ o, p n * (pred u F P j n - 2 * Y j n) * pred u F P j n =
    ∑ i ∈ u, (P i j ^ 2 - 2 * diagonal i (s i) j * P i j) := by
  rw [exchange]
  apply sum_congr rfl
  intro i hi
  have k : ∑ n ∈ o, p n * (pred u F P j n - 2 * Y j n) * F i n =
      (∑ n ∈ o, p n * F i n * pred u F P j n) -
      2 * ∑ n ∈ o, p n * F i n * Y j n := by
    rw [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun n _ => by ring
  rw [k, lookup h P j i hi, h.cross i hi j hj]
  ring

omit [DecidableEq I] in
def baseline (u : Finset I) (o : Finset N) (p : N → ℝ)
    (Y : I → N → ℝ) := ∑ j ∈ u, ∑ n ∈ o, p n * (Y j n)^2

omit [DecidableEq I] in
def shift (u : Finset I) (o : Finset N) (p c : N → ℝ)
    (b : I → ℝ) := ∑ j ∈ u, ∑ n ∈ o, p n * (b j * c n)^2

theorem quadratic (h : Frame u o p c F Y s) (P : I → I → ℝ) (b : I → ℝ)
    (j : I) (hj : j ∈ u) :
    (∑ n ∈ o, p n * (Y j n - pred u F P j n - b j * c n)^2) =
      (∑ n ∈ o, p n * (Y j n)^2) + (∑ n ∈ o, p n * (b j * c n)^2) +
      ∑ i ∈ u, (P i j ^ 2 - 2 * diagonal i (s i) j * P i j) := by
  have off : 2 * b j * ((∑ n ∈ o, p n * c n * pred u F P j n) -
      ∑ n ∈ o, p n * c n * Y j n) = 0 := by
    rw [centred h, h.yc j hj]
    ring
  rw [← normal h P j hj]
  conv_rhs => rw [← add_zero (_ + _ + _), ← off]
  simp only [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun n _ => by ring

theorem completion (h : Frame u o p c F Y s) (P : I → I → ℝ) (b : I → ℝ) :
    objective u o p c F Y P b =
      baseline u o p Y + shift u o p c b -
        (∑ i ∈ u, (s i)^2) + ∑ i ∈ u, rowError u i (s i) (P i) := by
  unfold objective baseline shift
  rw [sum_congr rfl (quadratic h P b), sum_add_distrib, sum_add_distrib]
  have z : (∑ j ∈ u, ∑ i ∈ u, (P i j^2 - 2 * diagonal i (s i) j * P i j)) =
      (∑ i ∈ u, rowError u i (s i) (P i)) - ∑ i ∈ u, (s i)^2 := by
    rw [sum_comm, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i hi
    have l : ∑ j ∈ u, (diagonal i (s i) j)^2 = (s i)^2 := by
      simp [diagonal, ite_pow, hi]
    unfold rowError
    conv_rhs => rhs; rw [← l]
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun j _ => by ring
  rw [z]
  ring

theorem rank_optimum (h : Frame u o p c F Y s)
    (w : Finset I) (v : Finset J) (q : J → I → ℝ) (a : I → J → ℝ)
    (b : I → ℝ) (t : ℝ) (hw : w ⊆ u) (ht : 0 ≤ t) (hs : leading u w s t)
    (ho : orth u v q) (hsize : v.card ≤ w.card) :
    objective u o p c F Y
        (fun i => row w axis (fun j => s i * axis j i)) (fun _ => 0) ≤
    objective u o p c F Y (fun i => row v q (a i)) b := by
  rw [completion h, completion h, tail_attained u w s hw]
  have nonneg : 0 ≤ shift u o p c b := sum_nonneg fun _ _ =>
    sum_nonneg fun n hn => mul_nonneg (h.pos n hn) (sq_nonneg _)
  have zero : shift u o p c (fun _ => 0) = 0 := by simp [shift]
  rw [zero]
  exact add_le_add
    (sub_le_sub_right (add_le_add_left nonneg _) _)
    (tail_lower u w v q a s t hw ht hs ho hsize)

theorem energy_reduction (h : Frame u o p c F Y s) (w : Finset I) (hw : w ⊆ u) :
    baseline u o p Y -
      objective u o p c F Y
        (fun i => row w axis (fun j => s i * axis j i)) (fun _ => 0) =
      ∑ i ∈ w, (s i)^2 := by
  rw [completion h, tail_attained u w s hw]
  have zero : shift u o p c (fun _ => 0) = 0 := by simp [shift]
  have a : u.filter (fun i => i ∈ w) = w := by
    ext i
    simp only [mem_filter]
    exact ⟨fun b => b.2, fun b => ⟨hw b,b⟩⟩
  unfold tail kept
  simp only [mul_sub, mul_one, mul_ite, mul_zero, sum_sub_distrib, ← sum_filter, a, zero]
  ring

end EquiSymbol.InkTransport
